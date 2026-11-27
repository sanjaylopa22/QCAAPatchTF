"""
Run from the repo root BEFORE launching any experiments:

    python test_quantum_equivalence.py

Checks (all must PASS):
  A. torch statevector backend == PennyLane backend (forward outputs AND gradients), CPU
  B. classical "cosine" control == quantum circuit without CNOTs (reviewer's closed form), CPU
  C. all three feature maps are bounded in [-1,1] and |S_q| <= n_q (Lemma 1)
  D. parameter counts: matched-parameter MLP control vs the quantum branch
  E. GPU (if available): torch backend runs forward+backward WITHOUT the NVRTC/complex-kernel error
     that PennyLane-on-GPU raised, and matches the CPU result
  F. rough speed comparison

Context: with the 'pennylane' backend on CUDA tensors, PennyLane builds complex matrices on the GPU and
torch JIT-compiles a complex kernel via NVRTC, which failed with "libnvrtc-builtins.so.13.0" missing.
The 'torch' backend uses only real tensors (RY and CNOT are real gates) and avoids that code path.
"""
import sys
import time

import torch

from layers.SelfAttention_Family import QuantumClassicalAttention as QCA

FAILS = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        FAILS.append(name)


def make(**kw):
    base = dict(d_keys=8, n_heads=4, num_qubits=4, num_var_layers=2, attention_dropout=0.0,
                output_attention=False, quantum_weight=0.5)
    base.update(kw)
    return QCA(**base)


def inputs(B=4, L=12, H=4, E=8, device="cpu", seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(B, L, H, E, generator=g).to(device).requires_grad_(True)
    k = torch.randn(B, L, H, E, generator=g).to(device)
    v = torch.randn(B, L, H, E, generator=g).to(device)
    return q, k, v


torch.manual_seed(0)

# ---------------- A. torch backend vs PennyLane ----------------
for ent in (True, False):
    for shared in (True, False):
        m_t = make(quantum_backend="torch", use_entanglement=ent, share_circuit_across_heads=shared)
        m_p = make(quantum_backend="pennylane", use_entanglement=ent, share_circuit_across_heads=shared)
        m_p.load_state_dict(m_t.state_dict())
        with torch.no_grad():
            for m in (m_t, m_p):
                m.var_params.normal_(0, 0.8)      # non-trivial circuit weights
            m_p.var_params.copy_(m_t.var_params)
        q1, k, v = inputs(); q2, _, _ = inputs()
        o1, _ = m_t(q1, k, v); o2, _ = m_p(q2, k, v)
        o1.sum().backward(); o2.sum().backward()
        d_out = (o1 - o2).abs().max().item()
        d_grad_q = (q1.grad - q2.grad).abs().max().item()
        d_grad_p = (m_t.var_params.grad - m_p.var_params.grad).abs().max().item()
        check(f"A. torch==PennyLane (entangle={ent}, shared_heads={shared})",
              d_out < 1e-4 and d_grad_q < 1e-4 and d_grad_p < 1e-4,
              f"max|out diff|={d_out:.1e}, |dq diff|={d_grad_q:.1e}, |dtheta diff|={d_grad_p:.1e}")

# ---------------- B. cosine control == no-CNOT circuit ----------------
m_ne = make(use_entanglement=False)
m_cos = make(quantum_score_type="cosine")
m_cos.load_state_dict(m_ne.state_dict())
with torch.no_grad():
    m_ne.var_params.normal_(0, 0.8); m_cos.var_params.copy_(m_ne.var_params)
q, k, v = inputs()
o_ne, _ = m_ne(q, k, v); o_cos, _ = m_cos(q, k, v)
d = (o_ne - o_cos).abs().max().item()
check("B. no-CNOT circuit == classical cosine map", d < 1e-5, f"max|diff|={d:.1e}")

# ---------------- C. boundedness ----------------
for st in ("quantum", "cosine", "mlp"):
    m = make(quantum_score_type=st)
    with torch.no_grad():
        for p in m.parameters():
            p.mul_(5.0)                           # push parameters far from init
    x = torch.randn(64, 12, 4, 8) * 10
    fq = m._score_features(x, "q"); fk = m._score_features(x, "k")
    Sq = torch.einsum("blhq,bshq->bhls", fq, fk)
    check(f"C. bounded features and |S_q|<=n_q ({st})",
          fq.abs().max() <= 1 + 1e-6 and Sq.abs().max() <= 4 + 1e-4,
          f"max|f|={fq.abs().max():.4f}, max|S_q|={Sq.abs().max():.4f} (bound 4)")

# ---------------- D. parameter counts ----------------
for st in ("quantum", "cosine", "mlp"):
    m = make(quantum_score_type=st)
    actual = sum(p.numel() for p in m.parameters())
    claimed = m.branch_param_count()["total"]
    extra = f", hidden={m.control_hidden}" if st == "mlp" else ""
    check(f"D. param count ({st}){extra}", actual == claimed, f"actual={actual}, reported={claimed}")
pq = make().branch_param_count()["total"]; pm = make(quantum_score_type="mlp").branch_param_count()["total"]
print(f"   -> quantum branch: {pq} params | matched MLP control: {pm} params  (report both in the paper)")

# ---------------- E. GPU ----------------
if torch.cuda.is_available():
    try:
        m = make().cuda()
        q, k, v = inputs(device="cuda")
        o, _ = m(q, k, v); o.sum().backward()
        torch.cuda.synchronize()
        m_cpu = make(); m_cpu.load_state_dict(m.cpu().state_dict()); m.cuda()
        qc, kc, vc = inputs()
        oc, _ = m_cpu(qc, kc, vc)
        d = (o.detach().cpu() - oc.detach()).abs().max().item()
        check("E. GPU forward+backward with torch backend", d < 1e-4, f"max|GPU-CPU diff|={d:.1e}")
    except Exception as e:                                         # noqa
        check("E. GPU forward+backward with torch backend", False, f"-> {type(e).__name__}: {str(e)[:200]}")
else:
    print("[SKIP] E. no CUDA device visible to torch")

# ---------------- F. speed ----------------
def bench(backend, device, B=224, iters=3):
    m = make(quantum_backend=backend).to(device)
    q, k, v = inputs(B=B, device=device)
    o, _ = m(q, k, v); o.sum().backward()                           # warm-up
    if device == "cuda": torch.cuda.synchronize()
    t = time.time()
    for _ in range(iters):
        q.grad = None; o, _ = m(q, k, v); o.sum().backward()
    if device == "cuda": torch.cuda.synchronize()
    return (time.time() - t) / iters

print("\nSpeed (fwd+bwd of ONE attention layer, B=224 = 32 batch x 7 variates, L=S=12, H=4):")
print(f"   torch backend, cpu : {bench('torch', 'cpu'):.3f} s")
print(f"   pennylane,     cpu : {bench('pennylane', 'cpu', iters=1):.3f} s")
if torch.cuda.is_available():
    print(f"   torch backend, cuda: {bench('torch', 'cuda'):.3f} s")

print("\n" + ("ALL CHECKS PASSED" if not FAILS else f"FAILED: {FAILS}"))
sys.exit(1 if FAILS else 0)

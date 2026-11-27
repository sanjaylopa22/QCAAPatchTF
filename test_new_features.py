"""
Run from the repo root:  python test_new_features.py
Tests the reviewer-driven additions (QCSA placement, num_patches/stride override, learnable lambda,
separate Q/K circuit sharing, |lambda*S_q|/|S_c| diagnostics, all three tasks).
"""
import sys
from types import SimpleNamespace

import torch

from layers.SelfAttention_Family import QuantumClassicalAttention as QCA, QuantumAttention
from models.QCAAPatchTF import Model

FAILS = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        FAILS.append(name)


def cfg(**kw):
    base = dict(task_name="long_term_forecast", seq_len=96, pred_len=24, enc_in=7, d_model=32, n_heads=4,
                e_layers=4, d_ff=64, dropout=0.0, activation="gelu", factor=1, output_attention=False,
                use_quantum_attention=True, num_class=5)
    base.update(kw)
    return SimpleNamespace(**base)


def layer_types(m):
    return ["Q" if isinstance(l.attention.inner_attention, QuantumAttention) else "F" for l in m.encoder.attn_layers]


torch.manual_seed(0)

# ---------------- 1. QCSA placement ----------------
expect = {"even": "QFQF", "odd": "FQFQ", "all": "QQQQ", "first": "QFFF", "last": "FFFQ"}
for k, v in expect.items():
    got = "".join(layer_types(Model(cfg(qcsa_layers=k))))
    check(f"1. qcsa_layers={k}", got == v, f"(got {got}, expected {v})")
check("1. use_quantum_attention=False -> all FA", "".join(layer_types(Model(cfg(use_quantum_attention=False)))) == "FFFF")
try:
    Model(cfg(qcsa_layers="odd", e_layers=1)); check("1. empty placement raises", False)
except ValueError:
    check("1. empty placement raises", True)
try:
    Model(cfg(qcsa_layers="bogus")); check("1. unknown placement raises", False)
except ValueError:
    check("1. unknown placement raises", True)

# ---------------- 2. patching options ----------------
for npch, exp_pl in [(6, 16), (4, 24), (12, 8), (3, 32)]:
    m = Model(cfg(num_patches=npch))
    check(f"2. num_patches={npch} -> patch_len={exp_pl}", m.patch_len == exp_pl, f"(got {m.patch_len})")
    out = m(torch.randn(2, 96, 7), None, None, None)
    check(f"2. forward ok with num_patches={npch}", out.shape == (2, 24, 7), f"{tuple(out.shape)}")
for pl, st in [(16, 16), (16, 8), (24, 6), (8, 8)]:
    m = Model(cfg(patch_len_override=pl, patch_stride_override=st))
    out = m(torch.randn(2, 96, 7), None, None, None)
    check(f"2. fixed patch {pl}/stride {st} forward", out.shape == (2, 24, 7) and m.patch_len == pl)
m = Model(cfg(patch_len_override=16))   # stride defaults to patch_len//2
check("2. override without stride -> stride = patch_len//2", m.patch_embedding.stride == 8)

# ---------------- 3. lambda ----------------
a = QCA(d_keys=8, n_heads=4, quantum_weight=0.7)
check("3. fixed lambda is a buffer, not a parameter", abs(float(a.quantum_weight) - 0.7) < 1e-6 and
      all(p is not a.quantum_weight for p in a.parameters()))
b = QCA(d_keys=8, n_heads=4, quantum_weight=0.7, learnable_lambda=True)
x = torch.randn(2, 6, 4, 8)
o, _ = b(x, x, x); o.sum().backward()
check("3. learnable lambda gets a gradient", b.quantum_weight.grad is not None and float(b.quantum_weight.grad.abs()) > 0)
check("3. deprecated entanglement_factor alias", abs(float(QCA(d_keys=8, entanglement_factor=0.3).quantum_weight) - 0.3) < 1e-7)

# ---------------- 4. Q/K sharing ----------------
s1 = QCA(d_keys=8, n_heads=4, share_qk_circuit=True)
s2 = QCA(d_keys=8, n_heads=4, share_qk_circuit=False)
check("4. shared Q/K -> no var_params_k", not hasattr(s1, "var_params_k"))
check("4. separate Q/K -> var_params_k exists", hasattr(s2, "var_params_k"))
for m, nm in ((s1, "shared"), (s2, "separate")):
    check(f"4. param count ({nm} Q/K) matches", sum(p.numel() for p in m.parameters()) == m.branch_param_count()["total"],
          f"{sum(p.numel() for p in m.parameters())} vs {m.branch_param_count()['total']}")
o, _ = s2(x, x, x); o.sum().backward()
check("4. both theta blocks receive gradients", s2.var_params.grad is not None and s2.var_params_k.grad is not None
      and float(s2.var_params.grad.abs().sum()) > 0 and float(s2.var_params_k.grad.abs().sum()) > 0)
for kw in (dict(learnable_lambda=True), dict(share_circuit_across_heads=False, share_qk_circuit=False),
           dict(quantum_score_type="mlp", learnable_lambda=True)):
    m = QCA(d_keys=8, n_heads=4, **kw)
    check(f"4. param count {kw}", sum(p.numel() for p in m.parameters()) == m.branch_param_count()["total"])

# ---------------- 5. diagnostics ----------------
d = QCA(d_keys=8, n_heads=4, quantum_weight=0.5, track_stats=True, attention_dropout=0.0)
q = torch.randn(3, 6, 4, 8); k = torch.randn(3, 6, 4, 8); v = torch.randn(3, 6, 4, 8)
d.train(); d(q, k, v); d.eval()
with torch.no_grad():
    d(q, k, v)
st_tr, st_ev = d.get_stats("train"), d.get_stats("eval")
check("5. train and eval stats recorded separately", st_tr["n_forward_calls"] == 1 and st_ev["n_forward_calls"] == 1)
with torch.no_grad():
    s_c = torch.einsum("blhe,bshe->bhls", q, k)
    sq = d.quantum_weight * torch.einsum("blhq,bshq->bhls", d._score_features(q, "q"), d._score_features(k, "k"))
    manual = float(sq.abs().mean() / s_c.abs().mean())
check("5. ratio matches manual computation", abs(st_tr["ratio_lambda_Sq_over_Sc"] - manual) < 1e-5,
      f"{st_tr['ratio_lambda_Sq_over_Sc']:.5f} vs {manual:.5f}")
check("5. max |lambda S_q| <= lambda * n_q (Lemma 1)", st_tr["max_abs_lambda_S_q"] <= st_tr["worst_case_logit_shift"] + 1e-6,
      f"{st_tr['max_abs_lambda_S_q']:.4f} <= {st_tr['worst_case_logit_shift']:.4f}")
d.reset_stats()
check("5. reset_stats", d.get_stats("train") is None and d.get_stats("eval") is None)
nt = QCA(d_keys=8, n_heads=4, track_stats=False); nt(q, k, v)
check("5. no recording when track_stats=False", nt.get_stats("train") is None)

# ---------------- 6. all three tasks with QCSA ----------------
m = Model(cfg(task_name="long_term_forecast")); o = m(torch.randn(2, 96, 7), None, None, None)
check("6. forecast shape", o.shape == (2, 24, 7)); o.sum().backward()
m = Model(cfg(task_name="anomaly_detection", pred_len=0)); o = m(torch.randn(2, 96, 7), None, None, None)
check("6. anomaly shape", o.shape == (2, 96, 7)); o.sum().backward()
m = Model(cfg(task_name="classification", pred_len=0)); o = m(torch.randn(2, 96, 7), None, None, None)
check("6. classification shape", o.shape == (2, 5)); o.sum().backward()
qc = [p for n, p in Model(cfg()).named_parameters() if "var_params" in n]
check("6. circuit parameters exist inside the full model", len(qc) == 2, f"({len(qc)} layers)")

# ---------------- 7. activation checkpointing ----------------
for nq in (4, 8):
    ma = QCA(d_keys=8, n_heads=4, num_qubits=nq, attention_dropout=0.0, quantum_checkpoint=False)
    mb = QCA(d_keys=8, n_heads=4, num_qubits=nq, attention_dropout=0.0, quantum_checkpoint=True)
    mb.load_state_dict(ma.state_dict())
    with torch.no_grad():
        ma.var_params.normal_(0, 0.8); mb.var_params.copy_(ma.var_params)
    xa = torch.randn(8, 12, 4, 8, requires_grad=True); xb = xa.detach().clone().requires_grad_(True)
    ma.train(); mb.train()
    oa, _ = ma(xa, xa, xa); ob, _ = mb(xb, xb, xb)
    oa.pow(2).sum().backward(); ob.pow(2).sum().backward()
    dg = max((xa.grad - xb.grad).abs().max().item(), (ma.var_params.grad - mb.var_params.grad).abs().max().item())
    check(f"7. checkpoint == no checkpoint (n_q={nq})", (oa - ob).abs().max().item() < 1e-6 and dg < 1e-5,
          f"out diff={(oa-ob).abs().max().item():.1e}, grad diff={dg:.1e}")

def _saved_mib(fn):
    tot = [0]
    def pack(t):
        tot[0] += t.numel() * t.element_size(); return t
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        fn()
    return tot[0] / 2 ** 20
m_plain = QCA(d_keys=8, n_heads=4, num_qubits=8, quantum_checkpoint=False).train()
m_ckpt = QCA(d_keys=8, n_heads=4, num_qubits=8, quantum_checkpoint=True).train()
xx = torch.randn(64, 12, 4, 8)
mp = _saved_mib(lambda: m_plain(xx, xx, xx)[0].sum()); mc = _saved_mib(lambda: m_ckpt(xx, xx, xx)[0].sum())
check("7. checkpointing reduces saved activations (n_q=8)", mc < 0.5 * mp, f"{mp:.0f} MiB -> {mc:.0f} MiB")

print("\n" + ("ALL CHECKS PASSED" if not FAILS else f"FAILED: {FAILS}"))
sys.exit(1 if FAILS else 0)

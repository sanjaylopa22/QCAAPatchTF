"""
Runtime benchmark: same architecture with and without the quantum term (Reviewer 1 minor 10; Reviewer 2 comment 1).

Measures, on random data of the stated shape (no dataset needed):
  * train_ms_per_iter : one optimisation step = forward + backward + Adam update, batch size B
  * infer_ms_per_batch: forward pass only (torch.no_grad, eval mode), batch size B
Both are medians over --repeats timed iterations after --warmup untimed ones, with CUDA synchronisation.

IMPORTANT FRAMING (state it in the paper): every QCSA variant here is a CLASSICAL simulation of the circuit. These
timings quantify the cost of simulating the quantum term; they say nothing about the runtime on quantum hardware.
The informative comparison is QCSA vs FA-only (same model, quantum term off) -- speed against other architectures
mostly reflects model size and patching, not the quantum term.

Usage (repo root):
  python benchmark_runtime.py                                   # QCAAPatchTF variants only
  python benchmark_runtime.py --baselines PatchTST iTransformer DLinear   # also TSLib baselines (best effort)
  python benchmark_runtime.py --num_qubits 4 6 8                # QCSA at several qubit counts
"""
import argparse
import csv
import statistics
import time
from types import SimpleNamespace

import torch


def cfg(a, **kw):
    base = dict(task_name="long_term_forecast", seq_len=a.seq_len, label_len=a.seq_len // 2, pred_len=a.pred_len,
                enc_in=a.enc_in, dec_in=a.enc_in, c_out=a.enc_in, d_model=a.d_model, n_heads=a.n_heads,
                e_layers=a.e_layers, d_layers=1, d_ff=a.d_ff, dropout=0.1, activation="gelu", factor=3,
                output_attention=False, use_quantum_attention=False, embed="timeF", freq="h", moving_avg=25,
                distil=True, top_k=5, num_kernels=6, individual=False, channel_independence=1, use_norm=1,
                down_sampling_layers=0, down_sampling_window=1, down_sampling_method=None, decomp_method="moving_avg",
                seg_len=48, num_class=2, expand=2, d_conv=4)
    base.update(kw)
    return SimpleNamespace(**base)


def make_model(name, a, **kw):
    if name == "QCAAPatchTF":
        from models.QCAAPatchTF import Model
        return Model(cfg(a, **kw))
    import importlib
    return importlib.import_module(f"models.{name}").Model(cfg(a, **kw))


def run_once(model, x, xm, xd, xdm, y, opt, train):
    if train:
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(model(x, xm, xd, xdm)[:, -y.shape[1]:, :], y)
        loss.backward()
        opt.step()
    else:
        with torch.no_grad():
            model(x, xm, xd, xdm)


def timeit(model, a, dev, train):
    B, L, P, C = a.batch, a.seq_len, a.pred_len, a.enc_in
    x = torch.randn(B, L, C, device=dev); xm = torch.randn(B, L, 4, device=dev)
    xd = torch.randn(B, L // 2 + P, C, device=dev); xdm = torch.randn(B, L // 2 + P, 4, device=dev)
    y = torch.randn(B, P, C, device=dev)
    model.train(train)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4) if train else None
    ts = []
    for i in range(a.warmup + a.repeats):
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        run_once(model, x, xm, xd, xdm, y, opt, train)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        if i >= a.warmup:
            ts.append((time.perf_counter() - t0) * 1000)
    return statistics.median(ts), (min(ts), max(ts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq_len", type=int, default=96)
    ap.add_argument("--pred_len", type=int, default=96)
    ap.add_argument("--enc_in", type=int, default=7)
    ap.add_argument("--d_model", type=int, default=32)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--e_layers", type=int, default=4)
    ap.add_argument("--d_ff", type=int, default=64)
    ap.add_argument("--num_qubits", type=int, nargs="+", default=[4])
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--baselines", nargs="*", default=[])
    ap.add_argument("--pennylane", action="store_true", help="also time the PennyLane backend (slow)")
    ap.add_argument("--out", default="runtime_benchmark.csv")
    a = ap.parse_args()
    dev = torch.device("cuda" if (a.device == "auto" and torch.cuda.is_available()) else ("cpu" if a.device == "auto" else a.device))

    variants = [("QCAAPatchTF FA-only (quantum term off)", "QCAAPatchTF", dict(use_quantum_attention=False))]
    for nq in a.num_qubits:
        variants.append((f"QCAAPatchTF QCSA n_q={nq} (torch statevector)", "QCAAPatchTF",
                         dict(use_quantum_attention=True, num_qubits=nq)))
    variants.append(("QCAAPatchTF classical bounded-MLP control", "QCAAPatchTF",
                     dict(use_quantum_attention=True, quantum_score_type="mlp")))
    if a.pennylane:
        variants.append((f"QCAAPatchTF QCSA n_q={a.num_qubits[0]} (PennyLane backend)", "QCAAPatchTF",
                         dict(use_quantum_attention=True, num_qubits=a.num_qubits[0], quantum_backend="pennylane")))
    for b in a.baselines:
        variants.append((b, b, {}))

    print(f"device={dev} ({torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu'}) | batch={a.batch} seq_len={a.seq_len} "
          f"pred_len={a.pred_len} vars={a.enc_in} d_model={a.d_model} heads={a.n_heads} layers={a.e_layers}")
    print("All QCSA rows are CLASSICAL SIMULATIONS of the circuit; timings do not predict quantum-hardware runtime.\n")
    rows, base_train = [], None
    for label, name, kw in variants:
        try:
            m = make_model(name, a, **kw).to(dev)
            n_par = sum(p.numel() for p in m.parameters())
            tr, tr_rng = timeit(m, a, dev, True)
            inf, inf_rng = timeit(m, a, dev, False)
        except Exception as e:  # noqa
            print(f"[skip] {label}: {type(e).__name__}: {str(e)[:120]}")
            continue
        base_train = tr if base_train is None else base_train
        rows.append([label, n_par, f"{tr:.1f}", f"{inf:.1f}", f"{tr / base_train:.2f}x"])
        print(f"{label:58s} params={n_par:>9,d}  train {tr:8.1f} ms/iter  infer {inf:8.1f} ms/batch  ({tr / base_train:.2f}x FA-only train)")
        del m
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["variant", "n_params", "train_ms_per_iter", "infer_ms_per_batch", "train_vs_FA_only"]); w.writerows(rows)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()

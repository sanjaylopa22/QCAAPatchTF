"""
Place at utils/qcsa_logging.py.

Reproducibility + diagnostics requested in review (R1 MC3 / MC9):
  * dump_run_config : every run writes results/<setting>/run_config.json with ALL arguments, parameter
                      counts, optimizer, gradient method, library versions, git commit, device.
  * collect/reset/dump QCSA stats : empirical magnitude ratio |lambda*S_q| / |S_c| per QCSA layer, measured
                      during training (training-mode passes) and on the test set (eval-mode passes).
"""
import json
import os
import platform
import subprocess
import sys

import torch


def _jsonable(v):
    if isinstance(v, (int, float, str, bool)) or v is None:
        return v
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return str(v)


def _git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def qcsa_modules(model):
    return [m for m in model.modules() if hasattr(m, "get_stats") and hasattr(m, "reset_stats")]


def describe_attention_layers(model):
    out = []
    for i, m in enumerate(qcsa_modules(model)):
        out.append({"qcsa_module_index": i, "score_type": m.quantum_score_type, "backend": m.quantum_backend,
                    "num_qubits": m.num_qubits, "num_var_layers": m.num_var_layers,
                    "use_entanglement": m.use_entanglement, "use_quantum_term": m.use_quantum_term,
                    "use_classical_term": m.use_classical_term, "lambda_init_or_current": float(m.quantum_weight.detach()),
                    "learnable_lambda": m.learnable_lambda, "share_across_heads": m.share_circuit_across_heads,
                    "share_qk_circuit": m.share_qk_circuit, "branch_params": m.branch_param_count()})
    return out


def dump_run_config(args, model, setting, results_root="./results"):
    d = os.path.join(results_root, setting)
    os.makedirs(d, exist_ok=True)
    info = {k: _jsonable(v) for k, v in vars(args).items()}
    n_total = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    task = str(getattr(args, "task_name", ""))
    info["_derived"] = {
        "n_params_total": n_total,
        "n_params_trainable": n_train,
        "optimizer": "RAdam (exp_classification)" if task == "classification" else "Adam (exp_*.py)",
        "gradient_method": "reverse-mode autograd (backprop) through the circuit simulation; "
                           "no parameter-shift / hardware execution",
        "qcsa_layers": describe_attention_layers(model),
        "torch": torch.__version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "git_commit": _git_commit(),
    }
    try:
        import pennylane as qml
        info["_derived"]["pennylane"] = qml.__version__
    except Exception:
        info["_derived"]["pennylane"] = None
    with open(os.path.join(d, "run_config.json"), "w") as f:
        json.dump(info, f, indent=2)
    return info


def reset_qcsa_stats(model):
    for m in qcsa_modules(model):
        m.reset_stats()


def collect_qcsa_stats(model, mode):
    res = []
    for i, m in enumerate(qcsa_modules(model)):
        s = m.get_stats(mode)
        if s is not None:
            s["qcsa_module_index"] = i
            res.append(s)
    return res


def dump_qcsa_stats(setting, train_stats, eval_stats, results_root="./results"):
    d = os.path.join(results_root, setting)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "qcsa_stats.json"), "w") as f:
        json.dump({"during_training": train_stats, "test_set_eval": eval_stats}, f, indent=2)
    for tag, stats in (("training", train_stats), ("test", eval_stats)):
        for s in stats:
            print(f"[QCSA stats/{tag}] module {s['qcsa_module_index']}: lambda={s['lambda']:.3f}  "
                  f"mean|lambda*S_q|/mean|S_c| = {s['ratio_lambda_Sq_over_Sc']:.4f}  "
                  f"max|lambda*S_q| = {s['max_abs_lambda_S_q']:.3f} (worst case {s['worst_case_logit_shift']:.3f})")

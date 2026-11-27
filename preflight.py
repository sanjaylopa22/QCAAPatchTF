"""
Pre-flight check -- run BEFORE launching experiments:   python preflight.py --suites ablation long pems classification anomaly m4

Blocking problems (exit code 1): code files not in place, a requested model missing or not registered in exp/exp_basic.py,
dataset files missing for a requested suite, WOPT_PL unset or equal to the derived patch length (SEQ_LEN // 6).
"""
import argparse
import os
import sys

DATASETS = {
    "ablation": ["./dataset/ETT-small/ETTh2.csv", "./dataset/ETT-small/ETTm2.csv", "./dataset/weather/weather.csv",
                 "./dataset/exchange_rate/exchange_rate.csv"],
    "long": ["./dataset/ETT-small/ETTh1.csv", "./dataset/ETT-small/ETTh2.csv", "./dataset/ETT-small/ETTm1.csv",
             "./dataset/ETT-small/ETTm2.csv", "./dataset/weather/weather.csv", "./dataset/electricity/electricity.csv",
             "./dataset/exchange_rate/exchange_rate.csv", "./dataset/traffic/traffic.csv"],
    "pems": [f"./dataset/PEMS/PEMS0{i}.npz" for i in (3, 4, 7, 8)],
    "classification": [f"./dataset/{n}" for n in ("EthanolConcentration", "Handwriting", "Heartbeat", "FaceDetection",
                                                    "JapaneseVowels", "UWaveGestureLibrary", "SpokenArabicDigits")],
    "anomaly": [f"./dataset/{n}" for n in ("SMD", "MSL", "SMAP", "SWaT", "PSM")],
    "m4": ["./dataset/m4"],
}
CODE_MARKERS = [
    ("run.py", "global_seed", "seed fix + new flags (run.py)"),
    ("run.py", "skip_if_done", "resume support (run.py)"),
    ("models/QCAAPatchTF.py", "quantum_score_type", "model wrapper (models/QCAAPatchTF.py)"),
    ("layers/SelfAttention_Family.py", "class QuantumClassicalAttention", "attention module (layers/SelfAttention_Family.py)"),
    ("utils/qcsa_logging.py", "dump_run_config", "logging helpers (utils/qcsa_logging.py)"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suites", nargs="+", default=["ablation"], choices=sorted(DATASETS))
    ap.add_argument("--models", nargs="*", default=["QCAAPatchTF"])
    a = ap.parse_args()
    blocking, warnings = [], []

    def report(ok, msg, blocker=True):
        print(("[ ok ] " if ok else ("[FAIL] " if blocker else "[warn] ")) + msg)
        if not ok:
            (blocking if blocker else warnings).append(msg)

    try:
        import torch
        report(True, f"torch {torch.__version__}, cuda available: {torch.cuda.is_available()}"
                     + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
        report(torch.cuda.is_available(), "a CUDA GPU is visible to torch (CPU runs would be very slow)", blocker=False)
    except Exception as e:  # noqa
        report(False, f"torch import failed: {e}")
    try:
        import scipy  # noqa
        report(True, "scipy available (needed by the aggregators)")
    except Exception:
        report(False, "scipy missing: pip install scipy")
    try:
        import pennylane  # noqa
        report(True, f"pennylane {pennylane.__version__} (only needed for --quantum_backend pennylane / the cross-check test)")
    except Exception:
        report(False, "pennylane not installed (optional; needed only for the cross-check test)", blocker=False)

    print()
    for path, marker, label in CODE_MARKERS:
        ok = os.path.isfile(path) and marker in open(path, errors="ignore").read()
        report(ok, f"{label}" + ("" if ok else f"  -> copy the supplied file to ./{path}"))
    p = "exp/exp_anomaly_detection.py"
    report(os.path.isfile(p) and "RAW (no adj.)" in open(p, errors="ignore").read(),
           "anomaly exp reports raw AND point-adjusted F1 (apply exp_anomaly_detection.patch)", blocker=False)

    print()
    basic = open("exp/exp_basic.py", errors="ignore").read() if os.path.isfile("exp/exp_basic.py") else ""
    for m in a.models:
        has_file = os.path.isfile(f"models/{m}.py")
        registered = f"'{m}'" in basic or f'"{m}"' in basic
        report(has_file, f"models/{m}.py exists")
        report(registered, f"'{m}' registered in exp/exp_basic.py model_dict" + ("" if registered else
               "  -> add it to the imports and model_dict"))

    print()
    for suite in a.suites:
        missing = [d for d in DATASETS[suite] if not os.path.exists(d)]
        report(not missing, f"datasets for '{suite}' present" + ("" if not missing else f"  MISSING: {missing}"))

    print()
    if "ablation" in a.suites or os.environ.get("WOPT_PL") is not None:
        wopt = os.environ.get("WOPT_PL", "")
        seq = int(os.environ.get("SEQ_LEN", "96"))
        report(wopt != "", "WOPT_PL is set (fixed patch length of the original WOptPatch runs)")
        if wopt:
            report(int(wopt) != seq // 6, f"WOPT_PL={wopt} differs from the derived patch length {seq // 6} (else WOptPatch == OptPatch)")

    print(f"\n{len(blocking)} blocking problem(s), {len(warnings)} warning(s)")
    sys.exit(1 if blocking else 0)


if __name__ == "__main__":
    main()

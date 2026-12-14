"""
FALLBACK when no terminal logs were saved: recompute the M4 summary from the saved forecast folders
m4_results_seed<seed>_<config>/  (written by run_other_tasks.sh) and print it in the SAME format the training script prints,
so aggregate_m4.py can read it.  UNTESTED against your data: it calls Time-Series-Library's own utils.m4_summary.M4Summary,
exactly as exp_short_term_forecasting.py does.  Run from the repo root:

  python m4_recompute.py --root_path ./dataset/m4 > logs/m4_recomputed.log
  python aggregate_m4.py --logs logs/m4_recomputed.log --out seed_summary_m4
"""
import argparse, glob, os, re
from utils.m4_summary import M4Summary

ap = argparse.ArgumentParser()
ap.add_argument("--root_path", default="./dataset/m4")
ap.add_argument("--pattern", default="./m4_results_seed*_*")
a = ap.parse_args()
for folder in sorted(glob.glob(a.pattern)):
    m = re.match(r".*m4_results_seed(\d+)_(.+)$", folder.rstrip("/"))
    if not m or not os.path.exists(os.path.join(folder, "Hourly_forecast.csv")):
        continue
    seed, cfg = int(m.group(1)), m.group(2)
    model = "QCAAPatchTF" if cfg.startswith(("QCSA", "FA-")) else cfg
    smape, owa, mape, mase = M4Summary(folder + "/", a.root_path).evaluate()
    print("Args in experiment:")
    print(f"  Model ID:           {cfg}_m4Hourly    Model:              {model}")
    print(f"  Des:                s{seed}               Loss:               SMAPE")
    print("smape:", dict(smape)); print("mape:", dict(mape)); print("mase:", dict(mase)); print("owa:", dict(owa))

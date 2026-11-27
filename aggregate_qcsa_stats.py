"""
Table of the empirical magnitude of the quantum term (Reviewer 1 MC3: "report lambda and, ideally, the empirical magnitude
ratio |lambda*S_q| / |S_c| during training").

Reads results/<setting>/qcsa_stats.json (written when --track_qcsa_stats 1) and summarises, per (config, dataset, QCSA layer):
  ratio_train / ratio_test = mean|lambda*S_q| / mean|S_c|   (mean +/- std over the runs = seeds x horizons)
  max|lambda*S_q| (largest over runs) and the worst-case bound lambda*n_q (Lemma 1).

  python aggregate_qcsa_stats.py --results ./results --out ./seed_summary_qcsa
"""
import argparse
import csv
import json
import os
import re
from collections import defaultdict

import numpy as np

FORECAST = re.compile(r"^(?P<task>long_term_forecast|short_term_forecast)_(?P<cfg>[A-Za-z0-9-]+)_(?P<ds>[A-Za-z0-9-]+)_(?P<pl>\d+)_"
                      r"[A-Za-z0-9]+_.*_s(?P<seed>\d+)_\d+$")
OTHER = re.compile(r"^(?P<task>anomaly_detection|classification)_(?P<cfg>[A-Za-z0-9-]+)_(?P<ds>[A-Za-z0-9-]+)_"
                   r"[A-Za-z0-9]+_.*_s(?P<seed>\d+)_\d+$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="./results")
    ap.add_argument("--out", default="./seed_summary_qcsa")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    acc = defaultdict(lambda: defaultdict(list))   # (task, cfg, ds, module) -> field -> values
    n_files = 0
    for name in sorted(os.listdir(a.results)):
        m = FORECAST.match(name) or OTHER.match(name)
        f = os.path.join(a.results, name, "qcsa_stats.json")
        if not m or not os.path.isfile(f):
            continue
        d = json.load(open(f))
        n_files += 1
        for section, tag in (("during_training", "train"), ("test_set_eval", "test")):
            for s in d.get(section, []):
                k = (m["task"], m["cfg"], m["ds"], s["qcsa_module_index"])
                acc[k][f"ratio_{tag}"].append(s["ratio_lambda_Sq_over_Sc"])
                acc[k][f"max_{tag}"].append(s["max_abs_lambda_S_q"])
                acc[k]["lambda"].append(s["lambda"])
                acc[k]["bound"].append(s["worst_case_logit_shift"])
    if not acc:
        raise SystemExit("no qcsa_stats.json found (runs need --track_qcsa_stats 1; the launchers pass it)")

    ms = lambda v: (f"{np.mean(v):.4f}", f"{np.std(v, ddof=1):.4f}" if len(v) > 1 else "nan")
    rows = [["task", "config", "dataset", "qcsa_layer", "n_runs", "lambda_mean", "ratio_train_mean", "ratio_train_std",
             "ratio_test_mean", "ratio_test_std", "max_abs_lambda_Sq_test", "worst_case_bound"]]
    for (task, cfg, ds, mod), v in sorted(acc.items()):
        rt, rs = ms(v["ratio_train"]), (ms(v["ratio_test"]) if v["ratio_test"] else ("nan", "nan"))
        rows.append([task, cfg, ds, mod, len(v["ratio_train"]), f"{np.mean(v['lambda']):.3f}", rt[0], rt[1], rs[0], rs[1],
                     f"{max(v['max_test']):.3f}" if v["max_test"] else "nan", f"{np.mean(v['bound']):.3f}"])
    with open(os.path.join(a.out, "qcsa_magnitude.csv"), "w", newline="") as fh:
        csv.writer(fh).writerows(rows)

    # compact LaTeX: ratio per config/dataset averaged over QCSA layers
    by = defaultdict(lambda: defaultdict(list))
    for (task, cfg, ds, mod), v in acc.items():
        by[(cfg, ds)]["train"] += v["ratio_train"]; by[(cfg, ds)]["test"] += v["ratio_test"]
        by[(cfg, ds)]["lam"] += v["lambda"]
    tex = [r"\begin{tabular}{|l|l|c|c|c|}", r"\hline",
           r"Config & Dataset & $\lambda$ & ratio (train) & ratio (test) \\ \hline"]
    for (cfg, ds), v in sorted(by.items()):
        tr, te = ms(v["train"]), (ms(v["test"]) if v["test"] else ("nan", "nan"))
        tex.append(f"{cfg} & {ds} & {np.mean(v['lam']):.2f} & ${tr[0]} \\pm {tr[1]}$ & ${te[0]} \\pm {te[1]}$ \\\\")
    tex += [r"\hline", r"\end{tabular}"]
    open(os.path.join(a.out, "qcsa_magnitude.tex"), "w").write("\n".join(tex) + "\n")
    print(f"read {n_files} runs; wrote {a.out}/qcsa_magnitude.csv and .tex "
          f"(ratio = mean|lambda*S_q| / mean|S_c|; Lemma 1 bound on any single logit shift = lambda*n_q)")


if __name__ == "__main__":
    main()

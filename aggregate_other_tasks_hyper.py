"""
Multi-seed aggregation for CLASSIFICATION accuracy and ANOMALY-DETECTION F1 (Reviewer 1 MC1 / MC8).

Inputs (written by the patched exp files; settings named by run_other_tasks.sh, e.g.
  anomaly_detection_QCSA-OptPatch_SMD_QCAAPatchTF_SMD_ftM_..._s2021_0 ):
  * anomaly:        ./result_anomaly_detection.txt  (POINT-ADJUSTED and RAW lines per run; needs the patched
                    exp_anomaly_detection.py)
  * classification: ./results/<setting>/result_classification.txt   ("accuracy:<float>")

Outputs per (config, dataset): mean +/- std over seeds; and, with --baseline CFG, paired differences (pairing by seed)
with 95% CI, paired-t p, and Holm correction across datasets.

Usage:
  python aggregate_other_tasks.py --task anomaly --anomaly-file ./result_anomaly_detection.txt --baseline QCSA-OptPatch
  python aggregate_other_tasks.py --task classification --results ./results --baseline QCSA-OptPatch
"""
import argparse
import os
import re
from collections import defaultdict

import numpy as np
from scipy import stats

SETTING = re.compile(r"^(?P<task>anomaly_detection|classification)_(?P<cfg>[A-Za-z0-9-]+)_(?P<ds>[A-Za-z0-9-]+)_"
                     r"[A-Za-z0-9]+_.*_s(?P<seed>\d+)_\d+$")
FLOAT = r"([0-9]*\.?[0-9]+)"


def parse_anomaly(path, ratio=1.0):
    """returns data[(cfg, ds)][seed] = dict(metric -> value), metrics: adj_P adj_R adj_F1 raw_P raw_R raw_F1"""
    data = defaultdict(dict)
    lines = [l.rstrip("\n") for l in open(path)]
    i = 0
    while i < len(lines):
        toks = lines[i].split() if lines[i].strip() else []
        m = SETTING.match(toks[0]) if toks else None
        r_tag = re.search(r"anomaly_ratio=" + FLOAT, lines[i])
        run_ratio = float(r_tag[1]) if r_tag else 1.0          # untagged (old-format) runs are the default ratio 1
        if m and m["task"] == "anomaly_detection" and abs(run_ratio - ratio) > 1e-9:
            i += 1; continue                                    # a run with another anomaly ratio: skip it (do NOT overwrite)
        if m and m["task"] == "anomaly_detection":
            vals = {}
            for l in lines[i + 1:i + 4]:
                mm = re.search(r"Precision : " + FLOAT + r", Recall : " + FLOAT + r", F-score : " + FLOAT, l)
                if not mm:
                    continue
                tag = "adj" if l.startswith("POINT-ADJUSTED") else "raw" if l.startswith("RAW") else "adj"  # old format = adjusted
                vals.update({f"{tag}_P": float(mm[1]), f"{tag}_R": float(mm[2]), f"{tag}_F1": float(mm[3])})
            data[(m["cfg"], m["ds"])][int(m["seed"])] = vals   # a later duplicate run of the same seed overwrites
            i += 1
        i += 1
    return data


def parse_classification(results_dir):
    data = defaultdict(dict)
    for name in sorted(os.listdir(results_dir)):
        m = SETTING.match(name)
        f = os.path.join(results_dir, name, "result_classification.txt")
        if not m or m["task"] != "classification" or not os.path.isfile(f):
            continue
        acc = re.findall(r"accuracy:" + FLOAT, open(f).read())
        if acc:
            data[(m["cfg"], m["ds"])][int(m["seed"])] = {"accuracy": float(acc[-1])}
    return data


def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); adj = np.empty_like(p); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(p) - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["anomaly", "classification"], required=True)
    ap.add_argument("--anomaly-file", default="./result_anomaly_detection.txt")
    ap.add_argument("--results", default="./results")
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--anomaly-ratio", type=float, default=1.0, help="anomaly detection: aggregate only the runs evaluated with this anomaly ratio (%%); the files get a _ratio<R> suffix when R != 1")
    ap.add_argument("--out", default="./seed_summary_other")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    sfx = "" if (args.task != "anomaly" or abs(args.anomaly_ratio - 1.0) < 1e-9) else f"_ratio{args.anomaly_ratio:g}"

    data = parse_anomaly(args.anomaly_file, args.anomaly_ratio) if args.task == "anomaly" else parse_classification(args.results)
    if not data:
        raise SystemExit("nothing parsed; check file paths and that setting names follow run_other_tasks.sh")
    metrics = ["adj_F1", "raw_F1", "adj_P", "adj_R", "raw_P", "raw_R"] if args.task == "anomaly" else ["accuracy"]
    cfgs = sorted({c for c, _ in data}); dss = sorted({d for _, d in data})

    rows = ["config,dataset,n_seeds," + ",".join(f"{m}_mean,{m}_std" for m in metrics)]
    for c in cfgs:
        for d in dss:
            runs = data.get((c, d))
            if not runs:
                continue
            cells = []
            for m in metrics:
                v = np.array([r[m] for r in runs.values() if m in r])
                cells += [f"{v.mean():.4f}", f"{v.std(ddof=1):.4f}" if len(v) > 1 else "nan"] if len(v) else ["nan", "nan"]
            rows.append(f"{c},{d},{len(runs)}," + ",".join(cells))
    open(os.path.join(args.out, f"{args.task}_mean_std{sfx}.csv"), "w").write("\n".join(rows) + "\n")

    if args.baseline:
        out = ["comparison,dataset,metric,n_pairs,mean_diff(A-B),ci95_low,ci95_high,p_paired_t,p_holm,A_better_in_k_of_n"]
        head = ["adj_F1", "raw_F1"] if args.task == "anomaly" else ["accuracy"]
        head = [m for m in head if any(m in r for runs in data.values() for r in runs.values())]   # raw_F1 exists only with the patched exp
        if args.task == "anomaly" and "raw_F1" not in head:
            print("[note] no raw (non point-adjusted) F1 found in the log (unpatched exp_anomaly_detection.py): only point-adjusted metrics are aggregated")
        for m in head:   # headline metric(s)
            for c in [x for x in cfgs if x != args.baseline]:
                res = []
                for d in dss:
                    a, b = data.get((c, d), {}), data.get((args.baseline, d), {})
                    seeds = sorted(sd for sd in set(a) & set(b) if m in a[sd] and m in b[sd])
                    if len(seeds) < 3:
                        continue
                    x = np.array([a[s][m] for s in seeds]); y = np.array([b[s][m] for s in seeds]); dlt = x - y
                    n = len(dlt); md, sd = dlt.mean(), dlt.std(ddof=1); t = stats.t.ppf(0.975, n - 1)
                    p = float(stats.ttest_rel(x, y).pvalue) if sd > 0 else float("nan")
                    res.append([d, n, md, md - t * sd / np.sqrt(n), md + t * sd / np.sqrt(n), p, int((dlt > 0).sum())])
                valid = [i for i, r in enumerate(res) if not np.isnan(r[5])]
                adj = dict(zip(valid, holm([res[i][5] for i in valid])))
                for i, r in enumerate(res):   # higher is better for F1/accuracy: "A better" = positive difference
                    out.append(f"{c} vs {args.baseline},{r[0]},{m},{r[1]},{r[2]:.4f},{r[3]:.4f},{r[4]:.4f},{r[5]:.4f},"
                               f"{adj.get(i, float('nan')):.4f},{r[6]}/{r[1]}")
        open(os.path.join(args.out, f"{args.task}_paired_vs_{args.baseline}{sfx}.csv"), "w").write("\n".join(out) + "\n")
    print(f"configs: {cfgs}\ndatasets: {dss}\nwrote results to {args.out}/  (higher is better; positive difference = A better)")


if __name__ == "__main__":
    main()

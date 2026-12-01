"""
Aggregate multi-seed results (Reviewer 1: MC1 statistical support, MC2/MC3 ablations/sweeps, MC8 baselines).

Reads ./results/<setting>/metrics.npy written by exp_long_term_forecasting.py  (array = [mae, mse, rmse, mape, mspe])
for settings named by the launchers in scripts/:

    long_term_forecast_<cfg>_<dataset>_<pred_len>_<ModelName>_..._s<seed>_<itr>

where <cfg> is the --model_id prefix (e.g. QCSA-OptPatch, CLS-MLP, FA-OptPatch, PatchTST, SW-nq6, PL-all).

For each (config, dataset):
  1. MSE/MAE are averaged over the prediction horizons *within each seed* (only seeds with every requested
     horizon are used, so each seed contributes one comparable number),
  2. mean +/- sample std (ddof=1) over seeds are reported,
  3. paired tests (pairing by seed): mean difference, 95% CI (t-based), paired-t p-value, Holm-adjusted p across
     datasets x metrics within each comparison, and in how many seeds A beat B.
     Negative mean difference = A has lower error than B.

Usage
  python aggregate_seeds.py --results ./results --out ./seed_summary
  python aggregate_seeds.py --horizons 96 336                          # when only some horizons were run
  python aggregate_seeds.py --compare QCSA-OptPatch:CLS-MLP FA-OptPatch:PatchTST
  python aggregate_seeds.py --vs-baseline QCSA-OptPatch                # every other config vs this one
"""
import argparse
import os
import re
from collections import defaultdict

import numpy as np
from scipy import stats

PATTERN = re.compile(
    r"^long_term_forecast_(?P<cfg>[A-Za-z0-9-]+)_(?P<ds>[A-Za-z0-9-]+)_(?P<pl>\d+)_"
    r"[A-Za-z0-9]+_.*_s(?P<seed>\d+)_\d+$"
)
MAE_IDX, MSE_IDX = 0, 1
PREFERRED_ORDER = ["QCSA-OptPatch", "QCSA-WOptPatch", "QCSA-NoEnt", "CLS-MLP", "FA-OptPatch", "FA-WOptPatch"]

DEFAULT_COMPARISONS = [
    ("QCSA vs FA (OptPatch)", "QCSA-OptPatch", "FA-OptPatch"),
    ("QCSA vs FA (WOptPatch)", "QCSA-WOptPatch", "FA-WOptPatch"),
    ("CNOT gates: QCSA vs QCSA-NoEnt (NoEnt == classical cosine map)", "QCSA-OptPatch", "QCSA-NoEnt"),
    ("Control: QCSA vs classical bounded MLP", "QCSA-OptPatch", "CLS-MLP"),
    ("Control: QCSA-NoEnt vs classical bounded MLP", "QCSA-NoEnt", "CLS-MLP"),
    ("Classical bounded MLP vs FA (OptPatch)", "CLS-MLP", "FA-OptPatch"),
    ("QCSA-NoEnt vs FA (OptPatch)", "QCSA-NoEnt", "FA-OptPatch"),
    ("Patch policy: QCSA Opt vs WOpt", "QCSA-OptPatch", "QCSA-WOptPatch"),
    ("Patch policy: FA Opt vs WOpt", "FA-OptPatch", "FA-WOptPatch"),
]


def load(results_dir):
    """returns data[cfg][ds][seed][pl] = (mse, mae)"""
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for name in sorted(os.listdir(results_dir)):
        m = PATTERN.match(name)
        f = os.path.join(results_dir, name, "metrics.npy")
        if not m or not os.path.isfile(f):
            continue
        arr = np.load(f)
        data[m["cfg"]][m["ds"]][int(m["seed"])][int(m["pl"])] = (float(arr[MSE_IDX]), float(arr[MAE_IDX]))
    return data


def per_seed_means(data, horizons):
    """avg[cfg][ds] = {seed: (mse_avg, mae_avg)} using only seeds with all requested horizons present"""
    avg = defaultdict(dict)
    for cfg, by_ds in data.items():
        for ds, by_seed in by_ds.items():
            out = {}
            for seed, by_pl in by_seed.items():
                if all(h in by_pl for h in horizons):
                    out[seed] = (np.mean([by_pl[h][0] for h in horizons]), np.mean([by_pl[h][1] for h in horizons]))
                else:
                    missing = [h for h in horizons if h not in by_pl]
                    print(f"[warn] {cfg}/{ds}/seed {seed}: missing horizons {missing}; seed skipped")
            if out:
                avg[cfg][ds] = out
    return avg


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running, m = 0.0, len(p)
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def ordered_cfgs(cfgs):
    known = [c for c in PREFERRED_ORDER if c in cfgs]
    return known + sorted(c for c in cfgs if c not in known)


def paired_rows(avg, datasets, label, a, b):
    """returns list of csv rows (strings) for comparison a - b"""
    if a not in avg or b not in avg:
        return []
    results = []
    for ds in datasets:
        if ds not in avg[a] or ds not in avg[b]:
            continue
        seeds = sorted(set(avg[a][ds]) & set(avg[b][ds]))
        if len(seeds) < 3:
            print(f"[warn] {label}/{ds}: only {len(seeds)} paired seeds; need >=3, skipped")
            continue
        for k, metric in enumerate(["MSE", "MAE"]):
            x = np.array([avg[a][ds][s][k] for s in seeds])
            y = np.array([avg[b][ds][s][k] for s in seeds])
            d = x - y
            n = len(d)
            md, sd = d.mean(), d.std(ddof=1)
            se = sd / np.sqrt(n)
            tcrit = stats.t.ppf(0.975, n - 1)
            p = float(stats.ttest_rel(x, y).pvalue) if sd > 0 else float("nan")  # identical across seeds -> no test
            results.append([ds, metric, n, md, md - tcrit * se, md + tcrit * se, p, int((d < 0).sum())])
    if not results:
        return []
    valid = [i for i, r in enumerate(results) if not np.isnan(r[6])]
    adj = dict(zip(valid, holm([results[i][6] for i in valid])))
    rows = []
    for i, r in enumerate(results):
        rows.append(f"{label},{r[0]},{r[1]},{r[2]},{r[3]:.4f},{r[4]:.4f},{r[5]:.4f},{r[6]:.4f},"
                    f"{adj.get(i, float('nan')):.4f},{r[7]}/{r[2]}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="./results")
    ap.add_argument("--out", default="./seed_summary")
    ap.add_argument("--horizons", type=int, nargs="+", default=[96, 192, 336, 720])
    ap.add_argument("--compare", nargs="*", default=None, help="pairs 'A:B' (tests A - B); default = built-in list")
    ap.add_argument("--vs-baseline", default=None, help="compare every other config against this one")
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="use only these seeds")
    ap.add_argument("--configs", nargs="+", default=None, help="use only these configs/models (e.g. QCSA-OptPatch PatchTST iTransformer DLinear)")
    ap.add_argument("--common-seeds", action="store_true",
                    help="per dataset, use only the seeds finished for EVERY config (fair comparison after an interrupted job)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    avg = per_seed_means(load(args.results), tuple(args.horizons))
    if not avg:
        raise SystemExit("No complete result sets found. Check --results, --horizons and the setting-name pattern.")
    if args.configs:
        avg = {c: v for c, v in avg.items() if c in args.configs}
        if not avg:
            raise SystemExit("none of the requested --configs has complete results")
    if args.seeds:
        for cfg in list(avg):
            for ds in list(avg[cfg]):
                avg[cfg][ds] = {sd: v for sd, v in avg[cfg][ds].items() if sd in args.seeds}
                if not avg[cfg][ds]:
                    del avg[cfg][ds]
    if args.common_seeds:
        for ds in {d for cfg in avg for d in avg[cfg]}:
            have = [set(avg[cfg][ds]) for cfg in avg if ds in avg[cfg]]
            common = set.intersection(*have) if have else set()
            print(f"[common-seeds] {ds}: using seeds {sorted(common)} (per-config seed counts before: "
                  f"{ {cfg: len(avg[cfg][ds]) for cfg in avg if ds in avg[cfg]} })")
            for cfg in avg:
                if ds in avg[cfg]:
                    avg[cfg][ds] = {sd: v for sd, v in avg[cfg][ds].items() if sd in common}
                    if not avg[cfg][ds]:
                        del avg[cfg][ds]
    datasets = sorted({ds for cfg in avg for ds in avg[cfg]})
    cfgs = ordered_cfgs(list(avg))

    # ---------- mean +/- std ----------
    lines = ["config,dataset,n_seeds,mse_mean,mse_std,mae_mean,mae_std"]
    summary = {}
    for cfg in cfgs:
        for ds in datasets:
            if ds not in avg[cfg]:
                continue
            vals = np.array(list(avg[cfg][ds].values()))
            n = len(vals)
            mean = vals.mean(0)
            std = vals.std(0, ddof=1) if n > 1 else np.array([np.nan, np.nan])
            summary[(cfg, ds)] = (n, mean, std)
            lines.append(f"{cfg},{ds},{n},{mean[0]:.4f},{std[0]:.4f},{mean[1]:.4f},{std[1]:.4f}")
    with open(os.path.join(args.out, "mean_std.csv"), "w") as f:
        f.write("\n".join(lines) + "\n")

    tex = [r"\begin{tabular}{|l|l|c|c|c|}", r"\hline",
           r"Dataset & Configuration & Seeds & MSE (mean $\pm$ std) & MAE (mean $\pm$ std) \\ \hline"]
    for ds in datasets:
        for cfg in cfgs:
            if (cfg, ds) in summary:
                n, mean, std = summary[(cfg, ds)]
                tex.append(f"{ds} & {cfg} & {n} & ${mean[0]:.3f} \\pm {std[0]:.3f}$ & ${mean[1]:.3f} \\pm {std[1]:.3f}$ \\\\")
        tex.append(r"\hline")
    tex.append(r"\end{tabular}")
    with open(os.path.join(args.out, "table_mean_std.tex"), "w") as f:
        f.write("\n".join(tex) + "\n")

    # ---------- paired tests ----------
    if args.vs_baseline:
        comps = [(f"{c} vs {args.vs_baseline}", c, args.vs_baseline) for c in cfgs if c != args.vs_baseline]
    elif args.compare:
        comps = [(pair.replace(":", " vs "), *pair.split(":")) for pair in args.compare]
    else:
        comps = DEFAULT_COMPARISONS
    rows = ["comparison,dataset,metric,n_pairs,mean_diff(A-B),ci95_low,ci95_high,p_paired_t,p_holm,A_better_in_k_of_n"]
    for label, a, b in comps:
        rows += paired_rows(avg, datasets, label, a, b)
    with open(os.path.join(args.out, "paired_tests.csv"), "w") as f:
        f.write("\n".join(rows) + "\n")

    print(f"configs found: {cfgs}\ndatasets: {datasets}\nhorizons: {args.horizons}")
    for name in ("mean_std.csv", "table_mean_std.tex", "paired_tests.csv"):
        print("wrote:", os.path.join(args.out, name))
    print("\nNote: with n seeds a paired t-test has n-1 degrees of freedom and limited power (n=5 -> 4). Report the CI "
          "and effect size, not only p. Holm correction is applied across datasets x metrics within each comparison.")


if __name__ == "__main__":
    main()

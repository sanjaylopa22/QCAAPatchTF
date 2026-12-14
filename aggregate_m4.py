"""
Aggregate M4 results over seeds from TERMINAL LOGS of run_other_tasks.sh (TASK=m4).

At the end of each seed's six-pattern pass, Time-Series-Library prints four lines:
    smape: {'Yearly': np.float64(14.171), 'Quarterly': ..., 'Monthly': ..., 'Others': ..., 'Average': ...}
    mape:  {...}      mase: {...}      owa: {...}
The model/config and seed are taken from the preceding "Args in experiment" block ("Model ID", "Model", "Des: s<seed>").

  python aggregate_m4.py --logs logs/m4_*.log --out seed_summary_m4 [--vs-baseline QCSA-OptPatch]
  python rank_summary.py --mean-std seed_summary_m4/mean_std.csv --target QCSA-OptPatch \
         --metrics smape_mean owa_mean mase_mean --exclude-datasets Average

Config name = text before "_m4" in the Model ID (QCAAPatchTF runs are called QCSA-OptPatch / FA-OptPatch); lower is better for all four metrics.
"""
import argparse, ast, csv, os, re
from collections import defaultdict
import numpy as np
from scipy import stats

GROUPS = ["Yearly", "Quarterly", "Monthly", "Others", "Average"]
METRICS = ["smape", "mape", "mase", "owa"]


def _parse_dict(txt, path, line):
    """Parse the printed metric dict; accept np.float64(...)/np.float32(...)/array(...), nan, inf, np.nan, None."""
    t = re.sub(r"np\.(?:float|int|double)\w*\(([^)]*)\)", r"\1", txt)
    t = re.sub(r"\b(?:np|numpy)\.(nan|inf)\b", r"\1", t)
    t = re.sub(r"\barray\(\s*([^)]*?)\s*\)", r"\1", t)
    try:
        return eval(t, {"__builtins__": {}}, {"nan": float("nan"), "inf": float("inf"), "None": float("nan")})
    except Exception as e:
        raise SystemExit("cannot parse a result line in %s:\n  %s\n  (%s: %s)" % (path, line.strip()[:300], type(e).__name__, e))

def parse_log(path, store, notes):
    cfg = seed = None
    cur = {}
    for line in open(path, errors="ignore"):
        if "Args in experiment" in line:
            cfg = seed = None; cur = {}
        m = re.search(r"Model ID:\s+(\S+?)\s*Model:\s+(\S+)", line)
        if m:
            mid, model = m.group(1), m.group(2)
            cfg = mid.split("_m4")[0] if "_m4" in mid else model
        m = re.search(r"Des:\s+s?(\d+)", line)
        if m:
            seed = int(m.group(1))
        m = re.match(r"\s*(smape|mape|mase|owa):\s*(\{.*\})\s*$", line)
        if m and cfg is not None and seed is not None:
            d = _parse_dict(m.group(2), path, line)
            cur[m.group(1)] = d
            if len(cur) == 4:
                key = (cfg, seed)
                if key in store:
                    notes.append(f"duplicate result for {key} in {os.path.basename(path)}; last one kept")
                store[key] = dict(cur); cur = {}

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i]); adj[i] = min(1.0, run)
    return adj

ap = argparse.ArgumentParser()
ap.add_argument("--logs", nargs="+", required=True)
ap.add_argument("--out", default="seed_summary_m4")
ap.add_argument("--vs-baseline", default=None, help="paired tests: every other config vs this one (A - B; negative = A better)")
ap.add_argument("--seeds", type=int, nargs="+", default=None)
ap.add_argument("--common-seeds", action="store_true", help="use only the seeds finished for EVERY config")
a = ap.parse_args()

store, notes = {}, []
for p in a.logs:
    parse_log(p, store, notes)
if not store:
    raise SystemExit("no complete M4 result blocks found (need the smape/mape/mase/owa lines printed after the Hourly pattern)")
if a.seeds:
    store = {k: v for k, v in store.items() if k[1] in a.seeds}
cfgs = sorted({k[0] for k in store})
if a.common_seeds:
    common = set.intersection(*[{s for (c, s) in store if c == cc} for cc in cfgs])
    print("[common-seeds] using seeds", sorted(common), "(per-config before:", {cc: sorted(s for (c, s) in store if c == cc) for cc in cfgs}, ")")
    store = {k: v for k, v in store.items() if k[1] in common}
for n in notes: print("[note]", n)
os.makedirs(a.out, exist_ok=True)

vals = defaultdict(lambda: defaultdict(dict))        # vals[(cfg, group)][metric][seed]
for (cfg, seed), res in store.items():
    for mt in METRICS:
        for g in GROUPS:
            if g in res[mt]:
                vals[(cfg, g)][mt][seed] = float(res[mt][g])
hdr = ["config", "dataset", "n_seeds"] + [f"{mt}_{s}" for mt in METRICS for s in ("mean", "std")]
rows = [hdr]
for cfg in cfgs:
    for g in GROUPS:
        v = vals[(cfg, g)]
        if not v: continue
        n = len(v["smape"]); r = [cfg, g, n]
        for mt in METRICS:
            x = np.array(list(v[mt].values())); r += [f"{x.mean():.4f}", f"{x.std(ddof=1):.4f}" if len(x) > 1 else "nan"]
        rows.append(r)
csv.writer(open(os.path.join(a.out, "mean_std.csv"), "w", newline=""), lineterminator="\n").writerows(rows)

if a.vs_baseline:
    out = [["comparison", "dataset", "metric", "n_pairs", "mean_diff(A-B)", "ci95_low", "ci95_high", "p_paired_t", "p_holm", "A_better_in_k_of_n"]]
    for cfg in [c for c in cfgs if c != a.vs_baseline]:
        for mt in METRICS:
            res = []
            for g in GROUPS:
                A, B = vals[(cfg, g)][mt], vals[(a.vs_baseline, g)][mt]
                seeds = sorted(set(A) & set(B))
                if len(seeds) < 3: continue
                x = np.array([A[s] for s in seeds]); y = np.array([B[s] for s in seeds]); d = x - y
                n = len(d); md, sd = d.mean(), d.std(ddof=1); t = stats.t.ppf(0.975, n - 1)
                p = float(stats.ttest_rel(x, y).pvalue) if sd > 0 else float("nan")
                res.append([g, n, md, md - t * sd / np.sqrt(n), md + t * sd / np.sqrt(n), p, int((d < 0).sum())])
            ok = [i for i, r in enumerate(res) if not np.isnan(r[5])]
            adj = dict(zip(ok, holm([res[i][5] for i in ok])))
            for i, r in enumerate(res):
                out.append([f"{cfg} vs {a.vs_baseline}", r[0], mt, r[1], f"{r[2]:.4f}", f"{r[3]:.4f}", f"{r[4]:.4f}", f"{r[5]:.4f}", f"{adj.get(i, float('nan')):.4f}", f"{r[6]}/{r[1]}"])
    csv.writer(open(os.path.join(a.out, "paired_tests.csv"), "w", newline=""), lineterminator="\n").writerows(out)
print(f"configs: {cfgs}\nseeds per config: { {c: sorted(s for (cc, s) in store if cc == c) for c in cfgs} }\nwrote {a.out}/mean_std.csv" + (" and paired_tests.csv" if a.vs_baseline else ""))

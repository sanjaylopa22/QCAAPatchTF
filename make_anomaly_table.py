"""
LaTeX table of anomaly-detection P / R / F1 (in %, mean over seeds) from aggregate_other_tasks.py's anomaly_mean_std.csv,
in the manuscript's layout (3 columns per model; best P blue, best R orange, best F1 red).

  python aggregate_other_tasks.py --task anomaly --baseline QCSA-OptPatch          # -> seed_summary_other/anomaly_mean_std.csv
  python make_anomaly_table.py --mean-std seed_summary_other/anomaly_mean_std.csv --out table_anomaly.tex
  python make_anomaly_table.py ... --metric-set raw          # raw (not point-adjusted) metrics, if the patched exp was used
  python make_anomaly_table.py ... --with-std                # mean +/- std in each cell (wider; use \\tiny)

Rules (stated in the caption): highest value per dataset and metric is coloured, ties share the colour; entries with fewer than
three seeds carry the seed count as a superscript and are NOT ranked. Models appear in the order below if present in the CSV.
"""
import argparse, csv

ap = argparse.ArgumentParser()
ap.add_argument("--mean-std", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--metric-set", choices=["adj", "raw"], default="adj")
ap.add_argument("--with-std", action="store_true")
ap.add_argument("--full-seeds", type=int, default=3)
a = ap.parse_args()

ORDER = ["Informer", "iTransformer", "Crossformer", "PatchTST", "Transformer", "FEDformer", "DLinear", "TimesNet", "QCSA-OptPatch"]
SHOW = {"QCSA-OptPatch": r"\textbf{QCAAPatchTF}"}
DS = ["SMD", "MSL", "SMAP", "SWaT", "PSM"]
COL = {"P": "3531FF", "R": "F56B00", "F1": "FE0000"}
D = {}
for r in csv.DictReader(open(a.mean_std)):
    D[(r["dataset"], r["config"])] = r
cfgs = [c for c in ORDER if any(k[1] == c for k in D)] + sorted({k[1] for k in D if k[1] not in ORDER})
dss = [d for d in DS if any(k[0] == d for k in D)]
key = lambda m: f"{a.metric_set}_{m}"
if key("P") + "_mean" not in next(iter(D.values())):
    raise SystemExit(f"column {key('P')}_mean not in the CSV (raw metrics need the patched exp_anomaly_detection.py)")

def val(ds, c, m):
    r = D.get((ds, c))
    if r is None or r.get(key(m) + "_mean") in (None, "", "nan"):
        return None
    return 100 * float(r[key(m) + "_mean"]), (100 * float(r[key(m) + "_std"]) if r[key(m) + "_std"] not in ("nan", "") else float("nan")), int(r["n_seeds"])

L = [r"\begin{table*}[hbt!]", r"\scriptsize", r"\tiny" if a.with_std else "",
     rf"\caption{{Complete results of the anomaly detection task ({'point-adjusted' if a.metric_set == 'adj' else 'without point adjustment'}), "
     r"anomaly ratio 1: precision P, recall R and F1-score (\%), " + (r"mean $\pm$ standard deviation" if a.with_std else "mean") +
     rf" over random seeds. The highest P (blue), R (orange) and F1 (red) per dataset are coloured, ties share the colour; "
     rf"entries with fewer than {a.full_seeds} seeds carry the seed count as a superscript and are not ranked.}}",
     r"\renewcommand{\arraystretch}{1.2}", r"\begin{center}", r"\begin{tabular}{|c|" + "ccc|" * len(cfgs) + "}", r"\hline",
     "Dataset & " + " & ".join(r"\multicolumn{3}{c|}{%s}" % SHOW.get(c, c) for c in cfgs) + r" \\ \hline",
     "Metrics & " + " & ".join("P & R & F1" for _ in cfgs) + r" \\ \hline"]
for ds in dss:
    best = {}
    for m in ("P", "R", "F1"):
        elig = [round(val(ds, c, m)[0], 1) for c in cfgs if val(ds, c, m) and val(ds, c, m)[2] >= a.full_seeds]
        best[m] = max(elig) if elig else None
    cells = []
    for c in cfgs:
        for m in ("P", "R", "F1"):
            v = val(ds, c, m)
            if v is None:
                cells.append("--"); continue
            t = f"{v[0]:.1f}" + (f"$\\pm${v[1]:.1f}" if a.with_std and v[1] == v[1] else "")
            if v[2] < a.full_seeds:
                t += f"$^{{{v[2]}}}$"
            elif best[m] is not None and round(v[0], 1) == best[m]:
                t = r"{\color[HTML]{%s} %s}" % (COL[m], t)
            cells.append(t)
    L.append(ds + " & " + " & ".join(cells) + r" \\")
L[-1] += r" \hline"
L += [r"\end{tabular}", r"\label{anofull}", r"\end{center}", r"\end{table*}"]
open(a.out, "w").write("\n".join(x for x in L if x != "") + "\n"); print("wrote", a.out, "| models:", cfgs, "| datasets:", dss)

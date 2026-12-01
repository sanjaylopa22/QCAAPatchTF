"""Anomaly-ratio sensitivity table (Table 'hypertabel3'): point-adjusted F1 for several anomaly ratios.
  python aggregate_other_tasks.py --task anomaly --anomaly-ratio 1      # -> seed_summary_other/anomaly_mean_std.csv
  python aggregate_other_tasks.py --task anomaly --anomaly-ratio 2      # -> ..._ratio2.csv
  python aggregate_other_tasks.py --task anomaly --anomaly-ratio 3      # -> ..._ratio3.csv
  python make_ratio_table.py --dir seed_summary_other --out table_anomaly_ratio.tex
Red = highest mean F1 in the row among entries with at least three seeds.
"""
import argparse, csv, os
ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="seed_summary_other"); ap.add_argument("--out", required=True)
ap.add_argument("--config", default="QCSA-OptPatch"); ap.add_argument("--datasets", nargs="+", default=["SMD", "SMAP", "PSM"])
ap.add_argument("--ratios", nargs="+", type=int, default=[1, 2, 3]); ap.add_argument("--metric", default="adj_F1")
a = ap.parse_args()
def load(r):
    f = os.path.join(a.dir, "anomaly_mean_std.csv" if r == 1 else f"anomaly_mean_std_ratio{r}.csv")
    return {(x["config"], x["dataset"]): x for x in csv.DictReader(open(f))} if os.path.isfile(f) else {}
T = {r: load(r) for r in a.ratios}
miss = [r for r in a.ratios if not T[r]]
if miss: print("[warn] no results file for ratio(s)", miss, "- those columns show '--'")
def val(r, d):
    x = T[r].get((a.config, d)); return None if x is None else (100 * float(x[a.metric + "_mean"]), x[a.metric + "_std"], int(x["n_seeds"]))
L = [r"\begin{table}[hbt!]", r"\scriptsize",
     r"\caption{\textcolor{red}{Sensitivity of QCAAPatchTF to the anomaly ratio: point-adjusted F1 (\%), mean $\pm$ std over three seeds; the main results use ratio 1. Red: highest mean in the row.}}",
     r"\label{hypertabel3}", r"\renewcommand{\arraystretch}{1.2}", r"\begin{center}", r"\begin{tabular}{|c|" + "c" * len(a.ratios) + "|}", r"\hline",
     "Dataset & " + " & ".join(f"ratio = {r}" + (" (main results)" if r == 1 else "") for r in a.ratios) + r" \\ \hline"]
for d in a.datasets:
    vals = {r: val(r, d) for r in a.ratios}; el = [v[0] for v in vals.values() if v and v[2] >= 3]; b = max(el) if el else None
    cells = []
    for r in a.ratios:
        v = vals[r]
        if v is None: cells.append("--"); continue
        t = f"{v[0]:.1f}" + (f"$\\pm${100 * float(v[1]):.1f}" if v[1] != "nan" else "") + (f"$^{{{v[2]}}}$" if v[2] < 3 else "")
        cells.append(r"{\color[HTML]{FE0000} %s}" % t if b is not None and v[2] >= 3 and v[0] == b else t)
    L.append(d + " & " + " & ".join(cells) + r" \\")
L[-1] += r" \hline"; L += [r"\end{tabular}", r"\end{center}", r"\end{table}"]
open(a.out, "w").write("\n".join(L) + "\n"); print("wrote", a.out)

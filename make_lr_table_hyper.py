"""Learning-rate sensitivity table (Table 'hypertabel2') from aggregate_seeds.py output.
  python aggregate_seeds.py --horizons 48 --seeds 2021 2022 2023 --configs QCSA-OptPatch QCSA-LR5e-4 QCSA-LR1e-3 QCSA-LR3e-3 --common-seeds --vs-baseline QCSA-OptPatch --out seed_summary_lr
  python make_lr_table.py --mean-std seed_summary_lr/mean_std.csv --out table_lr_sensitivity.tex
Red = lowest mean in the column among entries with at least three seeds; a superscript gives the seed count when it is below three.
"""
import argparse, csv
ap = argparse.ArgumentParser()
ap.add_argument("--mean-std", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--datasets", nargs="+", default=["PEMS04", "PEMS08"])
ap.add_argument("--configs", nargs="+", default=["QCSA-OptPatch", "QCSA-LR5e-4", "QCSA-LR1e-3", "QCSA-LR3e-3"])
a = ap.parse_args()
LAB = {"QCSA-OptPatch": r"$10^{-4}$ (default)", "QCSA-LR5e-4": r"$5\cdot10^{-4}$", "QCSA-LR1e-3": r"$10^{-3}$", "QCSA-LR2e-3": r"$2\cdot10^{-3}$", "QCSA-LR3e-3": r"$3\cdot10^{-3}$", "QCSA-LR5e-3": r"$5\cdot10^{-3}$"}
D = {(r["dataset"], r["config"]): r for r in csv.DictReader(open(a.mean_std))}
cols = [(d, m) for d in a.datasets for m in ("mse", "mae")]
best = {}
for d, m in cols:
    el = [float(D[(d, c)][m + "_mean"]) for c in a.configs if (d, c) in D and int(D[(d, c)]["n_seeds"]) >= 3]
    best[(d, m)] = min(el) if el else None
def cell(d, m, c):
    r = D.get((d, c))
    if r is None: return "--"
    v, s, n = float(r[m + "_mean"]), r[m + "_std"], int(r["n_seeds"])
    t = f"{v:.3f}" + (f"$\\pm${float(s):.3f}" if s != "nan" else "") + (f"$^{{{n}}}$" if n < 3 else "")
    return r"{\color[HTML]{FE0000} %s}" % t if best[(d, m)] is not None and n >= 3 and v == best[(d, m)] else t
L = [r"\begin{table}[hbt!]", r"\scriptsize",
     r"\caption{\textcolor{red}{Sensitivity of QCAAPatchTF to the learning rate on PEMS (horizon 48, lookback 96), mean $\pm$ std over three seeds; the main results use $10^{-4}$. Red: lowest mean in the column.}}",
     r"\label{hypertabel2}", r"\renewcommand{\arraystretch}{1.2}", r"\setlength{\tabcolsep}{3pt}", r"\begin{center}",
     r"\begin{tabular}{|c|" + "cc|" * len(a.datasets) + "}", r"\hline",
     "Learning rate & " + " & ".join(r"\multicolumn{2}{c|}{%s}" % d for d in a.datasets) + r" \\ \hline",
     " & " + " & ".join("MSE & MAE" for _ in a.datasets) + r" \\ \hline"]
for c in a.configs: L.append(LAB.get(c, c) + " & " + " & ".join(cell(d, m, c) for d, m in cols) + r" \\")
L[-1] += r" \hline"; L += [r"\end{tabular}", r"\end{center}", r"\end{table}"]
open(a.out, "w").write("\n".join(L) + "\n"); print("wrote", a.out)

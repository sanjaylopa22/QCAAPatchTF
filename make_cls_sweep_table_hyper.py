"""Classification sensitivity table (replaces the old 'k' table): accuracy (%), mean +/- std over seeds, one setting changed at a time.
  python make_cls_sweep_table.py --mean-std seed_summary_cls_sweep/classification_mean_std.csv --out table_cls_sensitivity.tex
Red = highest mean in the column among entries with at least three seeds (superscript = seed count when below three).
"""
import argparse, csv
ap = argparse.ArgumentParser()
ap.add_argument("--mean-std", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--datasets", nargs="+", default=["Handwriting", "JapaneseVowels", "UWaveGestureLibrary", "SpokenArabicDigits"])
a = ap.parse_args()
ROWS = [("QCSA-OptPatch", r"default ($n_q{=}4$, $L_v{=}2$, $\lambda{=}0.5$, 6 patches)"), ("QCSA-nq2", r"$n_q=2$"), ("QCSA-nq6", r"$n_q=6$"),
        ("QCSA-lv1", r"$L_v=1$"), ("QCSA-lv3", r"$L_v=3$"), ("QCSA-lam025", r"$\lambda=0.25$"), ("QCSA-lam1", r"$\lambda=1$"),
        ("QCSA-np4", r"4 patches"), ("QCSA-np8", r"8 patches")]
D = {(r["dataset"], r["config"]): r for r in csv.DictReader(open(a.mean_std))}
best = {}
for d in a.datasets:
    el = [float(D[(d, c)]["accuracy_mean"]) for c, _ in ROWS if (d, c) in D and int(D[(d, c)]["n_seeds"]) >= 3]
    best[d] = max(el) if el else None
def cell(d, c):
    r = D.get((d, c))
    if r is None: return "--"
    v, s, n = 100 * float(r["accuracy_mean"]), r["accuracy_std"], int(r["n_seeds"])
    t = f"{v:.1f}" + (f"$\\pm${100 * float(s):.1f}" if s != "nan" else "") + (f"$^{{{n}}}$" if n < 3 else "")
    return r"{\color[HTML]{FE0000} %s}" % t if best[d] is not None and n >= 3 and 100 * float(r["accuracy_mean"]) == 100 * best[d] else t
L = [r"\begin{table}[hbt!]", r"\scriptsize",
     r"\caption{\textcolor{red}{Sensitivity of QCAAPatchTF to its quantum hyperparameters on classification: accuracy (\%), mean $\pm$ std over three seeds, one setting changed at a time. Red: highest mean in the column.}}",
     r"\label{hypertabel1}", r"\renewcommand{\arraystretch}{1.2}", r"\setlength{\tabcolsep}{3pt}", r"\begin{center}",
     r"\begin{tabular}{|l|" + "c" * len(a.datasets) + "|}", r"\hline", "Setting & " + " & ".join(a.datasets) + r" \\ \hline"]
for c, lab in ROWS: L.append(lab + " & " + " & ".join(cell(d, c) for d in a.datasets) + r" \\")
L[-1] += r" \hline"; L += [r"\end{tabular}", r"\end{center}", r"\end{table}"]
open(a.out, "w").write("\n".join(L) + "\n"); print("wrote", a.out)

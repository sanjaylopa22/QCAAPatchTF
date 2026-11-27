"""
Ablation table in the manuscript's format (Dataset | Configuration | Seeds | MSE | MAE; mean +/- std; horizons averaged).

  python aggregate_seeds.py --results ./results --out seed_summary_ablation --horizons 96 336 --seeds 2021 2022 2023
  python make_ablation_table.py --mean-std seed_summary_ablation/mean_std.csv --datasets ETTm2 ETTh1 ETTh2 Exchange --out table_ablation.tex

A dataset is written ONLY if all six configurations have results for it (otherwise it is skipped with a message), so the
table can never silently show a partial ablation. Use --allow-partial to override.
"""
import argparse, csv

ap = argparse.ArgumentParser()
ap.add_argument("--mean-std", required=True)
ap.add_argument("--datasets", nargs="+", default=["ETTm2", "ETTh1", "ETTh2", "Exchange"])
ap.add_argument("--out", required=True)
ap.add_argument("--allow-partial", action="store_true")
ap.add_argument("--seeds-label", default="3 seeds")
a = ap.parse_args()
CFGS = ["QCSA-OptPatch", "QCSA-WOptPatch", "QCSA-NoEnt", "CLS-MLP", "FA-OptPatch", "FA-WOptPatch"]
D = {(r["dataset"], r["config"]): r for r in csv.DictReader(open(a.mean_std))}

L = [r"\begin{table}[hbt!]", r"\centering", r"\scriptsize", r"\tiny",
     rf"\caption{{Ablation study: mean $\pm$ std with {a.seeds_label}, MSE and MAE averaged over horizons 96 and 336.}}",
     r"\begin{tabular}{|l|l|c|c|c|}", r"\hline",
     r"Dataset & Configuration & Seeds & MSE (mean $\pm$ std) & MAE (mean $\pm$ std) \\ \hline"]
written = []
for ds in a.datasets:
    have = [c for c in CFGS if (ds, c) in D]
    if len(have) < len(CFGS) and not a.allow_partial:
        print(f"[skip] {ds}: missing configurations {[c for c in CFGS if c not in have]}"); continue
    for c in have:
        r = D[(ds, c)]
        L.append(f"{ds} & {c} & {r['n_seeds']} & ${float(r['mse_mean']):.3f} \\pm {float(r['mse_std']):.3f}$ & "
                 f"${float(r['mae_mean']):.3f} \\pm {float(r['mae_std']):.3f}$ \\\\")
    L.append(r"\hline"); written.append(ds)
L += [r"\end{tabular}", r"\label{table-ablation}", r"\end{table}"]
open(a.out, "w").write("\n".join(L) + "\n"); print("datasets written:", written, "->", a.out)

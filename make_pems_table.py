"""
Build the PEMS LaTeX table (MSE | MAE per model) from seed_summary_pems/mean_std.csv.
Re-run after the missing runs finish:
    python make_pems_table.py --mean-std seed_summary_pems/mean_std.csv --out table_pems_full.tex
Conventions (stated in the caption):
  * red = lowest mean, blue = second lowest, ranked ONLY among entries with >= 3 seeds;
  * entries with fewer than 5 seeds carry the seed count as a superscript; one-seed entries show no std;
  * "--" = no result.
"""
import argparse, csv

ap = argparse.ArgumentParser()
ap.add_argument("--mean-std", default="seed_summary_pems/mean_std.csv")
ap.add_argument("--out", default="table_pems_full.tex")
ap.add_argument("--full-seeds", type=int, default=5, help="seeds that count as complete (use 3 for a three-seed table)")
ap.add_argument("--seeds-label", default=None, help="word for the number of seeds in the caption (default: derived from --full-seeds)")
a = ap.parse_args()
WORD = a.seeds_label or {3: "three", 4: "four", 5: "five"}.get(a.full_seeds, str(a.full_seeds))

rows = list(csv.DictReader(open(a.mean_std)))
D = {}
for r in rows:
    f = lambda x: float(x) if x not in ("nan", "") else float("nan")
    D[(r["dataset"], r["config"])] = dict(n=int(r["n_seeds"]), mse=f(r["mse_mean"]), mse_sd=f(r["mse_std"]), mae=f(r["mae_mean"]), mae_sd=f(r["mae_std"]))
datasets = ["PEMS03", "PEMS04", "PEMS07", "PEMS08"]
models = [("Crossformer", "Crossformer"), ("EDformer", "EDformer"), ("iTransformer", "iTransformer"), ("PatchTST", "PatchTST"),
          ("DLinear", "DLinear"), ("QCSA-OptPatch", r"\textbf{QCAAPatchTF}")]

def fmt(ds, cfg, metric, rank):
    d = D.get((ds, cfg))
    if d is None:
        return "--"
    txt = f"{d[metric]:.3f}"
    if d["n"] >= 2:
        txt += f"$\\pm${d[metric + '_sd']:.3f}"
    if d["n"] < a.full_seeds:
        txt += f"$^{{{d['n']}}}$"
    if rank.get(cfg) == 1:
        return r"{\color[HTML]{FE0000} %s}" % txt
    if rank.get(cfg) == 2:
        return r"{\color{blue} %s}" % txt
    return txt

L = [r"\begin{table*}[hbt!]", r"\tiny",
     r"\caption{Short-term forecasting on the PEMS traffic datasets (lookback 96, horizon 48): MSE and MAE, mean $\pm$ standard deviation over random seeds. "
     rf"Superscripts give the number of seeds when fewer than {WORD} were completed (a single seed has no standard deviation). "
     r"Red and blue mark the lowest and second-lowest mean, ranked only among entries with at least three seeds; "
     r"differences between means are not by themselves statistically significant. ``--'': no result.}",
     r"\renewcommand{\arraystretch}{1.2}", r"\setlength{\tabcolsep}{1.3pt}", r"\begin{center}",
     r"\begin{tabular}{|c|" + "cc|" * len(models) + "}", r"\hline",
     "Dataset & " + " & ".join(r"\multicolumn{2}{c|}{%s}" % m[1] for m in models) + r" \\ \hline",
     " & " + " & ".join("MSE & MAE" for _ in models) + r" \\ \hline"]
for ds in datasets:
    cells = {}
    for metric in ("mse", "mae"):
        elig = sorted([(D[(ds, c)][metric], c) for c, _ in models if (ds, c) in D and D[(ds, c)]["n"] >= min(3, a.full_seeds)])
        rank = {}
        if len(elig) > 0: rank[elig[0][1]] = 1
        if len(elig) > 1: rank[elig[1][1]] = 2
        for c, _ in models:
            cells[(c, metric)] = fmt(ds, c, metric, rank)
    L.append(ds + " & " + " & ".join(cells[(c, "mse")] + " & " + cells[(c, "mae")] for c, _ in models) + r" \\")
L[-1] += r" \hline"
L += [r"\end{tabular}", r"\label{pemstab}", r"\end{center}", r"\end{table*}"]
open(a.out, "w").write("\n".join(L) + "\n")
print("wrote", a.out)

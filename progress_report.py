"""
How far has a run_main_seeds.sh job got?   (counts FINISHED runs = folders with metrics.npy, like the aggregator does)

  python progress_report.py --suite long --models QCSA-OptPatch PatchTST iTransformer DLinear --seeds 2021 2022 2023 2024 2025
  python progress_report.py --suite pems --models QCSA-OptPatch Crossformer EDformer

Prints finished/planned per model and per seed, the remaining count, the median minutes per finished run
(from file timestamps) and a rough ETA. Model names are the CONFIG names used in the settings
(QCAAPatchTF runs are called QCSA-OptPatch).
"""
import argparse, os, re, statistics, time
from collections import defaultdict

PAT = re.compile(r"^long_term_forecast_(?P<cfg>[A-Za-z0-9-]+)_(?P<ds>[A-Za-z0-9-]+)_(?P<pl>\d+)_[A-Za-z0-9]+_.*_s(?P<seed>\d+)_\d+$")
SUITES = {"long": (["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather", "Electricity", "Exchange", "Traffic"], [96, 192, 336, 720]),
          "pems": (["PEMS03", "PEMS04", "PEMS07", "PEMS08"], [48])}
ap = argparse.ArgumentParser()
ap.add_argument("--results", default="./results")
ap.add_argument("--suite", choices=SUITES, default="long")
ap.add_argument("--models", nargs="+", required=True)
ap.add_argument("--seeds", nargs="+", type=int, default=[2021, 2022, 2023, 2024, 2025])
a = ap.parse_args()
datasets, horizons = SUITES[a.suite]

done, mtimes = set(), []
for name in os.listdir(a.results):
    m = PAT.match(name); f = os.path.join(a.results, name, "metrics.npy")
    if m and os.path.isfile(f) and m["cfg"] in a.models and m["ds"] in datasets and int(m["pl"]) in horizons and int(m["seed"]) in a.seeds:
        done.add((m["cfg"], m["ds"], int(m["pl"]), int(m["seed"]))); mtimes.append(os.path.getmtime(f))
planned = len(a.models) * len(datasets) * len(horizons) * len(a.seeds)
print(f"suite={a.suite}: {len(done)} of {planned} planned runs finished, {planned - len(done)} remaining\n")

print(f"{'model':16s}" + "".join(f"{s:>8d}" for s in a.seeds) + f"{'total':>9s}   (finished runs per seed; one seed = {len(datasets)*len(horizons)} runs per model)")
for mdl in a.models:
    per = [sum(1 for (c, d, p, s) in done if c == mdl and s == sd) for sd in a.seeds]
    print(f"{mdl:16s}" + "".join(f"{x:>8d}" for x in per) + f"{sum(per):>9d}")
print("\nfinished runs per dataset (all models, seeds, horizons):")
for ds in datasets:
    n = sum(1 for k in done if k[1] == ds); tot = len(a.models) * len(horizons) * len(a.seeds)
    print(f"  {ds:12s} {n:4d} / {tot}")

if len(mtimes) >= 3:
    mtimes.sort(); gaps = [b - a_ for a_, b in zip(mtimes, mtimes[1:]) if b - a_ < 3600 * 24]
    if gaps:
        med = statistics.median(gaps) / 60; left = planned - len(done)
        print(f"\nmedian time between finished runs: {med:.1f} min  ->  rough ETA for the remaining {left}: {left*med/60/24:.1f} days "
              f"(the remaining runs may be slower, e.g. Traffic/Electricity with QCSA)")
last = max(mtimes) if mtimes else None
if last: print(f"last run finished {(time.time()-last)/3600:.1f} h ago")

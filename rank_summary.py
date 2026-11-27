"""
Quantify "best / second-best" claims from aggregated multi-seed means (Reviewer 1 MC4: the abstract's
"best or second-best performance on most of the evaluated settings" must be a counted statement, not an adjective).

Reads the CSV written by aggregate_seeds.py (mean_std.csv) or aggregate_other_tasks.py (*_mean_std.csv) and, for a target
config, reports per metric: on how many datasets it ranks 1st, 2nd, or lower, and WHICH datasets it is not top-2 on.

  python rank_summary.py --mean-std seed_summary/mean_std.csv --target QCSA-OptPatch
  python rank_summary.py --mean-std seed_summary_other/anomaly_mean_std.csv --target QCSA-OptPatch \
         --metrics adj_F1_mean raw_F1_mean --higher-is-better
Ties: values within --tol of each other share the better rank (default tol=0 means exact ties only).
Ranks use seed-MEANS; they do not account for seed variance -- pair them with paired_tests.csv before claiming a win.
"""
import argparse
import csv
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mean-std", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--metrics", nargs="+", default=["mse_mean", "mae_mean"])
    ap.add_argument("--higher-is-better", action="store_true")
    ap.add_argument("--tol", type=float, default=0.0)
    ap.add_argument("--exclude", nargs="*", default=[], help="configs to leave out of the ranking (e.g. ablation variants)")
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.mean_std)))
    by_ds = defaultdict(dict)
    for r in rows:
        if r["config"] in a.exclude:
            continue
        by_ds[r["dataset"]][r["config"]] = r
    if not any(a.target in d for d in by_ds.values()):
        raise SystemExit(f"target {a.target!r} not found in {a.mean_std}")

    print(f"target={a.target}  (ranking among {sorted({c for d in by_ds.values() for c in d if c not in a.exclude})})\n")
    for m in a.metrics:
        first, second, other, missing = [], [], [], []
        for ds, cfgs in sorted(by_ds.items()):
            if a.target not in cfgs or m not in cfgs[a.target]:
                missing.append(ds); continue
            v = {c: float(r[m]) for c, r in cfgs.items() if m in r and r[m] not in ("", "nan")}
            t = v[a.target]
            better = sum(1 for c, x in v.items() if c != a.target and ((x > t + a.tol) if a.higher_is_better else (x < t - a.tol)))
            rank = better + 1
            (first if rank == 1 else second if rank == 2 else other).append((ds, rank, t))
        n = len(first) + len(second) + len(other)
        print(f"[{m}] datasets compared: {n}")
        print(f"   1st: {len(first)}   2nd: {len(second)}   3rd or lower: {len(other)}   -> top-2 in {len(first)+len(second)} of {n}")
        if other:
            print("   NOT top-2 on: " + ", ".join(f"{d} (rank {r})" for d, r, _ in other))
        if missing:
            print("   no data for: " + ", ".join(missing))
        print()


if __name__ == "__main__":
    main()

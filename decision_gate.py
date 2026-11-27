"""
Pilot decision gate. Reads seed_summary_pilot/paired_tests.csv (from aggregate_seeds.py) and states, per comparison,
in how many dataset x metric cells QCSA is significantly better / worse / inconclusive.  It reports FACTS and what they
imply for the paper; it does not decide for you.

  python decision_gate.py --paired seed_summary_pilot/paired_tests.csv [--alpha 0.05]

A cell is "better" when the 95% CI of (QCSA - other) lies entirely below 0 (lower error) AND the Holm-adjusted p < alpha.
"""
import argparse
import csv
from collections import defaultdict

KEYS = {
    "QCSA vs FA (OptPatch)": "QCSA vs classical full attention",
    "Control: QCSA vs classical bounded MLP": "QCSA vs matched classical MLP control",
    "CNOT gates: QCSA vs QCSA-NoEnt (NoEnt == classical cosine map)": "QCSA vs no-CNOT circuit (= classical cosine map)",
}


def classify(r, alpha):
    lo, hi = float(r["ci95_low"]), float(r["ci95_high"])
    ph = r["p_holm"]
    sig = ph not in ("nan", "") and float(ph) < alpha
    if hi < 0 and sig:
        return "better"
    if lo > 0 and sig:
        return "worse"
    return "inconclusive"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paired", default="seed_summary_pilot/paired_tests.csv")
    ap.add_argument("--alpha", type=float, default=0.05)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.paired)))
    res = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["comparison"] in KEYS:
            res[r["comparison"]][classify(r, a.alpha)].append(f'{r["dataset"]}/{r["metric"]}')
    if not res:
        raise SystemExit("none of the expected comparisons found in the file; did the pilot finish for all configs?")

    print(f"Pilot gate (alpha={a.alpha}, Holm-adjusted, paired by seed)\n")
    summary = {}
    for k, label in KEYS.items():
        if k not in res:
            print(f"- {label}: no data"); continue
        d = res[k]; n = sum(len(v) for v in d.values())
        summary[k] = d
        print(f"- {label}: better in {len(d['better'])}/{n}, worse in {len(d['worse'])}/{n}, inconclusive in {len(d['inconclusive'])}/{n}")
        if d["better"]:
            print(f"    better on: {', '.join(d['better'])}")
    print()
    fa = summary.get("QCSA vs FA (OptPatch)", {}); ctl = summary.get("Control: QCSA vs classical bounded MLP", {})
    b_fa, b_ctl = len(fa.get("better", [])), len(ctl.get("better", []))
    if b_fa and b_ctl:
        print("READING: QCSA beats both plain attention and the matched classical control on some cells -> the quantum-specific "
              "claim has support; run the full ablation, sweeps and main tables.")
    elif b_fa and not b_ctl:
        print("READING: QCSA beats plain attention but NOT the matched classical control -> the gain is not shown to be quantum-"
              "specific. Still run the seeded main tables (reviewers require them), skip the sweeps, and reframe the claim "
              "(a bounded second score helps; the circuit is not shown to be necessary).")
    else:
        print("READING: no significant gain over plain attention in the pilot -> do not claim that the quantum term improves "
              "accuracy. Still run the seeded main tables and report the result as it is.")
    print("\nNote: 3 seeds give 2 degrees of freedom; 'inconclusive' may mean 'underpowered'. The full ablation uses 5 seeds.")


if __name__ == "__main__":
    main()

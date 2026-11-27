"""
Make the stock per-dataset scripts (scripts/**/QCAAPatchTF*.sh) actually run QCSA, and flag/repair stray 1-epoch runs.

  python enable_qcsa_in_scripts.py $(find scripts -name "QCAAPatchTF*.sh")                 # dry run: shows the changes
  python enable_qcsa_in_scripts.py --apply $(find scripts -name "QCAAPatchTF*.sh")         # writes them (keeps <file>.orig)
  python enable_qcsa_in_scripts.py --apply --fix-epochs <files>                            # also removes '--train_epochs 1'

What it does, per file that runs QCAAPatchTF:
  * inserts '--use_quantum_attention 1' after every '--model $model_name' / '--model QCAAPatchTF' line
    (without it the model runs classical full attention in every layer);
  * reports every '--train_epochs 1' (a leftover from quick tests in some commands); with --fix-epochs it deletes them so
    all horizons use the default number of epochs;
  * leaves files that already contain 'use_quantum_attention' untouched.
Hyperparameters in the scripts are NOT changed (they come from run.py defaults unless the script sets them).
"""
import argparse
import os
import re
import shutil

MODEL_LINE = re.compile(r"^(?P<indent>\s*)--model\s+(?P<m>\$model_name|\$\{model_name\}|QCAAPatchTF)\s*\\\s*$")
EPOCH1 = re.compile(r"^(?P<indent>\s*)--train_epochs\s+1\s*(?P<bs>\\)?\s*$")


def process(lines, fix_epochs):
    out, inserted, ep_lines = [], 0, []
    for i, line in enumerate(lines):
        raw = line.rstrip("\n")
        m = MODEL_LINE.match(raw)
        if m:
            out.append(f"{m['indent']}--model {m['m']} \\\n")
            out.append(f"{m['indent']}--use_quantum_attention 1 \\\n")
            inserted += 1
            continue
        e = EPOCH1.match(raw)
        if e:
            ep_lines.append(i + 1)
            if fix_epochs:
                if not e["bs"] and out and out[-1].rstrip().endswith("\\"):   # last arg of a command: drop dangling backslash
                    out[-1] = out[-1].rstrip()[:-1].rstrip() + "\n"
                continue
        out.append(line)
    return out, inserted, ep_lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--fix-epochs", action="store_true")
    a = ap.parse_args()
    for f in a.files:
        text = open(f).read()
        if "QCAAPatchTF" not in text:
            print(f"skip (not a QCAAPatchTF script): {f}"); continue
        if "use_quantum_attention" in text:
            print(f"skip (already sets use_quantum_attention): {f}"); continue
        lines = text.splitlines(keepends=True)
        out, ins, ep = process(lines, a.fix_epochs)
        status = f"{f}: +--use_quantum_attention 1 in {ins} command(s)"
        if ep:
            status += f"; '--train_epochs 1' at line(s) {ep}" + (" -> removed" if a.fix_epochs else " (kept; use --fix-epochs to remove)")
        if ins == 0:
            status += "  WARNING: no '--model' line matched; edit this file by hand"
        print(status)
        if a.apply and ins:
            shutil.copy(f, f + ".orig")
            open(f, "w").write("".join(out))


if __name__ == "__main__":
    main()

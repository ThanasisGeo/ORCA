"""Stage A final report (DECISIONS.md D19): per seed and pooled, on the 500 A2 test seeds.

    python precision/final_a_report.py [seeds...]      (default 0 1 2)

Reads out/stageA_eval_final_s<s>_test.csv and the script V2 comparator out/stageA_eval_V2_A2_test.csv.
Writes out/stageA_final_report.txt: Wilson CIs, D10 metrics (eval_a.summarize), success over all and over
static_feasible, exact McNemar vs script V2 paired on the test seed, the checkpoint-choice table and the spread
across seeds.
"""

import csv
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_a import summarize  # noqa: E402
from placement import wilson  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"
RUNS = Path(__file__).resolve().parents[1] / "runs_a"


def _val(v):
    if v in ("True", "False"):
        return v == "True"
    if v == "":
        return None
    try:
        return float(v)
    except ValueError:
        return v


def load(path):
    return [{k: _val(v) for k, v in r.items() if v != ""} for r in csv.DictReader(open(path))]   # empty = metric absent


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def rate(k, n):
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {k / n:.1%} (95% CI {lo:.1%}-{hi:.1%})"


def main():
    seeds = [int(x) for x in sys.argv[1:]] or [0, 1, 2]
    script = {int(r["seed"]): r for r in load(OUT / "stageA_eval_V2_A2_test.csv")}
    L = ["Stage A final report (D19): chosen checkpoint per training seed on the 500 A2 test seeds; "
         "script V2 on the same seeds: " + rate(sum(bool(r["success"]) for r in script.values()), len(script)), ""]
    pooled, per = [], {}
    for s in seeds:
        log = json.load(open(RUNS / f"final_A_s{s}" / "log.json"))
        chosen = int(open(RUNS / f"final_A_s{s}" / "chosen.txt").read().split()[-1])
        L.append(f"=== training seed {s}: curriculum changes {log['stage_changes']}; stop: {log['stop']}")
        L.append("  steps     100-seed eval (A2 sel)   200-seed choice (A2 sel)")
        for ev in log["evals"]:
            st = ev["steps"]
            f = OUT / f"stageA_eval_final_s{s}_sel_{st}.csv"
            sel = ""
            if f.exists():
                R = load(f)
                sel = rate(sum(bool(r["success"]) for r in R), len(R))
            L.append(f"  {st:>9,}  {ev['k']:>3}/{ev['n']} (train stage {ev.get('train_stage')})   {sel}"
                     + ("   <- chosen" if st == chosen else ""))
        rows = load(OUT / f"stageA_eval_final_s{s}_test.csv")
        per[s] = rows
        pooled += rows
        L.append(summarize(rows, f"--- seed {s}, checkpoint {chosen:,}, 500 A2 test seeds"))
        P = {int(r["seed"]): bool(r["success"]) for r in rows}
        b = sum(script[k]["success"] and not P[k] for k in P)
        c = sum(P[k] and not script[k]["success"] for k in P)
        L.append(f"paired vs script V2 (same 500 seeds): success only by script {b}, only by policy {c}; "
                 f"exact McNemar p = {mcnemar(b, c):.2g}")
        L.append("")
    L.append(summarize(pooled, f"=== POOLED over seeds {seeds} ({len(pooled)} episodes; the test placements repeat "
                               f"across seeds, so the pooled CI treats correlated episodes as independent)"))
    rates = [np.mean([bool(r["success"]) for r in per[s]]) for s in seeds]
    ratesF = [np.mean([bool(r["success"]) for r in per[s] if r["static_feasible"]]) for s in seeds]
    L.append(f"spread across seeds: success {', '.join(f'{x:.1%}' for x in rates)} (mean {np.mean(rates):.1%}, "
             f"sd {np.std(rates, ddof=1) if len(rates) > 1 else 0:.1%}); static_feasible "
             f"{', '.join(f'{x:.1%}' for x in ratesF)}")
    # majority-vote policy outcome per test seed vs script: a single pooled McNemar over (training seed, test seed) pairs
    b = sum(script[int(r["seed"])]["success"] and not r["success"] for r in pooled)
    c = sum(r["success"] and not script[int(r["seed"])]["success"] for r in pooled)
    L.append(f"pooled pairs (training seed x test seed) vs script V2: only script {b}, only policy {c}; "
             f"exact McNemar p = {mcnemar(b, c):.2g} (pairs are not independent across training seeds)")
    txt = "\n".join(L)
    (OUT / "stageA_final_report.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()

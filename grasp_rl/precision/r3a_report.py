"""R13.6: Stage A (D19 runs) re-scored under the amended D6 rule 3 (fingertip segment, 2026-12-06).

    python precision/r3a_report.py        -> out/stageA_r3A_report.txt

Reads out/stageA_eval_*_r3A.csv (rescore_r3a.sh). Episodes are identical to the D19 evaluations; only rule 3 differs.
"""

import csv
import sys
from math import comb
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from placement import wilson  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"
RUNS = Path(__file__).resolve().parents[1] / "runs_a"


def load(tag):
    return {r["seed"]: r for r in csv.DictReader(open(OUT / f"stageA_eval_{tag}.csv"))}


def ok(r, key="success"):
    return r[key] == "True"


def rate(R, key="success"):
    k = sum(ok(r, key) for r in R)
    lo, hi = wilson(k, len(R))
    return f"{k}/{len(R)} = {k / len(R):.1%} ({lo:.1%}-{hi:.1%})"


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def fl(v):
    return float(v) if v not in ("", None) else np.nan


def main():
    L = ["R13.6 Stage A re-scored under the amended D6 rule 3 (fingertip segment). Old rule = pad within X = 20 mm.", ""]
    S = load("V2_A2_test_r3A")
    L.append(f"script V2, 500 test seeds: new {rate(S.values())}; old {rate(S.values(), 'success_X20')}")
    L.append(f"  static_feasible: new {rate([r for r in S.values() if r['static_feasible'] == '1'])}")
    Ssel = load("V2_A2_r3A")
    L.append(f"script V2, 200 selection seeds: new {rate(Ssel.values())}; old {rate(Ssel.values(), 'success_X20')}")
    L.append("")
    L.append("selection success (200 seeds) per checkpoint, new rule [old rule]:")
    pooled = []
    for s in range(3):
        row = []
        for st in range(1, 7):
            R = load(f"final_s{s}_sel_{st}000000_r3A").values()
            row.append(f"{st}M {sum(ok(r) for r in R)} [{sum(ok(r, 'success_X20') for r in R)}]")
        L.append(f"  seed {s}: " + ", ".join(row))
    L.append("")
    for s in range(3):
        T = load(f"final_s{s}_test_r3A")
        b = sum(ok(S[k]) and not ok(T[k]) for k in T)
        c = sum(ok(T[k]) and not ok(S[k]) for k in T)
        pooled += [(k, T[k]) for k in T]
        L.append(f"seed {s} test (chosen {(RUNS / f'final_A_s{s}' / 'chosen.txt').read_text().split()[-1]} in D19): "
                 f"new {rate(T.values())}; old {rate(T.values(), 'success_X20')}; "
                 f"only script {b}, only policy {c}, exact McNemar p = {mcnemar(b, c):.2g}")
    k = sum(ok(r) for _, r in pooled)
    lo, hi = wilson(k, len(pooled))
    L.append(f"pooled policy test: {k}/{len(pooled)} = {k / len(pooled):.1%} ({lo:.1%}-{hi:.1%})")
    L.append("")
    L.append("why the script still fails under the new rule (500 test seeds):")
    from collections import Counter
    F = [r for r in S.values() if not ok(r)]
    L.append(f"  {len(F)} failures; phases {dict(Counter(r['failure_phase'] for r in F))}")
    H = [r for r in F if r["failure_phase"] == "hold"]
    L.append(f"  hold failures {len(H)}: held at the end {sum(r['held_end'] == 'True' for r in H)}; "
             f"rule 3 (segment) < 95% {sum(fl(r['rule3seg_frac']) < 0.95 for r in H)}; "
             f"thumb base > 5% of the hold {sum(fl(r['hold_nonprec_thumb_base']) > 0.05 for r in H)}, "
             f"palm {sum(fl(r['hold_nonprec_palm']) > 0.05 for r in H)}, "
             f"proximal {sum(fl(r['hold_nonprec_proximal']) > 0.05 for r in H)}; "
             f"rule 2 < 95% {sum(fl(r['rule2_frac']) < 0.95 for r in H)}")
    txt = "\n".join(L)
    (OUT / "stageA_r3A_report.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()

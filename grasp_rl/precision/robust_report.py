"""D23 robustness report (R16): script V2 vs the chosen D19 checkpoints under sim-to-real perturbations.

    python precision/robust_report.py      -> out/stageA_robust_report.txt

Nominal = out/stageA_eval_V2_A2_test_r3A.csv and final_s<s>_test_r3A.csv (amended D6). Perturbed =
out/stageA_eval_rob_<cond>_<who>.csv (robust_check.sh). All on the 500 A2 test seeds, paired by seed.
"""

import csv
import sys
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from placement import wilson  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"
CONDS = [("nominal", "none"), ("pose2", "pose 2 mm / 2°"), ("pose4", "pose 4 mm / 5°"), ("pose6", "pose 6 mm / 8°"),
         ("noise02", "target noise 0.02 rad"), ("noise05", "target noise 0.05 rad"), ("delay1", "delay 10 ms"),
         ("delay2", "delay 20 ms"), ("mm20", "mass/μ ±20%"), ("mm40", "mass/μ ±40%"),
         ("force01", "tip-force noise 0.1 N"), ("force03", "tip-force noise 0.3 N")]


def load(tag):
    p = OUT / f"stageA_eval_{tag}.csv"
    return {r["seed"]: r for r in csv.DictReader(open(p))} if p.exists() else None


def tag(cond, who):
    if cond == "nominal":
        return "V2_A2_test_r3A" if who == "script" else f"final_{who}_test_r3A"
    if cond.startswith("force") and who == "script":
        return "V2_A2_test_r3A"                        # the script does not observe tip forces: same as nominal
    return f"rob_{cond}_{who}"


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def ok(r, k="success"):
    return r[k] == "True"


def main():
    L = ["D23 robustness check (R16): success on the 500 A2 test seeds, amended D6 rule 3. Policy = chosen D19",
         "checkpoints (1M), pooled over seeds 0-2 (1500 episodes); per seed in brackets. Δ = change from nominal in",
         "percentage points. McNemar: script vs each policy seed, paired on the test seed (only script / only policy).", ""]
    L.append(f"{'condition':<24}{'script':>22}{'Δ':>7}   {'policy pooled':>22}{'Δ':>7}   per seed      held-at-end s/p   McNemar (s0, s1, s2)")
    nom = {}
    for cond, lab in CONDS:
        S = load(tag(cond, "script"))
        P = [load(tag(cond, f"s{s}")) for s in range(3)]
        if S is None or any(x is None for x in P):
            L.append(f"{lab:<24} (missing)")
            continue
        ks, n = sum(ok(r) for r in S.values()), len(S)
        kp = [sum(ok(r) for r in x.values()) for x in P]
        if cond == "nominal":
            nom = dict(s=ks / n, p=sum(kp) / (3 * n))
        lo, hi = wilson(ks, n)
        lo2, hi2 = wilson(sum(kp), 3 * n)
        hs = sum(ok(r, "held_end") for r in S.values()) / n
        hp = sum(ok(r, "held_end") for x in P for r in x.values()) / (3 * n)
        mc = []
        for x in P:
            b = sum(ok(S[k]) and not ok(x[k]) for k in x)
            c = sum(ok(x[k]) and not ok(S[k]) for k in x)
            mc.append(f"{b}/{c} p={mcnemar(b, c):.1g}")
        L.append(f"{lab:<24}{ks / n:>8.1%} ({lo:.1%}-{hi:.1%}){100 * (ks / n - nom['s']):>+7.1f}   "
                 f"{sum(kp) / (3 * n):>8.1%} ({lo2:.1%}-{hi2:.1%}){100 * (sum(kp) / (3 * n) - nom['p']):>+7.1f}   "
                 f"[{', '.join(str(k) for k in kp)}]   {hs:.0%}/{hp:.0%}   {'; '.join(mc)}")
    txt = "\n".join(L)
    (OUT / "stageA_robust_report.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()

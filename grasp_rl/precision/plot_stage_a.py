"""Stage A checkpoint figures (2026-12-06): what the residual PPO reached (D19 final runs, R13.2-R13.4).

    python precision/plot_stage_a.py      -> ../docs/figures/stageA_*.png

All numbers are read from out/stageA_eval_*.csv (no simulated data).
"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from placement import wilson  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"
FIG = Path(__file__).resolve().parents[2] / "docs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
SERIES = ["#257de0", "#f47230", "#00b894"]          # seeds 0, 1, 2 (fixed order)
SCRIPT_C = "#666666"
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
STEPS = [1, 2, 3, 4, 5, 6]

plt.rcParams.update({"font.size": 10, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2,
                     "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True})


def load(name):
    rows = list(csv.DictReader(open(OUT / f"stageA_eval_{name}.csv")))
    for r in rows:
        for k, v in list(r.items()):
            if v in ("True", "False"):
                r[k] = v == "True"
            elif v == "":
                r[k] = None
            else:
                try:
                    r[k] = float(v)
                except ValueError:
                    pass
    return rows


def rate(rows):
    k = sum(bool(r["success"]) for r in rows)
    lo, hi = wilson(k, len(rows))
    return k / len(rows), lo, hi, k, len(rows)


def fig_success():
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw=dict(width_ratios=[1, 1.3]))
    # (a) test seeds: script vs the three chosen checkpoints
    items = [("Script V2 alone", load("V2_A2_test"), SCRIPT_C)] + \
            [(f"Script + PPO, seed {s}", load(f"final_s{s}_test"), SERIES[s]) for s in range(3)]
    for i, (lab, rows, c) in enumerate(items):
        p, lo, hi, k, n = rate(rows)
        a.plot([lo * 100, hi * 100], [i, i], color=c, lw=2, solid_capstyle="round")
        a.plot(p * 100, i, "o", ms=9, color=c, mec="white", mew=2)
        a.text(hi * 100 + 0.6, i, f"{p:.1%}  ({k}/{n})", va="center", color=TXT)
    a.set_yticks(range(len(items)), [x[0] for x in items])
    a.invert_yaxis()
    a.set_xlim(75, 104)
    a.set_xlabel("D6 success on the 500 A2 test seeds, % (dot; line = 95% Wilson CI)")
    a.set_title("Test result of the chosen checkpoints (1M)", loc="left", color=TXT)
    a.grid(axis="y", visible=False)
    # (b) selection success vs checkpoint
    for s in range(3):
        ys = [rate(load(f"final_s{s}_sel_{st}000000"))[0] * 100 for st in STEPS]
        b.plot(STEPS, ys, "-o", color=SERIES[s], lw=2, ms=8, mec="white", mew=2, label=f"seed {s}")
    b.set_xticks(STEPS, [f"{x}M" for x in STEPS])
    b.set_ylim(85, 100)
    b.set_xlabel("PPO training steps (checkpoint)")
    b.set_ylabel("D6 success, %")
    b.set_title("Success on the 200 selection seeds falls after 1M", loc="left", color=TXT)
    b.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "stageA_success.png", dpi=150)


def fig_grip():
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
    # (a) median r per checkpoint
    a.axhspan(1.3, 3.0, color="#efefef", zorder=0)
    a.text(6.05, 2.15, "D6 band\n1.3-3", va="center", color=TXT2, fontsize=9)
    for s in range(3):
        ys = [np.median([r["r_mean"] for r in load(f"final_s{s}_sel_{st}000000") if r.get("r_mean") is not None])
              for st in STEPS]
        a.plot(STEPS, ys, "-o", color=SERIES[s], lw=2, ms=8, mec="white", mew=2, label=f"seed {s}")
    a.set_xticks(STEPS, [f"{x}M" for x in STEPS])
    a.set_ylim(0, None)
    a.set_xlabel("PPO training steps (checkpoint)")
    a.set_ylabel("median r over the hold (grip force / needed)")
    a.set_title("The grip gets lighter, into the band", loc="left", color=TXT)
    a.legend(frameon=False, loc="upper right")
    # (b) reward terms 1M vs 6M (pooled 3 seeds, 200 selection seeds each)
    terms = ["hold", "tip_contact", "success", "force_band", "nonprec", "spin", "slip"]
    v = {}
    for st in (1, 6):
        R = [r for s in range(3) for r in load(f"rt_s{s}_{st}000000")]
        v[st] = [np.mean([r.get(f"rterm_{t}") or 0.0 for r in R]) for t in terms]
    y = np.arange(len(terms))
    a2 = b
    a2.barh(y - 0.2, v[1], height=0.38, color=SERIES[0], label="1M", edgecolor="white", linewidth=2)
    a2.barh(y + 0.2, v[6], height=0.38, color="#84b9f3", label="6M", edgecolor="white", linewidth=2)
    for i, t in enumerate(terms):
        if t == "force_band":
            a2.annotate(f"{v[1][i]:+.0f} at 1M -> {v[6][i]:+.0f} at 6M", (4, i), ha="left", va="center",
                        color=TXT, fontsize=9)
    a2.axvline(0, color=TXT2, lw=0.8)
    a2.set_yticks(y, terms)
    a2.invert_yaxis()
    a2.set_xlabel("mean reward per episode (sum over the episode)")
    a2.set_title(f"Total reward {sum(v[1]):.0f} -> {sum(v[6]):.0f}: the band term",
                 loc="left", color=TXT)
    a2.legend(frameon=False, loc="lower right")
    a2.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(FIG / "stageA_grip_reward.png", dpi=150)


def fig_terciles():
    allr = list(csv.DictReader(open(OUT / "stageA_eval_rt_s0_1000000.csv")))      # terciles over the 200 objects (R13.3)
    allr = [dict(mass=float(r["mass"]), mu=float(r["mu"])) for r in allr]
    import json
    lib = json.loads((OUT / "library_stageA.json").read_text())
    nopose = {e["seed"] for e in lib["entries"] if e["split"] == "selection" and e.get("q_thumb") is None}
    R = {st: [r for s in range(3) for r in load(f"rt_s{s}_{st}000000") if int(r["seed"]) not in nopose] for st in (1, 6)}
    print(f"no-pose placements: {len(nopose)}; episodes per checkpoint: {len(R[1])}")
    mq = np.percentile([r["mass"] for r in allr], [100 / 3, 200 / 3])
    uq = np.percentile([r["mu"] for r in allr], [100 / 3, 200 / 3])
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", "#cce3fd", "#519ced", "#1757ac", "#0e3d7e"])
    for ax, st in zip(axes, (1, 6)):
        M = np.zeros((3, 3)); N = np.zeros((3, 3), int)
        for r in R[st]:
            i, j = int(np.searchsorted(mq, r["mass"])), int(np.searchsorted(uq, r["mu"]))
            M[i, j] += not r["success"]; N[i, j] += 1
        F = 100 * M / np.maximum(N, 1)
        ax.imshow(F, cmap=cmap, vmin=0, vmax=20)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{F[i, j]:.1f}%\n{int(M[i, j])}/{N[i, j]}", ha="center", va="center", fontsize=9,
                        color="white" if F[i, j] > 11 else TXT)
        ax.set_xticks(range(3), ["low μ", "mid μ", "high μ"])
        ax.set_yticks(range(3), ["light", "mid", "heavy"])
        ax.grid(False)
        ax.set_title(f"Failure rate at {st}M", loc="left", color=TXT)
    fig.suptitle("Failures by cube mass × friction (3 seeds × 200 selection seeds, without the 8 no-pose placements)", x=0.02, ha="left", color=TXT)
    fig.tight_layout()
    fig.savefig(FIG / "stageA_failures_mass_mu.png", dpi=150)


if __name__ == "__main__":
    fig_success()
    fig_grip()
    fig_terciles()
    print("written:", *sorted(p.name for p in FIG.glob("stageA_*.png")))

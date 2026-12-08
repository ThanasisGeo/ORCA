"""Collect all v2 runs into RESULTS.md and the figures in figures/.

    python experiments_v2/summarize.py

Needs runs/<run>/eval_v2/results.json (from eval_run.py) and runs/<run>/tb/ (TensorBoard).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator  # noqa: E402

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "runs"
FIG = HERE / "figures"
REF_RUN = "residual_cube_gripPenalty_20261116-115513"

NAMES = {
    "REF": "παλιό run (16/11)",
    "A": "A: baseline (ανοχή 3 cm)",
    "B": "B: ανοχή 1 cm",
    "C": "C: B + ιστορικό 3 βημάτων",
    "D": "D: B + 3x ποινή σφιξίματος",
    "E": "E: C + 3x ποινή σταδιακά",
    "F": "F: E + ανοχή σταδιακά 3→2→1 cm",
}
SHORT = {"REF": "παλιό run", "A": "A\nbaseline", "B": "B\nανοχή 1 cm", "C": "C\n+ ιστορικό",
         "D": "D\nποινή 3x", "E": "E\nποινή σταδιακά", "F": "F\nανοχή σταδιακά"}
MASS_BINS = [("0-60g", "20–60 g"), ("60-100g", "60–100 g"), ("100-151g", "100–150 g")]
BLUE = "#2f6fb3"
GREY = "#9a9a9a"

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def find_runs():
    runs = []
    if (RUNS / REF_RUN / "eval_v2" / "results.json").exists():
        runs.append(("REF", 0, RUNS / REF_RUN))
    for d in sorted(RUNS.glob("*_v2_*_s*")):
        m = re.search(r"_v2_([A-Z])_s(\d+)$", d.name)
        if m and (d / "eval_v2" / "results.json").exists():
            runs.append((m.group(1), int(m.group(2)), d))
    return runs


def load_scalar(run_dir: Path, tag: str):
    pts = []
    for ev_dir in sorted({p.parent for p in (run_dir / "tb").rglob("events.out.tfevents*")}):
        acc = EventAccumulator(str(ev_dir), size_guidance={"scalars": 0})
        acc.Reload()
        if tag in acc.Tags()["scalars"]:
            pts += [(e.step, e.value) for e in acc.Scalars(tag)]
    return sorted(pts)


def pct(vals):
    vals = [100 * v for v in vals if v is not None]
    if not vals:
        return "–"
    return f"{np.mean(vals):.0f}" if len(vals) == 1 else f"{np.mean(vals):.0f} ± {np.std(vals):.0f}"


def main():
    runs = find_runs()
    res = {(e, s): json.loads((d / "eval_v2" / "results.json").read_text())["final_model"] for e, s, d in runs}
    exps = [e for e in NAMES if any(k[0] == e for k in res)]
    by_exp = {e: [res[k] for k in sorted(res) if k[0] == e] for e in exps}
    scripted_file = HERE / "scripted" / "results.json"
    scripted = json.loads(scripted_file.read_text())["scripted"] if scripted_file.exists() else None

    # ------------------------------------------------------------------ RESULTS.md
    lines = [
        "# Αποτελέσματα", "",
        "Κάθε run δοκιμάστηκε σε 100 επεισόδια με τυχαίους κύβους (ίδιοι κύβοι για όλα τα runs).",
        "Ένα επεισόδιο μετράει ως επιτυχία αν ο κύβος δεν έπεσε και μετακινήθηκε λιγότερο από 3, 2 ή 1 cm",
        "από τη στιγμή που έφυγε το τραπέζι. Οι αριθμοί είναι για το `final_model`, μέσος όρος ± τυπική",
        "απόκλιση στα 3 seeds.", "",
    ]
    if scripted:
        lines += [f"Η λαβή χωρίς RL (scripted) πετυχαίνει {100 * scripted['success_3cm']:.0f}% στα 3 cm και "
                  f"{100 * scripted['success_1cm']:.0f}% στο 1 cm.", ""]
    lines += ["| Πείραμα | seeds | 3 cm % | 2 cm % | 1 cm % | πτώσεις % | δύναμη σφιξίματος (N) |",
              "|---|---|---|---|---|---|---|"]
    for e in exps:
        rs = by_exp[e]
        grip = [r["mean_grip_hold_N"] for r in rs]
        lines.append(f"| {NAMES[e]} | {len(rs)} | {pct([r['success_3cm'] for r in rs])} | "
                     f"{pct([r['success_2cm'] for r in rs])} | {pct([r['success_1cm'] for r in rs])} | "
                     f"{pct([r['dropped'] for r in rs])} | {np.mean(grip):.1f} |")

    lines += ["", "## Ανά βάρος κύβου (επιτυχία στο 1 cm, %)", "",
              "| Πείραμα | " + " | ".join(lbl for _, lbl in MASS_BINS) + " |", "|---|---|---|---|"]
    for e in exps:
        cells = [pct([r["by_mass"].get(b, {}).get("success_1cm") for r in by_exp[e]]) for b, _ in MASS_BINS]
        lines.append(f"| {NAMES[e]} | " + " | ".join(cells) + " |")

    lines += ["", "## Ανά run", "", "| run | 3 cm % | 1 cm % | πτώσεις % | δύναμη (N) |", "|---|---|---|---|---|"]
    for e, s, d in runs:
        r = res[(e, s)]
        lines.append(f"| `{d.name}` | {100 * r['success_3cm']:.0f} | {100 * r['success_1cm']:.0f} | "
                     f"{100 * r['dropped']:.0f} | {r['mean_grip_hold_N']:.1f} |")
    lines += ["", "Τα ίδια νούμερα για το `best_model`, και ανά τριβή, είναι στο `runs/<run>/eval_v2/results.json`.", ""]
    (HERE / "RESULTS.md").write_text("\n".join(lines))

    FIG.mkdir(exist_ok=True)
    x = np.arange(len(exps))
    labels = [SHORT[e] for e in exps]

    # ------------------------------------------------------------------ 1. success
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for j, (tol, alpha) in enumerate(((3, 0.35), (1, 1.0))):
        xs = x + (j - 0.5) * 0.36
        means = [100 * np.mean([r[f"success_{tol}cm"] for r in by_exp[e]]) for e in exps]
        ax.bar(xs, means, 0.34, color=BLUE, alpha=alpha, label=f"κινήθηκε < {tol} cm")
        for xi, e in zip(xs, exps):
            v = [100 * r[f"success_{tol}cm"] for r in by_exp[e]]
            ax.scatter([xi] * len(v), v, color="black", s=10, zorder=3)
        for xi, m in zip(xs, means):
            ax.text(xi, 2, f"{m:.0f}", ha="center", fontsize=9, color="white" if j == 1 and m > 5 else "black")
    if scripted:
        ax.axhline(100 * scripted["success_1cm"], color=GREY, ls="--", lw=1)
        ax.text(len(exps) - 0.5, 100 * scripted["success_1cm"] + 2, "χωρίς RL", color=GREY, ha="right", fontsize=9)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 100)
    ax.set_ylabel("επιτυχία (%)")
    ax.set_title("Πόσο συχνά κράτησε τον κύβο (100 δοκιμές ανά run)\nμπάρα = μέσος όρος των seeds, τελείες = κάθε seed", pad=28)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "1_success.png", dpi=130)
    plt.close(fig)

    # ------------------------------------------------------------------ 2. by mass
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for j, ((b, lbl), alpha) in enumerate(zip(MASS_BINS, (0.3, 0.6, 1.0))):
        xs = x + (j - 1) * 0.27
        means = [100 * np.mean([r["by_mass"].get(b, {}).get("success_1cm", 0) for r in by_exp[e]]) for e in exps]
        ax.bar(xs, means, 0.25, color=BLUE, alpha=alpha, label=lbl)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 100)
    ax.set_ylabel("επιτυχία στο 1 cm (%)")
    ax.set_title("Επιτυχία στο 1 cm ανά βάρος κύβου (μέσος όρος των seeds)", pad=28)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    fig.tight_layout()
    fig.savefig(FIG / "2_by_mass.png", dpi=130)
    plt.close(fig)

    # ------------------------------------------------------------------ 3. grip vs success
    fig, ax = plt.subplots(figsize=(8, 5))
    for e in exps:
        if e == "D":  # collapsed, nothing to place
            continue
        g = np.mean([r["mean_grip_hold_N"] for r in by_exp[e]])
        v = [100 * r["success_1cm"] for r in by_exp[e]]
        colour = BLUE if e == "E" else GREY
        if len(v) > 1:
            ax.plot([g, g], [min(v), max(v)], color=colour, alpha=0.5, lw=2)
        ax.scatter(g, np.mean(v), s=60, color=colour if e != "REF" else "white", edgecolor=colour, zorder=3)
        ax.annotate(e if e != "REF" else "παλιό run", (g, np.mean(v)), xytext=(8, -3), textcoords="offset points")
    ax.set_xlim(5, 11.5)
    ax.set_ylim(0, 100)
    ax.set_xlabel("μέση δύναμη σφιξίματος όσο κρατάει (N)")
    ax.set_ylabel("επιτυχία στο 1 cm (%)")
    ax.set_title("Επιτυχία και σφίξιμο (καλύτερα: πάνω αριστερά)\nκάθετη γραμμή = από το χειρότερο ως το καλύτερο seed")
    if "D" in exps:
        ax.text(5.1, 3, "το D δεν φαίνεται: 0% επιτυχία σε όλα τα seeds", fontsize=8, color=GREY)
    fig.tight_layout()
    fig.savefig(FIG / "3_grip_vs_success.png", dpi=130)
    plt.close(fig)

    # ------------------------------------------------------------------ 4. training progress
    train_exps = [e for e in exps if e != "REF"]
    cols = 3
    rows = int(np.ceil(len(train_exps) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3.2 * rows), sharex=True, sharey=True, squeeze=False)
    for ax, e in zip(axes.flat, train_exps):
        for (ee, s, d) in runs:
            if ee != e:
                continue
            pts = load_scalar(d, "rollout/success_rate")
            if pts:
                ax.plot([p[0] / 1e6 for p in pts], [100 * p[1] for p in pts], lw=1.2, label=f"seed {s}")
        ax.set_title(f"{NAMES[e]}", fontsize=10)
        if e == "D":
            ax.text(0.5, 0.5, "0% σε όλα τα seeds", transform=ax.transAxes, ha="center", color=GREY)
        ax.grid(alpha=0.3)
        ax.set_ylim(0, 100)
    for ax in list(axes.flat)[len(train_exps):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("βήματα training (εκατομμύρια)")
    for ax in axes[:, 0]:
        ax.set_ylabel("επιτυχία (%)")
    axes[0, 0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Επιτυχία κατά τη διάρκεια του training (τελευταία 100 επεισόδια, με την ανοχή του κάθε πειράματος)")
    fig.tight_layout()
    fig.savefig(FIG / "4_training.png", dpi=130)
    plt.close(fig)

    print(f"{len(runs)} runs -> {HERE / 'RESULTS.md'}, {FIG}/")


if __name__ == "__main__":
    main()

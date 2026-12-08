"""Evaluate one run on the training distribution (random cubes), final_model AND best_model.

    python eval_run.py <run_dir>            # -> <run_dir>/eval_v2/{episodes.csv, results.json}
    python eval_run.py --scripted <config>  # scripted baseline -> experiments_v2/scripted/

One pass of 100 episodes per model (same seeds for every model and run), and success is
computed afterwards at several tolerances from the final displacement:
    success@X cm = not dropped  and  moved < X cm since the table was removed.
The episode itself does not depend on hold_tolerance (it only changes reward/success, and the
policy never observes it), so one pass gives all tolerances.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

GRASP_RL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GRASP_RL))
from common import load_config, make_env  # noqa: E402
from diagnose import Policy  # noqa: E402

TOLS_CM = (3, 2, 1)
EPISODES = int(os.environ.get("EVAL_EPISODES", 100))  # override only for quick tests
SEED = 12345


def run_model(cfg, policy, episodes=EPISODES, seed=SEED):
    env = make_env(cfg)
    core = env.unwrapped
    n_act = env.action_space.shape[0]
    rows = []
    for k in range(episodes):
        obs, _ = env.reset(seed=seed + k)
        grip, info, steps = [], {}, 0
        for t in range(core.max_episode_steps):
            obs, _, term, trunc, info = env.step(policy(obs, n_act))
            steps = t + 1
            if t >= core.table_removal_step + 10:
                grip.append(info["reward_terms"]["grip_force"])
            if term or trunc:
                break
        o = info["object"]
        rows.append({
            "episode": k, "object": o["name"], "mass_g": round(1000 * o["mass"], 1),
            "friction": o["friction"], "required_N": round(info["required_grip_force"], 3),
            "dropped": int(bool(info["dropped"])), "steps": steps,
            "displacement_cm": round(100 * info["displacement"], 3),
            "grip_hold_mean_N": round(float(np.mean(grip)), 3) if grip else float("nan"),
        })
    env.close()
    return rows


def summarize(rows):
    d = np.array([np.inf if r["dropped"] else r["displacement_cm"] for r in rows])
    mass = np.array([r["mass_g"] for r in rows])
    fric = np.array([r["friction"] for r in rows])
    grip = np.array([r["grip_hold_mean_N"] for r in rows])
    req = np.array([r["required_N"] for r in rows])
    held = np.isfinite(d)
    out = {f"success_{t}cm": float(np.mean(d < t)) for t in TOLS_CM}
    out["dropped"] = float(np.mean(~held))
    out["median_slip_cm_if_held"] = float(np.median(d[held])) if held.any() else None
    out["mean_grip_hold_N"] = float(np.nanmean(grip)) if np.isfinite(grip).any() else None
    ok = held & np.isfinite(grip)
    # Does the grip follow what is needed? slope of grip force vs m*g/mu (0 = same squeeze for all).
    out["grip_vs_required_slope"] = float(np.polyfit(req[ok], grip[ok], 1)[0]) if ok.sum() > 5 else None
    out["by_mass"] = {}
    for lo, hi in ((0, 60), (60, 100), (100, 151)):
        m = (mass >= lo) & (mass < hi)
        if m.any():
            out["by_mass"][f"{lo}-{hi}g"] = {f"success_{t}cm": float(np.mean(d[m] < t)) for t in (3, 1)} | {"n": int(m.sum())}
    out["by_friction"] = {}
    for lo, hi in ((0.5, 0.75), (0.75, 1.0), (1.0, 1.21)):
        m = (fric >= lo) & (fric < hi)
        if m.any():
            out["by_friction"][f"{lo}-{hi}"] = {f"success_{t}cm": float(np.mean(d[m] < t)) for t in (3, 1)} | {"n": int(m.sum())}
    return out


def write(out_dir: Path, all_rows: dict, results: dict):
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "episodes.csv", "w", newline="") as fh:
        keys = ["model"] + list(next(iter(all_rows.values()))[0].keys())
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for model, rows in all_rows.items():
            for r in rows:
                w.writerow({"model": model, **r})
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", nargs="?")
    p.add_argument("--scripted", metavar="CONFIG")
    args = p.parse_args()
    if args.scripted:
        cfg = load_config(args.scripted)
        cfg["env"]["hold_tolerance"] = 0.03
        rows = run_model(cfg, Policy(cfg, None, "best_model"))
        res = {"scripted": summarize(rows)}
        write(Path(__file__).parent / "scripted", {"scripted": rows}, res)
        print(json.dumps(res, indent=2))
        return
    run = Path(args.run_dir)
    cfg = load_config(run / "config.yaml")
    cfg["env"]["hold_tolerance"] = 0.03  # only affects reward/success flags, not the episode
    all_rows, results = {}, {}
    for which in ("final_model", "best_model"):
        all_rows[which] = run_model(cfg, Policy(cfg, run, which))
        results[which] = summarize(all_rows[which])
        r = results[which]
        print(f"{which:12s} " + "  ".join(f"{t}cm={r[f'success_{t}cm']:.2f}" for t in TOLS_CM)
              + f"  dropped={r['dropped']:.2f}  grip={r['mean_grip_hold_N']:.1f}N", flush=True)
    write(run / "eval_v2", all_rows, results)


if __name__ == "__main__":
    main()

"""Evaluate Multi-Object Precision Grasping (per-shape D6/D10 report + optional MuJoCo viewer).

Examples:
    # 1. Adaptive scripted baseline on M3 (all 8 training shapes):
    python precision/eval_multi.py baseline_M3 --stage M3 --split test --n 160 --workers 4

    # 2. Trained policy on M3 (seen) and UNSEEN shapes:
    python precision/eval_multi.py curr_s0_M3     --stage M3     --split test --n 240 --policy runs_multi/multi_curr_s0/best_model.zip --obsrms runs_multi/multi_curr_s0/best_obsrms.npz
    python precision/eval_multi.py curr_s0_UNSEEN --stage UNSEEN --split test --n 120 --policy runs_multi/multi_curr_s0/best_model.zip --obsrms runs_multi/multi_curr_s0/best_obsrms.npz

    # 3. Watch live in MuJoCo viewer (add LIBGL_ALWAYS_SOFTWARE=1 if WSLg stalls):
    python precision/eval_multi.py view --stage UNSEEN --n 8 --render --speed 0.5 --policy runs_multi/multi_curr_s0/best_model.zip --obsrms runs_multi/multi_curr_s0/best_obsrms.npz
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from placement import wilson  # noqa: E402
from scene_cache import ensure_mjb  # noqa: E402
from stage_a_multi import CURRICULUM_STAGES, StageAMultiEnv  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"
_G: dict = {}


def load_rms(path: str) -> tuple[np.ndarray, np.ndarray, float, float]:
    z = np.load(path)
    clip = float(z["clip"]) if "clip" in z else 10.0
    eps = float(z["eps"]) if "eps" in z else 1e-8
    return z["mean"], z["var"], clip, eps


def _init(args: dict) -> None:
    _G["env"] = StageAMultiEnv(
        split=args["split"],
        stage=args["stage"],
        residual_scale=args["scale"],
        use_mjb=args["mjb"],
    )
    _G["policy"] = None
    if args.get("policy"):
        import torch
        torch.set_num_threads(1)
        from stable_baselines3 import PPO
        _G["policy"] = PPO.load(args["policy"], device="cpu")
        _G["rms"] = load_rms(args["obsrms"])


def _run_seed(seed: int) -> dict:
    env, pol = _G["env"], _G["policy"]
    o, _ = env.reset(seed=seed)
    done = False
    while not done:
        if pol is None:
            a = np.zeros(16, dtype=np.float32)
        else:
            mean, var, clip, eps = _G["rms"]
            o_in = o[: len(mean)]
            on = np.clip((o_in - mean) / np.sqrt(var + eps), -clip, clip)
            a, _ = pol.predict(on, deterministic=True)
        o, _, te, tr, info = env.step(a)
        done = te or tr
    m = info["episode_metrics"]
    m["seed"] = seed
    return m


def _render_loop(args: dict, seeds: list[int], speed: float) -> None:
    import mujoco.viewer

    env = StageAMultiEnv(split=args["split"], stage=args["stage"], residual_scale=args["scale"], use_mjb=args["mjb"])
    pol, rms = None, None
    if args.get("policy"):
        import torch
        torch.set_num_threads(1)
        from stable_baselines3 import PPO
        pol = PPO.load(args["policy"], device="cpu")
        rms = load_rms(args["obsrms"])

    with mujoco.viewer.launch_passive(env.m, env.d) as viewer:
        for seed in seeds:
            if not viewer.is_running():
                break
            o, _ = env.reset(seed=seed)
            done = False
            while not done and viewer.is_running():
                t0 = time.perf_counter()
                if pol is None:
                    a = np.zeros(16, dtype=np.float32)
                else:
                    mean, var, clip, eps = rms
                    o_in = o[: len(mean)]
                    on = np.clip((o_in - mean) / np.sqrt(var + eps), -clip, clip)
                    a, _ = pol.predict(on, deterministic=True)
                o, _, te, tr, info = env.step(a)
                done = te or tr
                viewer.sync()
                dt_wait = (0.01 / speed) - (time.perf_counter() - t0)
                if dt_wait > 0:
                    time.sleep(dt_wait)
            if done:
                m = info["episode_metrics"]
                print(
                    f"seed {seed} | shape={m['shape']:<16} | w={m['grasp_width_mm']:4.1f}mm h={m['height_mm']:4.1f}mm | "
                    f"success={str(m['success']):<5} held={str(m['held_end']):<5} phase={m['failure_phase']}"
                )
                time.sleep(0.5)


def format_report(rows: list[dict], header: str) -> str:
    by_shape: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_shape[r["shape"]].append(r)

    lines = [
        header,
        f"{'shape':<18} {'D6 success':>14} {'95% CI':>13} {'held':>7} {'r_med':>6} {'slip':>6} {'rot':>6}  failures",
    ]

    def row_line(label: str, grp: list[dict]) -> str:
        k = sum(bool(r["success"]) for r in grp)
        h = sum(bool(r["held_end"]) for r in grp)
        n = len(grp)
        lo, hi = wilson(k, n)
        rs = [r["r_mean"] for r in grp if r.get("r_mean") is not None]
        sl = [r["hold_slip_mm"] for r in grp if r.get("hold_slip_mm") is not None]
        rt = [r["rot_hold_deg"] for r in grp if r.get("rot_hold_deg") is not None]
        ph = Counter(r["failure_phase"] for r in grp if not r["success"])
        ph_s = ", ".join(f"{p}:{c}" for p, c in ph.most_common()) or "none"
        return (
            f"{label:<18} {k:3d}/{n:<3d} {k/max(n,1):6.1%} ({lo:4.0%}-{hi:4.0%}) "
            f"{h/max(n,1):6.1%} {np.median(rs) if rs else np.nan:6.2f} "
            f"{np.median(sl) if sl else np.nan:6.2f} {np.median(rt) if rt else np.nan:6.1f}  {ph_s}"
        )

    for name in sorted(by_shape):
        lines.append(row_line(name, by_shape[name]))
    lines.append("-" * 92)
    lines.append(row_line("ALL SHAPES", rows))
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--stage", default="M3", choices=list(CURRICULUM_STAGES))
    ap.add_argument("--split", default="test", choices=["selection", "test"])
    ap.add_argument("--n", type=int, default=160)
    ap.add_argument("--scale", type=float, default=0.25)
    ap.add_argument("--policy", default=None)
    ap.add_argument("--obsrms", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--speed", type=float, default=0.5)
    a = ap.parse_args()

    if a.policy and not a.obsrms:
        ap.error("--obsrms is required when --policy is set")

    base = 100_000 if a.split == "selection" else 900_000
    seeds = [base + i for i in range(a.n)]
    mjb = str(ensure_mjb())
    args = dict(split=a.split, stage=a.stage, scale=a.scale, policy=a.policy, obsrms=a.obsrms, mjb=mjb)

    if a.render:
        _render_loop(args, seeds, a.speed)
        return

    with Pool(a.workers, initializer=_init, initargs=(args,)) as pool:
        rows = pool.map(_run_seed, seeds, chunksize=2)

    OUT.mkdir(exist_ok=True)
    keys = sorted({k for r in rows for k in r})
    with open(OUT / f"multi_eval_{a.tag}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    hdr = f"Multi-Object Eval '{a.tag}' | stage={a.stage} | split={a.split} (n={len(rows)}) | policy={a.policy or 'scripted_only'}"
    txt = format_report(rows, hdr)
    (OUT / f"multi_eval_{a.tag}.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
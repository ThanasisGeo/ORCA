"""Fair head-to-head comparison on Michalis's 500 Stage A (A2) cube test seeds."""
from __future__ import annotations

import csv
import math
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from scene_cache import ensure_mjb
from stage_a import StageAEnv

OUT = THIS_DIR / "out"
_G: dict = {}


def _wilson(k: int, n: int) -> tuple[float, float]:
    z = 1.96
    p = k / n
    den = 1 + z * z / n
    cen = (p + z * z / (2 * n)) / den
    rad = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / den
    return max(0.0, cen - rad), min(1.0, cen + rad)


def _mcnemar_exact_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n))


def _init(cfg: dict) -> None:
    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    _G["env"] = StageAEnv(
        library="library_stageA.json",
        split="test",
        stage="A2",
        residual_scale=cfg["scale"],
        script={"backoff": 0.15},
        lower_speed=0.04,
        use_mjb=cfg["mjb"],
        rule3="segment",
    )
    _G["pol"] = PPO.load(cfg["policy"], device="cpu")
    z = np.load(cfg["obsrms"])
    _G["rms"] = (
        z["mean"],
        z["var"],
        float(z["clip"]) if "clip" in z else 10.0,
        float(z["eps"]) if "eps" in z else 1e-8,
    )
    _G["append_cube_desc"] = cfg["append_cube_desc"]


def _run_seed(seed: int) -> dict:
    env, pol = _G["env"], _G["pol"]
    mean, var, clip, eps = _G["rms"]
    o, _ = env.reset(seed=seed)
    done = False
    while not done:
        if _G["append_cube_desc"]:
            o_in = np.concatenate([o, np.array([0.0, 0.0, env.side, env.side], dtype=np.float32)])
        else:
            o_in = o
        on = np.clip((o_in - mean) / np.sqrt(var + eps), -clip, clip)
        a, _ = pol.predict(on, deterministic=True)
        o, _, te, tr, info = env.step(a)
        done = te or tr
    m = dict(info["episode_metrics"])
    m["seed"] = seed
    return m


def eval_policy(tag: str, cfg: dict, seeds: list[int], workers: int = 4) -> list[dict]:
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers, initializer=_init, initargs=(cfg,)) as pool:
        rows = pool.map(_run_seed, seeds, chunksize=4)
    OUT.mkdir(parents=True, exist_ok=True)
    csv_path = OUT / f"stageA2_compare_{tag}.csv"
    keys = list(dict.fromkeys(k for r in rows for k in r.keys()))
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)
    return rows


def summarize(name: str, rows: list[dict]) -> None:
    n = len(rows)
    succ = sum(bool(r["success"]) for r in rows)
    held = sum(bool(r.get("held_end", r.get("held", False))) for r in rows)
    lo, hi = _wilson(succ, n)
    r_med = float(np.nanmedian([r.get("r_mean", np.nan) for r in rows]))
    slip = float(np.nanmedian([r.get("slip_hold_mm", r.get("slip_max_mm", np.nan)) for r in rows]))
    rot = float(np.nanmedian([r.get("rot_hold_deg", np.nan) for r in rows]))
    print(
        f"{name:<28} {succ:>3}/{n}  {100*succ/n:5.1f}% ({100*lo:4.1f}%-{100*hi:5.1f}%)  "
        f"held={100*held/n:5.1f}%  r_med={r_med:4.2f}  slip={slip:4.2f}  rot={rot:4.1f}"
    )


def main() -> None:
    root = THIS_DIR.parent
    mjb = str(ensure_mjb())
    seeds = [900_000 + i for i in range(500)]

    michalis_cfg = dict(
        policy=str(root / "runs_michalis/D19_best_model/model_1000000.zip"),
        obsrms=str(root / "runs_michalis/D19_best_model/obsrms_1000000.npz"),
        scale=0.15,
        append_cube_desc=False,
        mjb=mjb,
    )
    kostas_cfg = dict(
        policy=str(root / "runs_multi/multi_curr_tilt_s0/best_model.zip"),
        obsrms=str(root / "runs_multi/multi_curr_tilt_s0/best_obsrms.npz"),
        scale=0.25,
        append_cube_desc=True,
        mjb=mjb,
    )

    rows_m = eval_policy("michalis_D19", michalis_cfg, seeds, workers=4)
    rows_k = eval_policy("kostas_curr_tilt", kostas_cfg, seeds, workers=4)

    print("\n=== Stage A Cubes (StageAEnv, stage=A2, test n=500, backoff=0.15) ===")
    summarize("Michalis D19 (cube-only)", rows_m)
    summarize("Kostas Multi+Tilt (8-shape)", rows_k)

    b = sum(bool(rm["success"]) and not bool(rk["success"]) for rm, rk in zip(rows_m, rows_k))
    c = sum(not bool(rm["success"]) and bool(rk["success"]) for rm, rk in zip(rows_m, rows_k))
    print(f"Paired McNemar: Michalis-only={b}, Kostas-only={c}, exact p={_mcnemar_exact_p(b, c):.4g}")


if __name__ == "__main__":
    main()
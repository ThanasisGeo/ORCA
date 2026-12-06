"""Action saturation of the residual policy (2026-12-06, asked for by Michalis): does the PPO want more authority than
+-0.15 rad?

    python precision/sat_check.py      -> out/sat_check.json, out/sat_check.txt

Chosen D19 checkpoints (1M, seeds 0-2), 500 A2 test seeds, deterministic actions, amended D6; nominal and the D23
pose error 6 mm / 8 deg. Per step the 16-d action a in [-1, 1]; "saturated" = |a_j| >= 0.99 (the env clips at 1).
Reported per phase (approach + closing t < 150, lowering 150-249, hold >= 250), per joint, and for successes vs
failures.
"""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
OUT = Path(__file__).resolve().parent / "out"
RUNS = Path(__file__).resolve().parents[1] / "runs_a"
JOINTS = ["T0", "T1", "T2", "T3", "I0", "I1", "I2", "M0", "M1", "M2", "R0", "R1", "R2", "P0", "P1", "P2"]   # display only
_G: dict = {}


def _init(mjb, s, robust):
    import torch
    torch.set_num_threads(1)
    from stable_baselines3 import PPO
    from stage_a import StageAEnv
    from vecnorm_io import load_obs_rms
    _G["env"] = StageAEnv(split="test", stage="A2", script={"backoff": 0.15}, use_mjb=mjb, robust=robust)
    R = RUNS / f"final_A_s{s}"
    _G["pol"] = PPO.load(str(R / "model_1000000.zip"), device="cpu")
    _G["rms"] = load_obs_rms(str(R / "obsrms_1000000.npz"))


def run(seed):
    env, pol = _G["env"], _G["pol"]
    mean, var, clip, eps = _G["rms"]
    o, _ = env.reset(seed=seed)
    A, done = [], False
    while not done:
        a, _ = pol.predict(np.clip((o - mean) / np.sqrt(var + eps), -clip, clip), deterministic=True)
        A.append(np.clip(a, -1, 1))
        o, r, te, tr, info = env.step(a)
        done = te or tr
    return seed, np.array(A, dtype=np.float32), bool(info["episode_metrics"]["success"]), env.entry.get("q_thumb") is not None


def summarize(res):
    def stats(rows, lo, hi):
        X = [A[lo:hi] for _, A, _, _ in rows if len(A) > lo]
        if not X:
            return None
        X = np.concatenate(X)
        sat = np.abs(X) >= 0.99
        return dict(steps=int(len(X)), any_joint_sat=float(sat.any(axis=1).mean()), mean_abs=float(np.abs(X).mean()),
                    p95_abs=float(np.percentile(np.abs(X), 95)), per_joint_sat=[round(float(v), 4) for v in sat.mean(axis=0)])
    out = {}
    pose = [r for r in res if r[3]]
    for grp, rows in (("all_with_pose", pose), ("success", [r for r in pose if r[2]]), ("failure", [r for r in pose if not r[2]])):
        out[grp] = dict(n=len(rows), **{ph: stats(rows, lo, hi) for ph, lo, hi in
                                         (("closing", 0, 150), ("lowering", 150, 250), ("hold", 250, 10_000))})
    return out


def main():
    from scene_cache import ensure_mjb
    mjb = str(ensure_mjb())
    import os
    seeds = [900_000 + i for i in range(int(os.environ.get("SAT_N", 500)))]
    out_name = os.environ.get("SAT_OUT", "sat_check")
    R = {}
    for cond, robust in (("nominal", None), ("pose6", {"pose_mm": 6, "yaw_deg": 8})):
        for s in range(3):
            with Pool(min(12, len(seeds)), initializer=_init, initargs=(mjb, s, robust)) as p:
                res = p.map(run, seeds, chunksize=4)
            R[f"{cond}_s{s}"] = summarize(res)
            a = R[f"{cond}_s{s}"]["all_with_pose"]
            print(f"{cond} s{s}: any joint saturated - closing {a['closing']['any_joint_sat']:.1%}, lowering "
                  f"{a['lowering']['any_joint_sat']:.1%}, hold {a['hold']['any_joint_sat']:.1%}; mean |a| hold "
                  f"{a['hold']['mean_abs']:.2f}", flush=True)
    (OUT / f"{out_name}.json").write_text(json.dumps(R, indent=1))
    L = ["Action saturation (|a_j| >= 0.99) of the chosen D19 checkpoints, 500 A2 test seeds, placements with a pose.",
         "Columns: share of steps with ANY joint saturated, mean |a|; per phase. Most saturated joints in the hold.", ""]
    for k, v in R.items():
        for grp in ("all_with_pose", "success", "failure"):
            g = v[grp]
            if not g["n"]:
                continue
            cells = []
            for ph in ("closing", "lowering", "hold"):
                x = g[ph]
                cells.append(f"{ph} {x['any_joint_sat']:.1%} (|a| {x['mean_abs']:.2f})" if x else f"{ph} -")
            top = ""
            if g["hold"]:
                pj = np.array(g["hold"]["per_joint_sat"])
                top = ", ".join(f"act{j} {pj[j]:.0%}" for j in np.argsort(-pj)[:3])
            L.append(f"{k:<11} {grp:<14} n={g['n']:<4} " + "; ".join(cells) + f"; hold top joints: {top}")
    (OUT / f"{out_name}.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

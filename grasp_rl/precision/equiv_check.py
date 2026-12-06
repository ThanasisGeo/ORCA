"""Equivalence checks for the D2 memory work (2026-12-06): every change must give identical episodes.

    python precision/equiv_check.py model      # XML-built vs .mjb-loaded model: every array and option field
    python precision/equiv_check.py episodes   # same seeds, script and seed-0 policy: identical D10 metrics
    python precision/equiv_check.py vec        # rollouts: SB3 SubprocVecEnv vs light workers, start methods, .mjb
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
RUNS = Path(__file__).resolve().parents[1] / "runs_a"
POLICY = RUNS / "final_A_s0" / "model_1000000.zip"
SCRIPT = {"backoff": 0.15}


def model_check():
    import mujoco
    from stage_a import StageAEnv

    a = StageAEnv(split="selection", stage="A2", script=SCRIPT).m
    b = StageAEnv(split="selection", stage="A2", script=SCRIPT, use_mjb=True).m
    diffs, n = [], 0
    for name in dir(a):
        if name.startswith("_"):
            continue
        try:
            va, vb = getattr(a, name), getattr(b, name)
        except Exception:
            continue
        if isinstance(va, np.ndarray):
            n += 1
            if va.shape != vb.shape or not np.array_equal(va, vb, equal_nan=True):
                diffs.append(name)
    for name in dir(a.opt):
        if not name.startswith("_"):
            va, vb = getattr(a.opt, name), getattr(b.opt, name)
            if isinstance(va, (int, float, np.ndarray)):
                n += 1
                if not np.array_equal(np.asarray(va), np.asarray(vb)):
                    diffs.append("opt." + name)
    print(f"model: {n} array/option fields compared; differing: {diffs or 'none'}")
    return not diffs


def run_episodes(use_mjb, policy):
    from stage_a import StageAEnv

    env = StageAEnv(split="selection", stage="A2", script=SCRIPT, use_mjb=use_mjb)
    pol = None
    if policy:
        import torch
        torch.set_num_threads(1)
        from stable_baselines3 import PPO
        from vecnorm_io import load_obs_rms
        pol = PPO.load(str(POLICY), device="cpu")
        mean, var, clip, eps = load_obs_rms(str(POLICY).replace("model_", "obsrms_").replace(".zip", ".npz"))
    out = []
    for s in range(100_000, 100_010):
        o, _ = env.reset(seed=s)
        h = hashlib.sha256()
        done = False
        while not done:
            a = np.zeros(16, np.float32) if pol is None else \
                pol.predict(np.clip((o - mean) / np.sqrt(var + eps), -clip, clip), deterministic=True)[0]
            o, r, te, tr, info = env.step(a)
            h.update(o.tobytes()); h.update(np.float64(r).tobytes())
            done = te or tr
        out.append((info["episode_metrics"], h.hexdigest()))
    return out


def episodes_check():
    ok = True
    for policy in (False, True):
        A, B = run_episodes(False, policy), run_episodes(True, policy)
        same_m = all(json.dumps(x[0], sort_keys=True, default=str) == json.dumps(y[0], sort_keys=True, default=str)
                     for x, y in zip(A, B))
        same_h = all(x[1] == y[1] for x, y in zip(A, B))
        print(f"episodes ({'seed-0 policy' if policy else 'script'}), 10 selection seeds, XML vs .mjb: D10 metrics "
              f"identical {same_m}, per-step obs+reward hash identical {same_h}; successes "
              f"{sum(x[0]['success'] for x in A)}/{sum(y[0]['success'] for y in B)}")
        ok &= same_m and same_h
    return ok


def _make(mjb, i):
    def _f():
        import sys as _s
        _s.path.insert(0, "/home/michalis/Documents/ece_ntua/9th/mechatronics/ORCA/grasp_rl/precision")
        from stage_a import StageAEnv
        return StageAEnv(split="train", stage="A2", script=SCRIPT, use_mjb=mjb)
    return _f


def rollout(kind, method, mjb, n=3, steps=1200):
    if kind == "sb3":
        from stable_baselines3.common.vec_env import SubprocVecEnv as V
    else:
        from light_vec import LightSubprocVecEnv as V
    if mjb:
        from scene_cache import ensure_mjb
        ensure_mjb()
    venv = V([_make(mjb, i) for i in range(n)], start_method=method)
    venv.seed(0)
    o = venv.reset()
    rng = np.random.default_rng(123)
    h = hashlib.sha256(); h.update(o.tobytes())
    for _ in range(steps):
        o, r, d, info = venv.step(rng.uniform(-1, 1, (n, 16)).astype(np.float32))
        h.update(o.tobytes()); h.update(r.tobytes()); h.update(d.tobytes())
    venv.close()
    return h.hexdigest()


def vec_check():
    cases = [("sb3", "forkserver", False), ("light", "forkserver", False), ("light", "fork", False),
             ("light", "spawn", False), ("light", "forkserver", True), ("light", "fork", True)]
    ref = None
    ok = True
    for c in cases:
        hx = rollout(*c)
        ref = ref or hx
        print(f"vec rollout {c[0]:>5} {c[1]:>10} mjb={c[2]!s:<5}: {hx[:16]} {'== reference' if hx == ref else 'DIFFERENT'}",
              flush=True)
        ok &= hx == ref
    return ok


if __name__ == "__main__":
    what = sys.argv[1]
    ok = {"model": model_check, "episodes": episodes_check, "vec": vec_check}[what]()
    print("PASS" if ok else "FAIL")

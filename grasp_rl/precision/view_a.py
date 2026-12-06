"""Watch Stage A episodes in the MuJoCo viewer (scripted pinch, or script + residual policy).

    python precision/view_a.py [--policy runs_a/final_A_s0/model_1000000.zip] [--split selection|test]
                               [--stage A2] [--seeds 100000 100001 ...] [--n 10] [--speed 1.0]

Without --policy: script V2 alone. --vecnorm defaults to the obsrms_<steps>.npz next to the model.
Each episode runs in real time (x --speed); the terminal prints the D6 outcome. Close the window to stop.
Do not run while a training job is running (DECISIONS.md D2 / D19 memory rules).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy")
    ap.add_argument("--vecnorm")
    ap.add_argument("--split", default="selection")
    ap.add_argument("--stage", default="A2")
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--script", default='{"backoff": 0.15}')
    ap.add_argument("--stageb", default=None, help='e.g. \'{"push": 1.0}\'')
    ap.add_argument("--no-mjb", action="store_true", help="build the scene from XML (1.8 GB instead of ~0.3 GB)")
    a = ap.parse_args()

    import mujoco.viewer
    from stage_a import DT, StageAEnv

    mjb = False
    if not a.no_mjb:
        from scene_cache import ensure_mjb
        mjb = str(ensure_mjb())
    env = StageAEnv(split=a.split, stage=a.stage, script=json.loads(a.script),
                    stageb=json.loads(a.stageb) if a.stageb else None, use_mjb=mjb)
    pol = None
    if a.policy:
        import torch
        torch.set_num_threads(1)
        from stable_baselines3 import PPO
        from vecnorm_io import load_obs_rms
        pol = PPO.load(a.policy, device="cpu")
        rms = load_obs_rms(a.vecnorm or a.policy.replace("model_", "obsrms_").replace(".zip", ".npz"))
    base = {"selection": 100_000, "test": 900_000}[a.split]
    seeds = a.seeds or [base + i for i in range(a.n)]

    with mujoco.viewer.launch_passive(env.m, env.d) as v:
        for s in seeds:
            o, _ = env.reset(seed=s)
            print(f"seed {s}: mass {env.mass * 1000:.0f} g, mu {env.mu:.2f}, side {env.side * 1000:.0f} mm", flush=True)
            done = False
            while not done and v.is_running():
                t0 = time.time()
                if pol is None:
                    act = np.zeros(16, dtype=np.float32)
                else:
                    mean, var, clip, eps = rms
                    act, _ = pol.predict(np.clip((o - mean) / np.sqrt(var + eps), -clip, clip), deterministic=True)
                o, r, te, tr, info = env.step(act)
                done = te or tr
                v.sync()
                time.sleep(max(0.0, DT / a.speed - (time.time() - t0)))
            if not v.is_running():
                break
            M = info["episode_metrics"]
            print(f"  success {M['success']}, held {M['held_end']}, failure phase {M['failure_phase']}, "
                  f"r mean {M.get('r_mean', float('nan')):.2f}", flush=True)
            time.sleep(1.0)


if __name__ == "__main__":
    main()

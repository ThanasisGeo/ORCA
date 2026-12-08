"""Simple simulation videos of trained policies on cubes of different mass and friction.

Run from grasp_rl/ (MUJOCO_GL=egl renders without opening a window):

    # the best model (E, seed 0), one cube after the other
    MUJOCO_GL=egl python experiments_v2/record_video.py --runs runs/*_v2_E_s0 --out experiments_v2/media/E.mp4
    # the other experiments side by side, same cubes
    MUJOCO_GL=egl python experiments_v2/record_video.py --cols 3 --out experiments_v2/media/others.mp4 \
        --runs scripted runs/*_v2_A_s0 runs/*_v2_B_s0 runs/*_v2_C_s0 runs/*_v2_D_s0 runs/*_v2_F_s0

Every panel gets the same cube and start position, so the only difference is the policy.
A small label in the corner says which policy, the mass and the friction.
"""

import argparse
import copy
import multiprocessing
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import imageio
import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

GRASP_RL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GRASP_RL))
from common import load_config, make_env  # noqa: E402
from diagnose import Policy  # noqa: E402

FONT = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 18)


def label_for(run):
    if run == "scripted":
        return "χωρίς RL"
    m = re.search(r"_v2_([A-Z])_s(\d+)$", Path(run).name)
    return f"{m.group(1)} (seed {m.group(2)})" if m else Path(run).name


def episode(run, which, base_cfg, obj, mass, friction, seed):
    """Frames of one episode, one per 0.02 s of simulated time (= real time at 50 fps)."""
    if run == "scripted":
        cfg, run_dir = copy.deepcopy(base_cfg), None
    else:
        run_dir = Path(run)
        cfg = load_config(run_dir / "config.yaml")
    cfg["env"]["objects"] = [obj]
    cfg["env"]["object_xy_jitter"] = 0.0
    env = make_env(cfg, render_mode="rgb_array")
    policy = Policy(cfg, run_dir, which)
    core = env.unwrapped
    core.object_mass, core.object_friction = mass, friction
    obs, _ = env.reset(seed=seed)
    frames = [env.render()]
    for t in range(1, core.max_episode_steps + 1):
        obs, _, terminated, truncated, _ = env.step(policy(obs, env.action_space.shape[0]))
        if t % 2 == 0:
            frames.append(env.render())
        if terminated or truncated:
            break
    return np.stack(frames), core.max_episode_steps // 2 + 1


def add_label(frame, text):
    img = Image.fromarray(frame)
    ImageDraw.Draw(img).text((10, 8), text, font=FONT, fill="white", stroke_width=2, stroke_fill="black")
    return np.asarray(img)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True, help="run folders and/or 'scripted'")
    p.add_argument("--labels", nargs="+", help="one per run (default: experiment and seed)")
    p.add_argument("--which", default="final_model", choices=["final_model", "best_model"])
    p.add_argument("--cases", nargs="+", default=["0.03:1.0", "0.08:0.75", "0.14:1.0", "0.14:0.5"],
                   help="mass_kg:friction, one episode each")
    p.add_argument("--cols", type=int, default=1, help="panels per row")
    p.add_argument("--object", default="cube_4cm")
    p.add_argument("--scripted-config", default=str(GRASP_RL / "configs/residual_cube_grip.yaml"))
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--fps", type=float, default=50, help="50 = real time, 25 = half speed")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    labels = args.labels or [label_for(r) for r in args.runs]
    base_cfg = load_config(args.scripted_config)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    blank = None
    # Each episode runs in a fresh process: the MuJoCo model (~0.7 GB) and its renderer are only
    # really freed when the process exits, so in one process the memory keeps growing.
    pool = ProcessPoolExecutor(max_workers=1, max_tasks_per_child=1, mp_context=multiprocessing.get_context("spawn"))
    with pool, imageio.get_writer(out, fps=args.fps, macro_block_size=8) as writer:
        for case in args.cases:
            mass, friction = (float(v) for v in case.split(":"))
            panels = []
            for run, label in zip(args.runs, labels):
                frames, n = pool.submit(episode, run, args.which, base_cfg, args.object,
                                        mass, friction, args.seed).result()
                frames = list(frames) + [frames[-1]] * (n - len(frames))  # cube fell early: keep the last frame
                text = f"{label} · {1000 * mass:.0f} g · μ {friction:g}"
                panels.append([add_label(f, text) for f in frames])
                print(f"{1000 * mass:.0f} g, μ {friction:g}: {label} done", flush=True)
            if blank is None:
                blank = np.zeros_like(panels[0][0])
            while len(panels) % args.cols:
                panels.append([blank] * len(panels[0]))
            for t in range(len(panels[0])):
                rows = [np.concatenate([p[t] for p in panels[r:r + args.cols]], axis=1)
                        for r in range(0, len(panels), args.cols)]
                writer.append_data(np.concatenate(rows, axis=0))
    print(f"saved {out}")


if __name__ == "__main__":
    main()

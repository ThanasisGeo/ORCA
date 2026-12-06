"""Evaluate Stage A (scripted baseline or scripted + residual policy) on D9 seeds.

    python precision/eval_a.py <tag> --split selection|test [--script '{"offset": 0.1}'] [--stage A0]
                               [--policy runs/<run>/model.zip --vecnorm runs/<run>/vecnormalize.pkl] [--n N]

Seeds: selection 100000+i (i < 200), test 900000+i (i < 500) (D9). Deterministic policy (mean action).
Writes out/stageA_eval_<tag>.csv (one row per episode, all D10 metrics) and .txt (summary).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from placement import wilson  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"
_G: dict = {}


def _init(args):
    import ctypes, gc
    from stage_a import StageAEnv

    _G["env"] = StageAEnv(library=args["library"], split=args["split"], stage=args["stage"],
                          residual_scale=args.get("scale", 0.15), script=args["script"],
                          lower_speed=args.get("lower_speed", 0.04), stageb=args.get("stageb"),
                          use_mjb=args.get("mjb") or False, no_script=args.get("no_script", False),
                          reward=args.get("reward"), rule3=args.get("rule3", "segment"), robust=args.get("robust"))
    _G["policy"] = None
    if args.get("policy"):
        import torch
        torch.set_num_threads(1)
        from stable_baselines3 import PPO
        from vecnorm_io import load_obs_rms
        _G["policy"] = PPO.load(args["policy"], device="cpu")
        _G["rms"] = load_obs_rms(args["vecnorm"])
    gc.collect()
    ctypes.CDLL("libc.so.6").malloc_trim(0)


def run_episode(seed):
    env, pol = _G["env"], _G["policy"]
    o, _ = env.reset(seed=seed)
    done = False
    while not done:
        if pol is None:
            a = np.zeros(16, dtype=np.float32)
        else:
            mean, var, clip, eps = _G["rms"]
            on = np.clip((o - mean) / np.sqrt(var + eps), -clip, clip)
            a, _ = pol.predict(on, deterministic=True)
        o, r, te, tr, info = env.step(a)
        done = te or tr
    M = info["episode_metrics"]
    M["seed"] = seed
    return M


def summarize(rows, header):
    lines = [header]

    def rate(R, key="success"):
        k = sum(bool(r[key]) for r in R)
        lo, hi = wilson(k, len(R))
        return f"{k}/{len(R)} = {k / max(len(R), 1):.1%} (95% CI {lo:.1%}-{hi:.1%})"

    F = [r for r in rows if r["static_feasible"]]
    lines.append(f"D6 headline success (rule 3: {'fingertip segment, amended 2026-12-06' if 'success_seg' in rows[0] and all(r['success'] == r['success_seg'] for r in rows) else 'pad within X = 20'}): "
                 f"all {rate(rows)}; static_feasible {rate(F)}")
    if "success_seg" in rows[0]:
        lines.append(f"  rule 3 fingertip segment (amended): all {rate(rows, 'success_seg')}; static_feasible {rate(F, 'success_seg')}")
        lines.append(f"  rule 3 pad within X = 20 (D19): all {rate(rows, 'success_X20')}; static_feasible {rate(F, 'success_X20')}")
    lines.append(f"held at the end (not dropped, thumb + another tip in contact): all {rate(rows, 'held_end')}")
    for x in (15, 25):
        lines.append(f"  X = {x}: all {rate(rows, f'success_X{x}')}; static_feasible {rate(F, f'success_X{x}')}")
    lines.append(f"  strict (rules 2, 3 on every step, X = 20): all {rate(rows, 'success_strict_X20')}")
    if "success_strict_seg" in rows[0]:
        lines.append(f"  strict (rules 2, 3 on every step, fingertip segment): all {rate(rows, 'success_strict_seg')}")
    ph = Counter(r["failure_phase"] for r in rows)
    lines.append("failure phase: " + ", ".join(f"{k} {v}" for k, v in ph.most_common()))
    H = [r for r in rows if "rule2_frac" in r]
    if H:
        lines.append(f"D6 rules over episodes reaching the hold window ({len(H)}): rule1 lifted {sum(r['rule1_ok'] for r in H)}, "
                     f"rule2 >= 95% {sum(r['rule2_frac'] >= 0.95 for r in H)}, rule3 >= 95% {sum(r['rule3_frac'] >= 0.95 for r in H)}, "
                     f"rule4 {sum(r['rule4_ok'] for r in H)}"
                     + (f", rule3 segment >= 95% {sum(r['rule3seg_frac'] >= 0.95 for r in H)}" if "rule3seg_frac" in H[0] else ""))
    keys = ["r_mean", "r_max", "total_force_max", "total_force_med", "total_force_p95", "hold_slip_mm", "rot_hold_deg", "drift_hold_mm", "hold_wmax",
            "hold_ntips_mean", "longest_rule2_viol", "longest_rule3_viol", "time_to_grasp", "time_to_lift"]
    keys += [f"hold_fmax_{n}" for n in ("thumb", "index", "middle")] + [f"hold_fmean_{n}" for n in ("thumb", "index")]
    keys += [f"hold_nonprec_{c}" for c in ("palm", "thumb_base", "proximal", "tip_outside_X", "tip_dorsal")]
    keys += [f"hold_nonprec_frac_X{x}" for x in (15, 20, 25)]
    lines.append("D10 metrics, median [p10, p90] over episodes that reached the hold window (time in env steps):")
    for k in keys:
        v = np.array([r[k] for r in rows if r.get(k) is not None], dtype=float)
        if len(v):
            lines.append(f"  {k:<26} {np.median(v):8.3f} [{np.percentile(v, 10):8.3f}, {np.percentile(v, 90):8.3f}]  n={len(v)}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--split", default="selection")
    ap.add_argument("--library", default="library_stageA.json")
    ap.add_argument("--script", default="{}")
    ap.add_argument("--stage", default="A0")
    ap.add_argument("--policy")
    ap.add_argument("--vecnorm")
    ap.add_argument("--scale", type=float, default=0.15)
    ap.add_argument("--n", type=int)
    ap.add_argument("--stageb", default=None, help='Stage B PREVIEW, e.g. \'{"drop": true}\' or \'{"push": 1.0}\'')
    ap.add_argument("--lower-speed", type=float, default=0.04, help="D3: 0.04 m/s (definition); 0.02 for the D3 check")
    ap.add_argument("--no-mjb", action="store_true", help="build the scene from XML in every worker (D2 amendment: "
                                                          ".mjb cache is the default)")
    ap.add_argument("--no-script", action="store_true", help="D20: no script (open-pose target + s_j * a)")
    ap.add_argument("--robust", default=None, help='D23 perturbations, e.g. \'{"pose_mm": 4, "yaw_deg": 5}\'')
    ap.add_argument("--rule3", default="segment", choices=["segment", "x20"], help="D6 rule 3: amended (default) or D19")
    ap.add_argument("--reward", default="{}", help="reward weights over D16 (only changes the logged rterm_* sums)")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("ORCA_WORKERS", 6)))
    a = ap.parse_args()
    base, n = {"selection": (100_000, 200), "test": (900_000, 500)}[a.split]
    seeds = [base + i for i in range(a.n or n)]
    args = dict(library=a.library, split=a.split, stage=a.stage, script=json.loads(a.script), policy=a.policy,
                vecnorm=a.vecnorm, scale=a.scale, lower_speed=a.lower_speed,
                stageb=json.loads(a.stageb) if a.stageb else None, no_script=a.no_script,
                reward=json.loads(a.reward) or None, rule3=a.rule3, robust=json.loads(a.robust) if a.robust else None)
    if not a.no_mjb:
        from scene_cache import ensure_mjb
        args["mjb"] = str(ensure_mjb())
    with Pool(a.workers, initializer=_init, initargs=(args,)) as pool:
        rows = pool.map(run_episode, seeds, chunksize=2)
    OUT.mkdir(exist_ok=True)
    keys = sorted({k for r in rows for k in r})
    with open(OUT / f"stageA_eval_{a.tag}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    hdr = (f"Stage A eval '{a.tag}': split {a.split} ({len(seeds)} seeds from {base}), stage {a.stage}, library {a.library}, "
           f"lowering {a.lower_speed * 100:g} cm/s, stage B preview {a.stageb}, script {json.dumps(a.script and json.loads(a.script))}, policy {a.policy or 'none (scripted only)'}, no_script {a.no_script}, reward {a.reward}, robust {a.robust}, scene {Path(args['mjb']).name if args.get('mjb') else 'XML'}")
    txt = summarize(rows, hdr)
    (OUT / f"stageA_eval_{a.tag}.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()

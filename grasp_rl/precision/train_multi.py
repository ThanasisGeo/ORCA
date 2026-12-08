"""Train Residual PPO with automated Object Curriculum (M0 -> M1 -> M2 -> M3).

    python precision/train_multi.py multi_curr_s0 --steps 6000000 --workers 8
    python precision/train_multi.py smoke_multi   --steps 100000  --workers 4 --eval-freq 50000 --eval-n 24

Outputs in runs_multi/<name>/: config.json, log.json, model_<steps>.zip, obsrms_<steps>.npz, best_model.zip
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from placement import wilson  # noqa: E402
from stage_a_multi import CURRICULUM_STAGES, StageAMultiEnv  # noqa: E402

RUNS = Path(__file__).resolve().parents[1] / "runs_multi"
_HERE = str(Path(__file__).resolve().parent)


def save_rms(path: Path, vn) -> None:
    np.savez(
        path,
        mean=vn.obs_rms.mean,
        var=vn.obs_rms.var,
        clip=np.array(vn.clip_obs, dtype=np.float64),
        eps=np.array(vn.epsilon, dtype=np.float64),
    )


def make_env_fn(split: str, stage: str, scale: float, mjb: str, delay: float = 0.0):
    def _f():
        if delay > 0:
            time.sleep(delay)
        import sys as _s
        _s.path.insert(0, str(Path(__file__).resolve().parent) if "__file__" in globals() else _HERE)
        from stage_a_multi import StageAMultiEnv
        return StageAMultiEnv(split=split, stage=stage, residual_scale=scale, use_mjb=mjb)
    return _f


def eval_stage(model, vn, env: StageAMultiEnv, stage: str, n_episodes: int) -> dict:
    env.set_stage(stage)
    mean, var, clip, eps = vn.obs_rms.mean, vn.obs_rms.var, vn.clip_obs, vn.epsilon
    by_shape: dict[str, list[bool]] = defaultdict(list)
    r_vals = []

    for i in range(n_episodes):
        o, _ = env.reset(seed=100_000 + i)
        done = False
        while not done:
            on = np.clip((o - mean) / np.sqrt(var + eps), -clip, clip)
            a, _ = model.predict(on, deterministic=True)
            o, _, te, tr, info = env.step(a)
            done = te or tr
        m = info["episode_metrics"]
        by_shape[m["shape"]].append(bool(m["success"]))
        if "r_mean" in m:
            r_vals.append(m["r_mean"])

    all_ok = [ok for vals in by_shape.values() for ok in vals]
    new_names = CURRICULUM_STAGES[stage]["new"]
    new_ok = [ok for name in new_names for ok in by_shape.get(name, [])]
    per_shape = {k: round(float(np.mean(v)), 4) for k, v in sorted(by_shape.items())}
    lo, hi = wilson(sum(all_ok), len(all_ok))

    return dict(
        stage=stage,
        n=len(all_ok),
        success=float(np.mean(all_ok)) if all_ok else 0.0,
        ci=[round(lo, 4), round(hi, 4)],
        new_success=float(np.mean(new_ok)) if new_ok else 0.0,
        r_med=float(np.median(r_vals)) if r_vals else float("nan"),
        per_shape=per_shape,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name", help="run folder name under runs_multi/")
    ap.add_argument("--steps", type=int, default=6_000_000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--scale", type=float, default=0.25, help="residual scale in rad")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--torch-threads", type=int, default=2)
    ap.add_argument("--curriculum", default="M0,M1,M2,M3", help="comma-separated stages")
    ap.add_argument("--eval-freq", type=int, default=500_000, help="eval & curriculum check interval")
    ap.add_argument("--eval-n", type=int, default=80, help="selection episodes per eval")
    ap.add_argument("--advance", type=float, default=0.80, help="overall success gate to advance stage")
    ap.add_argument("--advance-new", type=float, default=0.75, help="new-shapes success gate to advance stage")
    ap.add_argument("--max-stage-steps", type=int, default=2_000_000,
                    help="force advance after this many steps in a non-final stage (time safety)")
    a = ap.parse_args()

    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecMonitor, VecNormalize
    from light_vec import LightSubprocVecEnv
    from scene_cache import ensure_mjb, key_of

    torch.set_num_threads(a.torch_threads)
    stages = [s.strip() for s in a.curriculum.split(",")]
    for s in stages:
        assert s in CURRICULUM_STAGES, f"invalid stage {s}"

    mjb = str(ensure_mjb())
    run = RUNS / a.name
    run.mkdir(parents=True, exist_ok=True)
    cfg = dict(vars(a), stages=stages, mjb=mjb, mjb_key=key_of(mjb))
    (run / "config.json").write_text(json.dumps(cfg, indent=2))

    # Build lightweight parallel workers
    venv = LightSubprocVecEnv(
        [make_env_fn("train", stages[0], a.scale, mjb, delay=0.5 * i) for i in range(a.workers)],
        start_method="forkserver",
    )
    venv.seed(1000 * a.seed)
    venv = VecMonitor(venv)
    vn = VecNormalize(venv, norm_obs=True, norm_reward=True, gamma=0.99, clip_obs=10.0)

    model = PPO(
        "MlpPolicy",
        vn,
        seed=a.seed,
        verbose=0,
        device="cpu",
        n_steps=400,
        batch_size=min(2400, 400 * a.workers),
        n_epochs=5,
        learning_rate=a.lr,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        policy_kwargs=dict(net_arch=[256, 256], log_std_init=-1.5),
    )
    # Zero-init action mean layer -> step 0 equals the adaptive scripted baseline
    with torch.no_grad():
        model.policy.action_net.weight.zero_()
        model.policy.action_net.bias.zero_()

    eval_env = StageAMultiEnv(split="selection", stage=stages[0], residual_scale=a.scale, use_mjb=mjb)
    log: dict = dict(config=cfg, evals=[], transitions=[])
    stage_idx = 0
    steps_in_stage = 0
    best_final = -1.0
    t_start = time.time()

    def record_eval(step_now: int) -> dict:
        nonlocal stage_idx, steps_in_stage, best_final
        cur_stage = stages[stage_idx]
        res = eval_stage(model, vn, eval_env, cur_stage, a.eval_n)
        res["steps"] = step_now
        res["wall_min"] = round((time.time() - t_start) / 60.0, 2)
        log["evals"].append(res)

        per_str = " ".join(f"{k}:{v:.0%}" for k, v in res["per_shape"].items())
        print(
            f"[step {step_now:>9,} | {cur_stage} | {res['wall_min']:5.1f}m] "
            f"all={res['success']:.1%} new={res['new_success']:.1%} r={res['r_med']:.2f} | {per_str}",
            flush=True,
        )

        # Save checkpoint
        if step_now > 0:
            model.save(str(run / f"model_{step_now}"))
            save_rms(run / f"obsrms_{step_now}.npz", vn)
            if stage_idx == len(stages) - 1 and res["success"] >= best_final:
                best_final = res["success"]
                model.save(str(run / "best_model"))
                save_rms(run / "best_obsrms.npz", vn)

        # Object Curriculum advancement check
        if stage_idx < len(stages) - 1:
            gate_passed = (res["success"] >= a.advance) and (res["new_success"] >= a.advance_new)
            timeout_hit = steps_in_stage >= a.max_stage_steps
            if gate_passed or timeout_hit:
                old_s = stages[stage_idx]
                stage_idx += 1
                new_s = stages[stage_idx]
                steps_in_stage = 0
                reason = "gate" if gate_passed else "max_stage_steps"
                venv.env_method("set_stage", new_s)
                eval_env.set_stage(new_s)
                tr_rec = dict(step=step_now, from_stage=old_s, to_stage=new_s, reason=reason,
                              overall=res["success"], new_shapes=res["new_success"])
                log["transitions"].append(tr_rec)
                print(f"  >>> CURRICULUM ADVANCE: {old_s} -> {new_s} ({reason})", flush=True)

        (run / "log.json").write_text(json.dumps(log, indent=2))
        return res

    # Step-0 evaluation (= adaptive scripted baseline)
    print(f"Starting run '{a.name}': stages={stages}, steps={a.steps:,}, workers={a.workers}, scale={a.scale}", flush=True)
    record_eval(0)

    try:
        while model.num_timesteps < a.steps:
            chunk = min(a.eval_freq, a.steps - model.num_timesteps)
            model.learn(total_timesteps=chunk, reset_num_timesteps=False, progress_bar=False)
            steps_in_stage += chunk
            record_eval(int(model.num_timesteps))
    except KeyboardInterrupt:
        print("\nInterrupted by user — saving current checkpoint...", flush=True)

    model.save(str(run / "final_model"))
    save_rms(run / "final_obsrms.npz", vn)
    (run / "log.json").write_text(json.dumps(log, indent=2))
    print(f"\nDone in {(time.time() - t_start) / 60.0:.1f} min. Saved to {run}", flush=True)
    venv.close()


if __name__ == "__main__":
    main()
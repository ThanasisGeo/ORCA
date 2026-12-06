"""Phase 3 PILOT: residual PPO on Stage A (DECISIONS.md D16, PROPOSED-PILOT). Exploratory, not a reported result.

    python precision/train_a.py <run_name> [--steps 20000000] [--scale 0.15] [--lr 3e-4] [--workers 12]
                                [--baseline 0.55] [--throughput]

- 16-d residual (+-scale rad) on the scripted pinch; the policy's mean output layer starts at zero, so at step 0
  the deterministic policy is exactly the script.
- Every 1M steps: deterministic evaluation on 100 selection seeds (100000..100099) in the main process.
  At the end: all 200 selection seeds. Test seeds are never used here.
- Stopping rules (overnight plan, STEP 3):
    step 0: success must be within the scripted baseline's CI, else stop ("FALLBACK 3A")
    at 5M: success more than 10 pp below the scripted baseline -> stop ("FALLBACK 3B")
    after 8M: no improvement of the best over 3 consecutive evaluations -> stop (plateau)
    3 evaluations in a row >= 90% -> stop (done)
Stage A FINAL runs (D19, 2026-12-06): --fixed --curriculum A0,A1,A2 --eval-stage A2 --seed <s>
    no stopping rules except the step-0 check; the curriculum stage advances by one when the 100-seed
    evaluation (on --eval-stage seeds) reaches --advance (0.80), checked at every evaluation including step 0.
    No in-process final evaluation: checkpoints are chosen afterwards on 200 selection seeds (eval_a.py).
Outputs in runs_a/<run_name>/: log.json, eval_<steps>.json, model_<steps>.zip, obsrms_<steps>.npz, final files.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from placement import wilson  # noqa: E402
from vecnorm_io import save_obs_rms  # noqa: E402

RUNS = Path(__file__).resolve().parents[1] / "runs_a"
_HERE = str(Path(__file__).resolve().parent)


def _cpus(spec):
    out = set()
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        out |= set(range(int(lo), int(hi or lo) + 1))
    return out


def make(split="train", stage="A0", scale=0.15, library="library_stageA.json", script=None, delay=0.0, mjb=False,
         pin=None, no_script=False, reward=None, rule3="segment"):
    def _f():
        if pin:
            import os as _o
            _o.sched_setaffinity(0, _cpus(pin))
        time.sleep(delay)          # stagger start-up: each worker peaks at 2.15 GB while building the model (XML)
        import sys as _s
        _s.path.insert(0, str(Path(__file__).resolve().parent) if "__file__" in globals() else _HERE)
        from stage_a import StageAEnv
        return StageAEnv(library=library, split=split, stage=stage, residual_scale=scale, script=script, use_mjb=mjb,
                         no_script=no_script, reward=reward, rule3=rule3)
    return _f


def evaluate(model, vn, env, seeds):
    mean, var, clip, eps = vn.obs_rms.mean, vn.obs_rms.var, vn.clip_obs, vn.epsilon
    rows = []
    for s in seeds:
        o, _ = env.reset(seed=s)
        done = False
        while not done:
            a, _ = model.predict(np.clip((o - mean) / np.sqrt(var + eps), -clip, clip), deterministic=True)
            o, r, te, tr, info = env.step(a)
            done = te or tr
        rows.append(info["episode_metrics"])
    k = sum(r["success"] for r in rows)
    lo, hi = wilson(k, len(rows))
    F = [r for r in rows if r["static_feasible"]]
    from collections import Counter
    return dict(success=k / len(rows), k=k, n=len(rows), ci=[lo, hi],
                success_feasible=sum(r["success"] for r in F) / max(len(F), 1), n_feasible=len(F),
                phases=dict(Counter(r["failure_phase"] for r in rows)),
                r_mean=float(np.median([r["r_mean"] for r in rows if "r_mean" in r] or [np.nan])),
                nonprec=float(np.mean([r.get("hold_nonprec_frac_X20", 1.0) for r in rows])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--steps", type=int, default=20_000_000)
    ap.add_argument("--scale", type=float, default=0.15)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=10)   # 12 x 1.4 GB + main > 20 GB (measured)
    ap.add_argument("--stage", default="A0")
    ap.add_argument("--baseline", type=float, required=True, help="scripted selection success (fraction)")
    ap.add_argument("--baseline-ci", type=float, nargs=2, required=True)
    ap.add_argument("--script", default="{}")
    ap.add_argument("--seed", type=int, default=0, help="training seed (PPO init, env RNG)")
    ap.add_argument("--fixed", action="store_true", help="fixed budget: only the step-0 check stops the run")
    ap.add_argument("--curriculum", help="comma-separated stages, e.g. A0,A1,A2 (starts at the first)")
    ap.add_argument("--advance", type=float, default=0.80, help="advance the curriculum at this eval success")
    ap.add_argument("--eval-stage", help="object range of the evaluation seeds (default: --stage)")
    # D2 amendment (DECIDED 2026-12-06): light workers + the .mjb scene cache are the default; flags switch them off
    ap.add_argument("--no-light-workers", action="store_true", help="SB3's SubprocVecEnv worker (imports torch)")
    ap.add_argument("--no-mjb", action="store_true", help="build the scene from XML in every process")
    ap.add_argument("--start-method", default="forkserver")
    ap.add_argument("--torch-threads", type=int, default=2, help="torch threads in the main process")
    ap.add_argument("--pin-main", help="CPU list for the trainer process, e.g. 0-1 (speed test only)")
    ap.add_argument("--pin-workers", help="CPU list for the env workers, e.g. 2-11 (speed test only)")
    ap.add_argument("--profile", action="store_true", help="with --bench: time breakdown (needs light workers)")
    ap.add_argument("--bench", type=float, default=0, help="throughput bench: train for this many seconds, no evals")
    ap.add_argument("--trace", type=int, default=0, help="determinism trace: train this many steps, no evals, "
                                                          "write per-update losses, returns and VecNormalize stats")
    ap.add_argument("--stagger", type=float, default=6.0, help="seconds between worker starts")
    ap.add_argument("--rule3", default="segment", choices=["segment", "x20"],
                    help="D6 rule 3: amended fingertip-segment rule (default) or x20 (reproduces D19 exactly)")
    ap.add_argument("--no-script", action="store_true", help="D20: no script, open-pose target + s_j * a; no step-0 check")
    ap.add_argument("--reward", default="{}", help='reward weights over D16, e.g. \'{"force_band": 0.0}\' (D22) or '
                                                   '\'{"band_lo": -0.5, "band_hi": -0.02}\' (D21)')
    ap.add_argument("--init", help="continue from this model .zip (with its obsrms .npz next to it)")
    ap.add_argument("--throughput", action="store_true", help="only measure PPO steps/s for ~2 min")
    a = ap.parse_args()

    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize

    if a.pin_main:
        os.sched_setaffinity(0, _cpus(a.pin_main))
    torch.set_num_threads(a.torch_threads)
    script = json.loads(a.script)
    reward = json.loads(a.reward) or None
    stages = a.curriculum.split(",") if a.curriculum else [a.stage]
    a.stage = stages[0]
    eval_stage = a.eval_stage or a.stage
    run = RUNS / a.name
    run.mkdir(parents=True, exist_ok=True)
    cfg = dict(vars(a), ppo=dict(n_steps=400, batch_size=2400, n_epochs=5, gamma=0.99, gae_lambda=0.95,
                                 clip_range=0.2, ent_coef=0.0, learning_rate=a.lr,
                                 policy_kwargs=dict(net_arch=[256, 256], log_std_init=-1.0)))

    if a.no_light_workers:
        VecCls = SubprocVecEnv
    else:
        from light_vec import LightSubprocVecEnv as VecCls
    mjb = False
    if not a.no_mjb:
        from scene_cache import ensure_mjb, key_of
        mjb = str(ensure_mjb())
    cfg.update(light_workers=not a.no_light_workers, mjb=mjb or None, mjb_key=key_of(mjb) if mjb else None,
               torch_threads=a.torch_threads, start_method=a.start_method)
    (run / "config.json").write_text(json.dumps(cfg, indent=1))
    if a.profile:
        os.environ["ORCA_PROFILE"] = "1"           # inherited by the workers
    venv = VecCls([make("train", a.stage, a.scale, script=script, delay=a.stagger * i, mjb=mjb, pin=a.pin_workers,
                        no_script=a.no_script, reward=reward, rule3=a.rule3)
                   for i in range(a.workers)], start_method=a.start_method)
    prof = None
    if a.profile:
        from stable_baselines3.common.vec_env import VecEnvWrapper

        class ProfVec(VecEnvWrapper):
            def __init__(self, v):
                super().__init__(v)
                self.S, self.B, self.M = [], [], []

            def reset(self):
                return self.venv.reset()

            def step_async(self, actions):
                self.t0 = time.perf_counter()
                self.venv.step_async(actions)

            def step_wait(self):
                out = self.venv.step_wait()
                self.S.append(time.perf_counter() - self.t0)
                busy = [i["_prof"][0] for i in out[3]]
                self.B.append(max(busy))
                self.M.append(sum(busy) / len(busy))
                return out

        venv = prof = ProfVec(venv)
    venv.seed(1000 * a.seed)       # worker i: 1000*seed + i, so the 3 runs never share an env RNG stream (D19)
    venv = VecMonitor(venv)
    vn = VecNormalize(venv, norm_obs=True, norm_reward=True, gamma=0.99, clip_obs=10.0)
    pk = dict(cfg["ppo"]["policy_kwargs"])
    ppo_kw = {k: v for k, v in cfg["ppo"].items() if k != "policy_kwargs"}
    if a.init:
        model = PPO.load(a.init, env=vn, device="cpu", **ppo_kw)
        z = np.load(a.init.replace("model_", "obsrms_").replace(".zip", ".npz"))
        vn.obs_rms.mean, vn.obs_rms.var = z["mean"], z["var"]
    else:
        model = PPO("MlpPolicy", vn, seed=a.seed, verbose=0, device="cpu", policy_kwargs=pk, **ppo_kw)
        with torch.no_grad():                       # mean output layer = 0 -> the script at step 0
            model.policy.action_net.weight.zero_()
            model.policy.action_net.bias.zero_()

    eval_env = make("selection", eval_stage, a.scale, script=script, mjb=mjb, no_script=a.no_script, reward=reward,
                    rule3=a.rule3)()
    log = dict(evals=[], stop=None, baseline=a.baseline, baseline_ci=a.baseline_ci, eval_stage=eval_stage,
               curriculum=stages, stage_changes=[])
    cur = dict(i=0)

    if a.trace:
        import hashlib

        def h(x):
            return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()[:16]

        rows = []

        class Trace(BaseCallback):
            def _rec(self, tag):
                ep = [e["r"] for e in list(self.model.ep_info_buffer)]
                rows.append(dict(tag=tag, steps=int(self.num_timesteps),
                                 train={k: float(v) for k, v in self.model.logger.name_to_value.items()
                                        if k.startswith("train/")},
                                 ep_ret_mean=float(np.mean(ep)) if ep else None, n_ep=len(ep),
                                 buf_reward_sum=float(self.model.rollout_buffer.rewards.sum()),
                                 obs_mean=h(vn.obs_rms.mean), obs_var=h(vn.obs_rms.var), obs_count=float(vn.obs_rms.count),
                                 ret_mean=float(vn.ret_rms.mean), ret_var=float(vn.ret_rms.var)))

            def _on_rollout_end(self):
                self._rec("rollout_end")

            def _on_rollout_start(self):
                if self.num_timesteps:
                    self._rec("after_update")

            def _on_step(self):
                return True

        cb = Trace()
        t0 = time.time()
        model.learn(total_timesteps=a.trace, callback=cb, reset_num_timesteps=True)
        cb._rec("end")
        params = h(np.concatenate([p.detach().numpy().ravel() for p in model.policy.parameters()]))
        out = dict(rows=rows, final_params=params, wall=time.time() - t0, steps=int(model.num_timesteps), config=cfg)
        (run / "trace.json").write_text(json.dumps(out, indent=1))
        print(json.dumps(dict(trace_rows=len(rows), final_params=params, wall=out["wall"])), flush=True)
        venv.close()
        return

    if a.bench:
        rollout = 400 * a.workers
        t_start = time.time()
        model.learn(total_timesteps=rollout * 2, reset_num_timesteps=False)       # warm-up
        rollout_t, train_t = [0.0], [0.0]

        class Times(BaseCallback):
            def _on_rollout_start(self):
                self.tr = time.perf_counter()
                if hasattr(self, "te"):
                    train_t[0] += self.tr - self.te

            def _on_rollout_end(self):
                self.te = time.perf_counter()
                rollout_t[0] += self.te - self.tr

            def _on_step(self):
                return True
        tcb = Times()
        if prof is not None:
            prof.S, prof.B, prof.M = [], [], []
        t0, s0 = time.time(), model.num_timesteps
        marks = []
        while time.time() - t0 < a.bench:
            model.learn(total_timesteps=rollout * 5, reset_num_timesteps=False, callback=tcb)
            if hasattr(tcb, "te"):
                train_t[0] += time.perf_counter() - tcb.te      # the last update of this learn() call
                del tcb.te
            marks.append((time.time(), model.num_timesteps))
            print(json.dumps(dict(t=time.strftime("%H:%M:%S"), steps=model.num_timesteps - s0,
                                  sps=(model.num_timesteps - s0) / (time.time() - t0))), flush=True)
        if prof is not None:
            res_p = dict(prof_steps=len(prof.S), step_wall=sum(prof.S), sim_mean=sum(prof.M), sim_max=sum(prof.B),
                         rollout_wall=rollout_t[0], train_wall=train_t[0])
            print("PROFILE " + json.dumps(res_p), flush=True)
        res = dict(workers=a.workers, torch_threads=a.torch_threads, bench_s=time.time() - t0,
                   steps=model.num_timesteps - s0, sps=(model.num_timesteps - s0) / (time.time() - t0),
                   t_start=t_start, t0=t0, t_end=time.time(), marks=marks)
        (run / "bench.json").write_text(json.dumps(res, indent=1))
        print("BENCH " + json.dumps({k: v for k, v in res.items() if k != "marks"}), flush=True)
        venv.close()
        return

    if a.throughput:
        t0 = time.time()
        model.learn(total_timesteps=24_000, reset_num_timesteps=False)
        t1 = time.time()
        model.learn(total_timesteps=96_000, reset_num_timesteps=False)
        sps = 96_000 / (time.time() - t1)
        print(json.dumps(dict(ppo_steps_per_s=sps, warmup_s=t1 - t0, workers=a.workers)))
        (run / "throughput.json").write_text(json.dumps(dict(ppo_steps_per_s=sps, workers=a.workers)))
        venv.close()
        return

    def do_eval(steps, seeds):
        t = time.time()
        ev = evaluate(model, vn, eval_env, seeds)
        ev.update(steps=steps, eval_s=time.time() - t, wall=time.strftime("%H:%M:%S"), train_stage=stages[cur["i"]])
        if a.curriculum and ev["success"] >= a.advance and cur["i"] < len(stages) - 1:
            cur["i"] += 1
            vn.set_attr("stage", stages[cur["i"]])
            log["stage_changes"].append(dict(steps=steps, to=stages[cur["i"]]))
            print(f"  curriculum: {stages[cur['i'] - 1]} -> {stages[cur['i']]} at {steps:,} steps", flush=True)
        log["evals"].append(ev)
        model.save(run / f"model_{steps}.zip")
        save_obs_rms(vn, run / f"obsrms_{steps}.npz")
        (run / "log.json").write_text(json.dumps(log, indent=1))
        print(f"[{ev['wall']}] {steps:>10,} steps: success {ev['k']}/{ev['n']} ({ev['ci'][0]:.0%}-{ev['ci'][1]:.0%}), "
              f"feasible {ev['success_feasible']:.0%}, phases {ev['phases']}, r {ev['r_mean']:.2f}, "
              f"nonprec {ev['nonprec']:.3f} (eval {ev['eval_s']:.0f} s)", flush=True)
        return ev

    sel100 = [100_000 + i for i in range(100)]
    ev0 = do_eval(0, sel100)
    if not a.init and not a.no_script and not (a.baseline_ci[0] - 1e-9 <= ev0["success"] <= a.baseline_ci[1] + 1e-9):
        log["stop"] = "FALLBACK 3A: step-0 policy does not reproduce the scripted baseline"
        (run / "log.json").write_text(json.dumps(log, indent=1))
        print(log["stop"])
        venv.close()
        return

    class Stopper(BaseCallback):
        """Rules on steps counted from the start of this run (a continuation starts at 0 too)."""
        def __init__(self):
            super().__init__()
            self.start = None

        def _on_training_start(self):
            self.start = self.num_timesteps
            self.next = 1_000_000

        def _on_step(self):
            s = self.num_timesteps - self.start
            if s < self.next:
                return True
            self.next += 1_000_000
            ev = do_eval(s, sel100)
            E = log["evals"]
            if a.fixed:
                return True
            if 5_000_000 <= s < 6_000_000 and ev["success"] < a.baseline - 0.10:
                log["stop"] = f"FALLBACK 3B: at {s:,} steps success {ev['success']:.0%} < baseline - 10 pp"
                return False
            if len(E) >= 3 and all(x["success"] >= 0.90 for x in E[-3:]):
                log["stop"] = f"done: 3 evaluations in a row >= 90% (at {s:,})"
                return False
            if s >= 8_000_000 and len(E) >= 4:
                best_before = max(x["success"] for x in E[:-3])
                if all(x["success"] <= best_before for x in E[-3:]):
                    log["stop"] = f"plateau: no improvement over 3 evaluations (at {s:,})"
                    return False
            return True

    t0 = time.time()
    model.learn(total_timesteps=a.steps, callback=Stopper(), reset_num_timesteps=True)
    log["train_s"] = time.time() - t0
    log["stop"] = log["stop"] or f"reached {a.steps:,} steps"
    if a.fixed:
        (run / "log.json").write_text(json.dumps(log, indent=1))
        print("STOP:", log["stop"])
        venv.close()
        return
    # final: best checkpoint (by 100-seed success) on all 200 selection seeds
    best = max(log["evals"], key=lambda x: (x["success"], x["steps"]))
    from stable_baselines3 import PPO as _P
    bm = _P.load(run / f"model_{best['steps']}.zip", device="cpu")
    z = np.load(run / f"obsrms_{best['steps']}.npz")
    vn.obs_rms.mean, vn.obs_rms.var = z["mean"], z["var"]
    model = bm
    fin = evaluate(model, vn, eval_env, [100_000 + i for i in range(200)])
    fin.update(steps=best["steps"])
    log["final_selection200"] = fin
    (run / "log.json").write_text(json.dumps(log, indent=1))
    print("STOP:", log["stop"])
    print(f"final (best checkpoint {best['steps']:,}) on 200 selection seeds: {fin['k']}/200 "
          f"({fin['ci'][0]:.1%}-{fin['ci'][1]:.1%}); phases {fin['phases']}")
    venv.close()


if __name__ == "__main__":
    main()

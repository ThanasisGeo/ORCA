"""R13.4 check (2026-12-06, asked for by Michalis): do the extra 6M failures start with the cube sliding or rotating in
the pinch before the first non-fingertip contact? Tests the R13.3 hypothesis.

    python precision/slide_check.py            # writes out/slide_check.csv and out/slide_check.txt

Episodes: every static_feasible selection seed that fails at 6M in out/stageA_eval_rt_s<s>_6000000.csv (R13.3),
re-simulated (deterministic, identical to R13.3) with the 6M and the 1M checkpoint of the same training seed.
Reference: step 149, the last step before the table starts lowering (the pinch is closed, the cube still rests on
the table). Per step after it, relative to the reference (the hand is fixed, wrist locked):
  cube_mm   translation of the cube centre;  cube_deg  rotation of the cube;
  thumb_mm / index_mm  displacement of the thumb / index pad point in the CUBE frame (= slide of the pinch on the cube).
Events: t_np_any = first step (any time) with a non-fingertip contact; t_np = first step >= 150 with a non-fingertip contact (D6 rule 3 flag, X = 20); t_r2 = first step >= 250
without thumb + another tip in contact (rule 2).
"""

import csv
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
OUT = Path(__file__).resolve().parent / "out"
RUNS = Path(__file__).resolve().parents[1] / "runs_a"
T_REF = 149
_G: dict = {}


def _init(mjb):
    from stage_a import StageAEnv
    import torch
    torch.set_num_threads(1)
    _G["env"] = StageAEnv(split="selection", stage="A2", script={"backoff": 0.15}, use_mjb=mjb)
    _G["pol"] = {}


def _policy(s, st):
    if (s, st) not in _G["pol"]:
        from stable_baselines3 import PPO
        from vecnorm_io import load_obs_rms
        R = RUNS / f"final_A_s{s}"
        _G["pol"][(s, st)] = (PPO.load(str(R / f"model_{st}.zip"), device="cpu"), load_obs_rms(str(R / f"obsrms_{st}.npz")))
    return _G["pol"][(s, st)]


def _rot_deg(q0, q1):
    import mujoco
    qr = np.zeros(4)
    mujoco.mju_mulQuat(qr, q1, np.array([q0[0], -q0[1], -q0[2], -q0[3]]))
    return float(np.degrees(2 * np.arccos(np.clip(abs(qr[0]), 0, 1))))


def run(task):
    from stage_a import pad_world
    s, st, seed = task
    env = _G["env"]
    pol, (mean, var, clip, eps) = _policy(s, st)
    o, _ = env.reset(seed=seed)
    e, d = env.inner, env.d
    ob = e._obj_body
    rows, ref, t_np_any = [], None, None
    done = False
    while not done:
        a, _ = pol.predict(np.clip((o - mean) / np.sqrt(var + eps), -clip, clip), deterministic=True)
        o, r, te, tr, info = env.step(a)
        done = te or tr
        t = env.t - 1
        R = d.xmat[ob].reshape(3, 3)
        x = d.xpos[ob].copy()
        pads = [R.T @ (pad_world(d, env.F[n], env.pad_loc[n])[0] - x) for n in ("thumb", "index")]
        rec = env.M["steps"][-1]
        if t_np_any is None and rec["np"][20.0]:
            t_np_any = t
        if t == T_REF:
            ref = (x, d.xquat[ob].copy(), pads)
        if ref is not None and t > T_REF:
            rows.append(dict(t=t, cube_mm=1000 * float(np.linalg.norm(x - ref[0])), cube_deg=_rot_deg(ref[1], d.xquat[ob]),
                             thumb_mm=1000 * float(np.linalg.norm(pads[0] - ref[2][0])),
                             index_mm=1000 * float(np.linalg.norm(pads[1] - ref[2][1])),
                             np=bool(rec["np"][20.0]), rule2=bool(rec["rule2"]), cats="+".join(sorted(rec["cats"])),
                             r=float(rec["tipF"].sum() / (env.mass * 9.81 / env.mu))))
    M = info["episode_metrics"]
    return dict(s=s, st=st, seed=seed, mass=env.mass, mu=env.mu, success=M["success"], rows=rows, t_np_any=t_np_any)


def main():
    from scene_cache import ensure_mjb
    tasks = []
    for s in (0, 1, 2):
        B = list(csv.DictReader(open(OUT / f"stageA_eval_rt_s{s}_6000000.csv")))
        for r in B:
            if r["success"] == "False" and r["static_feasible"] == "1":
                tasks += [(s, 6_000_000, int(r["seed"])), (s, 1_000_000, int(r["seed"]))]
    with Pool(6, initializer=_init, initargs=(str(ensure_mjb()),)) as p:
        res = p.map(run, tasks, chunksize=1)
    by = {(x["s"], x["seed"], x["st"]): x for x in res}
    keys = ("cube_mm", "cube_deg", "thumb_mm", "index_mm")
    out = []
    for s, st, seed in tasks:
        if st != 6_000_000:
            continue
        A, B = by[(s, seed, 6_000_000)], by[(s, seed, 1_000_000)]
        ev = {}
        for tag, X in (("6M", A), ("1M", B)):
            R = X["rows"]
            t_np = next((r["t"] for r in R if r["np"]), None)
            t_r2 = next((r["t"] for r in R if r["t"] >= 250 and not r["rule2"]), None)
            ev[tag] = dict(t_np=t_np, t_r2=t_r2, success=X["success"])
        # event time: first non-fingertip contact at 6M, else first rule-2 loss
        t_ev = ev["6M"]["t_np"] if ev["6M"]["t_np"] is not None else ev["6M"]["t_r2"]
        row = dict(train_seed=s, seed=seed, mass_g=round(1000 * A["mass"]), mu=round(A["mu"], 3),
                   success_6M=A["success"], success_1M=B["success"], t_np_6M=ev["6M"]["t_np"], t_r2_6M=ev["6M"]["t_r2"],
                   t_np_1M=ev["1M"]["t_np"], t_event=t_ev, t_np_any_6M=A["t_np_any"], t_np_any_1M=B["t_np_any"],
                   cats_6M=next((r["cats"] for r in A["rows"] if r["t"] == t_ev), ""))
        for tag, X in (("6M", A), ("1M", B)):
            R = {r["t"]: r for r in X["rows"]}
            for k in keys:
                row[f"{k}_{tag}_at_event"] = R[t_ev - 1][k] if t_ev and t_ev - 1 in R else None   # the step BEFORE it
                row[f"{k}_{tag}_end"] = X["rows"][-1][k]
            row[f"r_{tag}_at_event"] = R[t_ev - 1]["r"] if t_ev and t_ev - 1 in R else None
            # first step at which the pinch has slid >= 1 mm or the cube has turned >= 5 deg
            row[f"t_slide1mm_{tag}"] = next((r["t"] for r in X["rows"] if max(r["thumb_mm"], r["index_mm"]) >= 1.0), None)
            row[f"t_rot5_{tag}"] = next((r["t"] for r in X["rows"] if r["cube_deg"] >= 5.0), None)
        out.append(row)
    with open(OUT / "slide_check.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"{len(out)} episodes written to out/slide_check.csv")


if __name__ == "__main__":
    main()

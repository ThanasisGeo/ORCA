"""Option (b) prep (D7a check 5): one-finger lift on the palm-up cache. PROVISIONAL, as R12.

    python precision/palmup_lift.py

Poses: the R12 cache poses kept at every mass and mu (palmup_cache_provisional.csv). Same scene, re-seat and grid
as R12 (palm-up, locked wrist, pad mesh, D12; mass {20, 50, 100, 150} g x mu {0.5, 0.8, 1.2}).
Per pose, grid point and lifted finger (thumb, index or middle):
  1. settle 1 s exactly as R12 (three fingers at the seated pose + 0.075 rad along J^T n);
  2. lift: the chosen finger's target moves linearly over 0.2 s to the seated pose - 0.3 rad along J^T n
     (inf-norm; away from the cube); the other two keep their targets;
  3. hold 1 s.
Two-finger hold kept if: not dropped (cube within 20 mm of its position at the lift), fingertip-only contact over
the last 0.9 s (every object contact >= 0.05 N is a D4/D4a tip contact, X = 20 mm; the lifted finger touching
counts as not lifted), both remaining tips touching at the end, drift < 5 mm (from the lift start to the end).
Index and middle touch the same cube face (R5), so lifting the thumb leaves no opposing pair: a control.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hand_geometry import PALMAR_LOCAL  # noqa: E402
from palmup_cache import F_MIN, MASSES, MUS, OFFSET, PAD_COS, SIDE, X_MM, make_env, place, seat  # noqa: E402
from placement import wilson  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"
LIFT = 0.30
WORKERS = int(os.environ.get("ORCA_WORKERS", 5))
FINGERS = ("thumb", "index", "middle")
_G: dict = {}


def classify(e, F, tips):
    """Precision tip names touching (>= F_MIN, D4/D4a) and whether any other contact >= F_MIN exists."""
    m, d = e.model, e.data
    f6 = np.zeros(6)
    touching, nonprec = set(), False
    for i in range(d.ncon):
        con = d.contact[i]
        if e._obj_geom not in (con.geom1, con.geom2):
            continue
        other = con.geom2 if con.geom1 == e._obj_geom else con.geom1
        mujoco.mj_contactForce(m, d, i, f6)
        if f6[0] < F_MIN:
            continue
        if other not in tips:
            nonprec = True
            continue
        f = F[tips[other]]
        Rt = d.xmat[f.tip_body].reshape(3, 3)
        zl = (Rt.T @ (con.pos - d.xpos[f.tip_body]))[2]
        nf = con.frame[:3] if con.geom1 == other else -con.frame[:3]
        if zl < f.z_tip - X_MM / 1000 or (Rt @ PALMAR_LOCAL) @ nf < PAD_COS:
            nonprec = True
        else:
            touching.add(tips[other])
    return touching, nonprec


def lift_one(job):
    pi, row, mass, mu, lifted = job
    e, F = _G["e"], _G["F"]
    m, d = e.model, e.data
    q0 = json.loads(row["q3"])
    R = np.array(json.loads(row["quat"])).reshape(3, 3)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, R.flatten())
    c = np.array(json.loads(row["c_world"]))
    curled = row["curled3"] in ("True", "1", "true")
    q, dirs = seat(e, F, q0, c, quat, curled)
    m.body_mass[e._obj_body] = mass
    m.body_inertia[e._obj_body] = mass * SIDE * SIDE / 6.0
    m.geom_friction[e._obj_geom, 0] = mu
    mujoco.mj_setConst(m, d)
    place(e, F, q, c, quat, curled)
    d.ctrl[:] = d.qpos[e._act_qpos]
    lo, hi = m.actuator_ctrlrange[F[lifted].actuators].T
    for n in q:
        d.ctrl[F[n].actuators] = np.clip(q[n] + OFFSET * dirs[n], *m.actuator_ctrlrange[F[n].actuators].T)
    tips = {F[n].tip_geom: n for n in q}
    start = d.ctrl[F[lifted].actuators].copy()
    end = np.clip(q[lifted] - LIFT * dirs[lifted], lo, hi)
    out = dict(pose=pi, mass=mass, mu=mu, lifted=lifted)
    for k in range(500):                                   # 1 s settle (R12)
        mujoco.mj_step(m, d)
    if not np.isfinite(d.qpos).all():
        return dict(out, keep=False, unstable=True, pre_ok=False, dropped=True, nonprec=False, tips_end=0, drift_mm=np.nan)
    touch0, _ = classify(e, F, tips)
    out["pre_ok"] = len(touch0) == 3
    p0 = d.xpos[e._obj_body].copy()
    nonprec, unstable = False, False
    for k in range(600):                                   # 0.2 s lift + 1 s hold
        if k < 100:
            d.ctrl[F[lifted].actuators] = start + (end - start) * (k + 1) / 100
        mujoco.mj_step(m, d)
        if not np.isfinite(d.qpos).all():
            unstable = True
            break
        if k >= 150:                                       # last 0.9 s of the hold
            touching, npc = classify(e, F, tips)
            if npc or lifted in touching:
                nonprec = True
    drift = 1000 * float(np.linalg.norm(d.xpos[e._obj_body] - p0)) if not unstable else np.nan
    dropped = unstable or drift > 20.0
    touching, _ = classify(e, F, tips) if not unstable else (set(), True)
    rest = set(FINGERS) - {lifted}
    keep = bool(not dropped and not nonprec and rest <= touching and drift < 5.0)
    return dict(out, keep=keep, unstable=unstable, dropped=bool(dropped), nonprec=nonprec,
                tips_end=len(touching & rest), drift_mm=drift)


def _init():
    _G["e"], _G["F"] = make_env()


def main():
    rows = [r for r in csv.DictReader(open(OUT / "stagec_reach.csv")) if r["three"] == "1"]
    cache = {}
    for r in csv.DictReader(open(OUT / "palmup_cache_provisional.csv")):
        cache.setdefault(int(r["pose"]), []).append(r["keep"] == "True")
    poses = sorted(p for p, v in cache.items() if all(v))
    jobs = [(p, rows[p], ms, mu, f) for p in poses for ms in MASSES for mu in MUS for f in FINGERS]
    t0 = time.time()
    with Pool(WORKERS, initializer=_init) as pool:
        res = pool.map(lift_one, jobs, chunksize=6)
    wall = time.time() - t0
    with open(OUT / "palmup_lift_provisional.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(res[0]))
        w.writeheader()
        w.writerows(res)
    L = [f"PROVISIONAL one-finger lift on the palm-up cache (D7a check 5, option (b)). {len(poses)} cache poses x "
         f"{len(MASSES)} masses x {len(MUS)} mu x 3 lifted fingers = {len(res)} sims; {wall:.0f} s, {WORKERS} workers. "
         f"Unstable: {sum(r['unstable'] for r in res)}; three tips touching before the lift: "
         f"{sum(r['pre_ok'] for r in res)}/{len(res)}.",
         "keep = two-finger hold after lifting: not dropped, fingertip-only over the last 0.9 s, both remaining tips "
         "touching at the end, drift < 5 mm.", ""]
    for f in FINGERS:
        L.append(f"lifted {f} (remaining: {' + '.join(x for x in FINGERS if x != f)}):")
        L.append(f"  {'mass g':>6} {'mu':>4} {'kept':>9} {'95% CI':>13} {'dropped':>8} {'nonprec':>8} {'drift med':>9}")
        for ms in MASSES:
            for mu in MUS:
                R = [r for r in res if r["lifted"] == f and r["mass"] == ms and r["mu"] == mu]
                k = sum(r["keep"] for r in R)
                lo, hi = wilson(k, len(R))
                L.append(f"  {ms * 1000:6.0f} {mu:4.1f} {k:4d}/{len(R):<4d} {100 * lo:5.1f}-{100 * hi:5.1f}% "
                         f"{sum(r['dropped'] for r in R):8d} {sum(r['nonprec'] for r in R):8d} "
                         f"{np.nanmedian([r['drift_mm'] for r in R]):9.2f}")
        per = {}
        for r in res:
            if r["lifted"] == f:
                per.setdefault(r["pose"], []).append(r["keep"])
        L.append(f"  poses whose two-finger hold survives at every mass/mu: {sum(all(v) for v in per.values())}/{len(poses)}; "
                 f"at >= 1: {sum(any(v) for v in per.values())}/{len(poses)}")
    both = {}
    for r in res:
        if r["lifted"] in ("index", "middle"):
            both.setdefault(r["pose"], []).append(r["keep"])
    L.append(f"poses where BOTH the index lift and the middle lift survive at every mass/mu (a full gait cycle could "
             f"alternate them): {sum(all(v) for v in both.values())}/{len(poses)}")
    txt = "\n".join(L)
    print(txt)
    (OUT / "palmup_lift_provisional.txt").write_text(txt + "\n")


if __name__ == "__main__":
    main()

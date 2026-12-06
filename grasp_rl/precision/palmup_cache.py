"""Phase 4 PREP (overnight step 4c; D14, approved as PREP 2026-12-06): palm-up grasp cache. PROVISIONAL output.

    python precision/palmup_cache.py [n_poses]

Input: the valid palm-up three-finger poses (thumb + index + middle) from R5 (out/stagec_reach.csv, three == 1;
cube side 36 mm). Scene: locked wrist, pad mesh, D12 contact settings; palm-up mount as in stagec.py (R3:
equal to upstream's palm-up mount, mirrored for the left hand); table moved away.

Per pose:
  1. Re-seat: R5 poses were found on the core tip hull. Each finger is backed off along -J^T n (n = from its
     pad point to the cube centre; inf-norm) until its pad-mesh tip no longer penetrates the cube (as R6.3).
  2. Settle 1 s with fixed joint targets: the re-seated pose plus 0.075 rad along J^T n for thumb, index and
     middle (the D17 closing offset); every other joint holds its position.
Kept if: not dropped (cube within 20 mm of its start), contact fingertip-only over the last 0.9 s (every
object contact >= 0.05 N is a D4/D4a tip contact, X = 20 mm), all three tips touching at the end, and drift
(cube displacement over the 1 s, palm frame = world, the hand is fixed) < 5 mm.
Grid per pose: mass {20, 50, 100, 150} g x mu {0.5, 0.8, 1.2}.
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
from hand_geometry import PALMAR_LOCAL, fingers, pad_local, pad_world  # noqa: E402
from placement import wilson  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"
SIDE = 0.036
CAP = 0.3
OFFSET = 0.075
X_MM = 20.0
PAD_COS = np.cos(np.radians(60.0))
F_MIN = 0.05
MASSES = (0.020, 0.050, 0.100, 0.150)
MUS = (0.5, 0.8, 1.2)
CURLED = {"mcp": 1.6, "pip": 1.8}
WORKERS = int(os.environ.get("ORCA_WORKERS", 5))
_G: dict = {}


def make_env():
    from orca_sim import OrcaHandGrasp

    e = OrcaHandGrasp(side="left", motor_force_limit=CAP, wrist="locked", tip_collision="pad")
    m = e.model
    F = fingers(m, "left")
    m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC                # D12
    m.opt.impratio = 10.0
    m.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)
    for f in F.values():
        m.geom_condim[f.tip_geom] = 4
    m.geom_condim[e._obj_geom] = 4
    b = m.body("left_mount").id                                # palm-up mount (stagec.py, R3)
    q = np.zeros(4)
    mujoco.mju_mulQuat(q, np.array([0.0, 1.0, 0.0, 0.0]), m.body_quat[b].copy())
    m.body_quat[b] = q
    m.body_pos[b] = [0.0, 0.0, 0.10]
    tb = m.body("table").id
    m.body_pos[tb] = [1.0, 1.0, -1.0]                          # table out of the way (mocap starts here)
    m.geom_size[e._obj_geom] = [SIDE / 2] * 3
    m.geom_rbound[e._obj_geom] = SIDE / 2 * np.sqrt(3)
    m.geom_aabb[e._obj_geom] = [0, 0, 0, SIDE / 2, SIDE / 2, SIDE / 2]
    import ctypes, gc
    gc.collect()
    ctypes.CDLL("libc.so.6").malloc_trim(0)
    return e, F


def place(e, F, q, c, quat, curled):
    m, d = e.model, e.data
    mujoco.mj_resetData(m, d)
    d.qpos[:] = e._open_qpos
    for n in ("index", "middle", "ring", "pinky"):
        d.qpos[F[n].qpos] = 0.0
    if curled:
        for n in ("ring", "pinky"):
            d.qpos[F[n].qpos[1]] = CURLED["mcp"]
            d.qpos[F[n].qpos[2]] = CURLED["pip"]
    for n, qq in q.items():
        d.qpos[F[n].qpos] = qq
    d.qpos[e._obj_qpos:e._obj_qpos + 3] = c
    d.qpos[e._obj_qpos + 3:e._obj_qpos + 7] = quat
    mujoco.mj_forward(m, d)


def seat(e, F, q, c, quat, curled):
    m, d = e.model, e.data
    q = {k: np.array(v) for k, v in q.items()}
    dirs = {}
    jp = np.zeros((3, m.nv))
    place(e, F, q, c, quat, curled)
    for n in q:
        f = F[n]
        p, _ = pad_world(d, f, pad_local(f, 10.0))
        nrm = (c - p) / np.linalg.norm(c - p)
        mujoco.mj_jac(m, d, jp, None, p, f.tip_body)
        v = jp[:, f.dofs].T @ nrm
        dirs[n] = v / (np.abs(v).max() + 1e-12)
    for n in q:
        f = F[n]

        def dist(s):
            qq = dict(q)
            qq[n] = q[n] - s * dirs[n]
            place(e, F, qq, c, quat, curled)
            return mujoco.mj_geomDistance(m, d, f.tip_geom, e._obj_geom, 0.05, None)

        if dist(0.0) < 0:
            lo, hi = 0.0, 0.05
            while dist(hi) < 0 and hi < 1.0:
                hi *= 2
            for _ in range(25):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if dist(mid) < 0 else (lo, mid)
            q[n] = q[n] - hi * dirs[n]
    return q, dirs


def settle(job):
    pi, row, mass, mu = job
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
    for n in q:
        f = F[n]
        d.ctrl[f.actuators] = np.clip(q[n] + OFFSET * dirs[n], *m.actuator_ctrlrange[f.actuators].T)
    tips = {F[n].tip_geom: n for n in q}
    f6 = np.zeros(6)
    p0 = d.xpos[e._obj_body].copy()
    nonprec = 0
    touching = set()
    unstable = False
    for k in range(500):
        mujoco.mj_step(m, d)
        if not np.isfinite(d.qpos).all():
            unstable = True
            break
        if k < 50:
            continue
        touching = set()
        for i in range(d.ncon):
            con = d.contact[i]
            if e._obj_geom not in (con.geom1, con.geom2):
                continue
            other = con.geom2 if con.geom1 == e._obj_geom else con.geom1
            mujoco.mj_contactForce(m, d, i, f6)
            if f6[0] < F_MIN:
                continue
            if other not in tips:
                nonprec += 1
                continue
            f = F[tips[other]]
            Rt = d.xmat[f.tip_body].reshape(3, 3)
            zl = (Rt.T @ (con.pos - d.xpos[f.tip_body]))[2]
            nf = con.frame[:3] if con.geom1 == other else -con.frame[:3]
            if zl < f.z_tip - X_MM / 1000 or (Rt @ PALMAR_LOCAL) @ nf < PAD_COS:
                nonprec += 1
            else:
                touching.add(tips[other])
    drift = 1000 * float(np.linalg.norm(d.xpos[e._obj_body] - p0)) if not unstable else np.nan
    dropped = unstable or drift > 20.0
    keep = bool(not dropped and nonprec == 0 and len(touching) == 3 and drift < 5.0)
    return dict(pose=pi, mass=mass, mu=mu, keep=keep, dropped=bool(dropped), unstable=unstable,
                nonprec_contact_steps=nonprec, tips_end=len(touching), drift_mm=drift)


def _init():
    _G["e"], _G["F"] = make_env()


def main():
    rows = [r for r in csv.DictReader(open(OUT / "stagec_reach.csv")) if r["three"] == "1"]
    n = int(sys.argv[1]) if len(sys.argv) > 1 else len(rows)
    rows = rows[:n]
    jobs = [(i, r, ms, mu) for i, r in enumerate(rows) for ms in MASSES for mu in MUS]
    t0 = time.time()
    with Pool(WORKERS, initializer=_init) as pool:
        res = pool.map(settle, jobs, chunksize=6)
    wall = time.time() - t0
    with open(OUT / "palmup_cache_provisional.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(res[0]))
        w.writeheader()
        w.writerows(res)
    lines = [f"PROVISIONAL palm-up grasp cache (D14 PREP, overnight step 4c; does not scope D7). {len(rows)} R5 three-finger "
             f"poses x {len(MASSES)} masses x {len(MUS)} mu = {len(res)} settles; {wall:.0f} s, {WORKERS} workers.",
             "keep = not dropped, fingertip-only contact (D4/D4a, X = 20) over the last 0.9 s, 3 tips touching at the end, "
             "drift < 5 mm. Unstable (NaN) runs: " + str(sum(r["unstable"] for r in res)),
             f"{'mass g':>6} {'mu':>4} {'kept':>12} {'95% CI':>13} {'dropped':>8} {'nonprec':>8} {'drift med mm':>12}"]
    for ms in MASSES:
        for mu in MUS:
            R = [r for r in res if r["mass"] == ms and r["mu"] == mu]
            k = sum(r["keep"] for r in R)
            lo, hi = wilson(k, len(R))
            lines.append(f"{ms * 1000:6.0f} {mu:4.1f} {k:5d}/{len(R):<5d} {100 * lo:5.1f}-{100 * hi:5.1f}% "
                         f"{sum(r['dropped'] for r in R):8d} {sum(r['nonprec_contact_steps'] > 0 for r in R):8d} "
                         f"{np.nanmedian([r['drift_mm'] for r in R]):12.2f}")
    allk = {}
    for r in res:
        allk.setdefault(r["pose"], []).append(r["keep"])
    lines.append(f"poses kept at every mass/mu: {sum(all(v) for v in allk.values())}/{len(rows)}; "
                 f"at >= 1: {sum(any(v) for v in allk.values())}/{len(rows)}")
    txt = "\n".join(lines)
    print(txt)
    (OUT / "palmup_cache_provisional.txt").write_text(txt + "\n")


if __name__ == "__main__":
    main()

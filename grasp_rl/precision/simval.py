"""Phase 2.1 simulator validation (and the 2.3 mass/inertia check). Test only: the repo's model is unchanged.

    python precision/simval.py masscheck          # 2.3: inertia scaling + mj_setConst, body_invweight0 before/after
    python precision/simval.py geometry           # pad-mesh variant: hull extents, re-seated 34 poses, D4/D4a
    python precision/simval.py hold [n_poses]     # contact-setting grid x multiccd x geometry, dynamic hold of the 34 poses

Settings (DECISIONS.md D13): baseline = pyramidal/condim 3/impratio 1; elliptic x condim {4, 6} x impratio {1, 10}.
condim is set on the 5 tip geoms and on the object geom. The object geom has priority 1, so its condim and its
friction (mu, 0.005, 0.0001) apply to every object contact (tips, other links, table).

Pad-mesh variant: each tip's collision geom uses the whole *-FingerTipAssembly mesh (thumb: T-DP.stl) from
models/v2/left.mjcf. Only the mesh is taken; the tip-body frames and the mesh files' coordinates are the same as
in our scene (identical body poses, byte-identical shared STLs), so the mesh goes at the body origin.

Hold test, per pose (the 34 R2 thumb-index pinches), per setting, per load case:
  squeeze 0.3 s (table in place) -> table lowered 4 cm at 4 cm/s (1 s, D3) -> hold 1 s -> torque about the
  pinch axis 0.5 s. Joint targets: the pose plus 0.15 rad along each finger's J^T n direction (n = contact
  normal into the cube, inf-norm scaled), which saturates the 0.3 N*m cap on the most loaded joint.
  Mass changes scale the inertia and call mj_setConst (D13, 2.3).
Metrics: held, drift and rotation over the hold, tip-cube relative displacement ("slip"), spin about the pinch
axis under torque, contacts per tip-cube pair, steps with a non-precision contact >= 0.05 N, grip ratio r,
and wall time.
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hand_geometry import PALMAR_LOCAL, fingers  # noqa: E402
from placement import CAP, OUT, TABLE_Z, _set_cube, scene_check, wilson  # noqa: E402

SETTINGS = [
    dict(name="baseline", cone=0, condim=3, impratio=1.0),
    dict(name="E4-1", cone=1, condim=4, impratio=1.0),
    dict(name="E4-10", cone=1, condim=4, impratio=10.0),
    dict(name="E6-1", cone=1, condim=6, impratio=1.0),
    dict(name="E6-10", cone=1, condim=6, impratio=10.0),
]
_names = os.environ.get("ORCA_SETTINGS", "all")
if _names != "all":
    SETTINGS = [x for x in SETTINGS if x["name"] in _names.split(",")]
LOADS = [dict(name="nominal", mass=0.050, mu=1.0), dict(name="hard", mass=0.150, mu=0.5)]
SQUEEZE = float(os.environ.get("ORCA_SQUEEZE", 0.15))   # rad, along J^T n (R7.4: 0.15; D17: 0.075)
TORQUE = 0.002          # N*m about the pinch axis
# Run configuration (environment variables, so each RESULTS entry can state it):
#   ORCA_WRIST=actuated|locked  (R6 ran with "actuated"; from R7 on "locked", D15)
#   ORCA_GEOMS=default,pad      geometries in the hold grid
#   ORCA_SETTINGS=all|<names>   contact settings in the hold grid
#   ORCA_LOWER_DEPTH=0.08       table lowering (m) at 4 cm/s. R6 used 0.08 as a test fixture: with the actuated
#                               wrist the hand sagged ~0.35 rad and a 4 cm table caught the cube. D3 is 0.04.
WRIST = os.environ.get("ORCA_WRIST", "actuated")
GEOMS = os.environ.get("ORCA_GEOMS", "default,pad").split(",")
LOWER_DEPTH = float(os.environ.get("ORCA_LOWER_DEPTH", 0.08))
STEPS = dict(squeeze=150, lower=int(round(LOWER_DEPTH / 0.04 * 500)), hold=500, torque=250)   # 2 ms steps
PAD_COS45 = np.cos(np.radians(45.0))
OUT_TAG = os.environ.get("ORCA_TAG", "")   # suffix for output files
F_MIN = 0.05
X_MM = 20.0
PAD_COS = np.cos(np.radians(60.0))
WORKERS = int(os.environ.get("ORCA_WORKERS", 6))   # measured: pad variant 1.9 GB peak / 1.1 GB steady per worker
_G: dict = {}


# ---------------------------------------------------------------- models
def make_env(pad: bool):
    """The grasp env with the scene variant from orca_sim.scene_variants (tip collision core/pad; wrist per WRIST)."""
    from orca_sim import OrcaHandGrasp

    e = OrcaHandGrasp(side="left", motor_force_limit=CAP, wrist=WRIST, tip_collision="pad" if pad else "core")
    e.reset(seed=0)
    import ctypes, gc
    gc.collect()
    ctypes.CDLL("libc.so.6").malloc_trim(0)
    return e


def apply_setting(e, F, s, multiccd: bool):
    m = e.model
    m.opt.cone = s["cone"]
    m.opt.impratio = s["impratio"]
    for f in F.values():
        m.geom_condim[f.tip_geom] = s["condim"]
    m.geom_condim[e._obj_geom] = s["condim"]
    bit = int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)   # MuJoCo 4: multi-CCD is on unless disabled
    if multiccd:
        m.opt.disableflags &= ~bit
    else:
        m.opt.disableflags |= bit


def set_mass(e, mass, mu, side):
    """Scale inertia with mass (solid cube) and recompute the derived constants (D13, 2.3)."""
    m = e.model
    b = e._obj_body
    m.body_mass[b] = mass
    m.body_inertia[b] = mass * side * side / 6.0
    m.geom_friction[e._obj_geom, 0] = mu
    mujoco.mj_setConst(m, e.data)


# ---------------------------------------------------------------- poses
def load_poses():
    rows = [r for r in csv.DictReader(open(OUT / "feasibility_poses.csv")) if r["mode"] == "2f"]
    poses = []
    for r in rows:
        side = float(r["side_mm"]) / 1000
        poses.append(dict(
            q={"thumb": np.array(json.loads(r["q_thumb"])), "index": np.array(json.loads(r["q_index"]))},
            side=side, c=np.array([float(r["cx"]), float(r["cy"]), TABLE_Z + side / 2]),
            yaw=np.radians(float(r["pinch_dir_deg"]))))
    return poses


def place(e, F, q, c, yaw, side):
    m, d = e.model, e.data
    mujoco.mj_resetData(m, d)
    d.qpos[:] = e._open_qpos
    for name in ("index", "middle", "ring", "pinky"):
        d.qpos[F[name].qpos] = 0.0
    for name, qq in q.items():
        d.qpos[F[name].qpos] = qq
    _set_cube(e, c, yaw, side)
    mujoco.mj_forward(m, d)


def squeeze_dirs(e, F, p):
    """Per finger: joint direction J^T n (n = contact normal finger->cube), inf-norm 1; contact points."""
    m, d = e.model, e.data
    place(e, F, p["q"], p["c"], p["yaw"], p["side"])
    out, pts = {}, {}
    for name in p["q"]:
        f = F[name]
        for i in range(d.ncon):
            con = d.contact[i]
            if {con.geom1, con.geom2} == {f.tip_geom, e._obj_geom}:
                n = con.frame[:3] if con.geom1 == f.tip_geom else -con.frame[:3]
                jp = np.zeros((3, m.nv))
                mujoco.mj_jac(m, d, jp, None, con.pos, f.tip_body)
                v = jp[:, f.dofs].T @ n
                out[name] = v / np.abs(v).max()
                pts[name] = con.pos.copy()
                break
    return out, pts


def seat(e, F, p, dirs):
    """Pad variant: back each finger off along -dir until its tip geom no longer penetrates the cube."""
    m, d = e.model, e.data
    q = {k: v.copy() for k, v in p["q"].items()}
    info = {}
    for name in q:
        f = F[name]

        def dist(s):
            qq = dict(q)
            qq[name] = p["q"][name] - s * dirs[name]
            place(e, F, qq, p["c"], p["yaw"], p["side"])
            return mujoco.mj_geomDistance(m, d, f.tip_geom, e._obj_geom, 0.05, None)

        d0 = dist(0.0)
        lo, hi = 0.0, 0.0
        if d0 < 0:
            hi = 0.05
            while dist(hi) < 0 and hi < 1.0:
                hi *= 2
            for _ in range(30):
                mid = (lo + hi) / 2
                if dist(mid) < 0:
                    lo = mid
                else:
                    hi = mid
        q[name] = p["q"][name] - hi * dirs[name]
        info[name] = dict(pen_mm=-1000 * min(d0, 0.0), backoff_rad=hi)
    return q, info


# ---------------------------------------------------------------- hold test
def _rotvec(q1, q0):
    qr = np.zeros(4)
    q0c = np.array([q0[0], -q0[1], -q0[2], -q0[3]])
    mujoco.mju_mulQuat(qr, q1, q0c)
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, qr, 1.0)
    return v


def _palm_rel(e, d):
    """Cube position and rotation in the palm frame, and the palm rotation."""
    pb = e._palm_body
    Rp = d.xmat[pb].reshape(3, 3)
    Rc = d.xmat[e._obj_body].reshape(3, 3)
    return Rp.T @ (d.xpos[e._obj_body] - d.xpos[pb]), Rp.T @ Rc, Rp


def _angle(R1, R0, axis=None):
    """Rotation R1 R0^T as a rotation vector (frame of R0's parent); |.| in deg, or its component on axis."""
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, (R1 @ R0.T).flatten())
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return np.degrees(np.linalg.norm(v) if axis is None else v @ axis)


def hold_test(e, F, Fdef, q, dirs, p, load, squeeze=SQUEEZE):
    m, d = e.model, e.data
    e._palm_body = [b for b in range(m.nbody) if "L-Carpals" in m.body(b).name][0]
    jn = [m.joint(i).name for i in range(m.njnt)]
    e._wrist_q = m.jnt_qposadr[m.joint("left_wrist").id] if "left_wrist" in jn else None
    tips = {F[n].tip_geom: n for n in q}
    side = p["side"]
    set_mass(e, load["mass"], load["mu"], side)
    place(e, F, q, p["c"], p["yaw"], side)
    d.ctrl[:] = d.qpos[e._act_qpos]
    for name in q:
        f = F[name]
        tgt = q[name] + squeeze * dirs[name]
        lo, hi = m.actuator_ctrlrange[f.actuators, 0], m.actuator_ctrlrange[f.actuators, 1]
        d.ctrl[f.actuators] = np.clip(tgt, lo, hi)
    home = e._table_home.copy()
    d.mocap_pos[e._table_mocap] = home
    oq = e._obj_qpos
    force = np.zeros(6)
    rec = dict(npair={n: [] for n in q}, fN={n: [] for n in q}, nonprec=0, nonprec_any=0, idx_ang=[])
    total = sum(STEPS.values())
    t0 = time.perf_counter()
    s_hold0 = STEPS["squeeze"] + STEPS["lower"]
    s_tq0 = s_hold0 + STEPS["hold"]
    axis = None
    for k in range(total):
        if STEPS["squeeze"] <= k < s_hold0:
            d.mocap_pos[e._table_mocap] = home - [0, 0, LOWER_DEPTH * (k - STEPS["squeeze"] + 1) / STEPS["lower"]]
        if k == STEPS["squeeze"]:
            pr_l0, Rr_l0, _ = _palm_rel(e, d)
        if k == s_hold0:
            pr_h0, Rr_h0, _ = _palm_rel(e, d)
            Rc = d.xmat[e._obj_body].reshape(3, 3)
            rel_h0 = {n: Rc.T @ (d.xpos[F[n].tip_body] - d.xpos[e._obj_body]) for n in q}
        if k == s_tq0:
            pr_t0, Rr_t0, Rp = _palm_rel(e, d)
            Rc = d.xmat[e._obj_body].reshape(3, 3)
            rel_t0 = {n: Rc.T @ (d.xpos[F[n].tip_body] - d.xpos[e._obj_body]) for n in q}
            pt = d.xpos[F["index"].tip_body] - d.xpos[F["thumb"].tip_body]
            axis = pt / np.linalg.norm(pt)
            axis_palm = Rp.T @ axis
            d.xfrc_applied[e._obj_body, 3:] = TORQUE * axis
        mujoco.mj_step(m, d)
        if s_hold0 <= k < s_tq0:
            cnt = {n: 0 for n in q}
            fn = {n: 0.0 for n in q}
            bad = False
            cats = set()
            idx_cos = 1.0 + 1e-9      # worst (smallest) cos over index contacts >= F_MIN this step
            for i in range(d.ncon):
                con = d.contact[i]
                if e._obj_geom not in (con.geom1, con.geom2):
                    continue
                other = con.geom2 if con.geom1 == e._obj_geom else con.geom1
                mujoco.mj_contactForce(m, d, i, force)
                if e._is_table_geom[other]:
                    rec["table"] = rec.get("table", 0) + (force[0] >= F_MIN)
                    continue
                if other in tips:
                    n = tips[other]
                    cnt[n] += 1
                    fn[n] += force[0]
                    f = Fdef[n]
                    R = d.xmat[f.tip_body].reshape(3, 3)
                    zl = (R.T @ (con.pos - d.xpos[f.tip_body]))[2]
                    nf = con.frame[:3] if con.geom1 == other else -con.frame[:3]
                    cosang = (R @ PALMAR_LOCAL) @ nf
                    if force[0] >= F_MIN and n == "index":
                        idx_cos = min(idx_cos, cosang)
                    if force[0] >= F_MIN:
                        if zl < f.z_tip - X_MM / 1000:
                            cats.add(f"{n}:outside_X")
                        if cosang < PAD_COS:
                            cats.add(f"{n}:dorsal_60")
                        if cosang < PAD_COS45:
                            cats.add(f"{n}:beyond_45")     # sensitivity only (D4a 45 deg); not counted in nonprec
                        if zl < f.z_tip - X_MM / 1000 or cosang < PAD_COS:
                            bad = True
                elif force[0] >= F_MIN:
                    bad = True
                    cats.add("link:" + re.sub(r"_[0-9a-f]{8}$", "", m.body(m.geom_bodyid[other]).name.removeprefix("left_")))
            for n in q:
                rec["npair"][n].append(cnt[n])
                rec["fN"][n].append(fn[n])
            rec["nonprec"] += bad
            rec["idx_ang"].append(np.degrees(np.arccos(np.clip(idx_cos, -1, 1))) if idx_cos <= 1.0 else np.nan)
            for c in cats:
                rec.setdefault("cats", {})[c] = rec.setdefault("cats", {}).get(c, 0) + 1
    wall = time.perf_counter() - t0
    pr_end, Rr_end, _ = _palm_rel(e, d)
    Rc = d.xmat[e._obj_body].reshape(3, 3)
    rel_end = {n: Rc.T @ (d.xpos[F[n].tip_body] - d.xpos[e._obj_body]) for n in q}
    both = all(v[-1] > 0 for v in rec["npair"].values())
    lift_drift = 1000 * np.linalg.norm(pr_t0 - pr_l0)          # palm frame, from the start of lowering
    held = bool(both and lift_drift < 10.0 and rec.get("table", 0) == 0)
    fsum = np.array(rec["fN"]["thumb"]) + np.array(rec["fN"]["index"])
    return dict(
        held=held,
        dropped_under_torque=bool(held and 1000 * np.linalg.norm(pr_end - pr_t0) > 10.0),
        wrist_end_rad=float(d.qpos[e._wrist_q]) if e._wrist_q is not None else 0.0,
        table_steps=int(rec.get("table", 0)),
        lift_drift_mm=lift_drift,
        lift_rot_deg=_angle(Rr_t0, Rr_l0),
        drift_mm=1000 * np.linalg.norm(pr_t0 - pr_h0),
        rot_hold_deg=_angle(Rr_t0, Rr_h0),
        slip_hold_mm=1000 * max(np.linalg.norm(rel_end_ - rel_h0[n]) for n, rel_end_ in
                                {n: rel_t0[n] for n in q}.items()),
        spin_deg=_angle(Rr_end, Rr_t0, axis_palm),
        slip_torque_mm=1000 * max(np.linalg.norm(rel_end[n] - rel_t0[n]) for n in q),
        pairs_thumb=float(np.mean(rec["npair"]["thumb"])), pairs_index=float(np.mean(rec["npair"]["index"])),
        pairs_max=int(max(max(v) for v in rec["npair"].values())),
        nonprec_frac=rec["nonprec"] / STEPS["hold"],
        viol=json.dumps({k: round(v / STEPS["hold"], 4) for k, v in sorted(rec.get("cats", {}).items())}),
        r_mean=float(fsum.mean() / (load["mass"] * 9.81 / load["mu"])),
        ftip_max=float(fsum.max()),     # thumb + index normal force, max over the hold (N); D6 rule 4 F_max = 10 N
        r_end=float(fsum[-50:].mean() / (load["mass"] * 9.81 / load["mu"])),
        idx_ang_end=float(np.nanmean(rec["idx_ang"][-50:])) if np.isfinite(rec["idx_ang"][-50:]).any() else np.nan,
        idx_ang_max=float(np.nanmax(rec["idx_ang"])) if np.isfinite(rec["idx_ang"]).any() else np.nan,
        idx_dorsal_frac=rec.get("cats", {}).get("index:dorsal_60", 0) / STEPS["hold"],
        f_thumb=float(np.mean(rec["fN"]["thumb"])), f_index=float(np.mean(rec["fN"]["index"])),
        ms_per_sim_s=1000 * wall / (total * m.opt.timestep),
    )


def _init(prep, pad, fdef):
    # One model per worker (~1 GB peak each; both models in one worker peaked at 1.9 GB).
    _G["envs"] = {pad: make_env(pad)}
    _G["F"] = {pad: fingers(_G["envs"][pad].model, "left")}
    _G["Fdef"] = fdef
    _G["prep"] = prep


def _job(job):
    si, mccd, pad, pi, li = job
    e, F = _G["envs"][pad], _G["F"][pad]
    apply_setting(e, F, SETTINGS[si], mccd)
    pr = _G["prep"][pi]
    q = pr["q_pad"] if pad else pr["q"]
    res = hold_test(e, F, _G["Fdef"], q, pr["dirs"], pr["pose"], LOADS[li])
    return dict(setting=SETTINGS[si]["name"], multiccd=int(mccd), geometry="pad" if pad else "default",
                pose=pi, load=LOADS[li]["name"], **res)


def prepare(poses):
    e0, e1 = make_env(False), make_env(True)
    F0, F1 = fingers(e0.model, "left"), fingers(e1.model, "left")
    prep = []
    for p in poses:
        dirs, _ = squeeze_dirs(e0, F0, p)
        q_pad, info = seat(e1, F1, p, dirs)
        prep.append(dict(pose=p, q=p["q"], dirs=dirs, q_pad=q_pad, seat=info))
    return prep, (e0, F0, e1, F1)


# ---------------------------------------------------------------- Coulomb sanity test
COULOMB_POSES = list(range(0, 30, 3))      # 10 of the 34 poses, evenly spread
COULOMB_MASS = 0.100
RAMP_S = 10.0                               # mu goes 1.0 -> 0 linearly over 10 s
SLIP_SPEED = 0.020                          # m/s, palm frame, 20 ms average: gross slip (creep is ~0.2-1.5 mm/s)
WIN = 10                                    # steps (20 ms)


def coulomb_test(e, F, q, dirs, p):
    """Hold the cube (D3 lowering), then lower mu slowly and find where it starts to slide out (gross slip).

    Per step: r = sum of tip normal forces / (m g / mu(t)) (D6), and the Coulomb threshold for the actual contact
    geometry, r_c = 1 - sum_i N_i (n_i . z) / (m g), n_i the contact normal pushing on the cube (normal forces with
    an upward component carry part of the weight). Onset = first step where the cube's palm-frame speed, averaged
    over 20 ms, exceeds 20 mm/s; r and r_c are taken 50 ms before. Coulomb predicts onset at r ~= r_c (earlier if
    friction also resists a torque); onset clearly below r_c means the model holds more than Coulomb allows.
    Creep: mean palm-frame speed while 2.5 <= r <= 3.5 (inside the D6 reward band, far from slip).
    """
    m, d = e.model, e.data
    tips = {F[n].tip_geom: n for n in q}
    set_mass(e, COULOMB_MASS, 1.0, p["side"])
    place(e, F, q, p["c"], p["yaw"], p["side"])
    d.ctrl[:] = d.qpos[e._act_qpos]
    for name in q:
        f = F[name]
        d.ctrl[f.actuators] = np.clip(q[name] + SQUEEZE * dirs[name], *m.actuator_ctrlrange[f.actuators].T)
    home = e._table_home.copy()
    mg = COULOMB_MASS * 9.81
    force = np.zeros(6)
    pre = STEPS["squeeze"] + STEPS["lower"] + 250
    n_ramp = int(RAMP_S / m.opt.timestep)
    hist, pos, creep, other_contact, onset = [], [], [], False, None
    for k in range(pre + n_ramp):
        if STEPS["squeeze"] <= k < STEPS["squeeze"] + STEPS["lower"]:
            d.mocap_pos[e._table_mocap] = home - [0, 0, LOWER_DEPTH * (k - STEPS["squeeze"] + 1) / STEPS["lower"]]
        mu = 1.0 if k < pre else max(1.0 - (k - pre) / n_ramp, 1e-3)
        m.geom_friction[e._obj_geom, 0] = mu
        mujoco.mj_step(m, d)
        if k < pre:
            continue
        sumN, up = 0.0, 0.0
        for i in range(d.ncon):
            con = d.contact[i]
            if e._obj_geom not in (con.geom1, con.geom2):
                continue
            other = con.geom2 if con.geom1 == e._obj_geom else con.geom1
            mujoco.mj_contactForce(m, d, i, force)
            if other in tips:
                n_on_obj = con.frame[:3] if con.geom2 == e._obj_geom else -con.frame[:3]
                sumN += force[0]
                up += force[0] * n_on_obj[2]
            elif force[0] >= F_MIN:
                other_contact = True
        hist.append((mu, sumN * mu / mg, 1.0 - up / mg))
        pos.append(_palm_rel(e, d)[0])
        if len(pos) > WIN:
            v = np.linalg.norm(pos[-1] - pos[-1 - WIN]) / (WIN * m.opt.timestep)
            if 2.5 <= hist[-1][1] <= 3.5:
                creep.append(v)
            if v > SLIP_SPEED:
                onset = hist[max(0, len(hist) - 26)]
                break
    mu_, r_, rc_ = onset if onset else (np.nan, np.nan, np.nan)
    return dict(other_contact=other_contact, mu=mu_, r=r_, rc=rc_,
                creep_mm_s=1000 * float(np.mean(creep)) if creep else np.nan)


def coulomb():
    poses = load_poses()
    sel = [poses[i] for i in COULOMB_POSES]
    pad = "pad" in GEOMS
    prep, (e0, F0, e1, F1) = prepare(sel)
    e, F = (e1, F1) if pad else (e0, F0)
    rows = []
    for imp in (1.0, 10.0):
        apply_setting(e, F, dict(name=f"E4-{imp:g}", cone=1, condim=4, impratio=imp), True)
        for pi, pr in zip(COULOMB_POSES, prep):
            r = coulomb_test(e, F, pr["q_pad"] if pad else pr["q"], pr["dirs"], pr["pose"])
            rows.append(dict(impratio=imp, pose=pi, **r))
    with open(OUT / f"simval_coulomb{OUT_TAG}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = [f"Coulomb sanity test: wrist {WRIST}, geometry {'pad' if pad else 'default'}, elliptic condim 4, multi-CCD on; "
             f"cube {COULOMB_MASS * 1000:.0f} g; mu ramped 1 -> 0 over {RAMP_S:.0f} s after the D3 lift; poses {COULOMB_POSES}",
             f"onset = palm-frame speed > {SLIP_SPEED * 1000:.0f} mm/s (20 ms average); r, r_c 50 ms before. "
             "r_c = Coulomb threshold for the actual normals.",
             f"{'impratio':>8} {'r median':>8} {'r min':>6} {'r max':>6} {'r_c median':>10} {'r/r_c median':>12} {'min':>5} {'max':>5} "
             f"{'mu median':>9} {'creep mm/s (r 2.5-3.5)':>23}"]
    for imp in (1.0, 10.0):
        R = [r for r in rows if r["impratio"] == imp]
        r_ = np.array([x["r"] for x in R])
        ratio = r_ / np.array([x["rc"] for x in R])
        lines.append(f"{imp:8g} {np.nanmedian(r_):8.2f} {np.nanmin(r_):6.2f} {np.nanmax(r_):6.2f} "
                     f"{np.nanmedian([x['rc'] for x in R]):10.2f} {np.nanmedian(ratio):12.2f} {np.nanmin(ratio):5.2f} "
                     f"{np.nanmax(ratio):5.2f} {np.nanmedian([x['mu'] for x in R]):9.3f} "
                     f"{np.nanmedian([x['creep_mm_s'] for x in R]):23.2f}")
        lines.append(f"{'':8} per pose r/r_c: {', '.join(f'{v:.2f}' for v in ratio)}; "
                     f"non-tip contact >= 0.05 N during the ramp: {sum(x['other_contact'] for x in R)}/{len(R)}; "
                     f"no onset: {int(np.isnan(r_).sum())}")
    txt = "\n".join(lines)
    print(txt)
    (OUT / f"simval_coulomb{OUT_TAG}.txt").write_text(txt + "\n")


# ---------------------------------------------------------------- grip strength vs pad rolling (D13, 2026-12-06)
GRIP_OFFSETS = (0.025, 0.05, 0.075, 0.10, 0.15)     # rad past contact along J^T n (inf-norm); 0.15 = R7.4
GRIP_N = 10


def start_angles(prep, e1, F1):
    """Index starting pad angle (deg) of each re-seated pose: largest over the index-cube contacts (D13)."""
    out = []
    for pr in prep:
        p = pr["pose"]
        place(e1, F1, pr["q_pad"], p["c"], p["yaw"], p["side"])
        worst = None
        for i in range(e1.data.ncon):
            con = e1.data.contact[i]
            if {con.geom1, con.geom2} == {F1["index"].tip_geom, e1._obj_geom}:
                R = e1.data.xmat[F1["index"].tip_body].reshape(3, 3)
                nf = con.frame[:3] if con.geom1 == F1["index"].tip_geom else -con.frame[:3]
                a = np.degrees(np.arccos(np.clip((R @ PALMAR_LOCAL) @ nf, -1, 1)))
                worst = a if worst is None else max(worst, a)
        out.append(np.nan if worst is None else float(worst))
    return out




def grip():
    assert WRIST == "locked"
    poses = load_poses()
    prep, (e0, F0, e1, F1) = prepare(poses)
    ang = start_angles(prep, e1, F1)
    for pr, a in zip(prep, ang):
        pr["start_deg"] = a
    bins = np.histogram(ang, bins=[0, 40, 50, 60, 180])[0]
    order = np.argsort(ang)
    sel = sorted(int(order[i]) for i in np.round(np.linspace(0, len(order) - 1, GRIP_N)).astype(int))
    apply_setting(e1, F1, dict(name="E4-10", cone=1, condim=4, impratio=10.0), True)
    t0 = time.time()
    rows = []          # one process: each sim takes ~0.1 s, so no pool (peak RSS 2.3 GB, both models)
    for pi in sel:
        pr = prep[pi]
        for li in range(len(LOADS)):
            for off in GRIP_OFFSETS:
                res = hold_test(e1, F1, F0, pr["q_pad"], pr["dirs"], pr["pose"], LOADS[li], squeeze=off)
                rows.append(dict(pose=pi, start_deg=pr["start_deg"], load=LOADS[li]["name"], offset=off, **res))
    wall = time.time() - t0
    for r in rows:
        r.pop("viol", None)
    with open(OUT / f"grip_sweep{OUT_TAG}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = [f"Grip strength vs index pad rolling: wrist {WRIST}, pad mesh, D12 (elliptic, condim 4, impratio 10, multi-CCD on); "
             f"D3 lowering {LOWER_DEPTH * 100:.0f} cm; hold 1 s; {len(rows)} sims in {wall:.0f} s, 1 process",
             f"index starting angle over the 34 re-seated poses: <40: {bins[0]}, 40-50: {bins[1]}, 50-60: {bins[2]}, >60: {bins[3]}",
             f"poses (sorted by starting angle, evenly spaced): {sel}",
             "per cell: held | index angle at end of hold (deg, mean of last 0.1 s) | max over hold | index-dorsal fraction | "
             "r mean over hold | r end"]
    for li, load in enumerate(LOADS):
        lines.append(f"\nload {load['name']}: {load['mass'] * 1000:.0f} g, mu {load['mu']}")
        lines.append(f"{'pose':>4} {'start':>5} | " + " | ".join(f"{'offset ' + format(o, 'g'):^27}" for o in GRIP_OFFSETS))
        for pi in sel:
            cells = []
            for off in GRIP_OFFSETS:
                r = next(x for x in rows if x["pose"] == pi and x["load"] == load["name"] and x["offset"] == off)
                cells.append(f"{'H' if r['held'] else '-'} {r['idx_ang_end']:4.0f} {r['idx_ang_max']:4.0f} "
                             f"{r['idx_dorsal_frac']:4.2f} {r['r_mean']:4.1f} {r['r_end']:4.1f}")
            lines.append(f"{pi:>4} {ang[pi]:5.1f} | " + " | ".join(f"{c:^27}" for c in cells))
        lines.append("summary per offset (over the poses): held k/n; median index angle at end; median rise over start; "
                     "poses with any index-dorsal step; median r")
        for off in GRIP_OFFSETS:
            R = [x for x in rows if x["load"] == load["name"] and x["offset"] == off]
            k = sum(x["held"] for x in R)
            lo, hi = wilson(k, len(R))
            rise = [x["idx_ang_end"] - x["start_deg"] for x in R]
            fmax = [x["ftip_max"] for x in R]
            lines.append(f"  offset {off:5.3f}: held {k}/{len(R)} ({100 * lo:.0f}-{100 * hi:.0f}%), angle end {np.nanmedian([x['idx_ang_end'] for x in R]):4.0f}, "
                         f"rise {np.nanmedian(rise):+4.0f}, dorsal poses {sum(x['idx_dorsal_frac'] > 0 for x in R)}, "
                         f"r {np.median([x['r_mean'] for x in R]):4.1f}, tip force max over hold median {np.median(fmax):4.1f} N "
                         f"(max {max(fmax):4.1f}; > 10 N in {sum(f > 10 for f in fmax)}/{len(R)})")
    txt = "\n".join(lines)
    print(txt)
    (OUT / f"grip_sweep{OUT_TAG}.txt").write_text(txt + "\n")


# ---------------------------------------------------------------- commands
def masscheck():
    e = make_env(False)
    m, d = e.model, e.data
    b = e._obj_body
    side = float(2 * m.geom_size[e._obj_geom][0])
    lines = [f"object body {b}, side {side * 1000:.1f} mm (env default after reset)",
             "  'stale' = what the env does now (mass/inertia changed, no mj_setConst)."]

    def row(tag):
        dof = m.jnt_dofadr[m.body_jntadr[b]]
        return (f"  {tag:<34} mass {m.body_mass[b] * 1000:6.1f} g  inertia {m.body_inertia[b][0]:.3e}  "
                f"body_invweight0 {m.body_invweight0[b].round(2)}  dof_invweight0 [{m.dof_invweight0[dof]:.1f}, "
                f"{m.dof_invweight0[dof + 3]:.0f}]  stat.meaninertia {m.stat.meaninertia:.4g}")

    lines.append(row("as loaded"))
    m0 = m.body_mass[b]
    for mass in (0.020, 0.150):
        m.body_mass[b] = mass
        m.body_inertia[b] = mass * side * side / 6.0
        lines.append(row(f"{mass * 1000:.0f} g, inertia scaled (stale)"))
        mujoco.mj_setConst(m, d)
        lines.append(row(f"{mass * 1000:.0f} g, after mj_setConst"))
        ref = make_env(False)
        rm = ref.model
        rm.body_mass[b] = mass
        rm.body_inertia[b] = mass * side * side / 6.0
        mujoco.mj_setConst(rm, ref.data)
        assert np.allclose(rm.body_invweight0[b], m.body_invweight0[b])
    m.body_mass[b] = m0
    lines.append("  check: mj_setConst on a fresh model gives the same body_invweight0 as on the modified one (assert passed)")
    txt = "\n".join(lines)
    print(txt)
    (OUT / "simval_mass.txt").write_text(txt + "\n")


def geometry():
    poses = load_poses()
    prep, (e0, F0, e1, F1) = prepare(poses)
    lines = ["tip collision hull extents in the tip-body frame (mm): x min (palm side), z max (distal end)"]
    for n in F0:
        a, b = F0[n].verts, F1[n].verts
        lines.append(f"  {n:<7} default x_min {a[:, 0].min() * 1000:6.1f}  z_max {a[:, 2].max() * 1000:5.1f}   "
                     f"pad x_min {b[:, 0].min() * 1000:6.1f}  z_max {b[:, 2].max() * 1000:5.1f}")
    pen = {n: [pr["seat"][n]["pen_mm"] for pr in prep] for n in ("thumb", "index")}
    bo = {n: [pr["seat"][n]["backoff_rad"] for pr in prep] for n in ("thumb", "index")}
    lines.append(f"34 R2 poses placed unchanged on the pad model: penetration (mm) thumb median {np.median(pen['thumb']):.1f} "
                 f"max {max(pen['thumb']):.1f}; index median {np.median(pen['index']):.1f} max {max(pen['index']):.1f}")
    lines.append(f"  re-seated by backing off along -J^T n: back-off (rad, inf-norm) thumb median {np.median(bo['thumb']):.3f}, "
                 f"index median {np.median(bo['index']):.3f}")
    for tag, Fz in (("X from the default hull's distal end", F0), ("X from the pad hull's distal end", F1)):
        for x in (15.0, 20.0, 25.0):
            ok, why_c = 0, {}
            for pr in prep:
                p = pr["pose"]
                Fx = {k: (F1[k] if Fz is F1 else _with_ztip(F1[k], F0[k].z_tip)) for k in F1}
                r = scene_check(e1, Fx, pr["q_pad"], p["c"], p["yaw"], p["side"], x)
                ok += r[0]
                why_c[r[1]] = why_c.get(r[1], 0) + 1
            lines.append(f"  re-seated poses pass D4 + D4a, {tag}, X = {x:.0f}: {ok}/34  {why_c}")
    lines.append("default model, same 34 poses unchanged (check): "
                 + str(sum(scene_check(e0, F0, pr['q'], pr['pose']['c'], pr['pose']['yaw'], pr['pose']['side'], 20.0)[0]
                           for pr in prep)) + "/34 at X = 20")
    txt = "\n".join(lines)
    print(txt)
    (OUT / f"simval_geometry{OUT_TAG}.txt").write_text(txt + "\n")


def _with_ztip(f, z):
    from dataclasses import replace
    return replace(f, z_tip=z)


def hold(n_poses=None):
    poses = load_poses()[:n_poses]
    prep, (e0, F0, e1, F1) = prepare(poses)
    del e0, e1, F1          # free the parent's models before the workers start
    t0 = time.time()
    rows = []
    for pad in [g == "pad" for g in GEOMS]:   # one pool per geometry, so each worker holds one model
        jobs = [(si, mc, pad, pi, li) for si in range(len(SETTINGS)) for mc in (False, True)
                for pi in range(len(prep)) for li in range(len(LOADS))]
        with Pool(WORKERS, initializer=_init, initargs=(prep, pad, F0)) as pool:
            rows += pool.map(_job, jobs, chunksize=4)
    print(f"{len(rows)} sims in {time.time() - t0:.0f} s")
    tag = "" if n_poses is None else f"_n{n_poses}"
    with open(OUT / f"simval_hold{OUT_TAG}{tag}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summarize(rows, tag)


def summarize(rows, tag=""):
    lines = []
    for load in LOADS:
        lines.append(f"\nload {load['name']}: {load['mass'] * 1000:.0f} g, mu {load['mu']}; torque {TORQUE * 1000:.0f} mN*m about the pinch axis")
        lines.append(f"{'geometry':<8} {'setting':<9} {'mccd':<4} {'held':>5} {'95% CI':>11} {'lift':>5} {'wrist':>5} {'drift':>6} {'rot':>5} "
                     f"{'slipH':>6} {'spin|med':>8} {'spin|p90':>8} {'slipT':>6} {'pairs T/I':>9} {'max':>3} {'nonprec':>7} {'r':>5} {'ms/s':>6}")
        for geo in GEOMS:
            for s in SETTINGS:
                for mc in (0, 1):
                    R = [r for r in rows if r["load"] == load["name"] and r["geometry"] == geo
                         and r["setting"] == s["name"] and r["multiccd"] == mc]
                    if not R:
                        continue
                    H = [r for r in R if r["held"]]
                    k, n = len(H), len(R)
                    lo, hi = wilson(k, n)

                    def med(key, rr=H, f=np.median):
                        return f([abs(r[key]) for r in rr]) if rr else float("nan")
                    lines.append(
                        f"{geo:<8} {s['name']:<9} {mc:<4} {k:>2}/{n:<2} {100 * lo:4.0f}-{100 * hi:3.0f}% "
                        f"{med('lift_drift_mm', R):5.1f} {med('wrist_end_rad', R):5.2f} {med('drift_mm'):6.2f} {med('rot_hold_deg'):5.1f} {med('slip_hold_mm'):6.2f} "
                        f"{med('spin_deg'):8.1f} {med('spin_deg', f=lambda a: np.percentile(a, 90)):8.1f} "
                        f"{med('slip_torque_mm'):6.2f} {med('pairs_thumb', R, np.mean):4.1f}/{med('pairs_index', R, np.mean):<4.1f} "
                        f"{max(r['pairs_max'] for r in R):>3} {med('nonprec_frac', R, np.mean):7.3f} {med('r_mean'):5.2f} "
                        f"{np.median([r['ms_per_sim_s'] for r in R]):6.1f}")
    lines.append("\nNon-precision breakdown (mean fraction of hold steps, over all poses; categories >= 0.01;"
                 " beyond_45 = D4a sensitivity at 45 deg, not counted as a violation):")
    for load in LOADS:
        for geo in GEOMS:
            for s_ in SETTINGS:
                for mc in (0, 1):
                    R = [r for r in rows if r["load"] == load["name"] and r["geometry"] == geo
                         and r["setting"] == s_["name"] and r["multiccd"] == mc]
                    if not R:
                        continue
                    agg = {}
                    for r in R:
                        for k, v in json.loads(r["viol"]).items():
                            agg[k] = agg.get(k, 0.0) + v / len(R)
                    nz = sum(1 for r in R if json.loads(r["viol"]))
                    lines.append(f"  {load['name']:<7} {geo:<7} {s_['name']:<8} mccd{mc}: poses with any {nz}/{len(R)}; "
                                 + ", ".join(f"{k} {v:.2f}" for k, v in sorted(agg.items(), key=lambda kv: -kv[1]) if v >= 0.01))
    lines.append("\nheld: both tips touch at the end of the hold, the cube moved < 10 mm in the PALM frame from the start of")
    lines.append("lowering to the end of the hold, and no cube-table contact >= 0.05 N during the hold. lift: that palm-frame")
    lines.append("displacement (mm, median over all poses). wrist: wrist angle at the end (rad, median; target 0).")
    lines.append("drift/rot/slipH: over the 1 s hold, medians over held poses (mm, deg, mm). spin: |rotation about the pinch")
    lines.append("axis| over the 0.5 s torque phase (deg). slipT: tip-cube relative displacement over the torque phase (mm).")
    lines.append("pairs: mean contact points per tip-cube pair over the hold, all poses; max over steps. nonprec: mean fraction")
    lines.append("of hold steps with a non-precision object contact >= 0.05 N (D4/D4a at X = 20 from the default hull).")
    lines.append("r: grip ratio (D6), median over held poses. ms/s: wall ms per simulated second (1 core).")
    txt = "\n".join(lines)
    print(txt)
    (OUT / f"simval_hold{OUT_TAG}{tag}.txt").write_text(txt + "\n")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "hold"
    if cmd == "masscheck":
        masscheck()
    elif cmd == "geometry":
        geometry()
    elif cmd == "coulomb":
        coulomb()
    elif cmd == "grip":
        grip()
    elif cmd == "summarize":
        summarize([{k: (v == "True" if v in ("True", "False") else float(v) if k not in ("setting", "geometry", "load") else v)
                    for k, v in r.items()}
                   for r in csv.DictReader(open(OUT / (sys.argv[2] if len(sys.argv) > 2 else "simval_hold.csv")))])
    else:
        hold(int(sys.argv[2]) if len(sys.argv) > 2 else None)

"""Stage C scoping: fingertip grasp reachability in a palm-up mount, and 2-finger rotation about the pinch axis.

    python precision/stagec.py reach [n]     # palm-up: 2- and 3-finger fingertip grasps of a free cube
    python precision/stagec.py pivot         # 2-finger: rotation range about the thumb-index contact line

Palm-up mount (analysis only, nothing in the repo changes): the left grasp scene's mount rotated 180 deg about
world x, which is how the grasp scene was derived from upstream's palm-up cube-orientation mount; the table
is moved 1 m away. Verified below: flexing the index MCP moves its tip up.

reach: candidate cube poses are drawn from thumb/index pad pairs that face each other (pads 30-45 mm apart,
normals opposed within 60 deg). The cube (side 36 mm, upstream's task cube) gets face normal u = thumb->index
and a random roll about u; its centre is the pads' midpoint. For that cube pose each finger is solved
independently (exact hull-face contact, Newton-corrected, distal X = 20 mm, pad side D4a), then the thumb +
index (+ middle on the index face, contacts >= 10 mm apart) combination is checked in MuJoCo: only distal
pad contacts with the cube, penetration <= 1 mm, no other link touching it. Ring and pinky: straight, or
curled (MCP 1.6, PIP 1.8) if straight collides.

pivot: for each valid 2-finger pose the cube is rotated about the line through the two contact points
(fingers fixed) in 5 deg steps; the reachable range is the contiguous interval around 0 in which the MuJoCo
check still passes (both tips touching, only distal pad contacts, no other link, no table). Kinematic only:
it says nothing about which torque turns the cube (with condim 3 there is no torsional friction at all).
"""

from __future__ import annotations

import csv
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hand_geometry import PALMAR_LOCAL, fingers, hull_vertices, pad_local, pad_world, support_points  # noqa: E402
from placement import wilson  # noqa: E402

PAD_COS = np.cos(np.radians(60.0))
X_MM = 20.0
SIDE = 0.036
CAP = 0.3
OUT = Path(__file__).resolve().parent / "out"
CURLED = {"mcp": 1.6, "pip": 1.8}
_G: dict = {}


def make_env(palm_up: bool):
    from orca_sim import OrcaHandGrasp

    e = OrcaHandGrasp(side="left", motor_force_limit=CAP)
    e.reset(seed=0)
    m = e.model
    if palm_up:
        b = m.body("left_mount").id
        q = np.zeros(4)
        mujoco.mju_mulQuat(q, np.array([0.0, 1.0, 0.0, 0.0]), m.body_quat[b].copy())
        m.body_quat[b] = q
        m.body_pos[b] = [0.0, 0.0, 0.10]
    e.palm_up = palm_up
    mujoco.mj_forward(m, e.data)
    return e


def base_pose(e, F, curled=False):
    d = e.data
    mujoco.mj_resetData(e.model, d)
    d.qpos[:] = e._open_qpos
    for name in ("index", "middle", "ring", "pinky"):
        d.qpos[F[name].qpos] = 0.0
    if getattr(e, "palm_up", False):
        d.mocap_pos[e._table_mocap] = [1.0, 1.0, -1.0]      # mj_resetData puts the table back
    if curled:
        for name in ("ring", "pinky"):
            d.qpos[F[name].qpos[1]] = CURLED["mcp"]
            d.qpos[F[name].qpos[2]] = CURLED["pip"]


def set_cube(e, c, quat, side):
    m, d = e.model, e.data
    m.geom_size[e._obj_geom] = [side / 2] * 3
    m.geom_rbound[e._obj_geom] = side / 2 * np.sqrt(3)
    m.geom_aabb[e._obj_geom] = [0, 0, 0, side / 2, side / 2, side / 2]
    d.qpos[e._obj_qpos : e._obj_qpos + 3] = c
    d.qpos[e._obj_qpos + 3 : e._obj_qpos + 7] = quat


def check(e, F, q, c, quat, side, curled, table_z=None):
    """MuJoCo check; returns (ok, reason, contact points by finger)."""
    m, d = e.model, e.data
    base_pose(e, F, curled)
    for name, qq in q.items():
        d.qpos[F[name].qpos] = qq
    set_cube(e, c, quat, side)
    if table_z is not None:
        d.mocap_pos[e._table_mocap] = e._table_home + [0, 0, table_z]
    mujoco.mj_forward(m, d)
    tip_of = {F[n].tip_geom: n for n in q}
    pts = {}
    for i in range(d.ncon):
        con = d.contact[i]
        g1, g2 = con.geom1, con.geom2
        if e._obj_geom in (g1, g2):
            other = g2 if g1 == e._obj_geom else g1
            if e._is_table_geom[other]:
                return False, "cube touches the table", None
            if other not in tip_of:
                return False, "cube touches another link", None
            f = F[tip_of[other]]
            R = d.xmat[f.tip_body].reshape(3, 3)
            if (R.T @ (con.pos - d.xpos[f.tip_body]))[2] < f.z_tip - X_MM / 1000:
                return False, "contact outside distal X", None
            n_f2o = con.frame[:3] if g1 == other else -con.frame[:3]
            if (R @ PALMAR_LOCAL) @ n_f2o < PAD_COS:
                return False, "contact not on the pad side (D4a)", None
            if con.dist < -0.001:
                return False, "penetration > 1 mm", None
            pts.setdefault(tip_of[other], []).append(con.pos.copy())
        elif (e._is_hand_geom[g1] and e._is_table_geom[g2]) or (e._is_hand_geom[g2] and e._is_table_geom[g1]):
            return False, "hand touches the table", None
    if len(pts) < len(q):
        return False, "a tip does not touch", None
    return True, "ok", {k: np.mean(v, axis=0) for k, v in pts.items()}


def sample(e, f, n, rng):
    m, d = e.model, e.data
    base_pose(e, _G.get("F") or fingers(m, "left"))
    lo, hi = m.jnt_range[f.joints, 0], m.jnt_range[f.joints, 1]
    Q = rng.uniform(lo, hi, size=(n, len(f.joints)))
    loc = pad_local(f, 10.0)
    P, N, X = np.zeros((n, 3)), np.zeros((n, 3)), np.zeros((n, 3))
    R = np.zeros((n, 3, 3))
    for k, q in enumerate(Q):
        d.qpos[f.qpos] = q
        mujoco.mj_kinematics(m, d)
        P[k], N[k] = pad_world(d, f, loc)
        X[k], R[k] = d.xpos[f.tip_body], d.xmat[f.tip_body].reshape(3, 3)
    return dict(Q=Q, P=P, N=N, X=X, R=R)


def face_candidates(e, f, S, hull, c, Rc, axis, sign, side, cap=40, avoid=None):
    """Configs of finger f touching the cube face whose outward normal is sign*Rc[:,axis]."""
    m, d = e.model, e.data
    o = sign * Rc[:, axis]
    t1, t2 = Rc[:, (axis + 1) % 3], Rc[:, (axis + 2) % 3]
    face_pt = c + (side / 2) * o
    rel = S["P"] - c
    dist = rel @ o - side / 2
    pre = np.nonzero((np.abs(dist) < 0.010) & (np.abs(rel @ t1) < side / 2) & (np.abs(rel @ t2) < side / 2)
                     & (S["N"] @ (-o) > PAD_COS))[0]
    if len(pre) == 0:
        return []
    sp, _ = support_points(hull, S["X"][pre], S["R"][pre], -o)
    order = pre[np.argsort(np.abs((sp - face_pt) @ (-o)))][:cap]
    jacp = np.zeros((3, m.nv))
    lo, hi = m.jnt_range[f.joints, 0], m.jnt_range[f.joints, 1]
    out = []
    for k in order:
        q = S["Q"][k].copy()
        for _ in range(4):
            d.qpos[f.qpos] = q
            mujoco.mj_kinematics(m, d)
            Xk, Rk = d.xpos[f.tip_body].copy(), d.xmat[f.tip_body].reshape(3, 3).copy()
            spk, loc = support_points(hull, Xk[None], Rk[None], -o)
            p = float((spk[0] - face_pt) @ (-o))
            if abs(p) < 0.0003:
                break
            mujoco.mj_comPos(m, d)
            mujoco.mj_jac(m, d, jacp, None, spk[0], f.tip_body)
            a = (-o) @ jacp[:, f.dofs]
            q = np.clip(q - p * a / (a @ a + 1e-12), lo, hi)
        if abs(p) >= 0.0003 or loc[0, 2] < f.z_tip - X_MM / 1000 or (Rk @ PALMAR_LOCAL) @ (-o) < PAD_COS:
            continue
        r = spk[0] - c
        if abs(r @ t1) > side / 2 - 0.002 or abs(r @ t2) > side / 2 - 0.002:
            continue
        if avoid is not None and np.linalg.norm(spk[0] - avoid) < 0.010:
            continue
        out.append((q, spk[0]))
    return out


def _init_reach():
    _G["e"] = make_env(palm_up=True)
    _G["F"] = fingers(_G["e"].model, "left")


def reach_job(job):
    """job = (c, Rc) -> dict(two=..., three=..., poses)."""
    c, Rc = job
    e, F, S, H = _G["e"], _G["F"], _G["S"], _G["H"]
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, Rc.flatten())
    res = dict(two=False, three=False, reason2="", reason3="")
    th = face_candidates(e, F["thumb"], S["thumb"], H["thumb"], c, Rc, 0, -1, SIDE)
    ix = face_candidates(e, F["index"], S["index"], H["index"], c, Rc, 0, +1, SIDE)
    if not th or not ix:
        res["reason2"] = res["reason3"] = "no thumb/index face contact"
        return res
    for curled in (False, True):
        for qt, _ in th[:8]:
            for qi, pi in ix[:8]:
                if not res["two"]:
                    ok, why, pts = check(e, F, {"thumb": qt, "index": qi}, c, quat, SIDE, curled)
                    res["reason2"] = why
                    if ok:
                        res.update(two=True, q2={"thumb": qt.tolist(), "index": qi.tolist()}, curled2=curled)
                if not res["three"]:
                    mids = face_candidates(e, F["middle"], S["middle"], H["middle"], c, Rc, 0, +1, SIDE, avoid=pi)
                    if not mids:
                        res["reason3"] = res["reason3"] or "no middle contact on the index face"
                    for qm, _ in mids[:6]:
                        ok, why, pts = check(e, F, {"thumb": qt, "index": qi, "middle": qm}, c, quat, SIDE, curled)
                        res["reason3"] = why
                        if ok:
                            res.update(three=True, curled3=curled,
                                       q3={"thumb": qt.tolist(), "index": qi.tolist(), "middle": qm.tolist()})
                            break
                if res["two"] and res["three"]:
                    return res
    return res


def run_reach(n):
    OUT.mkdir(exist_ok=True)
    e = make_env(palm_up=True)
    F = fingers(e.model, "left")
    _G["F"] = F
    # mount check: index MCP flexion should raise the tip
    base_pose(e, F)
    mujoco.mj_kinematics(e.model, e.data)
    z0 = e.data.xpos[F["index"].tip_body][2]
    e.data.qpos[F["index"].qpos[1]] += 0.5
    mujoco.mj_kinematics(e.model, e.data)
    dz = e.data.xpos[F["index"].tip_body][2] - z0
    rng = np.random.default_rng(0)
    _G["S"] = {nm: sample(e, F[nm], 200_000, rng) for nm in ("thumb", "index", "middle")}
    _G["H"] = {nm: hull_vertices(e.model, F[nm]) for nm in ("thumb", "index", "middle")}
    T, I = _G["S"]["thumb"], _G["S"]["index"]
    jobs, rng2 = [], np.random.default_rng(3)
    while len(jobs) < n:
        a, b = rng2.integers(len(T["P"])), rng2.integers(len(I["P"]))
        dv = I["P"][b] - T["P"][a]
        dist = np.linalg.norm(dv)
        if not 0.030 < dist < 0.045 or T["N"][a] @ I["N"][b] > -PAD_COS:
            continue
        u = dv / dist
        tmp = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1.0, 0])
        v = np.cross(u, tmp)
        v /= np.linalg.norm(v)
        w = np.cross(u, v)
        roll = rng2.uniform(0, np.pi / 2)
        v, w = np.cos(roll) * v + np.sin(roll) * w, -np.sin(roll) * v + np.cos(roll) * w
        jobs.append(((T["P"][a] + I["P"][b]) / 2, np.column_stack([u, v, w])))
    with Pool(14, initializer=_init_reach) as pool:
        results = pool.map(reach_job, jobs, chunksize=4)
    palm = [b for b in range(e.model.nbody) if "Carpals" in e.model.body(b).name][0]
    base_pose(e, F)
    mujoco.mj_kinematics(e.model, e.data)
    Rp, xp = e.data.xmat[palm].reshape(3, 3), e.data.xpos[palm].copy()
    rows = []
    for (c, Rc), r in zip(jobs, results):
        cp = Rp.T @ (c - xp)
        up = Rp.T @ Rc[:, 0]
        rows.append(dict(two=int(r["two"]), three=int(r["three"]), cx_palm_mm=cp[0] * 1000, cy_palm_mm=cp[1] * 1000,
                         cz_palm_mm=cp[2] * 1000, axis_palm=json.dumps(np.round(up, 3).tolist()),
                         reason2=r["reason2"], reason3=r["reason3"],
                         q2=json.dumps(r.get("q2")), q3=json.dumps(r.get("q3")), quat=json.dumps(Rc.flatten().round(5).tolist()),
                         c_world=json.dumps(np.round(c, 5).tolist()), curled3=r.get("curled3", "")))
    with open(OUT / "stagec_reach.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    k2, k3 = sum(r["two"] for r in rows), sum(r["three"] for r in rows)
    lines = [f"palm-up mount check: index tip moves {dz * 1000:+.1f} mm in z for +0.5 rad MCP flexion",
             f"cube side {SIDE * 1000:.0f} mm; candidate cube poses {n} (from opposed thumb/index pad pairs); joint samples 200k/finger",
             f"  2-finger (thumb + index) valid: {k2}/{n} = {k2 / n:.1%} (Wilson {wilson(k2, n)[0]:.1%}-{wilson(k2, n)[1]:.1%})",
             f"  3-finger (thumb + index + middle) valid: {k3}/{n} = {k3 / n:.1%} (Wilson {wilson(k3, n)[0]:.1%}-{wilson(k3, n)[1]:.1%})"]
    for key in ("reason2", "reason3"):
        hist = {}
        for r in rows:
            if (key == "reason2" and not r["two"]) or (key == "reason3" and not r["three"]):
                hist[r[key]] = hist.get(r[key], 0) + 1
        lines.append(f"  failures ({'2' if key == 'reason2' else '3'}-finger, last check per pose): {hist}")
    v3 = [r for r in rows if r["three"]]
    if v3:
        C = np.array([[r["cx_palm_mm"], r["cy_palm_mm"], r["cz_palm_mm"]] for r in v3])
        lines.append(f"  3-finger cube centres in the palm frame (mm): x {C[:, 0].min():.0f}..{C[:, 0].max():.0f}, "
                     f"y {C[:, 1].min():.0f}..{C[:, 1].max():.0f}, z {C[:, 2].min():.0f}..{C[:, 2].max():.0f}; "
                     f"ring/pinky curled in {sum(1 for r in v3 if r['curled3'])}/{len(v3)}")
    txt = "\n".join(lines)
    (OUT / "stagec_reach.txt").write_text(txt + "\n")
    print(txt)


def pivot_range(e, F, q, c, quat0, side, curled, table_z):
    ok, why, pts = check(e, F, q, c, quat0, side, curled, table_z)
    if not ok:
        return None
    a = pts["index"] - pts["thumb"]
    a /= np.linalg.norm(a)
    p0 = pts["thumb"]
    lim = {}
    for sgn in (+1, -1):
        last = 0
        for deg in range(5, 181, 5):
            qa = np.array([np.cos(np.radians(sgn * deg) / 2), *(np.sin(np.radians(sgn * deg) / 2) * a)])
            qn = np.zeros(4)
            mujoco.mju_mulQuat(qn, qa, quat0)
            Rm = np.zeros(9)
            mujoco.mju_quat2Mat(Rm, qa)
            cn = p0 + Rm.reshape(3, 3) @ (c - p0)
            if not check(e, F, q, cn, qn, side, curled, table_z)[0]:
                break
            last = deg
        lim[sgn] = last
    return lim[+1] + lim[-1], lim


def run_pivot():
    lines = []
    # palm-down: the R2 poses, table lowered 4 cm (hold phase of D3)
    e = make_env(palm_up=False)
    F = fingers(e.model, "left")
    rows = [r for r in csv.DictReader(open(OUT / "feasibility_poses.csv")) if r["mode"] == "2f"]
    widths = []
    for r in rows:
        q = {"thumb": np.array(json.loads(r["q_thumb"])), "index": np.array(json.loads(r["q_index"]))}
        side = float(r["side_mm"]) / 1000
        c = np.array([float(r["cx"]), float(r["cy"]), 0.110 + side / 2])
        yaw = np.radians(float(r["pinch_dir_deg"]))
        res = pivot_range(e, F, q, c, np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]), side, False, -0.04)
        if res:
            widths.append(res[0])
    W = np.array(widths)
    lines.append(f"palm-down (table 4 cm down), R2 poses valid at the start: {len(W)}/{len(rows)}; "
                 f"reachable rotation about the pinch line (deg): median {np.median(W):.0f}, "
                 f"min {W.min():.0f}, max {W.max():.0f}; >= 90 deg in {np.mean(W >= 90):.0%}")
    # palm-up: the 2-finger poses from `reach`
    e = make_env(palm_up=True)
    F = fingers(e.model, "left")
    rows = [r for r in csv.DictReader(open(OUT / "stagec_reach.csv")) if r["two"] == "1"]
    widths = []
    for r in rows[:300]:
        qd = json.loads(r["q2"])
        q = {k: np.array(v) for k, v in qd.items()}
        Rc = np.array(json.loads(r["quat"])).reshape(3, 3)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, Rc.flatten())
        c = np.array(json.loads(r["c_world"]))
        for curled in (False, True):
            res = pivot_range(e, F, q, c, quat, SIDE, curled, None)
            if res:
                widths.append(res[0])
                break
    W = np.array(widths)
    if len(W):
        lines.append(f"palm-up, 2-finger poses from reach (first {min(300, len(rows))}): valid at the start {len(W)}; "
                     f"reachable rotation (deg): median {np.median(W):.0f}, min {W.min():.0f}, max {W.max():.0f}; "
                     f">= 90 deg in {np.mean(W >= 90):.0%}")
    txt = "\n".join(lines)
    (OUT / "stagec_pivot.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "reach"
    if cmd == "reach":
        run_reach(int(sys.argv[2]) if len(sys.argv) > 2 else 2000)
    else:
        run_pivot()

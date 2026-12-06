"""Coverage of a cube-placement randomisation region by valid thumb-index fingertip pinches.

    python precision/placement.py check34                 # D4a / X re-check of the R2 poses
    python precision/placement.py coverage [n] [region]   # fraction of placements with >=1 valid pinch

A placement (cube centre c on the table, yaw, side s) is *covered* at X if at least one thumb-index pose
exists with:
  - thumb touching one vertical face and index the opposite face (any of the 4 face pairs),
  - every hand-cube contact on the thumb or index tip, within the distal X mm (D4), with the contact
    normal within 60 deg of the pad normal (D4a), penetration <= 1 mm,
  - no other hand link touching the cube, no hand-table contact; wrist 0, other fingers straight.

Search per finger and face (no IK from scratch): 300 000 random joint samples per finger (uniform over
the joint ranges); samples whose pad point lies near the face are moved onto exact hull-face contact by
3 Newton steps along the face normal (|penetration| < 0.3 mm after), then thumb x index combinations are
checked in MuJoCo. A placement can be wrongly reported as uncovered (sampling), never wrongly covered:
every covered placement has a pose that passed the MuJoCo check.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hand_geometry import (  # noqa: E402
    PALMAR_LOCAL, fingers, hull_vertices, pad_local, pad_world, support_points,
)

# Hand height above the table (D8 amendment, PROVISIONAL 2026-12-06): ORCA_HAND_RAISE_MM lowers the table and the
# cube together by that much (the hand stays where it is). Default 0 = the scene as built.
HAND_RAISE = float(os.environ.get("ORCA_HAND_RAISE_MM", 0.0)) / 1000
TABLE_Z = 0.110 - HAND_RAISE
CAP = 0.3
PAD_COS = np.cos(np.radians(60.0))
XS = (15.0, 20.0, 25.0)
N_SAMPLES = 300_000
OUT = Path(__file__).resolve().parent / "out"
REGION = dict(cx=0.19, cy=-0.04, dxy=0.005, yaw_deg=50.0, dyaw_deg=15.0, side=(0.034, 0.040))

WORKERS = int(os.environ.get("ORCA_WORKERS", 6))   # measured: pad variant peaks at 1.9 GB per worker at start-up, 1.1 GB after
# Scene variant (orca_sim scene_variants.py), e.g. ORCA_VARIANT="wrist=locked,tip_collision=pad"
VARIANT = dict(kv.split("=") for kv in os.environ.get("ORCA_VARIANT", "").split(",") if kv)
# Optional limit on the index's starting pad angle (DECISIONS D13, 2026-12-06): the largest angle over the
# index-cube contacts between contact normal and pad normal. Off by default (D4a 60 deg only).
INDEX_MAX_DEG = float(os.environ.get("ORCA_INDEX_MAX_DEG", 60.0))
INDEX_COS = np.cos(np.radians(INDEX_MAX_DEG))
_G: dict = {}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def _env():
    from orca_sim import OrcaHandGrasp

    e = OrcaHandGrasp(side="left", motor_force_limit=CAP, **VARIANT)
    if HAND_RAISE:
        e.model.body_pos[e.model.body("table").id][2] -= HAND_RAISE   # mj_resetData puts the mocap table here
        e._table_home = e.model.body_pos[e.model.body("table").id].copy()
    e.reset(seed=0)
    return e


def _sample(e, f, n, rng):
    m, d = e.model, e.data
    mujoco.mj_resetData(m, d)
    d.qpos[:] = e._open_qpos
    lo, hi = m.jnt_range[f.joints, 0], m.jnt_range[f.joints, 1]
    Q = rng.uniform(lo, hi, size=(n, len(f.joints)))
    loc = pad_local(f, 10.0)
    P, N, X, R = (np.zeros((n, 3)) for _ in range(4))
    R = np.zeros((n, 3, 3))
    for k, q in enumerate(Q):
        d.qpos[f.qpos] = q
        mujoco.mj_kinematics(m, d)
        P[k], N[k] = pad_world(d, f, loc)
        X[k], R[k] = d.xpos[f.tip_body], d.xmat[f.tip_body].reshape(3, 3)
    keep = (P[:, 2] > TABLE_Z - 0.005) & (P[:, 2] < TABLE_Z + 0.06)
    return dict(Q=Q[keep], P=P[keep], N=N[keep], X=X[keep], R=R[keep])


def _init():
    _G["e"] = _env()
    _G["F"] = fingers(_G["e"].model, "left")
    import ctypes, gc
    gc.collect()
    ctypes.CDLL("libc.so.6").malloc_trim(0)   # drop the start-up peak (original model loaded, then the variant)


def _set_cube(e, c, yaw, side):
    m, d = e.model, e.data
    m.geom_size[e._obj_geom] = [side / 2] * 3
    m.geom_rbound[e._obj_geom] = side / 2 * np.sqrt(3)
    m.geom_aabb[e._obj_geom] = [0, 0, 0, side / 2, side / 2, side / 2]
    d.qpos[e._obj_qpos : e._obj_qpos + 3] = c
    d.qpos[e._obj_qpos + 3 : e._obj_qpos + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]


def scene_check(e, F, q, c, yaw, side, x_mm):
    """MuJoCo check of a thumb+index pose. Returns (ok, reason, info)."""
    m, d = e.model, e.data
    mujoco.mj_resetData(m, d)
    d.qpos[:] = e._open_qpos
    for name in ("index", "middle", "ring", "pinky"):
        d.qpos[F[name].qpos] = 0.0
    for name, qq in q.items():
        d.qpos[F[name].qpos] = qq
    _set_cube(e, c, yaw, side)
    mujoco.mj_forward(m, d)
    tip_of = {F[n].tip_geom: n for n in q}
    touched, cos_min = {}, {}
    for i in range(d.ncon):
        con = d.contact[i]
        g1, g2 = con.geom1, con.geom2
        if e._obj_geom in (g1, g2):
            other = g2 if g1 == e._obj_geom else g1
            if e._is_table_geom[other]:
                continue
            if other not in tip_of:
                return False, "cube touches another link", None
            f = F[tip_of[other]]
            R = d.xmat[f.tip_body].reshape(3, 3)
            zl = (R.T @ (con.pos - d.xpos[f.tip_body]))[2]
            if zl < f.z_tip - x_mm / 1000:
                return False, "contact outside distal X", None
            n_f2o = con.frame[:3] if g1 == other else -con.frame[:3]     # finger -> cube
            if (R @ PALMAR_LOCAL) @ n_f2o < PAD_COS:
                return False, "contact not on the pad side (D4a)", None
            if con.dist < -0.001:
                return False, "penetration > 1 mm", None
            touched[tip_of[other]] = float((R @ PALMAR_LOCAL) @ n_f2o)
            cos_min[tip_of[other]] = min(cos_min.get(tip_of[other], 1.0), touched[tip_of[other]])
        elif (e._is_hand_geom[g1] and e._is_table_geom[g2]) or (e._is_hand_geom[g2] and e._is_table_geom[g1]):
            return False, "hand touches the table", None
    if len(touched) < len(q):
        return False, "a pinching tip does not touch", None
    return True, "ok", {"pad_cos": touched, "pad_cos_min": cos_min}


def _face_candidates(e, f, S, hull, c, o, side, x_mm, cap=40, pad_cos=PAD_COS):
    """Joint configs of finger f whose hull touches the face with outward normal o (exact, Newton-corrected)."""
    m, d = e.model, e.data
    w = np.array([-o[1], o[0], 0.0])
    face_pt = c + (side / 2) * o
    rel = S["P"] - c
    dist = rel @ o - side / 2
    pre = np.nonzero((np.abs(dist) < 0.010) & (np.abs(rel @ w) < side / 2) & (S["P"][:, 2] > TABLE_Z)
                     & (S["P"][:, 2] < TABLE_Z + side) & (S["N"] @ (-o) > pad_cos))[0]
    if len(pre) == 0:
        return []
    sp, _ = support_points(hull, S["X"][pre], S["R"][pre], -o)
    pen = (sp - face_pt) @ (-o)
    order = pre[np.argsort(np.abs(pen))][:cap]
    out = []
    jacp = np.zeros((3, m.nv))
    lo, hi = m.jnt_range[f.joints, 0], m.jnt_range[f.joints, 1]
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
        if abs(p) >= 0.0003:
            continue
        if loc[0, 2] < f.z_tip - x_mm / 1000:
            continue
        if abs((spk[0] - c) @ w) > side / 2 - 0.002 or not (TABLE_Z + 0.002 < spk[0, 2] < TABLE_Z + side - 0.002):
            continue
        if (Rk @ PALMAR_LOCAL) @ (-o) < pad_cos:
            continue
        out.append(q)
    return out


def placement_covered(job, xs=XS, index_cos=None, index_deg=None):
    """job = (c, yaw, side) -> {x_mm: (covered, reason histogram)}."""
    c, yaw, side = job
    e, F = _G["e"], _G["F"]
    index_cos = INDEX_COS if index_cos is None else index_cos
    index_deg = INDEX_MAX_DEG if index_deg is None else index_deg
    res = {}
    for x_mm in xs:
        reasons, covered, best = {}, False, None
        for k in range(4):
            u_yaw = yaw + k * np.pi / 2
            u = np.array([np.cos(u_yaw), np.sin(u_yaw), 0.0])
            th = _face_candidates(e, F["thumb"], _G["S"]["thumb"], _G["H"]["thumb"], c, -u, side, x_mm)
            ix = _face_candidates(e, F["index"], _G["S"]["index"], _G["H"]["index"], c, u, side, x_mm,
                                  pad_cos=index_cos)
            if not th or not ix:
                reasons["no thumb/index face contact"] = reasons.get("no thumb/index face contact", 0) + 1
                continue
            tried = 0
            for qt in th[:8]:
                for qi in ix[:8]:
                    ok, why, info = scene_check(e, F, {"thumb": qt, "index": qi}, c, yaw, side, x_mm)
                    if ok and info["pad_cos_min"]["index"] < index_cos:
                        ok, why = False, f"index starting angle > {index_deg:g} deg"
                    reasons[why] = reasons.get(why, 0) + 1
                    tried += 1
                    if ok:
                        covered, best = True, dict(face=k, q_thumb=qt.round(3).tolist(), q_index=qi.round(3).tolist(), **info)
                        break
                if covered:
                    break
            if covered:
                break
        res[x_mm] = (covered, reasons, best)
    return res


SWEEP_LIMITS = (40.0, 45.0, 50.0, 60.0)


def placement_min_limit(job):
    """Strictest index starting-angle limit (deg) at which the placement is covered at X = 20; inf if none."""
    for lim in SWEEP_LIMITS:
        if placement_covered(job, xs=(20.0,), index_cos=np.cos(np.radians(lim)), index_deg=lim)[20.0][0]:
            return lim
    return float("inf")


def run_sweep(n, region, seed, tag):
    """Wide-area sweep (FALLBACK 1A): per placement, the strictest covered index limit. X = 20 only."""
    OUT.mkdir(exist_ok=True)
    _prepare(0)
    jobs, meta = sample_region(n, region, seed)
    with Pool(WORKERS, initializer=_init) as pool:
        lims = pool.map(placement_min_limit, jobs, chunksize=4)
    rows = [dict(mt, min_limit_deg=l) for mt, l in zip(meta, lims)]
    with open(OUT / f"sweep_{tag}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    hdr = (f"region {json.dumps(region)}; placements {n}; seed {seed}; variant {VARIANT}; limits {SWEEP_LIMITS}; X = 20; "
           f"hand raise {HAND_RAISE * 1000:g} mm")
    txt = hdr + "\n" + "\n".join(f"  covered at <= {l:g} deg: {sum(r['min_limit_deg'] <= l for r in rows)}/{n}"
                                   for l in SWEEP_LIMITS)
    (OUT / f"sweep_{tag}.txt").write_text(txt + "\n")
    print(txt)


def placement_pose(job):
    """Scripted-grasp target for one placement (2.2): a thumb-index pose at the chosen index limit
    (static_feasible = 1), else one at D4a's 60 deg (static_feasible = 0), else none. X = 20."""
    for lim, feas in ((INDEX_MAX_DEG, 1), (60.0, 0)):
        cov, _, best = placement_covered(job, xs=(20.0,), index_cos=np.cos(np.radians(lim)), index_deg=lim)[20.0]
        if cov:
            ang = float(np.degrees(np.arccos(np.clip(best["pad_cos_min"]["index"], -1, 1))))
            return dict(static_feasible=feas, q_thumb=best["q_thumb"], q_index=best["q_index"], index_start_deg=ang)
    return dict(static_feasible=0, q_thumb=None, q_index=None, index_start_deg=None)


def placement_from_seed(region, seed):
    """The cube placement of evaluation episode `seed` (D9 seeds): one draw of sample_region."""
    jobs, meta = sample_region(1, region, seed)
    return jobs[0], meta[0]


def run_library(region, n_train, tag):
    """Pose library for Stage A: n_train training placements (seed 7) + the 200 selection and 500 test placements."""
    OUT.mkdir(exist_ok=True)
    _prepare(0)
    jobs, meta = sample_region(n_train, region, 7)
    split = ["train"] * n_train
    for base, k, name in ((100_000, 200, "selection"), (900_000, 500, "test")):
        for i in range(k):
            j, mt = placement_from_seed(region, base + i)
            jobs.append(j); meta.append(dict(mt, seed=base + i)); split.append(name)
    with Pool(WORKERS, initializer=_init) as pool:
        poses = pool.map(placement_pose, jobs, chunksize=4)
    lib = [dict(split=sp, c=[float(v) for v in j[0]], yaw=float(j[1]), side=float(j[2]), **mt, **ps)
           for sp, j, mt, ps in zip(split, jobs, meta, poses)]
    (OUT / f"library_{tag}.json").write_text(json.dumps(dict(region=region, index_limit_deg=INDEX_MAX_DEG,
                                                             hand_raise_mm=HAND_RAISE * 1000,
                                                             variant=VARIANT, entries=lib)))
    for sp in ("train", "selection", "test"):
        L = [x for x in lib if x["split"] == sp]
        k = sum(x["static_feasible"] for x in L)
        lo, hi = wilson(k, len(L))
        print(f"{sp}: {len(L)} placements; static_feasible {k} ({k / len(L):.1%}, {lo:.1%}-{hi:.1%}); "
              f"no pose at 60 deg: {sum(x['q_thumb'] is None for x in L)}")


def _prepare(seed=0):
    e = _env()
    F = fingers(e.model, "left")
    rng = np.random.default_rng(seed)
    _G["S"] = {n: _sample(e, F[n], N_SAMPLES, rng) for n in ("thumb", "index")}
    _G["H"] = {n: hull_vertices(e.model, F[n]) for n in ("thumb", "index")}


def sample_region(n, region, seed):
    rng = np.random.default_rng(seed)
    jobs, meta = [], []
    for _ in range(n):
        dx, dy = rng.uniform(-region["dxy"], region["dxy"], 2)
        dyaw = rng.uniform(-region["dyaw_deg"], region["dyaw_deg"])
        side = rng.uniform(*region["side"])
        c = np.array([region["cx"] + dx, region["cy"] + dy, TABLE_Z + side / 2])
        jobs.append((c, np.radians(region["yaw_deg"] + dyaw), side))
        meta.append(dict(dx_mm=dx * 1000, dy_mm=dy * 1000, dyaw_deg=dyaw, side_mm=side * 1000))
    return jobs, meta


def run_coverage(n, region, seed, tag):
    OUT.mkdir(exist_ok=True)
    _prepare(0)
    jobs, meta = sample_region(n, region, seed)
    with Pool(WORKERS, initializer=_init) as pool:        # fork: children share the samples
        results = pool.map(placement_covered, jobs, chunksize=4)
    rows = []
    for mt, r in zip(meta, results):
        rows.append(dict(mt, **{f"covered_X{int(x)}": int(r[x][0]) for x in XS}))
    with open(OUT / f"coverage_{tag}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = [f"region {json.dumps(region)}; placements {n}; placement seed {seed}; joint samples {N_SAMPLES}/finger (seed 0); "
             f"variant {VARIANT or 'original scene'}; index starting-angle limit {INDEX_MAX_DEG:g} deg; hand raise {HAND_RAISE * 1000:g} mm"]
    for x in XS:
        k = sum(r[f"covered_X{int(x)}"] for r in rows)
        lo, hi = wilson(k, n)
        lines.append(f"  X = {x:.0f} mm: covered {k}/{n} = {k / n:.1%}  (Wilson 95% CI {lo:.1%}-{hi:.1%})")
    agg = {}
    for r in results:
        for why, cnt in r[20.0][1].items():
            agg[why] = agg.get(why, 0) + cnt
    lines.append(f"  check outcomes at X = 20 (all attempts): {agg}")
    txt = "\n".join(lines)
    (OUT / f"coverage_{tag}.txt").write_text(txt + "\n")
    print(txt)
    return rows


def check34():
    """Re-check the 34 R2 two-finger poses: D4a with MuJoCo contact normals, and X = 15/20/25."""
    e = _env()
    F = fingers(e.model, "left")
    rows = [r for r in csv.DictReader(open(OUT / "feasibility_poses.csv")) if r["mode"] == "2f"]
    out = {x: 0 for x in XS}
    reasons = {x: {} for x in XS}
    cos_all = []
    for r in rows:
        q = {"thumb": np.array(json.loads(r["q_thumb"])), "index": np.array(json.loads(r["q_index"]))}
        side = float(r["side_mm"]) / 1000
        c = np.array([float(r["cx"]), float(r["cy"]), TABLE_Z + side / 2])
        yaw = np.radians(float(r["pinch_dir_deg"]))
        for x in XS:
            ok, why, info = scene_check(e, F, q, c, yaw, side, x)
            out[x] += ok
            reasons[x][why] = reasons[x].get(why, 0) + 1
            if ok and x == 20.0:
                cos_all += list(info["pad_cos"].values())
    print(f"R2 two-finger poses: {len(rows)}")
    for x in XS:
        print(f"  X = {x:.0f} mm: pass D4 + D4a (MuJoCo contact normals) {out[x]}/{len(rows)}; {reasons[x]}")
    if cos_all:
        ang = np.degrees(np.arccos(np.clip(cos_all, -1, 1)))
        print(f"  angle between contact normal and pad normal (X = 20, passing contacts): "
              f"median {np.median(ang):.0f} deg, max {ang.max():.0f} deg")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "coverage"
    if cmd == "check34":
        check34()
    elif cmd == "library":
        region = dict(REGION, **json.loads(sys.argv[2]))
        run_library(region, int(sys.argv[3]), sys.argv[4])
    elif cmd == "sweep":
        n = int(sys.argv[2])
        region = dict(REGION, **json.loads(sys.argv[3]))
        run_sweep(n, region, seed=int(os.environ.get("ORCA_PLACEMENT_SEED", 5)), tag=sys.argv[4])
    else:
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 600
        region = dict(REGION, **json.loads(sys.argv[3])) if len(sys.argv) > 3 else REGION
        tag = sys.argv[4] if len(sys.argv) > 4 else "proposed"
        run_coverage(n, region, seed=int(os.environ.get("ORCA_PLACEMENT_SEED", 1 if tag == "proposed" else 2)), tag=tag)

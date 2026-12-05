"""Static feasibility of a palm-down fingertip pinch with the simulated ORCA v2 left hand.

    python precision/feasibility.py          # -> precision/out/feasibility.txt, feasibility_poses.csv

1. Reach (sampling, no IK): random joint configurations per finger -> pad point and pad normal
   (pad point = palm-side surface of the tip collision hull, PAD_BACK_MM from the distal end).
2. Pinch poses: thumb + index (2-finger) or thumb + index + middle (3-finger) configurations whose pads lie
   on opposite faces of a cube of side 34-40 mm resting on the table (the Stage-A object range): pads at
   the same height (+-3 mm), horizontal gap = the cube side, pad normals within PAD_MAX_DEG of the pinch
   axis. Each candidate is then checked in MuJoCo with the cube placed there: the cube touches only the
   distal X_MM of the pinching tips, at most 2 mm deep, and the hand does not touch the table.
3. Forces, per valid pose (quasi-static; MuJoCo's own Jacobians and gravity terms):
      actuator torque needed    tau = qfrc_bias + J^T (N n + F z)     (N normal push, F upward friction load)
      actuator torque possible  max(-cap, kp (ctrl_min - q)) <= tau <= min(cap, kp (ctrl_max - q))
   with |F| <= mu N per contact (pyramidal cone, vertical tangent) and thumb N = sum of the opposing
   fingers' N. Gives the largest normal force per finger and the heaviest cube each pose can hold per mu.

Assumptions: rigid static contact at the measured contact point; force direction = the cube face normal;
friction load shared freely between fingers; joint frictionloss and joint-limit torques ignored
(conservative); torques act at the joints (the sim has no tendons). Nothing about closing, slip or spin
dynamics: that is Phase 2.
"""

from __future__ import annotations

import csv
import itertools
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hand_geometry import fingers, is_fingertip_point, pad_local, pad_world  # noqa: E402

G = 9.81
CAP = 0.3             # N*m, motor_force_limit of the configs
X_MM = 20.0           # distal-X rule (proposed value)
PAD_BACK_MM = 10.0    # pad point: 10 mm back from the distal end (middle of the distal-20 mm region)
PAD_MAX_DEG = 60.0    # pad normal within this angle of the push direction (pad, not side/back of the tip)
TABLE_Z = 0.110
SIDES_MM = (34, 37, 40)
MUS = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2)
N_SAMPLES = 60_000
OUT = Path(__file__).resolve().parent / "out"


def sample_pads(m, d, f, n, rng):
    lo, hi = m.jnt_range[f.joints, 0], m.jnt_range[f.joints, 1]
    Q = rng.uniform(lo, hi, size=(n, len(f.joints)))
    loc = pad_local(f, PAD_BACK_MM)
    P, Nn = np.zeros((n, 3)), np.zeros((n, 3))
    X, R = np.zeros((n, 3)), np.zeros((n, 3, 3))
    for k, q in enumerate(Q):
        d.qpos[f.qpos] = q
        mujoco.mj_kinematics(m, d)
        P[k], Nn[k] = pad_world(d, f, loc)
        X[k], R[k] = d.xpos[f.tip_body], d.xmat[f.tip_body].reshape(3, 3)
    keep = (P[:, 2] > TABLE_Z + 0.002) & (P[:, 2] < TABLE_Z + 0.045)
    return dict(Q=Q[keep], P=P[keep], N=Nn[keep], X=X[keep], R=R[keep])


def support(f, X, R, direction):
    """Exact furthest point of the tip's convex collision hull along `direction` (a hull vertex),
    and its body-frame z (for the distal-X rule)."""
    w = f.verts @ (R.T @ direction)
    k = int(np.argmax(w))
    return X + R @ f.verts[k], float(f.verts[k, 2])


def finger_terms(m, d, f, point, n_in):
    jacp = np.zeros((3, m.nv))
    mujoco.mj_jac(m, d, jacp, None, point, f.tip_body)
    J = jacp[:, f.dofs]
    q = d.qpos[f.qpos]
    kp = m.actuator_gainprm[f.actuators, 0]
    cmin, cmax = m.actuator_ctrlrange[f.actuators].T
    return dict(b=d.qfrc_bias[f.dofs].copy(), aN=J.T @ n_in, aF=J.T @ np.array([0, 0, 1.0]),
                lo=np.maximum(-CAP, kp * (cmin - q)), hi=np.minimum(CAP, kp * (cmax - q)))


def fmax(t, N, mu):
    """Largest upward load this finger can carry while pushing with normal force N (-inf if impossible)."""
    lo_F, hi_F = -mu * N, mu * N
    rl = t["lo"] - t["b"] - N * t["aN"]
    rh = t["hi"] - t["b"] - N * t["aN"]
    for a, l, h in zip(t["aF"], rl, rh):
        if abs(a) < 1e-9:
            if l > 0 or h < 0:
                return -np.inf
        elif a > 0:
            lo_F, hi_F = max(lo_F, l / a), min(hi_F, h / a)
        else:
            lo_F, hi_F = max(lo_F, h / a), min(hi_F, l / a)
    return hi_F if hi_F >= lo_F else -np.inf


def nmax(t):
    Ns = np.linspace(0, 20, 801)
    ok = [N for N in Ns if fmax(t, N, 0.0) > -np.inf]
    return max(ok) if ok else 0.0


def max_mass_g(terms, opp, mu, Ns=np.linspace(0, 6, 61)):
    """Heaviest cube (g): the thumb pushes with the sum of the opposing fingers' normal forces."""
    if len(opp) == 1:
        W = max(fmax(terms["thumb"], N, mu) + fmax(terms[opp[0]], N, mu) for N in Ns)
    else:
        fa = [fmax(terms[opp[0]], N, mu) for N in Ns]
        fb = [fmax(terms[opp[1]], N, mu) for N in Ns]
        W = -np.inf
        for a, b in itertools.product(range(len(Ns)), range(len(Ns))):
            if a + b < len(Ns) and fa[a] > -np.inf and fb[b] > -np.inf:
                W = max(W, fmax(terms["thumb"], Ns[a] + Ns[b], mu) + fa[a] + fb[b])
    return max(0.0, W) / G * 1000


def check_scene(e, F, pinchers, q, c, yaw, side):
    """Set the hand pose and a cube of `side` at c; check contacts. Returns (ok, reason, contacts)."""
    m, d = e.model, e.data
    mujoco.mj_resetData(m, d)
    d.qpos[:] = e._open_qpos
    for name in ("index", "middle", "ring", "pinky"):
        d.qpos[F[name].qpos] = 0.0                     # non-pinching fingers straight, above the cube
    for name in pinchers:
        d.qpos[F[name].qpos] = q[name]
    m.geom_size[e._obj_geom] = [side / 2] * 3
    m.geom_rbound[e._obj_geom] = side / 2 * np.sqrt(3)
    m.geom_aabb[e._obj_geom] = [0, 0, 0, side / 2, side / 2, side / 2]
    d.qpos[e._obj_qpos : e._obj_qpos + 3] = c
    d.qpos[e._obj_qpos + 3 : e._obj_qpos + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    mujoco.mj_forward(m, d)
    tip_of = {F[n].tip_geom: n for n in pinchers}
    contacts = {}
    for i in range(d.ncon):
        con = d.contact[i]
        g1, g2 = con.geom1, con.geom2
        if e._obj_geom in (g1, g2):
            other = g2 if g1 == e._obj_geom else g1
            if e._is_table_geom[other]:
                continue
            if other not in tip_of:
                return False, "cube touches a non-pinching link", None
            n = tip_of[other]
            if not is_fingertip_point(d, F[n], con.pos, X_MM):
                return False, "cube touches a tip outside the distal 20 mm", None
            if con.dist < -0.001:
                return False, "tip > 1 mm inside the cube", None
            if n not in contacts or con.dist < contacts[n][0]:
                contacts[n] = (con.dist, con.pos.copy())
        elif (e._is_hand_geom[g1] and e._is_table_geom[g2]) or (e._is_hand_geom[g2] and e._is_table_geom[g1]):
            return False, "hand touches the table", None
    if len(contacts) < len(pinchers):
        return False, "a pinching tip does not touch its face", None
    return True, "ok", contacts


def main() -> None:
    from orca_sim import OrcaHandGrasp

    OUT.mkdir(exist_ok=True)
    e = OrcaHandGrasp(side="left", motor_force_limit=CAP)
    e.reset(seed=0)
    m, d = e.model, e.data
    F = fingers(m, "left")
    rng = np.random.default_rng(0)
    mujoco.mj_resetData(m, d)
    d.qpos[:] = e._open_qpos
    S = {n: sample_pads(m, d, F[n], N_SAMPLES, rng) for n in ("thumb", "index", "middle")}
    cos_max = np.cos(np.radians(PAD_MAX_DEG))
    lines = [f"samples per finger {N_SAMPLES}; pads at cube height: " + ", ".join(f"{n} {len(S[n]['Q'])}" for n in S)]
    rows = []
    for mode in ("2f", "3f"):
        T, I, M = S["thumb"], S["index"], S["middle"]
        cand, reasons = [], {}

        def bump(k):
            reasons[k] = reasons.get(k, 0) + 1

        for a in rng.permutation(len(T["P"]))[:8000]:
            dv = I["P"] - T["P"][a]
            hor = np.linalg.norm(dv[:, :2], axis=1)
            sel = (np.abs(dv[:, 2]) < 0.006) & (hor > SIDES_MM[0] / 1000 - 0.008) & (hor < SIDES_MM[-1] / 1000 + 0.008)
            for b in np.nonzero(sel)[0][:4]:
                u0 = np.arctan2(dv[b, 1], dv[b, 0])
                for dyaw in np.radians([-20, -10, 0, 10, 20]):
                    yaw = u0 + dyaw
                    u = np.array([np.cos(yaw), np.sin(yaw), 0.0])
                    v = np.array([-u[1], u[0], 0.0])
                    if T["N"][a] @ u < cos_max or -(I["N"][b] @ u) < cos_max:
                        bump("pad not facing the face")
                        continue
                    st, zt = support(F["thumb"], T["X"][a], T["R"][a], u)
                    si, zi = support(F["index"], I["X"][b], I["R"][b], -u)
                    side = (si - st) @ u
                    if not SIDES_MM[0] / 1000 <= side <= SIDES_MM[-1] / 1000:
                        bump("gap not a 34-40 mm cube")
                        continue
                    if zt < F["thumb"].z_tip - X_MM / 1000 or zi < F["index"].z_tip - X_MM / 1000:
                        bump("touching point outside the distal 20 mm")
                        continue
                    pts = [st, si]
                    q = {"thumb": T["Q"][a], "index": I["Q"][b]}
                    pinchers = ["thumb", "index"]
                    if mode == "3f":
                        dm = M["P"] - si
                        pre = np.nonzero((np.abs(dm @ u) < 0.008) & (np.abs(dm[:, 2]) < 0.006)
                                         & (np.abs(dm @ v) > 0.010) & (np.abs(dm @ v) < side - 0.008)
                                         & (-(M["N"] @ u) > cos_max))[0]
                        found = None
                        for c_ in pre[:200]:
                            sm, zm = support(F["middle"], M["X"][c_], M["R"][c_], -u)
                            if abs((sm - si) @ u) < 0.0007 and zm >= F["middle"].z_tip - X_MM / 1000:
                                found = (c_, sm)
                                break
                        if found is None:
                            bump("no middle tip on the same face")
                            continue
                        q["middle"] = M["Q"][found[0]]
                        pts.append(found[1])
                        pinchers = ["thumb", "index", "middle"]
                    pts = np.array(pts)
                    lat = pts @ v
                    if lat.max() - lat.min() > side - 0.006:
                        bump("contacts too far apart along the face")
                        continue
                    zc = pts[:, 2]
                    if zc.min() < TABLE_Z + 0.002 or zc.max() > TABLE_Z + side - 0.002:
                        bump("contact above/below the cube")
                        continue
                    centre = st + (side / 2) * u + ((lat.max() + lat.min()) / 2 - st @ v) * v
                    c = np.array([centre[0], centre[1], TABLE_Z + side / 2])
                    ok, why, contacts = check_scene(e, F, pinchers, q, c, yaw, side)
                    bump(why)
                    if ok:
                        cand.append((pinchers, q, c, yaw, u, contacts, side))
                    break
        side_mm = "34-40"
        lines.append(f"\n== {mode}, cube side {side_mm} mm: {len(cand)} valid pinch poses; checks: {reasons}")
        for pinchers, q, c, yaw, u, contacts, side in cand:
            check_scene(e, F, pinchers, q, c, yaw, side)     # restore this pose in d (forward computed)
            terms = {n: finger_terms(m, d, F[n], contacts[n][1], u if n == "thumb" else -u) for n in pinchers}
            r = dict(mode=mode, side_mm=round(side * 1000, 1), cx=c[0], cy=c[1], pinch_dir_deg=np.degrees(yaw),
                     contact_height_mm=1000 * (np.mean([contacts[n][1][2] for n in pinchers]) - TABLE_Z))
            for n in pinchers:
                r[f"Nmax_{n}"] = nmax(terms[n])
            for mu in MUS:
                r[f"mmax_g_mu{mu}"] = max_mass_g(terms, pinchers[1:], mu)
            for n in pinchers:
                r[f"q_{n}"] = np.round(q[n], 3).tolist()
            rows.append(r)
        rs = [r for r in rows if r["mode"] == mode]
        if not rs:
            continue
        A = lambda k: np.array([r[k] for r in rs])  # noqa: E731
        lines.append(f"   cube side {A('side_mm').min():.1f}..{A('side_mm').max():.1f} mm (median {np.median(A('side_mm')):.1f})")
        lines.append(f"   cube centre x {A('cx').min():.3f}..{A('cx').max():.3f}, y {A('cy').min():.3f}..{A('cy').max():.3f}; "
                     f"pinch direction {A('pinch_dir_deg').min():.0f}..{A('pinch_dir_deg').max():.0f} deg; "
                     f"contact height {A('contact_height_mm').min():.0f}..{A('contact_height_mm').max():.0f} mm above the table")
        for n in rs[0]:
            if n.startswith("Nmax_"):
                lines.append(f"   {n:12s} (N): median {np.median(A(n)):.2f}, best {A(n).max():.2f}")
        lines.append("   heaviest cube (g) per mu: median over poses | best pose | share of poses holding 150 g with safety x2")
        for mu in MUS:
            v = A(f"mmax_g_mu{mu}")
            lines.append(f"     mu {mu:.1f}: {np.median(v):5.0f} | {v.max():5.0f} | {np.mean(v >= 300):.0%}")
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k.startswith(("Nmax", "mmax", "q_")), k))
    with open(OUT / "feasibility_poses.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    txt = "\n".join(lines)
    (OUT / "feasibility.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()

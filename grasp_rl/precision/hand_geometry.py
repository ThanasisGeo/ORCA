"""Fingertip geometry of the simulated ORCA v2 hand, for precision-grasp work.

- finger lookup (tip body, joints, collision geom) by joint name, so it works for both hands
- the distal-X contact rule: a contact is a *fingertip* contact if the contact point lies in
  the last X mm of the tip link, measured along the link's long axis (body-frame z)
- pad points and pad normals (palm side = -x in the tip link frame)
- a small damped-least-squares IK that puts a pad point on a target with a target normal

Nothing here changes the model. See DECISIONS.md for the definitions these implement.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

FINGER_PREFIX = {"thumb": "t", "index": "i", "middle": "m", "ring": "r", "pinky": "p"}
FINGER_JOINTS = {
    "thumb": ["t-cmc", "t-abd", "t-mcp", "t-pip"],
    "index": ["i-abd", "i-mcp", "i-pip"],
    "middle": ["m-abd", "m-mcp", "m-pip"],
    "ring": ["r-abd", "r-mcp", "r-pip"],
    "pinky": ["p-abd", "p-mcp", "p-pip"],
}
PALMAR_LOCAL = np.array([-1.0, 0.0, 0.0])  # palm-side direction in every tip-link frame (checked: +flexion moves the tip to -x)


@dataclass
class Finger:
    name: str
    tip_body: int
    tip_geom: int                 # the tip link's collision geom
    joints: list[int]             # joint ids, proximal -> distal
    qpos: np.ndarray              # qpos addresses
    dofs: np.ndarray              # dof addresses
    actuators: np.ndarray         # actuator ids driving these joints
    z_tip: float                  # distal end of the collision hull along body z (m)
    verts: np.ndarray             # collision-mesh vertices in the body frame


def _geom_verts_in_body(m: mujoco.MjModel, g: int) -> np.ndarray:
    mid = m.geom_dataid[g]
    v = m.mesh_vert[m.mesh_vertadr[mid] : m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, m.geom_quat[g])
    return v @ R.reshape(3, 3).T + m.geom_pos[g]


def fingers(m: mujoco.MjModel, side: str = "left") -> dict[str, Finger]:
    out = {}
    act_joint = m.actuator_trnid[:, 0]
    for name, jnames in FINGER_JOINTS.items():
        jids = [m.joint(f"{side}_{j}").id for j in jnames]
        tip_body = int(m.jnt_bodyid[jids[-1]])
        geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == tip_body and m.geom_contype[g]]
        assert len(geoms) == 1, (name, geoms)
        verts = _geom_verts_in_body(m, geoms[0])
        out[name] = Finger(
            name=name,
            tip_body=tip_body,
            tip_geom=geoms[0],
            joints=jids,
            qpos=np.array([m.jnt_qposadr[j] for j in jids]),
            dofs=np.array([m.jnt_dofadr[j] for j in jids]),
            actuators=np.array([int(np.nonzero(act_joint == j)[0][0]) for j in jids]),
            z_tip=float(verts[:, 2].max()),
            verts=verts,
        )
    return out


def hull_vertices(m: mujoco.MjModel, f: Finger) -> np.ndarray:
    """Vertices of the tip's convex collision hull (MuJoCo's own hull), body frame."""
    mid = m.geom_dataid[f.tip_geom]
    adr = m.mesh_graphadr[mid]
    nv = m.mesh_graph[adr]
    ids = m.mesh_graph[adr + 2 + nv : adr + 2 + 2 * nv]
    v = m.mesh_vert[m.mesh_vertadr[mid] + ids]
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, m.geom_quat[f.tip_geom])
    return v @ R.reshape(3, 3).T + m.geom_pos[f.tip_geom]


def support_points(hull: np.ndarray, X: np.ndarray, R: np.ndarray, direction: np.ndarray):
    """Furthest hull point along `direction` for many tip poses at once.
    X (n,3), R (n,3,3) -> world points (n,3), body-frame points (n,3)."""
    dl = np.einsum("nji,j->ni", R, direction)          # direction in each body frame
    k = np.argmax(hull @ dl.T, axis=0)                   # best vertex per pose
    local = hull[k]
    return X + np.einsum("nij,nj->ni", R, local), local


# ---------------------------------------------------------------- distal-X rule
def contact_local_z(d: mujoco.MjData, f: Finger, point: np.ndarray) -> float:
    R = d.xmat[f.tip_body].reshape(3, 3)
    return float((R.T @ (point - d.xpos[f.tip_body]))[2])


def is_fingertip_point(d: mujoco.MjData, f: Finger, point: np.ndarray, x_mm: float) -> bool:
    """Distal-X rule: contact point within the last x_mm of the tip link (body-frame z)."""
    return contact_local_z(d, f, point) >= f.z_tip - x_mm / 1000.0


# ---------------------------------------------------------------- pad point / normal
def pad_local(f: Finger, back_mm: float = 10.0) -> np.ndarray:
    """A point on the palm-side surface of the collision hull, back_mm from the distal end."""
    z = f.z_tip - back_mm / 1000.0
    band = f.verts[np.abs(f.verts[:, 2] - z) < 0.004]
    return np.array([band[:, 0].min(), 0.0, z])


def pad_world(d: mujoco.MjData, f: Finger, local: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    R = d.xmat[f.tip_body].reshape(3, 3)
    return d.xpos[f.tip_body] + R @ local, R @ PALMAR_LOCAL


# ---------------------------------------------------------------- IK
def solve_pad_ik(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    f: Finger,
    target: np.ndarray,
    target_normal: np.ndarray,
    local: np.ndarray,
    normal_weight: float = 0.02,
    iters: int = 300,
    restarts: int = 6,
    rng: np.random.Generator | None = None,
    q0: np.ndarray | None = None,
) -> tuple[np.ndarray, float, float]:
    """Joint angles for finger f so the pad point reaches `target` with pad normal ~ target_normal.

    Task-priority damped least squares, joint-limited: the position comes first; the normal is
    improved only in the position task's null space (scaled by normal_weight; 0 = position only).
    Among restarts, the solutions within 0.5 mm of the target are ranked by normal error.
    Writes the best solution into d.qpos. Returns (q, position error m, normal angle error rad).
    """
    rng = rng or np.random.default_rng(0)
    lo, hi = m.jnt_range[f.joints, 0], m.jnt_range[f.joints, 1]
    jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    k = len(f.joints)
    best = (None, np.inf, np.inf, (np.inf, np.inf))
    for r in range(restarts):
        if r == 0:
            q = (lo + hi) / 2 if q0 is None else np.clip(q0, lo, hi)
        else:
            q = rng.uniform(lo, hi)
        for _ in range(iters):
            d.qpos[f.qpos] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            p, n = pad_world(d, f, local)
            mujoco.mj_jac(m, d, jacp, jacr, p, f.tip_body)
            Jp = jacp[:, f.dofs]
            Jn = -np.cross(n, jacr[:, f.dofs].T).T  # d n / dq = omega x n
            Jp_pinv = Jp.T @ np.linalg.inv(Jp @ Jp.T + 1e-6 * np.eye(3))
            dq = Jp_pinv @ (target - p)
            if normal_weight > 0:
                Nproj = np.eye(k) - Jp_pinv @ Jp
                JnN = Jn @ Nproj
                dq += normal_weight * 50 * Nproj @ (JnN.T @ np.linalg.solve(JnN @ JnN.T + 1e-3 * np.eye(3), target_normal - n))
            q = np.clip(q + np.clip(dq, -0.2, 0.2), lo, hi)
        d.qpos[f.qpos] = q
        mujoco.mj_kinematics(m, d)
        p, n = pad_world(d, f, local)
        pe = float(np.linalg.norm(target - p))
        ne = float(np.arccos(np.clip(n @ target_normal, -1, 1)))
        cost = (0.0, ne) if pe < 0.0005 else (pe, ne)
        if cost < best[3]:
            best = (q.copy(), pe, ne, cost)
    d.qpos[f.qpos] = best[0]
    mujoco.mj_kinematics(m, d)
    return best[0], best[1], best[2]

"""Static wrist torque of the palm-down hand (original scene, wrist at 0): hand weight + a cube held in the pinch.

    python precision/wrist_torque.py

tau = sum_i m_i ((r_i - p) x g) . a over the bodies distal to the wrist joint, plus the cube (mass at its centre,
as placed by each of the 34 R2/R4 pinch poses). p, a: wrist joint anchor and axis. The pinch forces are internal to
hand + cube, so they do not enter. Cross-checked against MuJoCo's qfrc_bias with no cube.
"""
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simval import load_poses, make_env, place  # noqa: E402
from hand_geometry import fingers  # noqa: E402
from placement import OUT  # noqa: E402

CUBE_KG = (0.0, 0.050, 0.150)
e = make_env(False)
m, d = e.model, e.data
F = fingers(m, "left")
j = m.joint("left_wrist").id
dof = m.jnt_dofadr[j]
wbody = m.jnt_bodyid[j]
def _below_wrist(b):
    while b != 0:
        if b == wbody:
            return True
        b = m.body_parentid[b]
    return False


sub = [b for b in range(m.nbody) if _below_wrist(b)]
g = m.opt.gravity


def tau(cube_kg):
    p, a = d.xanchor[j], d.xaxis[j]
    t = sum(m.body_mass[b] * np.cross(d.xipos[b] - p, g) @ a for b in sub)
    return t + cube_kg * np.cross(d.xpos[e._obj_body] - p, g) @ a


lines = [f"hand mass distal to the wrist: {m.body_mass[sub].sum():.3f} kg ({len(sub)} bodies)"]
mujoco.mj_resetData(m, d)
d.qpos[:] = e._open_qpos
mujoco.mj_forward(m, d)
lines.append(f"open pose, no cube: tau = {tau(0):+.3f} N*m; MuJoCo qfrc_bias at the wrist {d.qfrc_bias[dof]:+.3f} N*m")
res = {c: [] for c in CUBE_KG}
for p in load_poses():
    place(e, F, p["q"], p["c"], p["yaw"], p["side"])
    for c in CUBE_KG:
        res[c].append(abs(tau(c)))
for c in CUBE_KG:
    r = np.array(res[c])
    lines.append(f"34 pinch poses, cube {c * 1000:3.0f} g: |tau| median {np.median(r):.3f}, max {r.max():.3f} N*m")
T = max(res[0.150])
lines.append(f"T_static (hand + 150 g, worst pose) = {T:.3f} N*m; with a 2x margin for acceleration and "
             f"squeeze transients: >= {2 * T:.2f} N*m (the sim's cap is 0.30 N*m)")
txt = "\n".join(lines)
print(txt)
(OUT / "wrist_torque.txt").write_text(txt + "\n")

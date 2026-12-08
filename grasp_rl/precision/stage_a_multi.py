"""Multi-Object Stage A environment with Object Curriculum (M0 -> M3) and Unseen shapes.

Reuses the precision-grasp physics (locked wrist, pad meshes, D12 contact settings, .mjb cache,
D3 table lowering, amended D6 rule 3, D10 metrics) and adds:
  - multi-primitive geometry switching (box, cylinder, capsule, sphere, ellipsoid);
  - exact analytical obj_bottom() for every primitive;
  - fast differential-IK adaptive scripted pinch (<0.5 ms/reset) + +-0.25 rad residual;
  - 115-d observation (D11 111-d with anisotropic half-extents + 4 shape-agnostic descriptors);
  - cumulative weighted Object Curriculum stages M0..M3 + held-out UNSEEN evaluation set.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

sys.path.insert(0, str(Path(__file__).resolve().parent))
from orca_sim.grasp_objects import (  # noqa: E402
    GEOM_TYPES,
    ObjectSpec,
    bounding_radius,
    half_extents,
    solid_inertia,
    to_geom_size,
)
from hand_geometry import PALMAR_LOCAL, fingers, pad_local, pad_world  # noqa: E402
from stage_a import (  # noqa: E402
    CAP,
    DT,
    EP_STEPS,
    F_MAX,
    F_MIN,
    FINGER_ORDER,
    H_LIFT,
    HOLD0,
    LIB_DIR,
    LOWER_DEPTH,
    LOWER_START,
    PAD_COS,
    SCRIPT_DEFAULT,
    TABLE_Z,
    XS,
    _longest,
    _quat_yaw,
)

# ---------------------------------------------------------------- object catalogue (all heights <= 40 mm)
MULTI_OBJECTS: dict[str, ObjectSpec] = {
    s.name: s
    for s in [
        # M0: Anchor
        ObjectSpec("cube",             "box",       ((0.016, 0.020), (0.016, 0.020), (0.016, 0.020))),
        # M1: Anisotropic boxes
        ObjectSpec("rect_bar",         "box",       ((0.012, 0.016), (0.022, 0.032), (0.015, 0.019))),
        ObjectSpec("flat_box",         "box",       ((0.016, 0.021), (0.016, 0.021), (0.011, 0.014))),
        ObjectSpec("narrow_box",       "box",       ((0.012, 0.015), (0.014, 0.018), (0.016, 0.020))),
        # M2: 1D curved (rolling risk)
        ObjectSpec("cylinder_upright", "cylinder",  ((0.014, 0.019), (0.015, 0.020))),
        ObjectSpec("cylinder_lying",   "cylinder",  ((0.014, 0.018), (0.020, 0.028)), upright=False),
        # M3: 3D curved + smaller scale
        ObjectSpec("sphere",           "sphere",    ((0.015, 0.020),)),
        ObjectSpec("small_cube",       "box",       ((0.012, 0.016), (0.012, 0.016), (0.012, 0.016))),
        # Held-out UNSEEN test shapes (never used in training)
        ObjectSpec("ellipsoid",        "ellipsoid", ((0.015, 0.019), (0.020, 0.025), (0.015, 0.018))),
        ObjectSpec("capsule_lying",    "capsule",   ((0.014, 0.018), (0.010, 0.016)), upright=False),
        ObjectSpec("thin_flat",        "box",       ((0.016, 0.020), (0.016, 0.020), (0.009, 0.011))),
        ObjectSpec("extra_narrow",     "box",       ((0.010, 0.012), (0.018, 0.025), (0.015, 0.019))),
    ]
}

# Cumulative Object + Physics Curriculum stages
CURRICULUM_STAGES: dict[str, dict[str, Any]] = {
    "M0": dict(
        prev=[],
        new=["cube"],
        mass=(0.020, 0.100),
        mu=(0.80, 1.20),
    ),
    "M1": dict(
        prev=["cube"],
        new=["rect_bar", "flat_box", "narrow_box"],
        mass=(0.020, 0.130),
        mu=(0.65, 1.20),
    ),
    "M2": dict(
        prev=["cube", "rect_bar", "flat_box", "narrow_box"],
        new=["cylinder_upright", "cylinder_lying"],
        mass=(0.020, 0.150),
        mu=(0.55, 1.20),
    ),
    "M3": dict(
        prev=["cube", "rect_bar", "flat_box", "narrow_box", "cylinder_upright", "cylinder_lying"],
        new=["sphere", "small_cube"],
        mass=(0.020, 0.150),
        mu=(0.50, 1.20),
    ),
    "UNSEEN": dict(
        prev=[],
        new=["ellipsoid", "capsule_lying", "thin_flat", "extra_narrow"],
        mass=(0.020, 0.150),
        mu=(0.50, 1.20),
    ),
}

# D16 amended + D21 asymmetric force band (prevents grip relaxation & slip on curved shapes)
REWARD_MULTI_DEFAULT = dict(
    hold=1.0,
    tip_contact=0.2,
    nonprec=-1.0,
    band_lo=-0.5,
    band_hi=-0.02,
    slip=-0.6,
    spin=-0.25,
    tilt=-0.8,
    action_rate=-0.05,
    drop=-20.0,
    success=20.0,
)


def exact_obj_bottom(pos: np.ndarray, R: np.ndarray, shape: str, size: np.ndarray) -> float:
    """Exact lowest world-z point of any MuJoCo primitive."""
    z = float(pos[2])
    r2 = R[2]
    if shape == "box":
        return z - float(np.abs(r2) @ size)
    if shape == "sphere":
        return z - float(size[0])
    if shape == "cylinder":
        r, h = float(size[0]), float(size[1])
        az = abs(float(r2[2]))
        return z - (r * np.sqrt(max(0.0, 1.0 - az * az)) + h * az)
    if shape == "capsule":
        r, h = float(size[0]), float(size[1])
        return z - (r + h * abs(float(r2[2])))
    if shape == "ellipsoid":
        return z - float(np.sqrt(np.sum((r2 * size) ** 2)))
    raise ValueError(shape)


def _pinch_half_width(spec: ObjectSpec, size: np.ndarray) -> float:
    """Half-width along the object's local x-axis (aligned with the pinch axis u)."""
    if spec.shape in ("box", "ellipsoid"):
        return float(size[0])
    return float(size[0])  # radius for sphere, cylinder, capsule


def _curvature_flags(spec: ObjectSpec) -> tuple[float, float]:
    """Continuous shape-agnostic descriptors: (horizontal curvature, vertical curvature)."""
    if spec.shape == "box":
        return 0.0, 0.0
    if spec.shape == "cylinder":
        return (1.0, 0.0) if spec.upright else (0.5, 1.0)
    if spec.shape == "capsule":
        return (1.0, 0.5) if spec.upright else (0.5, 1.0)
    if spec.shape in ("sphere", "ellipsoid"):
        return 1.0, 1.0
    return 0.0, 0.0


def _make_obj_quat(yaw: float, upright: bool) -> np.ndarray:
    quat = _quat_yaw(yaw)
    if not upright:
        q_lie = np.array([np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0, 0.0])
        mujoco.mju_mulQuat(quat, quat.copy(), q_lie)
    return quat


class StageAMultiEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(
        self,
        library: str = "library_stageA.json",
        split: str = "train",
        stage: str = "M0",
        residual_scale: float = 0.25,
        script: dict | None = None,
        reward: dict | None = None,
        render_mode: str | None = None,
        use_mjb: bool | str = False,
        new_shape_prob: float = 0.5,
    ) -> None:
        from orca_sim import OrcaHandGrasp

        assert stage in CURRICULUM_STAGES, f"unknown stage {stage}"
        kw = dict(
            side="left",
            motor_force_limit=CAP,
            wrist="locked",
            tip_collision="pad",
            render_mode=render_mode,
            camera="side",
        )
        if use_mjb:
            from scene_cache import cached_model, ensure_mjb
            with cached_model(use_mjb if isinstance(use_mjb, str) else ensure_mjb()):
                self.inner = OrcaHandGrasp(**kw)
        else:
            self.inner = OrcaHandGrasp(**kw)

        e = self.inner
        self.m, self.d = e.model, e.data
        m = self.m
        self.F = fingers(m, "left")

        # D12 contact settings
        m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        m.opt.impratio = 10.0
        m.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)
        for f in self.F.values():
            m.geom_condim[f.tip_geom] = 4
        m.geom_condim[e._obj_geom] = 4
        assert m.nu == 16, m.nu
        self.scratch = mujoco.MjData(m)

        # Load valid anchor poses from library_stageA.json
        lib = json.loads((LIB_DIR / library).read_text())
        self.raise_m = float(lib.get("hand_raise_mm", 0.0)) / 1000.0
        tb = m.body("table").id
        m.body_pos[tb][2] -= self.raise_m
        e._table_home = m.body_pos[tb].copy()
        self.table_z = TABLE_Z - self.raise_m

        all_entries = [x for x in lib["entries"] if x["split"] == split]
        self.valid_entries = [x for x in all_entries if x.get("q_thumb") is not None]
        self.by_seed = {x["seed"]: x for x in all_entries if "seed" in x and x.get("q_thumb") is not None}
        self.split = split
        self.stage = stage
        self.new_shape_prob = float(new_shape_prob)
        self.residual_scale = float(residual_scale)
        self.script = dict(SCRIPT_DEFAULT, backoff=0.15, **(script or {}))
        self.rw = dict(REWARD_MULTI_DEFAULT, **(reward or {}))
        self.render_mode = render_mode

        self.tip_geom = np.array([self.F[n].tip_geom for n in FINGER_ORDER])
        self.tip_bodies = {int(self.F[n].tip_body) for n in FINGER_ORDER}
        self.geom_finger = {int(g): i for i, g in enumerate(self.tip_geom)}
        self.pad_loc = {n: pad_local(self.F[n], 10.0) for n in FINGER_ORDER}
        self.ctrl_lo = m.actuator_ctrlrange[:, 0].copy()
        self.ctrl_hi = m.actuator_ctrlrange[:, 1].copy()

        bodies = [m.body(b).name for b in range(m.nbody)]
        self.body_cat = {}
        for b, name in enumerate(bodies):
            n = name.removeprefix("left_")
            if "Carpals" in n or "palm" in n.lower() or "Tower" in n or "mount" in n.lower() or "Wrist" in n:
                self.body_cat[b] = "palm"
            elif n.startswith("T-") and "DP" not in n:
                self.body_cat[b] = "thumb_base"
            else:
                self.body_cat[b] = "proximal"

        self.lower_speed = 0.04
        self.lower_end = LOWER_START + int(round(LOWER_DEPTH / self.lower_speed / DT))
        self.hold0 = self.lower_end
        self.ep_steps = self.hold0 + (EP_STEPS - HOLD0)

        self.action_space = spaces.Box(-1.0, 1.0, shape=(16,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(115,), dtype=np.float32)

        self.spec: ObjectSpec = MULTI_OBJECTS["cube"]
        self.obj_size = np.array([0.018, 0.018, 0.018])
        self.ext = np.array([0.018, 0.018, 0.018])
        self.init_hz = 0.018
        self.r_pinch = 0.018
        self.entry: dict[str, Any] = self.valid_entries[0]

        import ctypes
        import gc
        gc.collect()
        ctypes.CDLL("libc.so.6").malloc_trim(0)

    # ------------------------------------------------------------------ curriculum API
    def set_stage(self, stage: str) -> None:
        if stage not in CURRICULUM_STAGES:
            raise ValueError(f"unknown stage '{stage}', available: {list(CURRICULUM_STAGES)}")
        self.stage = stage

    def _pick_shape(self, rng: np.random.Generator, seed: int | None, options: dict) -> ObjectSpec:
        if "shape" in options:
            return MULTI_OBJECTS[options["shape"]]
        st = CURRICULUM_STAGES[self.stage]
        if self.split == "train":
            if st["prev"] and rng.random() >= self.new_shape_prob:
                name = st["prev"][int(rng.integers(len(st["prev"])))]
            else:
                name = st["new"][int(rng.integers(len(st["new"])))]
            return MULTI_OBJECTS[name]
        # Evaluation: cycle evenly and deterministically across all shapes of the stage
        pool = st["prev"] + st["new"]
        idx = int(seed if seed is not None else rng.integers(len(pool))) % len(pool)
        return MULTI_OBJECTS[pool[idx]]

    def _sample_size(self, spec: ObjectSpec, rng: np.random.Generator) -> np.ndarray:
        if spec.name in ("cube", "small_cube"):
            lo, hi = spec.size[0]
            s = float(rng.uniform(lo, hi))
            return np.array([s, s, s], dtype=np.float64)
        return np.array(
            [float(rng.uniform(s[0], s[1])) if isinstance(s, tuple) else float(s) for s in spec.size],
            dtype=np.float64,
        )

    # ------------------------------------------------------------------ geometry & fast adaptive script
    def _set_primitive(self, spec: ObjectSpec, size: np.ndarray, mass: float, mu: float) -> None:
        m, d, e = self.m, self.d, self.inner
        g, b = e._obj_geom, e._obj_body
        ext = half_extents(spec.shape, size)
        m.geom_type[g] = GEOM_TYPES[spec.shape]
        m.geom_size[g] = to_geom_size(spec.shape, size)
        m.geom_aabb[g] = np.concatenate([np.zeros(3), ext])
        m.geom_rbound[g] = bounding_radius(spec.shape, size)
        m.geom_friction[g, 0] = mu
        m.body_mass[b] = mass
        m.body_inertia[b] = solid_inertia(spec.shape, size, mass)
        mujoco.mj_setConst(m, d)
        self.spec = spec
        self.obj_size = size
        self.ext = ext
        self.init_hz = float(ext[1] if not spec.upright else ext[2])
        self.r_pinch = _pinch_half_width(spec, size)

    def _open_target(self) -> np.ndarray:
        e, F = self.inner, self.F
        open_t = e._open_qpos[e._act_qpos].copy()
        for n in ("index", "middle", "ring", "pinky"):
            open_t[F[n].actuators] = 0.0
        return open_t

    def _place(self, d: mujoco.MjData, qhand: dict[str, np.ndarray], c: np.ndarray, quat: np.ndarray) -> None:
        e = self.inner
        mujoco.mj_resetData(self.m, d)
        d.qpos[:] = e._open_qpos
        for n in ("index", "middle", "ring", "pinky"):
            d.qpos[self.F[n].qpos] = 0.0
        for n, q in qhand.items():
            d.qpos[self.F[n].qpos] = q
        d.qpos[e._obj_qpos : e._obj_qpos + 3] = c
        d.qpos[e._obj_qpos + 3 : e._obj_qpos + 7] = quat
        d.mocap_pos[e._table_mocap] = e._table_home
        mujoco.mj_forward(self.m, d)

    def _adaptive_script_targets(
        self, entry: dict[str, Any], rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """Adapt a valid cube anchor pose to the current primitive's width & height."""
        e, m, F, sd = self.inner, self.m, self.F, self.scratch
        open_t = self._open_target()

        q0 = {
            "thumb": np.array(entry["q_thumb"], dtype=np.float64),
            "index": np.array(entry["q_index"], dtype=np.float64),
        }
        c_ref = np.array(entry["c"], dtype=np.float64)
        c_obj = np.array([c_ref[0], c_ref[1], self.table_z + self.init_hz], dtype=np.float64)

        # 1. Recover the exact face normal of the anchor cube pose (yaw + k * pi/2)
        self._place(sd, q0, c_ref, _quat_yaw(entry["yaw"]))
        p_t0, _ = pad_world(sd, F["thumb"], self.pad_loc["thumb"])
        p_i0, _ = pad_world(sd, F["index"], self.pad_loc["index"])
        chord = p_i0 - p_t0
        chord[2] = 0.0

        best_k, best_dot = 0, -1e9
        for k in range(4):
            yk = entry["yaw"] + k * (np.pi / 2.0)
            uk = np.array([np.cos(yk), np.sin(yk), 0.0])
            dot = float(uk @ chord)
            if dot > best_dot:
                best_dot, best_k = dot, k
        yaw_face = float(entry["yaw"] + best_k * (np.pi / 2.0))
        quat_obj = _make_obj_quat(yaw_face, self.spec.upright)

        # 2. Gentle vertical-only IK adjustment when the primitive is shorter/taller than the anchor cube
        q_adapt = {k: v.copy() for k, v in q0.items()}
        dz_raw = float(c_obj[2] - c_ref[2])
        jacp = np.zeros((3, m.nv))
        if abs(dz_raw) > 0.0015:
            self._place(sd, q_adapt, c_obj, quat_obj)
            for n in ("thumb", "index"):
                f = F[n]
                lo, hi = self.ctrl_lo[f.actuators], self.ctrl_hi[f.actuators]
                q = q_adapt[n].copy()
                p0, _ = pad_world(sd, f, self.pad_loc[n])
                target_z = max(self.table_z + 0.011, p0[2] + np.clip(dz_raw, -0.008, 0.004))
                goal = np.array([p0[0], p0[1], target_z])
                for _ in range(6):
                    sd.qpos[f.qpos] = q
                    mujoco.mj_kinematics(m, sd)
                    mujoco.mj_comPos(m, sd)
                    p, _ = pad_world(sd, f, self.pad_loc[n])
                    err = goal - p
                    if float(np.linalg.norm(err)) < 0.0005:
                        break
                    mujoco.mj_jac(m, sd, jacp, None, p, f.tip_body)
                    Jp = jacp[:, f.dofs]
                    dq = Jp.T @ np.linalg.solve(Jp @ Jp.T + 1e-4 * np.eye(3), err)
                    q = np.clip(q + np.clip(dq, -0.08, 0.08), lo, hi)
                q_adapt[n] = q

        # 3. Self-centering inward direction J^T(c_obj - p) + bracketed surface seating
        self._place(sd, q_adapt, c_obj, quat_obj)
        pre, con, clo = open_t.copy(), open_t.copy(), open_t.copy()
        for n in ("thumb", "index"):
            f = F[n]
            lo, hi = self.ctrl_lo[f.actuators], self.ctrl_hi[f.actuators]
            p, _ = pad_world(sd, f, self.pad_loc[n])
            v = c_obj - p
            v[2] = 0.0
            nrm = v / (np.linalg.norm(v) + 1e-12)
            mujoco.mj_jac(m, sd, jacp, None, p, f.tip_body)
            dvec = jacp[:, f.dofs].T @ nrm
            dvec = dvec / (np.abs(dvec).max() + 1e-12)

            def _gdist(shift: float) -> float:
                sd.qpos[f.qpos] = np.clip(q_adapt[n] + shift * dvec, lo, hi)
                mujoco.mj_kinematics(m, sd)
                return float(mujoco.mj_geomDistance(m, sd, f.tip_geom, e._obj_geom, 0.05, None))

            d0 = _gdist(0.0)
            q_c = q_adapt[n].copy()
            if d0 > 0.0003:
                # March inward in 0.05 rad steps until first contact, then bisect
                s_prev, s_hit = 0.0, None
                for step_i in range(1, 10):
                    s_cur = 0.05 * step_i
                    if _gdist(s_cur) <= 0.0:
                        s_hit = s_cur
                        break
                    s_prev = s_cur
                if s_hit is not None:
                    a_s, b_s = s_prev, s_hit
                    for _ in range(8):
                        mid = 0.5 * (a_s + b_s)
                        if _gdist(mid) > 0.0:
                            a_s = mid
                        else:
                            b_s = mid
                    q_c = np.clip(q_adapt[n] + b_s * dvec, lo, hi)
                else:
                    q_c = np.clip(q_adapt[n] + 0.35 * dvec, lo, hi)
            elif d0 < -0.0008:
                # March outward in 0.05 rad steps until clear, then bisect back to touch
                s_prev, s_clear = 0.0, None
                for step_i in range(1, 8):
                    s_cur = -0.05 * step_i
                    if _gdist(s_cur) >= 0.0:
                        s_clear = s_cur
                        break
                    s_prev = s_cur
                if s_clear is not None:
                    a_s, b_s = s_clear, s_prev
                    for _ in range(8):
                        mid = 0.5 * (a_s + b_s)
                        if _gdist(mid) >= 0.0:
                            a_s = mid
                        else:
                            b_s = mid
                    q_c = np.clip(q_adapt[n] + b_s * dvec, lo, hi)

            sd.qpos[f.qpos] = q_adapt[n]
            mujoco.mj_kinematics(m, sd)

            pre[f.actuators] = np.clip(q_c - self.script["backoff"] * dvec, lo, hi)
            con[f.actuators] = q_c
            clo[f.actuators] = np.clip(q_c + self.script["offset"] * dvec, lo, hi)

        return c_obj, quat_obj, (open_t, pre, con, clo)

    def script_target(self, t: int) -> np.ndarray:
        s = self.script
        o, p, c, k = self._wp
        if t < s["t_pre"]:
            return o + ((t + 1) / s["t_pre"]) * (p - o)
        if t < s["t_contact"]:
            return p + ((t + 1 - s["t_pre"]) / (s["t_contact"] - s["t_pre"])) * (c - p)
        if t < s["t_close"]:
            return c + ((t + 1 - s["t_contact"]) / (s["t_close"] - s["t_contact"])) * (k - c)
        return k

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        options = options or {}
        rng = self.np_random

        if self.split == "train":
            entry = self.valid_entries[int(rng.integers(len(self.valid_entries)))]
        else:
            entry = self.by_seed.get(seed)
            if entry is None:
                entry = self.valid_entries[int(seed or 0) % len(self.valid_entries)]
        self.entry = entry

        st = CURRICULUM_STAGES[options.get("stage", self.stage)]
        spec = self._pick_shape(rng, seed, options)
        size = self._sample_size(spec, rng)
        mass = float(options.get("mass", rng.uniform(*st["mass"])))
        mu = float(options.get("mu", rng.uniform(*st["mu"])))
        self.mass, self.mu = mass, mu

        self._set_primitive(spec, size, mass, mu)
        c_obj, quat_obj, self._wp = self._adaptive_script_targets(entry, rng)

        e, m, d = self.inner, self.m, self.d
        self._place(d, {}, c_obj, quat_obj)
        d.ctrl[:] = self._wp[0]
        mujoco.mj_step(m, d, nstep=20)

        self.t = 0
        self.prev_res = np.zeros(16, dtype=np.float32)
        self.R_palm = d.xmat[e._palm_body].reshape(3, 3).copy()
        self.p_palm = d.xpos[e._palm_body].copy()
        self.r2_ref = d.xmat[e._obj_body].reshape(3, 3)[2].copy()
        self._metrics_init()
        self._contacts()
        return self._obs(), {}

    def step(self, action: np.ndarray):
        a = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        e, m, d = self.inner, self.m, self.d
        tgt = np.clip(self.script_target(self.t) + self.residual_scale * a, self.ctrl_lo, self.ctrl_hi)
        d.ctrl[:] = tgt

        for sub in range(5):
            k = self.t * 5 + sub + 1
            depth = float(np.clip((k * 0.002 - LOWER_START * DT) * self.lower_speed, 0.0, LOWER_DEPTH))
            d.mocap_pos[e._table_mocap] = e._table_home - [0.0, 0.0, depth]
            mujoco.mj_step(m, d)

        self.t += 1
        c = self._contacts()
        self._metrics_step(c)
        terminated = bool(self._dropped())
        truncated = self.t >= self.ep_steps
        rew = self._reward(c, a, terminated, truncated)
        self.prev_res = a

        info: dict[str, Any] = {}
        if terminated or truncated:
            info["episode_metrics"] = self._metrics_final(terminated)
            info["is_success"] = info["episode_metrics"]["success"]
        return self._obs(), rew, terminated, truncated, info

    # ------------------------------------------------------------------ physics & obs
    def table_top(self) -> float:
        return float(self.d.mocap_pos[self.inner._table_mocap][2] - self.inner._table_home[2] + self.table_z)

    def obj_bottom(self) -> float:
        R = self.d.xmat[self.inner._obj_body].reshape(3, 3)
        return exact_obj_bottom(self.d.xpos[self.inner._obj_body], R, self.spec.shape, self.obj_size)

    def _dropped(self) -> bool:
        if self.t < LOWER_START:
            return False
        return (self.t >= self.lower_end and self.obj_bottom() < self.table_top() + 0.003) or (
            self.d.xpos[self.inner._obj_body][2] < self.table_z - 0.10
        )

    def _contacts(self) -> dict[str, Any]:
        e, m, d, F = self.inner, self.m, self.d, self.F
        og, ob = e._obj_geom, e._obj_body
        f6 = np.zeros(6)
        tipF = {x: np.zeros(5) for x in XS}
        nonprec = {x: False for x in XS}
        cats: set[str] = set()
        total = 0.0
        np_seg = False
        slip_v = np.zeros(5)
        slip_w = np.zeros(5)

        vo = np.zeros(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, ob, vo, 0)
        for i in range(d.ncon):
            con = d.contact[i]
            g1, g2 = con.geom1, con.geom2
            if og not in (g1, g2):
                continue
            other = g2 if g1 == og else g1
            if e._is_table_geom[other] or not e._is_hand_geom[other]:
                continue
            mujoco.mj_contactForce(m, d, i, f6)
            fn = float(f6[0])
            if fn < 1e-9:
                continue
            total += fn
            k = self.geom_finger.get(int(other))
            if k is None:
                if fn >= F_MIN:
                    for x in XS:
                        nonprec[x] = True
                    cats.add(self.body_cat.get(int(m.geom_bodyid[other]), "proximal"))
                    if int(m.geom_bodyid[other]) not in self.tip_bodies:
                        np_seg = True
                continue
            f = F[FINGER_ORDER[k]]
            R = d.xmat[f.tip_body].reshape(3, 3)
            zl = float((R.T @ (con.pos - d.xpos[f.tip_body]))[2])
            nf = con.frame[:3] if g1 == other else -con.frame[:3]
            pad_ok = float((R @ PALMAR_LOCAL) @ nf) >= PAD_COS
            for x in XS:
                if pad_ok and zl >= f.z_tip - x / 1000.0:
                    tipF[x][k] += fn
                elif fn >= F_MIN:
                    nonprec[x] = True
                    if x == 20.0:
                        cats.add("tip_dorsal" if zl >= f.z_tip - x / 1000.0 else "tip_outside_X")
            vt = np.zeros(6)
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, f.tip_body, vt, 0)
            vrel = (vo[3:] + np.cross(vo[:3], con.pos - d.xipos[ob])) - (
                vt[3:] + np.cross(vt[:3], con.pos - d.xipos[f.tip_body])
            )
            vrel -= (vrel @ nf) * nf
            slip_v[k] += fn * float(np.linalg.norm(vrel))
            slip_w[k] += fn

        self.c = dict(
            tipF=tipF,
            nonprec=nonprec,
            cats=cats,
            total=total,
            np_seg=np_seg,
            slip=np.divide(slip_v, slip_w, out=np.zeros(5), where=slip_w > 0),
        )
        return self.c

    def _obs(self) -> np.ndarray:
        e, d, F = self.inner, self.d, self.F
        Rp, pp = self.R_palm, self.p_palm
        ob = e._obj_body
        Ro = Rp.T @ d.xmat[ob].reshape(3, 3)
        po = Rp.T @ (d.xpos[ob] - pp)
        v = d.qvel[e._obj_qvel : e._obj_qvel + 6]
        lin = Rp.T @ v[:3]
        ang = Rp.T @ (d.xmat[ob].reshape(3, 3) @ v[3:])
        pads = [Rp.T @ (pad_world(d, F[n], self.pad_loc[n])[0] - pp) - po for n in FINGER_ORDER]
        tf = self.c["tipF"][20.0]
        curv_xy, curv_z = _curvature_flags(self.spec)
        geom_desc = [curv_xy, curv_z, 2.0 * self.r_pinch, 2.0 * self.init_hz]

        obs = np.concatenate([
            d.qpos[e._act_qpos],
            d.qvel[e._act_qvel],
            self.script_target(min(self.t, self.ep_steps - 1)),
            self.prev_res,
            po,
            Ro[:, 0],
            Ro[:, 1],
            lin,
            ang,
            self.ext,
            [self.mass, self.mu],
            np.concatenate(pads),
            tf,
            (tf >= F_MIN).astype(float),
            [(Rp.T @ (np.array([0.0, 0.0, self.table_top()]) - pp))[2]],
            [self.t / self.ep_steps],
            geom_desc,
        ])
        return obs.astype(np.float32)

    # ------------------------------------------------------------------ reward & D6/D10 metrics
    def _reward(self, c: dict[str, Any], a: np.ndarray, terminated: bool, truncated: bool) -> float:
        w = self.rw
        tc = c["tipF"][20.0] >= F_MIN
        pinch = bool(tc[0] and tc[1:].any())
        lifted = self.t > LOWER_START and self.obj_bottom() >= self.table_top() + H_LIFT
        r_ratio = float(c["tipF"][20.0].sum()) / (self.mass * 9.81 / self.mu)
        on = float(self.t >= LOWER_START)
        band_term = on * (
            w["band_lo"] * min(max(0.0, 1.3 - r_ratio), 5.0)
            + w["band_hi"] * min(max(0.0, r_ratio - 3.0), 5.0)
        )
        slip = float(c["slip"].max()) * 1000.0 * DT
        spin = float(np.linalg.norm(self.d.qvel[self.inner._obj_qvel + 3 : self.inner._obj_qvel + 6]))
        r2_cur = self.d.xmat[self.inner._obj_body].reshape(3, 3)[2]
        tilt_rad = float(np.arccos(np.clip(float(np.dot(r2_cur, self.r2_ref)), -1.0, 1.0)))
        tilt_excess = min(max(0.0, tilt_rad - 0.05), 1.0)

        rew = (
            w["hold"] * float(pinch and lifted)
            + w["tip_contact"] * float(pinch)
            + w["nonprec"] * float(c["np_seg"])
            + band_term
            + w["slip"] * min(slip, 5.0) * on
            + w["spin"] * min(spin, 5.0) * on
            + w["tilt"] * tilt_excess * on
            + w["action_rate"] * float(np.sum((a - self.prev_res) ** 2))
        )
        if terminated:
            rew += w["drop"]
        if truncated and not terminated:
            rew += w["success"] * float(self._metrics_final(False, quick=True)["success"])
        return float(rew)

    def _metrics_init(self) -> None:
        self.M: dict[str, Any] = dict(steps=[], first_grasp=None, first_lift=None)

    def _metrics_step(self, c: dict[str, Any]) -> None:
        t = self.t - 1
        tc = c["tipF"][20.0] >= F_MIN
        e, d = self.inner, self.d
        lifted = self.obj_bottom() >= self.table_top() + H_LIFT
        rec = dict(
            t=t,
            tipF=c["tipF"][20.0].copy(),
            tc=tc,
            rule2=bool(tc[0] and tc[1:].any()),
            np_seg=c["np_seg"],
            cats=set(c["cats"]),
            total=c["total"],
            lifted=lifted,
            slip=c["slip"].copy(),
            pos=d.xpos[e._obj_body].copy(),
            quat=d.xquat[e._obj_body].copy(),
            w=float(np.linalg.norm(d.qvel[e._obj_qvel + 3 : e._obj_qvel + 6])),
            tilt_deg=float(np.degrees(np.arccos(np.clip(float(np.dot(d.xmat[e._obj_body].reshape(3, 3)[2], self.r2_ref)), -1.0, 1.0)))),
        )
        self.M["steps"].append(rec)
        if self.M["first_grasp"] is None and rec["rule2"]:
            self.M["first_grasp"] = t
        if self.M["first_lift"] is None and t >= LOWER_START and lifted:
            self.M["first_lift"] = t

    def _metrics_final(self, terminated: bool, quick: bool = False) -> dict[str, Any]:
        S = self.M["steps"]
        H = [s for s in S if s["t"] >= self.hold0]
        complete = len(H) == self.ep_steps - self.hold0 and not terminated
        out: dict[str, Any] = {}
        if H:
            r1 = all(s["lifted"] for s in H)
            r2 = float(np.mean([s["rule2"] for s in H]))
            r3 = float(np.mean([not s["np_seg"] for s in H]))
            r4 = all(s["total"] <= F_MAX for s in H)
            out["success"] = bool(complete and r1 and r2 >= 0.95 and r3 >= 0.95 and r4)
            out["success_strict"] = bool(complete and r1 and r2 == 1.0 and r3 == 1.0 and r4)
        else:
            out["success"] = False
            out["success_strict"] = False
        if quick:
            return out

        mg_mu = self.mass * 9.81 / self.mu
        out.update(
            shape=self.spec.name,
            geom_type=self.spec.shape,
            stage=self.stage,
            mass=self.mass,
            mu=self.mu,
            grasp_width_mm=round(2000.0 * self.r_pinch, 1),
            height_mm=round(2000.0 * self.init_hz, 1),
            terminated=bool(terminated),
            held_end=bool(not terminated and S and S[-1]["rule2"]),
            time_to_grasp=self.M["first_grasp"],
            time_to_lift=self.M["first_lift"],
        )
        if H:
            r_vals = np.array([s["tipF"].sum() for s in H]) / mg_mu
            slip = np.array([s["slip"] for s in H]).sum(axis=0) * DT * 1000.0
            ntc = np.array([s["tc"].sum() for s in H])
            q0, q1 = H[0]["quat"], H[-1]["quat"]
            qr = np.zeros(4)
            mujoco.mju_mulQuat(qr, q1, np.array([q0[0], -q0[1], -q0[2], -q0[3]]))
            out.update(
                r_mean=float(r_vals.mean()),
                total_force_max=float(max(s["total"] for s in H)),
                hold_slip_mm=float(slip.max()),
                rot_hold_deg=float(np.degrees(2.0 * np.arccos(np.clip(abs(qr[0]), 0.0, 1.0)))),
                drift_hold_mm=float(1000.0 * np.linalg.norm(H[-1]["pos"] - H[0]["pos"])),
                hold_ntips_mean=float(ntc.mean()),
                rule1_ok=bool(all(s["lifted"] for s in H)),
                rule2_frac=float(np.mean([s["rule2"] for s in H])),
                rule3seg_frac=float(np.mean([not s["np_seg"] for s in H])),
                rule4_ok=bool(all(s["total"] <= F_MAX for s in H)),
                longest_rule3seg_viol=_longest([s["np_seg"] for s in H]),
                tilt_max_deg=float(max(s["tilt_deg"] for s in H)),
            )
            for cat in ("palm", "thumb_base", "proximal"):
                out[f"hold_nonprec_{cat}"] = float(np.mean([cat in s["cats"] for s in H]))

        if out["success"]:
            phase = "none"
        elif not any(s["tc"].any() for s in S if s["t"] < LOWER_START):
            phase = "approach"
        elif not (S[LOWER_START - 1]["rule2"] if len(S) >= LOWER_START else False):
            phase = "closure"
        elif terminated and len(S) < self.hold0:
            phase = "lift"
        else:
            phase = "hold"
        out["failure_phase"] = phase
        return out
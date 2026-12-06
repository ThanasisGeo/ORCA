"""Stage A: precision pick (DECISIONS.md D3, D5, D6, D8-D12, D15).

A gym env around orca_sim's OrcaHandGrasp scene variant (locked wrist, pad mesh), with:
  - D12 contact settings (elliptic cone, condim 4 on the tips and the object, impratio 10, multi-CCD on);
  - the cube placed from a pose library (placement.py `library`): training draws a library entry;
    evaluation (D9) uses the entry computed for that exact seed;
  - the scripted thumb-index pinch (2.2) plus a 16-d residual of +-0.15 rad (D11a);
  - D3 timeline: grasp 0-1.5 s, table lowered 4 cm at 4 cm/s (1.5-2.5 s), hold window 2.5-4.0 s, 400 steps;
  - D6 success and the D10 metrics, returned in info["episode_metrics"] at the end of the episode;
  - the 111-d observation of D11.

Mass and friction come from the env's RNG (D8 curriculum stage), the placement from the library.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hand_geometry import PALMAR_LOCAL, fingers, pad_local, pad_world  # noqa: E402

TABLE_Z = 0.110
CAP = 0.3
DT = 0.01                      # env step (5 x 2 ms)
EP_STEPS = 400
LOWER_START, LOWER_END = 150, 250     # D3: 1.5 s -> 2.5 s, 0.4 mm per env step
LOWER_DEPTH = 0.04
HOLD0 = 250                    # hold window 2.5-4.0 s = steps 250..399
H_LIFT = 0.02                  # D6 rule 1
F_MIN = 0.05                   # D5/D6 contact threshold (N)
F_MAX = 10.0                   # D6 rule 4
PAD_COS = np.cos(np.radians(60.0))
XS = (15.0, 20.0, 25.0)
FINGER_ORDER = ("thumb", "index", "middle", "ring", "pinky")
STAGES = {  # D8 curriculum
    "A0": dict(mass=(0.020, 0.100), mu=(0.8, 1.2)),
    "A1": dict(mass=(0.020, 0.150), mu=(0.6, 1.2)),
    "A2": dict(mass=(0.020, 0.150), mu=(0.5, 1.2)),
}
LIB_DIR = Path(__file__).resolve().parent / "out"

# Script parameters (2.2). Times in env steps (10 ms).
SCRIPT_DEFAULT = dict(
    t_pre=40,          # open -> pre-pose (contact pose backed off along -J^T n)
    t_contact=90,      # pre-pose -> contact pose
    t_close=120,       # contact pose -> contact + offset along J^T n, then held
    backoff=0.30,      # rad (inf-norm) of the pre-pose back-off
    offset=0.075,      # rad (inf-norm) closing offset past contact (R8.2 rule)
)

REWARD_DEFAULT = dict(hold=1.0, tip_contact=0.2, nonprec=-1.0, force_band=-0.1, slip=-0.5, spin=-0.2,
                      action_rate=-0.05, drop=-20.0, success=20.0)    # D16 (PROPOSED-PILOT)


def _quat_yaw(yaw):
    return np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])


class StageAEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, library: str = "library_stageA.json", split: str = "train", stage: str = "A0",
                 residual_scale: float = 0.15, script: dict | None = None, reward: dict | None = None,
                 render_mode: str | None = None, lower_speed: float = 0.04, stageb: dict | None = None,
                 use_mjb: bool | str = False, no_script: bool = False, rule3: str = "segment",
                 robust: dict | None = None):
        from orca_sim import OrcaHandGrasp

        kw = dict(side="left", motor_force_limit=CAP, wrist="locked", tip_collision="pad", render_mode=render_mode,
                  camera="side")
        if use_mjb:   # D2 memory work: load the compiled scene variant from the .mjb cache (scene_cache.py)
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

        lib = json.loads((LIB_DIR / library).read_text())
        self.lib_region = lib["region"]
        # D8 amendment (PROVISIONAL): table and cube lowered together by hand_raise_mm; the hand stays.
        self.raise_m = float(lib.get("hand_raise_mm", 0.0)) / 1000
        tb = m.body("table").id
        m.body_pos[tb][2] -= self.raise_m
        e._table_home = m.body_pos[tb].copy()
        self.table_z = TABLE_Z - self.raise_m
        self.entries = [x for x in lib["entries"] if x["split"] == split]
        self.by_seed = {x["seed"]: x for x in self.entries if "seed" in x}
        self.split = split
        self.stage = stage
        self.residual_scale = residual_scale
        self.script = dict(SCRIPT_DEFAULT, **(script or {}))
        self.rw = dict(REWARD_DEFAULT, **(reward or {}))
        self.render_mode = render_mode

        self.tip_geom = np.array([self.F[n].tip_geom for n in FINGER_ORDER])
        # D6 rule 3 (amended 2026-12-06, option A): "segment" = only contact by a part other than a fingertip segment
        # (palm, thumb base, proximal/middle links) is non-precision; "x20" = the D19 rule (pad within X = 20 mm)
        assert rule3 in ("segment", "x20"), rule3
        self.rule3 = rule3
        # D23 robustness check (evaluation only): pose_mm / yaw_deg, act_noise (rad), delay (env steps), massmu (+-frac),
        # force_noise (N). Empty = nominal (no code path below changes anything).
        self.rb = dict(robust or {})
        self.obs_dp, self.obs_R = np.zeros(3), np.eye(3)
        self.tip_bodies = {int(self.F[n].tip_body) for n in FINGER_ORDER}
        self.geom_finger = {int(g): i for i, g in enumerate(self.tip_geom)}
        self.pad_loc = {n: pad_local(self.F[n], 10.0) for n in FINGER_ORDER}
        self.ctrl_lo, self.ctrl_hi = m.actuator_ctrlrange[:, 0].copy(), m.actuator_ctrlrange[:, 1].copy()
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
        # D20 (no script): the target stays at the open pose; joint target = open + s_j * a_j with
        # s_j = max(open - lower limit, upper limit - open), so a = 0 is the open hand and the full range is reachable
        self.no_script = bool(no_script)
        if self.no_script:
            self.open_t = self._open_target()
            self.residual_scale = np.maximum(self.open_t - self.ctrl_lo, self.ctrl_hi - self.open_t)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(16,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(111,), dtype=np.float32)
        self.entry = None
        # D3 timeline; lower_speed 0.04 m/s is the definition, 0.02 the D3 check (the hold window moves later)
        self.lower_speed = lower_speed
        # Stage B PREVIEW (overnight step 4a; Stage B is not defined yet): {"drop": True} removes the table at 1.5 s
        # instead of lowering it; {"push": F} pushes the cube with F newtons for 0.1 s at 3.0 s (hold window),
        # horizontal direction drawn from the episode RNG.
        self.stageb = dict(stageb or {})
        self.lower_end = LOWER_START + int(round(LOWER_DEPTH / lower_speed / DT))
        self.hold0 = self.lower_end
        self.ep_steps = self.hold0 + (EP_STEPS - HOLD0)
        import ctypes, gc
        gc.collect()
        ctypes.CDLL("libc.so.6").malloc_trim(0)   # drop the start-up peak (2.15 GB -> 1.4 GB measured)

    # ------------------------------------------------------------------ setup
    def _set_object(self, side, mass, mu):
        m, e = self.m, self.inner
        g, b = e._obj_geom, e._obj_body
        m.geom_size[g] = [side / 2] * 3
        m.geom_rbound[g] = side / 2 * np.sqrt(3)
        m.geom_aabb[g] = [0, 0, 0, side / 2, side / 2, side / 2]
        m.geom_friction[g, 0] = mu
        m.body_mass[b] = mass
        m.body_inertia[b] = mass * side * side / 6.0
        mujoco.mj_setConst(m, self.d)

    def _place(self, d, qhand, c, yaw):
        e = self.inner
        mujoco.mj_resetData(self.m, d)
        d.qpos[:] = e._open_qpos
        for n in ("index", "middle", "ring", "pinky"):
            d.qpos[self.F[n].qpos] = 0.0
        for n, q in qhand.items():
            d.qpos[self.F[n].qpos] = q
        d.qpos[e._obj_qpos:e._obj_qpos + 3] = c
        d.qpos[e._obj_qpos + 3:e._obj_qpos + 7] = _quat_yaw(yaw)
        mujoco.mj_forward(self.m, d)

    def _open_target(self):
        e, F = self.inner, self.F
        open_t = e._open_qpos[e._act_qpos].copy()
        for n in ("index", "middle", "ring", "pinky"):
            open_t[F[n].actuators] = 0.0
        return open_t

    def _script_targets(self, entry):
        """Per-actuator joint-target waypoints: open, pre, contact, closed."""
        e, m, F = self.inner, self.m, self.F
        sd = self.scratch
        open_t = self._open_target()
        if self.no_script:
            return open_t, open_t, open_t, open_t
        if entry["q_thumb"] is None:
            return open_t, open_t, open_t, open_t
        q = {"thumb": np.array(entry["q_thumb"]), "index": np.array(entry["q_index"])}
        c, yaw = np.array(entry["c"]), entry["yaw"]
        self._place(sd, q, c, yaw)
        pre, con, clo = open_t.copy(), open_t.copy(), open_t.copy()
        jp = np.zeros((3, m.nv))
        for n in ("thumb", "index"):
            f = F[n]
            p, _ = pad_world(sd, f, self.pad_loc[n])
            # contact normal finger -> cube: from the pad point towards the cube centre, horizontal
            v = c - p
            v[2] = 0.0
            nrm = v / (np.linalg.norm(v) + 1e-12)
            mujoco.mj_jac(m, sd, jp, None, p, f.tip_body)
            dq = jp[:, f.dofs].T @ nrm
            dq = dq / (np.abs(dq).max() + 1e-12)
            lo, hi = self.ctrl_lo[f.actuators], self.ctrl_hi[f.actuators]
            pre[f.actuators] = np.clip(q[n] - self.script["backoff"] * dq, lo, hi)
            con[f.actuators] = q[n]
            clo[f.actuators] = np.clip(q[n] + self.script["offset"] * dq, lo, hi)
        return open_t, pre, con, clo

    def script_target(self, t):
        s = self.script
        o, p, c, k = self._wp
        if t < s["t_pre"]:
            a = (t + 1) / s["t_pre"]
            return o + a * (p - o)
        if t < s["t_contact"]:
            a = (t + 1 - s["t_pre"]) / (s["t_contact"] - s["t_pre"])
            return p + a * (c - p)
        if t < s["t_close"]:
            a = (t + 1 - s["t_contact"]) / (s["t_close"] - s["t_contact"])
            return c + a * (k - c)
        return k

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        rng = self.np_random
        if self.split == "train":
            entry = self.entries[int(rng.integers(len(self.entries)))]
        else:
            entry = self.by_seed[seed]
        if "entry" in options:
            entry = options["entry"]
        st = STAGES[options.get("stage", self.stage)]
        mass, mu = float(rng.uniform(*st["mass"])), float(rng.uniform(*st["mu"]))
        if "mass" in options:
            mass = options["mass"]
        if "mu" in options:
            mu = options["mu"]
        self.entry, self.mass, self.mu, self.side = entry, mass, mu, entry["side"]
        self.mass_obs, self.mu_obs = mass, mu
        c_true, yaw_true = np.array(entry["c"]), entry["yaw"]
        if self.rb:                                   # D23: perturbations from a separate RNG (nominal draws unchanged)
            rr = self.rrng = np.random.default_rng([int(seed or 0), 77])
            ang, sgn = rr.uniform(0, 2 * np.pi), rr.choice([-1.0, 1.0])
            dp = self.rb.get("pose_mm", 0.0) / 1000 * np.array([np.cos(ang), np.sin(ang), 0.0])
            dyaw = sgn * np.radians(self.rb.get("yaw_deg", 0.0))
            c_true, yaw_true = c_true + dp, yaw_true + dyaw
            self.obs_dp = dp
            cz, sz = np.cos(-dyaw), np.sin(-dyaw)
            self.obs_R = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1.0]])
            a = self.rb.get("massmu", 0.0)
            fm, fu = rr.uniform(1 - a, 1 + a), rr.uniform(1 - a, 1 + a)
            self.mass, self.mu = mass * fm, mu * fu      # true values (D6, r); the observation keeps mass_obs / mu_obs
            self.delay_q = []
        self._set_object(self.side, self.mass, self.mu)
        self._wp = self._script_targets(entry)          # planned from the library pose (entry c, yaw)
        e, m, d = self.inner, self.m, self.d
        self._place(d, {}, c_true, yaw_true)
        d.mocap_pos[e._table_mocap] = e._table_home
        d.ctrl[:] = self._wp[0]
        mujoco.mj_step(m, d, nstep=20)       # settle the cube on the table (as OrcaHandGrasp.reset)
        self.t = 0
        self.prev_res = np.zeros(16, dtype=np.float32)
        self.R_palm = d.xmat[e._palm_body].reshape(3, 3).copy()      # fixed (locked wrist)
        self.p_palm = d.xpos[e._palm_body].copy()
        ang = float(self.np_random.uniform(0, 2 * np.pi))
        self.push_dir = np.array([np.cos(ang), np.sin(ang), 0.0])
        self._metrics_init()
        self._contacts()
        return self._obs(), {}

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        e, m, d = self.inner, self.m, self.d
        tgt = np.clip(self.script_target(self.t) + self.residual_scale * a, self.ctrl_lo, self.ctrl_hi)
        if self.rb:                                   # D23: delay, then target noise
            k = int(self.rb.get("delay", 0))
            if k:
                self.delay_q.append(tgt)
                tgt = self.delay_q.pop(0) if len(self.delay_q) > k else self._wp[0]
            if self.rb.get("act_noise"):
                tgt = np.clip(tgt + self.rrng.normal(0.0, self.rb["act_noise"], 16), self.ctrl_lo, self.ctrl_hi)
        d.ctrl[:] = tgt
        for _ in range(5):
            k = self.t * 5 + _ + 1                      # physics step count
            depth = np.clip((k * 0.002 - LOWER_START * DT) * self.lower_speed, 0.0, LOWER_DEPTH)
            if self.stageb.get("drop") and k * 0.002 > LOWER_START * DT:
                depth = 0.5
            d.mocap_pos[e._table_mocap] = e._table_home - [0, 0, depth]
            if self.stageb.get("push"):
                on = 300 <= self.t < 310
                d.xfrc_applied[e._obj_body, :3] = self.stageb["push"] * self.push_dir if on else 0.0
            mujoco.mj_step(m, d)
        self.t += 1
        c = self._contacts()
        self._metrics_step(c, a)
        terminated = bool(self._dropped())
        truncated = self.t >= self.ep_steps
        rew = self._reward(c, a, terminated, truncated)
        self.prev_res = a
        info = {}
        if terminated or truncated:
            info["episode_metrics"] = self._metrics_final(terminated)
            info["is_success"] = info["episode_metrics"]["success"]
        return self._obs(), rew, terminated, truncated, info

    # ------------------------------------------------------------------ physics helpers
    def table_top(self):
        return float(self.d.mocap_pos[self.inner._table_mocap][2] - self.inner._table_home[2] + self.table_z)

    def obj_bottom(self):
        R = self.d.xmat[self.inner._obj_body].reshape(3, 3)
        h = self.side / 2
        return float(self.d.xpos[self.inner._obj_body][2] - h * np.abs(R[2]).sum())

    def _dropped(self):
        if self.t < LOWER_START:
            return False
        # resting on the (lowered) table, or fallen off it
        return (self.t >= self.lower_end and self.obj_bottom() < self.table_top() + 0.003) or \
            self.d.xpos[self.inner._obj_body][2] < self.table_z - 0.10

    def _contacts(self):
        """Per step: tip forces (D5) at X = 20, and non-precision flags at X = 15/20/25, by category."""
        e, m, d, F = self.inner, self.m, self.d, self.F
        og = e._obj_geom
        f6 = np.zeros(6)
        tipF = {x: np.zeros(5) for x in XS}
        nonprec = {x: False for x in XS}
        cats = set()
        total = 0.0
        np_seg = False
        slip_v = np.zeros(5)
        slip_w = np.zeros(5)
        table = False
        ob = e._obj_body
        vo = np.zeros(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, ob, vo, 0)
        for i in range(d.ncon):
            con = d.contact[i]
            g1, g2 = con.geom1, con.geom2
            if og not in (g1, g2):
                continue
            other = g2 if g1 == og else g1
            if e._is_table_geom[other]:
                continue
            if not e._is_hand_geom[other]:
                continue
            mujoco.mj_contactForce(m, d, i, f6)
            fn = f6[0]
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
            zl = (R.T @ (con.pos - d.xpos[f.tip_body]))[2]
            nf = con.frame[:3] if g1 == other else -con.frame[:3]
            pad_ok = (R @ PALMAR_LOCAL) @ nf >= PAD_COS
            for x in XS:
                if pad_ok and zl >= f.z_tip - x / 1000:
                    tipF[x][k] += fn
                elif fn >= F_MIN:
                    nonprec[x] = True
                    if x == 20.0:
                        cats.add("tip_dorsal" if zl >= f.z_tip - x / 1000 else "tip_outside_X")
            # slip: tangential relative velocity at the contact point (force-weighted per finger)
            vt = np.zeros(6)
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, f.tip_body, vt, 0)
            r_o = con.pos - d.xipos[ob]
            r_t = con.pos - d.xipos[f.tip_body]
            vrel = (vo[3:] + np.cross(vo[:3], r_o)) - (vt[3:] + np.cross(vt[:3], r_t))
            vrel -= (vrel @ nf) * nf
            slip_v[k] += fn * np.linalg.norm(vrel)
            slip_w[k] += fn
        self.c = dict(tipF=tipF, nonprec=nonprec, cats=cats, total=total, np_seg=np_seg,
                      slip=np.divide(slip_v, slip_w, out=np.zeros(5), where=slip_w > 0))
        return self.c

    # ------------------------------------------------------------------ observation (D11, 111-d)
    def _obs(self):
        e, d, F = self.inner, self.d, self.F
        Rp, pp = self.R_palm, self.p_palm
        ob = e._obj_body
        Ro = Rp.T @ d.xmat[ob].reshape(3, 3)
        po = Rp.T @ (d.xpos[ob] - pp)
        if self.rb:                                   # D23: the policy sees the planned (erroneous) object pose
            Ro = Rp.T @ self.obs_R @ d.xmat[ob].reshape(3, 3)
            po = Rp.T @ (d.xpos[ob] - self.obs_dp - pp)
        v = d.qvel[e._obj_qvel:e._obj_qvel + 6]            # free joint: linear (world), angular (local)
        lin = Rp.T @ v[:3]
        ang = Rp.T @ (d.xmat[ob].reshape(3, 3) @ v[3:])
        pads = []
        for n in FINGER_ORDER:
            p, _ = pad_world(d, F[n], self.pad_loc[n])
            pads.append(Rp.T @ (p - pp) - po)
        tf = self.c["tipF"][20.0]
        if self.rb.get("force_noise"):                # D23: noisy observed tip forces (reward / D6 use the true ones)
            tf = np.maximum(0.0, tf + self.rrng.normal(0.0, self.rb["force_noise"], 5))
        obs = np.concatenate([
            d.qpos[e._act_qpos], d.qvel[e._act_qvel], self.script_target(min(self.t, self.ep_steps - 1)), self.prev_res,
            po, Ro[:, 0], Ro[:, 1], lin, ang, [self.side / 2] * 3, [self.mass_obs, self.mu_obs],
            np.concatenate(pads), tf, (tf >= F_MIN).astype(float),
            [(Rp.T @ (np.array([0, 0, self.table_top()]) - pp))[2]], [self.t / self.ep_steps]])
        return obs.astype(np.float32)

    # ------------------------------------------------------------------ reward (pilot, DECISIONS D16)
    def _reward(self, c, a, terminated, truncated):
        w = self.rw
        tc = c["tipF"][20.0] >= F_MIN
        pinch = bool(tc[0] and tc[1:].any())
        lifted = self.t > LOWER_START and self.obj_bottom() >= self.table_top() + H_LIFT
        r_ratio = c["tipF"][20.0].sum() / (self.mass * 9.81 / self.mu)
        band = max(0.0, 1.3 - r_ratio) + max(0.0, r_ratio - 3.0) if self.t >= LOWER_START else 0.0
        if "band_lo" in w:      # D21: asymmetric band, each side capped at 5 units as in D16
            on = float(self.t >= LOWER_START)
            band_term = on * (w["band_lo"] * min(max(0.0, 1.3 - r_ratio), 5.0) + w["band_hi"] * min(max(0.0, r_ratio - 3.0), 5.0))
        else:
            band_term = w["force_band"] * min(band, 5.0)
        slip = float(c["slip"].max()) * 1000 * DT     # mm this step
        spin = float(np.linalg.norm(self.d.qvel[self.inner._obj_qvel + 3:self.inner._obj_qvel + 6]))
        T = (("hold", w["hold"] * float(pinch and lifted)),
             ("tip_contact", w["tip_contact"] * float(pinch)),
             ("nonprec", w["nonprec"] * float(c["np_seg"] if self.rule3 == "segment" else c["nonprec"][20.0])),   # D16 amendment
             ("force_band", band_term),
             ("slip", w["slip"] * min(slip, 5.0) * float(self.t >= LOWER_START)),
             ("spin", w["spin"] * min(spin, 5.0) * float(self.t >= LOWER_START)),
             ("action_rate", w["action_rate"] * float(np.sum((a - self.prev_res) ** 2))))
        rew = T[0][1]
        for _, v in T[1:]:                             # same left-to-right sum as before (bit-identical)
            rew = rew + v
        T = dict(T)
        if terminated:
            rew += w["drop"]
            T["drop"] = w["drop"]
        if truncated and not terminated:
            T["success"] = w["success"] * float(self._success_now())
            rew += T["success"]
        for k, v in T.items():                         # per-episode sums of each reward term (logged, D10 extra)
            self.rterms[k] = self.rterms.get(k, 0.0) + float(v)
        return float(rew)

    # ------------------------------------------------------------------ D6 / D10 metrics
    def _metrics_init(self):
        self.M = dict(steps=[], first_grasp=None, first_lift=None)
        self.rterms = {}

    def _metrics_step(self, c, a):
        t = self.t - 1                                 # index of the step just taken
        tc = c["tipF"][20.0] >= F_MIN
        e, d = self.inner, self.d
        lifted = self.obj_bottom() >= self.table_top() + H_LIFT
        rec = dict(t=t, tipF=c["tipF"][20.0].copy(), tc=tc, rule2=bool(tc[0] and tc[1:].any()),
                   np={x: c["nonprec"][x] for x in XS}, np_seg=c["np_seg"], cats=set(c["cats"]), total=c["total"], lifted=lifted,
                   slip=c["slip"].copy(), pos=d.xpos[e._obj_body].copy(),
                   quat=d.xquat[e._obj_body].copy(),
                   w=float(np.linalg.norm(d.qvel[e._obj_qvel + 3:e._obj_qvel + 6])))
        self.M["steps"].append(rec)
        if self.M["first_grasp"] is None and rec["rule2"]:
            self.M["first_grasp"] = t
        if self.M["first_lift"] is None and t >= LOWER_START and lifted:
            self.M["first_lift"] = t

    def _success_now(self):
        return self._metrics_final(False, quick=True)["success"]

    def _metrics_final(self, terminated, quick=False):
        S = self.M["steps"]
        H = [s for s in S if s["t"] >= self.hold0]
        out: dict[str, Any] = {f"rterm_{k}": v for k, v in getattr(self, "rterms", {}).items()}
        mg_mu = self.mass * 9.81 / self.mu
        complete = len(H) == self.ep_steps - self.hold0 and not terminated
        for x in XS:
            if not H:
                out[f"success_X{int(x)}"] = False
                out[f"success_strict_X{int(x)}"] = False
                continue
            r1 = all(s["lifted"] for s in H)
            r2 = np.mean([s["rule2"] for s in H])
            r3 = np.mean([not s["np"][x] for s in H])
            r4 = all(s["total"] <= F_MAX for s in H)
            out[f"success_X{int(x)}"] = bool(complete and r1 and r2 >= 0.95 and r3 >= 0.95 and r4)
            out[f"success_strict_X{int(x)}"] = bool(complete and r1 and r2 == 1.0 and r3 == 1.0 and r4)
        if H:   # amended rule 3 (fingertip segment): headline unless rule3="x20"
            r1 = all(s["lifted"] for s in H)
            r2 = np.mean([s["rule2"] for s in H])
            r3 = np.mean([not s["np_seg"] for s in H])
            r4 = all(s["total"] <= F_MAX for s in H)
            out["success_seg"] = bool(complete and r1 and r2 >= 0.95 and r3 >= 0.95 and r4)
            out["success_strict_seg"] = bool(complete and r1 and r2 == 1.0 and r3 == 1.0 and r4)
        else:
            out["success_seg"] = out["success_strict_seg"] = False
        out["success"] = out["success_seg"] if self.rule3 == "segment" else out["success_X20"]
        if quick:
            return out
        e = self.entry
        out.update(static_feasible=int(e["static_feasible"]), mass=self.mass, mu=self.mu, side=self.side,
                   placement_seed=e.get("seed"), terminated=bool(terminated), steps=len(S))
        for win, W in (("hold", H), ("ep", S)):
            if not W:
                continue
            tf = np.array([s["tipF"] for s in W])
            for k, n in enumerate(FINGER_ORDER):
                out[f"{win}_fmax_{n}"] = float(tf[:, k].max())
                out[f"{win}_fmean_{n}"] = float(tf[:, k].mean())
            for x in XS:
                out[f"{win}_nonprec_frac_X{int(x)}"] = float(np.mean([s["np"][x] for s in W]))
            for cat in ("palm", "thumb_base", "proximal", "tip_outside_X", "tip_dorsal"):
                out[f"{win}_nonprec_{cat}"] = float(np.mean([cat in s["cats"] for s in W]))
            ntc = np.array([s["tc"].sum() for s in W])
            out[f"{win}_ntips_mean"], out[f"{win}_ntips_min"] = float(ntc.mean()), int(ntc.min())
            slip = np.array([s["slip"] for s in W]).sum(axis=0) * DT * 1000
            out[f"{win}_slip_mm"] = float(slip.max())
            out[f"{win}_wmax"] = float(max(s["w"] for s in W))
        if H:
            r = np.array([s["tipF"].sum() for s in H]) / mg_mu
            out["r_mean"], out["r_max"] = float(r.mean()), float(r.max())
            out["longest_rule2_viol"] = _longest([not s["rule2"] for s in H])
            out["longest_rule3_viol"] = _longest([s["np"][20.0] for s in H])
            q0, q1 = H[0]["quat"], H[-1]["quat"]
            qr = np.zeros(4)
            mujoco.mju_mulQuat(qr, q1, np.array([q0[0], -q0[1], -q0[2], -q0[3]]))
            out["rot_hold_deg"] = float(np.degrees(2 * np.arccos(np.clip(abs(qr[0]), 0, 1))))
            out["drift_hold_mm"] = float(1000 * np.linalg.norm(H[-1]["pos"] - H[0]["pos"]))
            out["total_force_max"] = float(max(s["total"] for s in H))
            tot = np.array([s["total"] for s in H])
            out["total_force_med"], out["total_force_p95"] = float(np.median(tot)), float(np.percentile(tot, 95))
        out["time_to_grasp"] = self.M["first_grasp"]
        out["time_to_lift"] = self.M["first_lift"]
        # failure phase (D10)
        if out["success"]:
            phase = "none"
        elif not any(s["tc"].any() for s in S if s["t"] < LOWER_START):
            phase = "approach"
        elif not (S[LOWER_START - 1]["rule2"] if len(S) >= LOWER_START else False):
            phase = "closure"
        elif terminated and len(S) < self.hold0 or any(not s["lifted"] for s in S if self.lower_end <= s["t"] < self.hold0 + 1):
            phase = "lift"
        else:
            phase = "hold"
        out["failure_phase"] = phase
        out["held_end"] = bool(not terminated and S and S[-1]["rule2"])
        if H:   # which D6 rule failed (hold window)
            out["rule1_ok"] = bool(all(s["lifted"] for s in H))
            out["rule2_frac"] = float(np.mean([s["rule2"] for s in H]))
            out["rule3_frac"] = float(np.mean([not s["np"][20.0] for s in H]))
            out["rule3seg_frac"] = float(np.mean([not s["np_seg"] for s in H]))
            out["longest_rule3seg_viol"] = _longest([s["np_seg"] for s in H])
            out["rule4_ok"] = bool(all(s["total"] <= F_MAX for s in H))
        return out

    def render(self):
        e = self.inner
        if e._renderer is None:
            e._renderer = mujoco.Renderer(self.m, height=480, width=640)
        e._renderer.update_scene(self.d, camera=e.camera)
        return e._renderer.render()


def _longest(flags):
    best = cur = 0
    for f in flags:
        cur = cur + 1 if f else 0
        best = max(best, cur)
    return best

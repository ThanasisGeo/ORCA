# Results: precision grasping

Each entry records the config, seeds, sample or episode counts, and 95% CIs where
something is estimated from episodes. Definitions are in [DECISIONS.md](DECISIONS.md).

---

## R0. Training throughput on the lab PC (2026-12-05)

- **Setup:** Stage 1b config (`grasp_rl/configs/residual_cube_grip.yaml`), `SubprocVecEnv`,
  `OMP_NUM_THREADS=1` in the workers, 4 torch threads. Script: a scratch copy of the SB3 loop
  (collect + update), with no evaluation callback. Measured once.

| Workers | Memory (RSS, all processes) | Env steps/s (random actions) | PPO steps/s (collect + update) |
|---|---|---|---|
| 4 | 5.4 GB | 5,300 | not measured |
| 12 | 15.9 GB (lowest free memory during the run: 6.3 GB) | 9,000 | **4,600** |
| 16 | out of memory: killed twice while the desktop was also using about 14 GB | – | – |

**Estimates at 12 workers:** 10M steps ≈ 36 min and 50M ≈ 3.0 h. With periodic
evaluation, add about 10–15% (an estimate, not measured).

Going from 4 to 12 workers only gave 1.7× the env throughput. Hypothesis, not checked: the
main process becomes the bottleneck when exchanging data with the workers.

## R1. Tip-link geometry (2026-12-05)

- **Source:** the compiled v2 left-hand model. Mesh vertices are given in each body's frame.
- **Palm side:** −x in every tip-link frame. Checked: positive flexion about the PIP axis
  (−y) moves the tip toward −x.

| Link | Collision hull z range (mm) | Skin (visual) z range | Skin palm-side bulge (skin x < −9 mm) |
|---|---|---|---|
| Thumb `T-DP` | −8.0 … 30.5 | 5.0 … 30.0 | none; the skin sits at x ≈ −7.5 over z 8–28 |
| Index/middle/ring `*-FingerTipAssembly` | −8.0 … 45.3 | 5.5 … 44.4 | z ≈ 24–44 |
| Pinky `P-FingerTipAssembly` | −7.5 … 38.3 | 5.5 … 37.4 | z ≈ 16–40 |

- **Collision vs visual surface:** the collision mesh is the inner black part (`*-IP_IP`,
  `T-DP_T-DP`). The skin meshes don't collide. On the palm side of fingers 2–5, the
  collision surface lies about 5–7 mm inside the skin over the pad (lowest-x vertex in 4 mm
  bands along z). For the thumb tip, the lowest-x vertex moves away from the palm side
  toward the tip: from x ≈ −8 mm at z 0–4 mm to x ≥ 0 beyond z ≈ 20 mm. The skin stays at
  x ≈ −7.5 mm.
- **Proximal phalanx hulls:** these run 8 mm past the PIP joint (index PP z up to 45 mm;
  the joint is at 37 mm). This is relevant for non-precision contacts near the PIP.

## R2. Static feasibility of a palm-down fingertip pinch (2026-12-05)

- **Script:** `grasp_rl/precision/feasibility.py`, output in `grasp_rl/precision/out/`.
  Deterministic: rng seed 0 and 60 000 random joint configurations per finger.
- **Model:** motor cap 0.3 N·m, kp 2, joint ranges as in the model. Proposed X = 20 mm;
  the pad must face the cube within 60°.

**Method:**
1. Search sampled thumb–index (and thumb–index–middle) combinations for exact hull–face
   contacts on a cube with side 34–40 mm resting on the table.
2. Check each candidate in MuJoCo with the cube in place: the cube touches only the distal
   20 mm of the pinching tips, at most 1 mm deep, and the hand does not touch the table.
3. Compute the quasi-static force capability for each valid pose:
   - joint torques needed: gravity + Jᵀ(normal push + upward friction load);
   - joint torques possible: the 0.3 N·m cap, and kp·(target range − q);
   - friction: |F| ≤ μN on a pyramidal cone.

**Assumptions:**
- rigid static contact;
- friction load shared freely between fingers;
- joint friction and joint-limit torques ignored (conservative);
- torques act at the joints (the sim has no tendons).

**This is a model of statics only.** Closing, slip and spin are tested in Phase 2.

**Valid poses**

| Pinch | Valid poses | Cube centre | Pinch direction (thumb→fingers, from +x) | Contact height above the table |
|---|---|---|---|---|
| 2-finger (thumb + index) | **34** of ≈150 000 pairs tried | x 0.181–0.204, y −0.052 to −0.033 m | 35–66° | 13–28 mm |
| 3-finger (thumb + index + middle) | **1** | (0.199, −0.030) | 37° | 23 mm |

Almost all pairs were rejected because a pad didn't face its cube face. The pads point
mostly down or sideways at cube height.

**Maximum normal force per finger** (no friction load), 2-finger poses: thumb median
**4.2 N** (best 5.5); index median **9.8 N** (best 10.7). **The thumb is the limiting
finger.**

**Heaviest cube (g) a 2-finger pose can hold, per μ.** Median over the 34 poses | best pose
| share of poses that hold 150 g with a 2× safety factor (300 g):

| μ | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 1.0 | 1.1 | 1.2 |
|---|---|---|---|---|---|---|---|---|
| median | 242 | 283 | 335 | 392 | 448 | 505 | 561 | 618 |
| best | 510 | 612 | 699 | 770 | 820 | 879 | 949 | 993 |
| share ≥ 300 g | 38% | 47% | 59% | 79% | 91% | 94% | 100% | 100% |

**Conclusions (statics only).** The force numbers and margins below are **static
hypotheses** until Phase 2 measures forces in simulation.
1. Statically, the motors are strong enough for the whole Stage A mass and friction range
   in a 2-finger pinch at the median valid pose. The margin is smallest at 150 g and
   μ 0.5 (1.6×). That is the basis for the A0 → A2 curriculum in DECISIONS D8.
2. The main limit is **reach, not force.** Valid fingertip pinches of a cube on the table
   are rare, and only exist about 2–5 cm from the current cube position, toward the
   thumb. That is why the object placement in D8 is OPEN.
3. One 3-finger pose isn't enough to judge 3-finger pinches. They need a denser search,
   or a placement chosen for them, before they are used.

**Not yet validated:**
- the static force numbers against simulation (Phase 2.2 measures the forces in a
  scripted pinch);
- whether the scripted grasp can reach these poses from the open hand without hitting
  the cube.

## R3. Our fork vs upstream `orca_sim` (2026-12-05)

- **Compared:** the fork `ThanasisGeo/orca_sim`, branch `grasp`, commit `b7665f7`, against
  `github.com/orcahand/orca_sim`, cloned 2026-12-05.
- **Upstream `main` is at `05e00da`** (2026-03-22). That is the exact commit the fork
  branched from: upstream main has nothing newer.
- The fork only **adds** files: the grasp envs, objects, scripted grasp, grasp scenes and
  tests. `envs.py` and `task_envs.py` are byte-identical to upstream.

**Compiled models.** Compiled from both trees: body poses, masses and inertias, joint
ranges and axes, damping, armature, actuator gains and limits, geom friction, condim,
solref, solimp and margin, mesh vertices, `invweight0`, and the solver options. They are
**identical** for `scene_left`, `scene_right`, `scene_right_cube_orientation` and
`scene_combined`.

**Upstream branches** (not merged into main):

| Branch | Commits ahead of main | What it changes |
|---|---|---|
| `fracapuano/orca-arm` (2026-05-19) | 38 | Arm scenes (ORCA arm, Panda) for cube stacking, more tests. No hand-model changes. |
| `fracapuano/take-in-orca-core` (2026-04-08) | 11 | Hand API built on `orca_core`, a joint mapping. No model changes. |
| `timm/mjx` (2026-05-12) | 11 | MJX (JAX) version of the cube-orientation env. Collision meshes **decimated** to 16-vertex hulls of the **same inner parts**, so the pads still don't collide. For MJX only: elliptic cone, `impratio` 10, solref 0.005, margin 0. **Contains a checkpoint** (`runs/ppo_cube/params.pkl`, `history.pkl`) for the MJX cube task. |
| `fracapuano/add-new-hands` | 0 | already merged |

**Task environments.** Upstream registers `OrcaHandLeft`, `OrcaHandRight`,
`OrcaHandCombined` (each also as `…Extended`) and **`OrcaHandRightCubeOrientation`**,
each in v1 and v2. The first three are bare hands: observation qpos + qvel, no reward.
The only task is the cube orientation.

**Pretrained checkpoints.** None on `main`. One MJX checkpoint on `timm/mjx` (above). It
would need the MJX code path and is for the right-hand palm-up cube task.

**`OrcaHandRightCubeOrientation` (v2, as shipped):**

| Item | Value |
|---|---|
| Hand and mount | Right hand, `right_mount` at (0, 0, 0.16) with quat (0, 0.707, 0.707, 0): **palm up**. Checked: flexing a finger raises its tip. |
| Cube | 36 mm, 80 g, inertia set explicitly. Friction (1.2, 0.01, 0.002) with **no priority**, so hand–cube friction = max(1.0, 1.2) = 1.2. A red top face (visual only). The cube starts **resting on the palm** (centre z 0.19, palm 0.158), not in a fingertip grasp. |
| Observation, **51-d** | qpos (24 = 17 hand + 7 cube) + qvel (23 = 17 + 6) + the red face's normal in the world frame (3) + its alignment with world up (1) |
| Action | 17 absolute joint targets (wrist included), clipped to the control ranges |
| Reward | 0.5·(alignment + 1) + 0.1·clip((cube z − 0.12)/0.12, 0, 1) − 1·dropped |
| Success | red face within 15° of up. The episode **ends on success**, and also on drop (cube z < 0.05 m). 200 steps (2 s). |
| Reset | the cube starts red-face down by default, or in a random axis-aligned non-solved orientation (`initial_red_face="random"`); optional xy jitter |
| Contact settings | condim 3 everywhere, pyramidal cone, `impratio` 1, `noslip` off, timestep 2 ms, frame skip 5. **No sensors.** |

**Phase 0 issues fixed upstream?** None.

| Issue | Upstream |
|---|---|
| Pads don't collide | not fixed: main collides with the same inner parts; `timm/mjx` makes them coarser |
| condim 3 | not changed |
| Pyramidal cone, `impratio` 1 | not changed (only in the MJX env) |
| No touch sensors | none on any branch |
| Actuator gains | identical |

**Unused models in the package.** `models/v2/left.mjcf` and `right.mjcf` (and
`*_cube_orientation.mjcf`) are older standalone files that no scene loads. Their tip
collision geom is the **whole `*-FingerTipAssembly` mesh**, whose palm-side extent
(x = −13.1 mm) **matches the silicone pad**, compared with −8.0 mm for the inner part the
scenes use. Their joint ranges are broken, though: there is no `angle="radian"`, so ranges
written in radians are read as degrees (for example the wrist is ±0.02 rad). The mesh is a
candidate pad collision shape for the Phase 2.1 test. The file itself is not usable.

**Palm-up mount transform (added 2026-12-05).** Measured with `mj_forward` on both
models. "Finger direction" is the unit vector from the palm body to the index tip with the
fingers straight; "palmar direction" is how the index tip moves when its MCP flexes.

| Model | Mount body pos (m) | Mount quat (w, x, y, z) | Palm body at (m) | Finger direction | Palmar direction |
|---|---|---|---|---|---|
| Upstream `OrcaHandRightCubeOrientation` | (0, 0, 0.16) | (0, 0.7071, 0.7071, 0) | (0.142, −0.015, 0.158) | (0.92, −0.40, −0.01) | (−0.19, 0.12, **0.97**): up |
| Our left grasp scene (palm down) | (0, 0, 0.172) | (0.7071, 0, 0, −0.7071) | (0.142, 0.015, 0.172) | (0.87, −0.49, −0.03) | (−0.23, 0.12, **−0.97**): down |
| **Our left hand, palm up** (as used in R5) | (0, 0, 0.10) | **(0, 0.7071, 0.7071, 0)** | (0.142, −0.015, 0.100) | (0.87, **+0.49**, 0.03) | (−0.23, **−0.12**, **0.97**): up |

- The **mirrored version for our left hand is the same quaternion** as upstream,
  (0, 0.7071, 0.7071, 0). The left model is already the mirror image of the right, so with
  the same mount rotation the left hand comes out mirrored across the world x–z plane:
  fingers point toward +y instead of −y. The palm still faces up, with the same 14° tilt.
- Our palm-down scene is this mount rotated 180° about world x (the comment in
  `scene_left_grasp.xml` says so, and the numbers agree).
- R5 used mount height 0.10 m (palm at z 0.100). Upstream uses 0.16 m (palm at z 0.158).
  The height only matters for a table or a drop threshold; R5 had no table.

**The `timm/mjx` checkpoint (added 2026-12-05; read only, nothing run or installed).**

| Item | Finding |
|---|---|
| Files | `runs/ppo_cube/params.pkl` (336 kB) and `history.pkl` (4 kB) |
| Commit | Added in **`111ddde`** (2026-05-08, message "slow"). Later commits change the env: `cb1e87d` changes the MJX env's default frame skip from 5 to 2. The checkpoint matches the code at `111ddde` (frame skip 5). |
| Task | Upstream's right-hand palm-up cube orientation (above), in MJX with the decimated meshes, elliptic cone, `impratio` 10 |
| Training | PPO in JAX/Flax, 1,024 parallel envs. **6.55 M steps** (100 updates); the script's default is 50 M. |
| What it achieves | The history logs only reward per step and mean alignment (the cosine between the red face and up, averaged over all rollout steps). Mean alignment rose from −0.15 to a **peak of 0.15** (update 96) and ended at 0.13. Success needs alignment ≥ 0.966 (15°). **No success rate is recorded.** A mean alignment of 0.13 corresponds to an average angle of about 82° from up: the policy has learned a small bias toward the goal, not the task. |
| GPU | Training needs the MJX path (`mujoco-mjx`, `jax`, `flax`, `optax`) and was written for a GPU. `examples/test_policy.py` (commit `14f21e1`) runs the policy in the ordinary CPU MuJoCo env with the model converted to MJX settings; it needs `jax` and `flax` but **no GPU**. The author notes a CPU–GPU simulation gap that has not been measured. |
| Our use | **None.** The lab PC has no NVIDIA GPU and Stage C is planned for CPU MuJoCo (Michalis, 2026-12-05). Nothing from `timm/mjx` is installed or run. |
| Safety | `history.pkl` was read with a loader that refuses code objects (it holds only numbers). `params.pkl` was not opened: loading it needs the branch's classes, and unpickling can run code. |

## R4. Stage A cube placement: D4a re-check and coverage (2026-12-05)

- **Script:** `grasp_rl/precision/placement.py`, output in `precision/out/coverage_*.{txt,csv}`.

**Re-check of the 34 R2 thumb–index poses.** The check uses MuJoCo's own contact normals
(D4a: within 60° of the pad normal).

| X | Pass D4 + D4a | Failures |
|---|---|---|
| 15 mm | 21 / 34 | 13 with contact outside the distal 15 mm |
| 20 mm | **34 / 34** | – |
| 25 mm | 34 / 34 | – |

The angle between the contact normal and the pad normal is median **45°**, maximum 60°:
the pads touch at a steep angle.

**How R2 searched.** There was no grid; it used random sampling.
- **Joint samples:** 60 000 configurations per finger, uniform over the full joint
  ranges.
  - Thumb: all 4 DoF (CMC, abduction, MCP, IP). About 15.6 values per joint in effect,
    so steps of about 0.09–0.14 rad.
  - Index: abduction, MCP and PIP. About 39 values per joint, so about 0.02–0.06 rad.
  - Wrist 0; middle, ring and pinky straight.
- **Pairing:** 8 000 thumb samples, each paired with up to 4 index samples whose pad
  points were at the same height (±6 mm) and 26–48 mm apart.
- **Cube yaw:** the pad-line direction ±0°/10°/20°.
- **Contact:** exact, from the support vertex of each tip's hull. The cube side is set by
  the pair (any value from 34 to 40 mm; the 34 poses span 34.0–39.2 mm). Each contact had
  to be in the distal 20 mm with the pad facing the face within 60°.
- **MuJoCo check:** contacts register within the 0.5 mm margin; penetration ≤ 1 mm; no
  other link touching the cube; no hand–table contact.

**Coverage method.**
- Placements are sampled uniformly over the region.
- For each placement and each of the 4 face pairs, thumb and index are solved
  independently: 300 000 joint samples per finger; candidates whose pad lies near the face
  are moved onto exact hull–face contact with Newton steps along the face normal
  (residual < 0.3 mm).
- They must touch inside the face (2 mm margin), in the distal X, with the pad facing it.
- Then up to 64 thumb × index combinations per face pair are checked in MuJoCo (D4 + D4a
  from the contact normals, penetration ≤ 1 mm, no other link touching the cube, no
  hand–table contact).
- "Covered" means at least one combination passed. Sampling can only **under**-report
  coverage.

| Region (centre (0.19, −0.04) m ± 5 mm, sides 34–40 mm) | Placements (seed) | X = 15 | **X = 20** | X = 25 |
|---|---|---|---|---|
| yaw 50° ± 15° (as proposed in D8) | 1000 (1) | 81.8% (79.3–84.1) | **83.1% (80.7–85.3)** | 83.1% (80.7–85.3) |
| **yaw 45° ± 10°** (revised; checked on fresh placements) | 1000 (2) | 91.1% (89.2–92.7) | **92.5% (90.7–94.0)** | 92.5% (90.7–94.0) |

The brackets are Wilson 95% CIs.

**Where coverage was lost** (first region, X = 20). The rate falls off with:
- yaw: 99–100% for yaw within −9…+3° of 50°; 83% for the outer bins on both sides; **51%
  for +9…+15°**;
- y offset: 66% at −5…−3 mm, rising to 94% at +1…+3 mm;
- cube size: 76% for 34–36 mm, 89% for 38–40 mm.

**Failures across all checks** (yaw 45° ± 10°, X = 20):

| Outcome | Count |
|---|---|
| hand touches the table | 4364 |
| another link touches the cube | 1747 |
| no thumb/index face contact | 244 |
| contact outside the distal X | 37 |

**Caveats.**
- The revised region was chosen from the first run's data; the 92.5% comes from a
  separate, fresh sample.
- "Covered" means a static pose exists. Whether the scripted grasp can reach it from the
  open hand is Phase 2.2.

## R5. Stage C scoping: palm-up reachability and two-finger pivoting (2026-12-05)

- **Script:** `grasp_rl/precision/stagec.py`, output in `precision/out/stagec_*.{txt,csv}`.
- **Palm-up mount (analysis only):** the left grasp mount rotated 180° about world x, which
  is how the grasp scene was derived from upstream's palm-up mount. Checked: +0.5 rad index
  MCP raises the tip by 17.9 mm. The table was removed for this analysis.

**Three-finger reachability, palm up.**
- **Cube:** side 36 mm (upstream's task cube).
- **Candidate poses:** 2 000. Each comes from a thumb pad and an index pad that face each
  other and are 30–45 mm apart. The cube's face normal is the thumb→index direction, with a
  random roll about it, and the centre at the pads' midpoint.
- **Solving:** each finger is solved onto exact face contact (as in R4). The middle
  finger touches the index face at least 10 mm from the index contact. Combinations are
  checked in MuJoCo (D4 at X = 20 mm, D4a, penetration ≤ 1 mm, no other link). Ring and
  pinky are straight, or curled if needed; they never needed curling.

| Grasp | Valid / candidate poses | Wilson 95% CI |
|---|---|---|
| 2-finger (thumb + index) | 790 / 2000 = 39.5% | 37.4–41.7% |
| **3-finger (thumb + index + middle)** | **594 / 2000 = 29.7%** | 27.7–31.7% |

For comparison, palm-down with the cube on the table, R2 found **1** three-finger pose.

**Where the three-finger cubes sit.** In the palm frame, measured from the `L-Carpals` body
origin:
- 65–79 mm above it (IQR along the palm normal);
- median 46 mm along the fingers and 32 mm across.

**Pinch axis:** median **65°** from the palm normal (IQR 57–72°). In 68% of the poses it is
within 30° of parallel to the palm. So the natural three-finger pinch axis lies roughly
**along the palm**: a turn about the palm normal is a turn about an axis **perpendicular**
to the pinch axis.

**Failures.** For 1 177 of the 2 000 candidates, no thumb/index face contact was found. For
the three-finger grasps another 203 had no middle-finger contact on the index face.

**Two-finger rotation about the pinch line.**
- The fingers stay fixed and the cube turns about the line through the two contact points,
  in 5° steps.
- The reachable range is the contiguous interval around 0° where the MuJoCo check still
  passes: both tips touching, only distal pad contacts, no other link, no table.

| Mount | Poses | Reachable rotation (both directions together) | ≥ 90° |
|---|---|---|---|
| Palm down, table 4 cm down (the R2 poses) | 34 | median **25°**, min 0°, max 65° | **0%** |
| Palm up (the first 300 two-finger poses above) | 300 | median **70°**, min 5°, max 360° | **39%** |

**This is kinematics only.**
- It says nothing about what would turn the cube.
- With condim 3 there is **no torsional friction**, so in the current model nothing resists
  or controls rotation about the pinch line at all. Phase 2.1 (condim 4/6) decides whether
  pivoting can be controlled.

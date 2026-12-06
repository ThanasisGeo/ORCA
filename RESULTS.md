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

## R6. Phase 2.1 simulator validation and 2.3 mass check (2026-12-05)

**Code and data.** Commit **`a3522b7`**, `grasp_rl/precision/simval.py`. Outputs are in
`precision/out/simval_hold.{csv,txt}`, `simval_geometry.txt` and `simval_mass.txt`. The
repo's model is unchanged; every variant was applied in memory for the test only.

### R6.1 Finding: the wrist cannot hold the hand palm-down (needs a decision)

- The 0.3 N·m actuator cap also applies to the wrist. Gravity alone puts **0.288 N·m** on the
  wrist (96% of the cap); the hand below the wrist weighs 0.49 kg.
- Once the table no longer supports the cube, the wrist servo saturates. The hand tips to
  **0.37 rad** with 50 g in the pinch, and to the **wrist joint limit (0.60 rad)** with 150 g.
  The fingertips move 30–45 mm.
- Consequences:
  - With D3's 4 cm table lowering, the sagging hand puts the cube back on the table.
  - The "frozen wrist" of D11a does not stay at 0.
  - The earlier power-grasp runs had the same sag. *Checked 2026-12-05; see "Caveat: earlier
    power-grasp results" below.*
- **Test fixture used here (not D3):** the table goes **8 cm** down at 4 cm/s, and all cube
  motion is measured **in the palm frame**. The settings comparison below is therefore valid
  with the hand sagging, but absolute numbers will change once the wrist is fixed.

### R6.2 Contact settings: dynamic hold of the 34 R2/R4 pinches

**Protocol, per pose (34), per setting, per load:**
- Joint targets are the pose plus 0.15 rad along each finger's Jᵀn. This saturates the
  0.3 N·m cap on the most loaded joint.
- Squeeze 0.3 s → table lowered 8 cm at 4 cm/s → hold 1 s → 2 mN·m about the pinch axis for
  0.5 s.
- Mass changes scale the inertia and call `mj_setConst` (R6.4).

**Loads:**
- nominal: 50 g, μ 1.0;
- hard: 150 g, μ 0.5 (the D8 A2 extremes).

**Settings** are set on the tip and object geoms; the object's priority makes its condim and
friction apply. **Held** means three things:
- both tips touch at the end of the hold;
- the cube moved < 10 mm in the palm frame between the start of lowering and the end of the
  hold;
- there was no cube–table contact during the hold.

Wilson 95% CIs, n = 34 poses each. Multi-CCD is **on by default** in MuJoCo 4.0.1, so the
current D12 setting is "baseline, multi-CCD 1".

Default geometry:

| Setting | Multi-CCD | Held, 50 g μ 1.0 | Held, 150 g μ 0.5 | Spin under 2 mN·m, median (50 g / 150 g) | Contacts per tip | Wall time vs current |
|---|---|---|---|---|---|---|
| baseline (pyramidal, condim 3, impratio 1) | off | 0/34 (0–10%) | 0/34 (0–10%) | n/a (cube rotates out) | 1 | 0.7× |
| **baseline = current D12** | on | **23/34 (51–81%)** | **12/34 (21–52%)** | 2.1° / 2.1° | 3–4 | 1.0× |
| elliptic, condim 4, impratio 1 | off | 1/34 (1–15%) | 1/34 (1–15%) | 5.7° / 1.4° | 1 | 0.8× |
| elliptic, condim 4, impratio 1 | on | 32/34 (81–98%) | 28/34 (66–92%) | 1.2° / 0.8° | 3–4 | 1.1× |
| elliptic, condim 4, impratio 10 | off | 34/34 (90–100%) | 34/34 (90–100%) | 0.5° / 0.6° | 1 | 1.0× |
| **elliptic, condim 4, impratio 10** | **on** | **34/34 (90–100%)** | **34/34 (90–100%)** | **0.2° / 0.1°** | 3–4 | **1.2–1.5×** |
| elliptic, condim 6 (either impratio) | — | same as condim 4 to within 0.1 mm / 0.1° | | | | slower than condim 4 |

Pad-mesh geometry (whole `*-FingerTipAssembly` mesh, poses re-seated; R6.3):

| Setting | Multi-CCD | Held, 50 g | Held, 150 g | Spin, median (50 g / 150 g) |
|---|---|---|---|---|
| baseline | on | 20/34 (42–74%) | **3/34 (3–23%)** | 18.5° / 5.7° |
| elliptic, condim 4, impratio 1 | on | 34/34 (90–100%) | 34/34 (90–100%) | 5.1° / 2.1° |
| elliptic, condim 4, impratio 10 | off | 34/34 | 34/34 | 1.9° / 0.6° |
| elliptic, condim 4, impratio 10 | on | 34/34 (90–100%) | 34/34 (90–100%) | 0.8° / 0.3° |

The full table is in `simval_hold.txt`: drift, rotation, slip, contacts per pair, the
non-precision fraction and r for all 40 combinations.

**What the data show:**
- **`impratio` 10 is the setting that matters.** With it, every pose holds under both loads,
  with either geometry and with multi-CCD on or off. Median drift over the hold is
  ≤ 0.65 mm and median spin under torque ≤ 2°.
- **Multi-CCD matters at `impratio` 1.** With one contact point per tip, the cube rotates
  out of the pinch about the pinch line during lowering.
- **condim 6 adds nothing over condim 4 here.** The rolling friction (0.0001) is too small
  to matter, and condim 6 is slower.
- **The current setting is weakest of the multi-CCD-on settings** (only the multi-CCD-off
  rows hold fewer), and it is the most sensitive to load: 23/34 → 12/34. With the pad mesh
  at 150 g it holds 3/34.
- **Wall time:** the recommended setting costs about 1.2–1.5× the current one per simulated
  second. This is single-core, with the Python metric loop included; it needs a training
  throughput re-measurement (R0) before Phase 3.

**Not explained yet: non-precision contacts during the hold.** In every setting, many hold
steps have a contact that breaks D4/D4a at X = 20:
- 0.9–1.0 of hold steps with the default geometry;
- 0.6–0.9 with the pad mesh.

Traced on pose 0:
- the index contact moves back to 21 mm from the tip (outside X = 20);
- its angle to the pad normal reaches 62° (over 60°);
- the index proximal phalanx touches the cube.

**Hypothesis:** this is caused by the wrist sag and by the cube turning 10–30° in the palm
frame during lowering. It is not yet broken down by cause across poses. It needs re-checking
after the wrist decision, before 2.2, because it bears directly on D6 rule 3.

### R6.3 Pad-mesh variant geometry

| Tip | Hull palm-side extent (x min), default → pad | Distal end (z max) |
|---|---|---|
| Index, middle, ring | −8.0 → −13.1 mm | 45.3 mm, unchanged |
| Pinky | −7.5 → −13.6 mm | 38.3 mm, unchanged |
| Thumb | −8.0 → −8.0 mm, but y ±7.5 → ±10.2 mm and x max 8.0 → 9.6 mm | 30.5 mm, unchanged |

- The thumb's silicone wraps the sides of the tip, not its −x face.
- Placed unchanged on the pad model, the 34 poses penetrate the cube by **4.1 mm** (thumb,
  median; max 6.6 mm) and **3.9 mm** (index, median; max 4.7 mm).
- Backed off along −Jᵀn until they just touch (median 0.036 rad thumb, 0.060 rad index), all
  34 pass D4 + D4a at X = 15, 20 and 25 mm. This holds with X measured from either hull's
  distal end, because the distal ends coincide.
- Choosing the pad mesh would change collision geometry, so R4 would be re-run (D13).

### R6.4 Phase 2.3: inertia scaling and `mj_setConst`

The env scales mass and inertia on reset but **does not call `mj_setConst`**. Measured on the
object body (40 mm cube):

| State | Mass | `body_invweight0` (translation, rotation) |
|---|---|---|
| as loaded | 50 g | 20.0, 7.5e4 |
| set to 20 g, inertia scaled, no `mj_setConst` | 20 g | 20.0, 7.5e4 (**stale**, still the 50 g values) |
| after `mj_setConst` | 20 g | 50.0, 1.875e5 |
| set to 150 g, after `mj_setConst` | 150 g | 6.67, 2.5e4 |

- `mj_setConst` on the modified model gives the same values as on a freshly loaded model
  with that mass (checked).
- `stat.meaninertia` does not change, because the hand dominates it.
- `simval.py` (`set_mass`) calls `mj_setConst`. The training env must do the same (D13 2.3);
  that is a change to the env and is not made yet.

## Caveat: earlier power-grasp results (Thanasis, 2026-11; checked 2026-12-05)

**The wrist sagged in the earlier power-grasp task as well** (original scene, actuated wrist,
0.3 N·m cap). Any result from those runs includes this motion.

Measured on `runs/residual_cube_gripPenalty_20261116-115513` (`best_model.zip`), with its
own `config.yaml`:
- 20 episodes, `reset` seeds 900 000–900 019, deterministic policy;
- the env as it was then, i.e. no `mj_setConst`.

| | Value |
|---|---|
| Success in these 20 episodes | 11/20 |
| Wrist angle at table removal (step 150) | median +0.103 rad (0.082–0.144) |
| Wrist angle at episode end | median **+0.242 rad** (0.096–0.370) |
| Palm displacement after table removal | median **7.1 mm**, max 13.9 mm |

- The wrist is already at about +0.1 rad before the table is removed. kp 2 needs about
  0.14 rad of error to produce the hand's 0.288 N·m gravity torque, whatever the cap.
- The scripted base policy alone shows the same wrist angles (+0.12 to +0.14 rad at the end,
  5 seeds each at 20 g and 150 g). That holds with and without `mj_setConst`, and with the
  0.3 N·m cap or the model's default 1.0 N·m.
- **Not checked:** how much the sag changed those runs' success rates.

## R7. Locked wrist, pad mesh: re-runs and checks (2026-12-05)

**Code:** commit **`e19b2fb`**, with `orca_sim` at **`eee91be`** (fork branch
`precision-grasp`, not pushed). Scene variant: `OrcaHandGrasp(wrist="locked",
tip_collision="pad")`. Contact settings per D12: elliptic cone, condim 4, `impratio` 10,
multi-CCD on, MuJoCo 4.0.1. The Coulomb test also ran `impratio` 1 for comparison.

### R7.1 Placement coverage with the pad mesh (R4 method)

- **Region:** D8 as approved, centre (0.19, −0.04) ± 5 mm, yaw 45° ± 10°, sides 34–40 mm.
- **Sample:** 1,000 fresh placements (seed 3); 300 000 joint samples per finger (seed 0).
- **Run:** 6 workers, 7 min; available memory never below 8 GB.

| X | Covered | Wilson 95% CI |
|---|---|---|
| 15, 20, 25 mm | **981/1000 = 98.1%** | 97.1–98.8% |

- With the inner-core hull this was 92.5% (R4).
- Check outcomes over all attempts at X = 20: hand touches the table 5,608; cube touches
  another link 1,330; pad side (D4a) 430; outside X 23; no face contact 62.

### R7.2 Coulomb sanity test (D12)

**Setup:**
- 10 of the 34 poses (0, 3, …, 27); 100 g cube.
- D3 lift (4 cm at 4 cm/s), then 0.5 s hold, then μ lowered linearly from 1.0 to 0 over 10 s.
- **Onset** = the first step where the cube's palm-frame speed, averaged over 20 ms, exceeds
  20 mm/s (gross slip).
- At 50 ms before onset: r = Σ tip normal forces / (m g / μ) (D6), and
  **r_c = 1 − Σᵢ Nᵢ (nᵢ·ẑ) / (m g)**. r_c is the Coulomb threshold for the actual contact
  normals; normal forces with an upward component carry part of the weight.
- Coulomb predicts onset at r ≈ r_c, or above it if the friction must also resist a torque.

| `impratio` | r at onset, median (range) | r/r_c, median (range) | μ at onset, median | Creep, mm/s, at 2.5 ≤ r ≤ 3.5 |
|---|---|---|---|---|
| 1 | 1.57 (0.94–3.57) | 1.29 (1.01–1.96) | 0.150 | 1.39 |
| **10** | **1.06 (0.91–1.30)** | **1.10 (0.94–1.32)** | 0.093 | **0.18** |

- No pose had a non-tip contact ≥ 0.05 N during the ramp, and every pose reached onset.
- **`impratio` 10 does not hold below the Coulomb limit.** The lowest r/r_c is 0.94; the bar
  for concern was r < 0.8.
- **`impratio` 1 lets go early,** up to twice the Coulomb threshold, and creeps 8× faster.
- A first version detected onset as total movement > 0.5–2 mm. It triggered on creep at
  μ ≈ 0.98, so it was replaced by the speed criterion; it is not used.

### R7.3 Static wrist torque (D15)

`precision/wrist_torque.py`, original scene (actuated wrist at 0):

- τ = Σ mᵢ ((rᵢ − p) × g)·a over the 17 bodies distal to the wrist (0.487 kg), plus the cube
  at its pinch position. p and a are the wrist anchor and axis.
- Cross-check: open pose, no cube, +0.285 N·m, against MuJoCo `qfrc_bias` −0.285 N·m (sign
  convention).

| Cube | \|τ\| over the 34 pinch poses, median | max |
|---|---|---|
| none | 0.288 N·m | 0.291 N·m |
| 50 g | 0.340 N·m | 0.345 N·m |
| **150 g** | 0.444 N·m | **0.455 N·m** |

**T = 0.455 N·m**, or ≥ 0.91 N·m with a 2× margin (D15).

### R7.4 Hold test with locked wrist and pad mesh, and the D4/D4a breakdown

**Setup:** R6.2 protocol, with D3's 4 cm lowering (no fixture needed; the wrist is at 0).
Re-seated poses (R6.3), 34 poses, n = 34 per cell.

| Setting | Held, 50 g μ 1.0 | Held, 150 g μ 0.5 | Spin, median, 50 g / 150 g |
|---|---|---|---|
| baseline, multi-CCD on | 33/34 (85–99%) | 4/34 (5–27%) | 20.7° / 7.3° |
| elliptic, condim 4, `impratio` 1, multi-CCD on | 34/34 (90–100%) | 34/34 (90–100%) | 5.2° / 2.2° |
| **D12: elliptic, condim 4, `impratio` 10, multi-CCD on** | **34/34 (90–100%)** | **34/34 (90–100%)** | **1.1° / 0.5°** |

With D12, the palm-frame drift over the hold is 0.45 / 0.29 mm (median, held poses). The full
grid is in `simval_hold_r7.txt`.

**D4/D4a violations during the hold, by finger and type.** Mean fraction of hold steps over
all 34 poses, D12 setting, contacts ≥ 0.05 N:

| Category | 50 g | 150 g |
|---|---|---|
| **Index: dorsal (contact > 60° from the pad normal)** | **0.42** | **0.51** |
| Thumb proximal link (`T-PP`) touches the cube | 0.02 | 0.03 |
| Thumb: outside X, or dorsal | < 0.01 | < 0.01 |
| *Sensitivity, D4a at 45°:* index beyond 45° | 0.97 | 0.97 |
| *Sensitivity:* thumb beyond 45° | 0.03 | 0.02 |
| Any violation (D6 rule 3 counts 60° only) | 0.44 | 0.54 |

- With the wrist locked, the violations are still there, so **the R6.2 hypothesis (wrist
  sag) is rejected.**
- The dominant violation is the **index pad angle**. It depends on the pose's starting
  (static, re-seated) index angle; correlation with the dorsal fraction is +0.78:

| Index static pad angle | Poses | Index-dorsal fraction of hold steps, 50 g / 150 g |
|---|---|---|
| < 40° | 13 | **0.00 / 0.00** |
| 40–50° | 14 | 0.53 / 0.73 |
| 50–60° | 7 | 1.00 / 1.00 |

- **Mechanism, observed:** under the squeeze the index pad rolls a further 10–20° relative to
  the contact normal. A pose that starts within 40° stays within 60°; above about 50° it
  always ends past 60°.
- This is a property of the poses, not of the contact model. All settings show it; D12 the
  least.

### R7.5 Env changes

- `mj_setConst` is now called after the mass and inertia are set on reset.
- New unit tests:
  - `body_invweight0` = (1/m, 1/I) after 5 randomised resets;
  - the wrist-locked variant: 16 actuators, no wrist joint, palm motionless with no table;
  - the pad variant uses the pad meshes.
- `pytest`: **53 passed**, including the existing scripted-grasp tests, with the default
  scene unchanged.

## R8. Index pad angle: coverage with a starting-angle limit, and pad rolling vs grip strength (2026-12-06)

**Code:** ORCA commit **`3e5971c`**, `orca_sim` **`eee91be`** (local only, README).
Scene and contact settings as R7: locked wrist, pad mesh, D12 (elliptic, condim 4,
`impratio` 10, multi-CCD on), MuJoCo 4.0.1.

**Starting index pad angle** (D13, 2026-12-06): the largest angle, over the index–cube
contacts of the static (re-seated) pose, between the contact normal (finger → cube) and the
pad normal. It reproduces the R7.4 bins exactly: < 40°: 13 poses, 40–50°: 14, 50–60°: 7.

**Measurement resolution.** On the pad mesh, the contact normal is the normal of a mesh
facet, so the measured angles take only a few values about 4.5° apart: 33.7, 38, 42.3,
46.8, 51.3, 55.8, 60.5, 64.5, 69.2 and 73.8°. A pad "rolls" one facet at a time; a 60°
limit is effectively "the 60.5° facet or beyond".

### R8.1 Placement coverage with the index starting angle limited

R7.1 method (`placement.py coverage`, `ORCA_INDEX_MAX_DEG`), approved D8 region, 1,000 fresh
placements (seed 4), 4 workers, about 8 min each. The index must start at or below the limit;
the thumb keeps D4a's 60°. The result is the same at X = 15, 20 and 25 mm.

| Index starting-angle limit | Covered | Wilson 95% CI |
|---|---|---|
| none (60°, R7.1) | 981/1000 = 98.1% | 97.1–98.8% |
| **45°** | **506/1000 = 50.6%** | 47.5–53.7% |
| **40°** | **304/1000 = 30.4%** | 27.6–33.3% |

- Both are below the 90% bar, so **FALLBACK 1A** applies (overnight plan): look for a
  shifted region (R8.3).
- Check outcomes over all attempts at 40°: hand touches the table 4,076; no thumb/index face
  contact 2,705; index starting angle above the limit 1,079; cube touches another link 889.
  Most low-angle index poses put another link on the table or the cube.
- The 45° result could not be computed from the 40° run: the run stores only covered or not
  per placement, and the search stops at the first valid pose. A sweep mode now records the
  strictest covered limit per placement (40, 45, 50 or 60°).

### R8.2 Pad rolling vs grip strength

**Setup** (`precision/simval.py grip`, out/`grip_sweep_r8.{csv,txt}`):
- 10 of the 34 R2 poses, sorted by starting angle and evenly spaced: poses 1, 2, 6, 9, 11,
  12, 14, 18, 19 and 32. Starting angles 29–60°: four below 40°, four at 43°, one at 52°,
  one at 60°.
- R7.4 hold protocol: squeeze, D3 lowering 4 cm, 1 s hold. The 0.5 s torque phase also ran;
  it is not used here.
- **Closing offset**: joint target past contact along Jᵀn (inf-norm), 0.025, 0.05, 0.075,
  0.10 and 0.15 rad. 0.15 is the R7.4 value; with kp 2 it saturates the 0.3 N·m cap on the
  most loaded joint.
- Loads 50 g μ 1.0 and 150 g μ 0.5. 100 sims, 14 s, one process.
- Index angle "at end" = mean over the last 0.1 s of the hold; "max" over the hold.
  Force = thumb + index normal force (D6 rule 4 limits the total to F_max = 10 N).

| Offset (rad) | Held, 50 g μ 1.0 | Held, 150 g μ 0.5 | r, median, 50 g / 150 g | Index angle at end, median rise over start, 50 g / 150 g | Runs with any index-dorsal step (of 10), 50 g / 150 g | Max tip force > 10 N (of 10), 50 g / 150 g |
|---|---|---|---|---|---|---|
| 0.025 | 10/10 | **1/10** | 5.1 / 0.0 | +4° / +4° | 1 / 1 | 0 / 0 |
| 0.05 | 10/10 | 8/10 | 8.5 / 1.3 | +8° / +13° | 1 / 4 | 0 / 0 |
| 0.075 | 10/10 | 10/10 | 12.1 / 1.9 | +9° / +11° | 1 / 1 | 0 / 0 |
| 0.10 | 10/10 | 10/10 | 15.7 / 2.6 | +9° / +12° | 2 / 2 | 1 / 1 |
| **0.15 (R7.4)** | 10/10 | 10/10 | 20.7 / 3.4 | **+16° / +17°** | **6 / 6** | **8 / 8** |

Wilson 95% CIs: 10/10 is 72–100%; 8/10 is 49–94%; 1/10 is 2–40%.

**By starting angle** (both loads, held runs; maximum index angle over the hold):

| Starting angle | Poses | 0.05 | 0.075 | 0.10 | 0.15 |
|---|---|---|---|---|---|
| < 40° (29–39°) | 4 | max 51°, 0 dorsal | 47°, 0 | 51°, 0 | 55°, 0 |
| 40–50° (all 43°) | 4 | 61°, 1 of 6 held runs | 56°, 0 | 57°, 0 | **61°, 8 of 8** |
| 50–60° (52°, 60°) | 2 | 65°, 3 of 4 | 69°, 2 of 4 | 69°, 4 of 4 | 74°, 4 of 4 |

**Findings:**
- **Grip force is set by the offset, almost independent of the load:** total tip normal
  force ≈ 1.4 N + 61 N/rad × offset (pooled fit over held runs, residual SD 1.1 N).
- **Rolling grows with grip force.** From 0.10 to 0.15 rad the rise roughly doubles
  (+9–12° to +16–17°). Below 0.10 it is +4–13°, larger with the heavier cube.
- **The R7.4 offset (0.15) is too strong.** The total tip force exceeds D6's F_max = 10 N in
  8/10 runs at both loads (median of the maximum 10.2–10.3 N), and 6/10 runs roll past 60°.
  At 0.10, only pose 1 (starting at 60°) goes over 10 N. This also contradicts R2's static
  estimate that a two-finger pinch cannot exceed about 8.4 N (D6 note); that estimate was a
  hypothesis.
- **The lightest working offset for 150 g μ 0.5 is 0.075** (10/10). At 0.05 two poses drop
  (8/10); at 0.025 nine drop. For 50 g μ 1.0 every offset holds, and even 0.025 gives r = 5,
  above D6's band of 1.3–3. The script alone cannot reach that band for light cubes: 0.025
  already gives about 2.5 N, which is r ≈ 5 at 50 g μ 1.0 and r ≈ 15 at 20 g μ 1.2.
- **Starting below 40° never went dorsal** at any offset (max 55° at 0.15, 51° at ≤ 0.10).
  **Starting at 43°** stays within 60° up to 0.10 (max 57°, one facet below the limit) but
  goes past at 0.15. **Starting above 50°** goes dorsal at every offset.
- *Limits of this sample:* 10 poses; the 40–45° range is four poses on the same facet
  (43°). Only one closing direction (Jᵀn) was tested.

### R8.4 Hold test on all 34 poses at the 0.075 rad closing offset (amendment 7)

R7.4 protocol (locked wrist, pad mesh, D12, D3 lowering 4 cm, re-seated poses), squeeze
**0.075 rad** instead of 0.15 (`ORCA_SQUEEZE=0.075`, out/`simval_hold_r8_off075.*`).
Multi-CCD on. 34 poses per load.

- **Held: 34/34 at 50 g μ 1.0 and 34/34 at 150 g μ 0.5** (Wilson 95% CI 90–100% each).
  Median r 11.9 and 1.9; spin under the 2 mN·m torque, median 1.3° and 0.5°.

**Index-dorsal fraction of hold steps, by starting angle** (mean over poses):

| Starting index angle | Poses | 0.075 rad, 50 g / 150 g | 0.15 rad (R7.4), 50 g / 150 g |
|---|---|---|---|
| ≤ 38.7° | 13 | **0.000 / 0.000** | 0.000 / 0.000 |
| 42.6–43.2° (the 42.x° facet) | 14 | **0.000 / 0.000** (0 of 14 poses with any dorsal step) | 0.531 / 0.729 (11 of 14) |
| 52.0–60.0° | 7 | 0.429 / 0.429 (3 of 7) | 1.000 / 1.000 (7 of 7) |

- The amendment's bar was > 5% for the poses at or below the 42.x° facet. They show 0%, so
  **the 45° limit stands** (D17).

### R8.3 Region search (FALLBACK 1A, revised by amendment 8)

`placement.py sweep`: for each placement, the strictest index starting-angle limit at which
it is covered (40, 45, 50 or 60°; X = 20). Locked wrist, pad mesh. Placements are drawn from
a wide area: centre (0.19, −0.04) ± 20 mm, yaw 45° ± 25°, sides 34–40 mm (seed 5).

| Hand raise | Placements | Covered at 40° / 45° / 50° / 60° | Run |
|---|---|---|---|
| +0 mm | 1,500 | 162 / 246 / 349 / 571 | 7 workers, 13 min |
| +5 mm | — | — | **killed by the memory watchdog** (5 GB free) after 5.6 min |
| +10 mm | — | — | **killed by the memory watchdog** after 3 min |

- A first +0 mm sweep (2,500 placements, ±15 mm) was also killed by the watchdog. I had run
  small tests alongside it; that should not have happened.
- The +5 and +10 mm sweeps were not repeated: the 60-minute budget for the search was nearly
  used up, and the +0 mm candidate already looked above the 80% target. **The effect of hand
  height is therefore not measured.**
- Coverage at 45° over the +0 mm sweep: by yaw, 25–29% for 30–55° and 0% above 60°; by
  centre shift, best at +0 to +10 mm in x and +5 to +10 mm in y.

**Candidate windows** (`region_pick.py`; box half-width 5 mm as in D8; ranked by the Wilson
lower bound, n ≥ 30 sweep placements per window):

| Centre shift (x, y) | Yaw | Sweep estimate at 45° |
|---|---|---|
| **(+7.5, +7.5) mm** | **45° ± 10°** | **36/36 (lower bound 90.4%)** |
| (+5.0, +12.5) mm | 45° ± 10° | 33/34 |
| (+2.5, +7.5) mm | 42.5° ± 10° | 29/30 |

Picked: centre **(0.1975, −0.0325) m** ± 5 mm, yaw 45° ± 10°, sides 34–40 mm, hand raise
+0 mm. Validation on **1,000 fresh placements** (seed 6), index limit 45°, 5 workers, 7.3 min,
at least 10 GB free throughout:

| X | Covered | Wilson 95% CI |
|---|---|---|
| 15 mm | 928/1000 = 92.8% | 91.0–94.2% |
| **20 mm** | **935/1000 = 93.5%** | **91.8–94.9%** |
| 25 mm | 937/1000 = 93.7% | 92.0–95.0% |

**≥ 80%, so this region is used** (D17, D8). For comparison, the approved D8 region covers
50.6% at 45° (R8.1).

## R9. Phase 2.2: scripted precision-grasp baseline (2026-12-06, overnight STEP 2)

**Code:** ORCA commit **`f113baf`**, `orca_sim` `eee91be` (local only). Env
`precision/stage_a.py` (D3 timeline, D5/D6/D10, D11 observation, D12 settings, locked wrist,
pad mesh). Evaluator `precision/eval_a.py`. Scripted only: the residual is zero.

**Setup:**
- Region and pose selection per D17: centre (0.1975, −0.0325) ± 5 mm, yaw 45° ± 10°, sides
  34–40 mm; thumb–index pose at the 45° index limit, else at 60°, else none.
- Pose library (`placement.py library`, 7.4 min): static_feasible **93.3%** of 2,000 training
  placements, **95.0%** of the 200 selection placements, **94.2%** of the 500 test
  placements. Without any pose (the hand stays open): 77 / 8 / 17.
- Object range **A0**: 20–100 g, μ 0.8–1.2 (D8), drawn per episode seed.
- Closing offset 0.075 rad (D17). Deterministic. D6 success at X = 20 unless stated.

**Tuning on the 200 selection seeds only** (5 variants; choice by D6 headline success):

| Variant | Change from D17 defaults | Selection success | Wilson 95% CI | Failure phases |
|---|---|---|---|---|
| V1 | none (pre-pose back-off 0.30 rad; 0.4 / 0.9 / 1.2 s) | 166/200 = 83.0% | 77.2–87.6% | hold 25, approach 8, closure 1 |
| **V2** | **back-off 0.15 rad** | **169/200 = 84.5%** | 78.8–88.9% | hold 23, approach 8 |
| V3 | back-off 0.50 rad | 168/200 = 84.0% | 78.3–88.4% | hold 24, approach 8 |
| V4 | slower closing (contact 1.1 s, closed 1.45 s) | 168/200 = 84.0% | 78.3–88.4% | hold 23, approach 8, closure 1 |
| V5 | faster (0.3 / 0.6 / 0.75 s) | 168/200 = 84.0% | 78.3–88.4% | hold 24, approach 8 |

The variants are within noise of each other; V2 is chosen by the rule.

**V1 failure breakdown** (the hold failures all break rule 3; all are static_feasible):
- tip contact **outside the distal 20 mm**: 15 episodes. The contact point moves proximally
  along the finger after closing;
- **thumb base or proximal link** (category `thumb_base`, thumb links other than T-DP)
  touching the cube: 9 episodes, index starting angles 33–43°;
- the 8 approach failures are the 8 placements with no pose at all.

**D3 check (lowering speed), V2 on the 200 selection seeds:**

| Lowering | Success | Wilson 95% CI |
|---|---|---|
| 4 cm/s (D3) | 169/200 = 84.5% | 78.8–88.9% |
| 2 cm/s (lowering 1.5–3.5 s, hold window 3.5–5.0 s) | 166/200 = 83.0% | 77.2–87.6% |

Discordant pairs: 5 succeed only at 4 cm/s, 2 only at 2 cm/s; **exact McNemar p = 0.45**.
No significant difference: D3's hypothesis that 4 cm/s is quasi-static is not contradicted.

**Reported: V2 on the 500 test seeds** (`stageA_eval_V2_test.{csv,txt}`):

| | Success | Wilson 95% CI |
|---|---|---|
| **D6 headline, all episodes** | **424/500 = 84.8%** | **81.4–87.7%** |
| D6 headline, static_feasible episodes | 414/471 = 87.9% | 84.6–90.5% |
| X = 15 / X = 25 | 84.4% / 86.2% | 81.0–87.3% / 82.9–88.9% |
| strict (rules 2 and 3 on every step) | 423/500 = 84.6% | 81.2–87.5% |

- **Failure phase:** hold 58, approach 17 (no pose), closure 1.
- **D6 rules**, over the 483 episodes reaching the hold window: rule 1 (lifted) 483; rule 2
  481; **rule 3: 424**; rule 4 (≤ 10 N) 483. Rule 3, non-precision contact, is the only
  material failure.
- **D10, medians [p10, p90] over those 483:**
  - r: 8.1 [4.7, 16.8]. The script grips far above D6's band of 1.3–3 on A0 cubes, as R8.2
    predicted.
  - total tip force max: 4.8 N [3.9, 5.7]; per tip about 2.3 N each.
  - slip: 0.77 mm [0.49, 1.07]; rotation over the hold: 2.2° [1.3, 3.6]; drift: 0.31 mm.
  - time to grasp: 0.91 s; time to lift (bottom 2 cm above the table): 2.02 s.
- **Go/no-go (D13): ≥ 30% → GO.** On to the Phase 3 pilot (D16).

## R10. Phase 3 pilot: residual PPO on Stage A (2026-12-06, overnight STEP 3; PILOT, not a reported result)

### R10.1 Throughput and memory

`train_a.py --throughput`: Stage A env (D12 settings, pad mesh, Python contact metrics every
env step), PPO as in D16.

| Workers | PPO steps/s | Memory |
|---|---|---|
| 3 | **1,402** | 5.35 GB total (7 processes); each worker 1.3 GB steady, 2.16 GB peak at start-up |
| 10 | — | **killed by the memory watchdog at 61 s** (5 GB free) |

- A Stage A worker uses about 1.3 GB, against the old power-grasp env's ~1.2 GB (R0), but
  the PC has only about 20 GB available, so 10 workers do not fit. The pilot uses 8.
- For comparison, R0 measured about 4,600 PPO steps/s with 12 workers on the old env.

### R10.2 Pilot run `pilot_A0_s0` (PILOT: exploratory, selection seeds only, not a reported result)

**Code:** ORCA commit **`419a1b6`** (the pilot ran on the code of `f113baf` plus the
worker-import fix and the memory changes in this commit), `orca_sim` `eee91be`.
- Config D16; script V2 (D17); object range A0; training seed 0; **8 workers**.
- Run folder `grasp_rl/runs_a/pilot_A0_s0/` (git-ignored). Log and config copied to
  `precision/out/pilot_A0_s0_{log,config}.json`.

| Steps | Selection success (100 seeds) | Wilson 95% CI | Over static_feasible | Failure phases | r, median | Wall |
|---|---|---|---|---|---|---|
| 0 (= script) | 87/100 | 79.0–92.2% | 88.8% (98) | hold 11, approach 2 | 8.14 | 04:51 |
| 1M | 97/100 | 91.5–99.0% | 99.0% | hold 1, approach 2 | 5.51 | 04:59 |
| 2M | 98/100 | 93.0–99.4% | **100%** | approach 2 | **2.28** | 05:08 |
| 3M | 98/100 | 93.0–99.4% | 100% | approach 2 | 2.54 | 05:17 |

- **Step-0 check passed:** 87/100 lies inside the scripted baseline's CI (78.8–88.9%), so
  the zero-initialised residual reproduces the script.
- **Stopped at 3M steps** by the rule "3 evaluations in a row ≥ 90%". Training wall time
  25.7 min (about 2,200 steps/s with 8 workers, including 4 evaluations of ~50 s).
- **Final: best checkpoint (3M) on all 200 selection seeds: 192/200 = 96.0%** (95% CI
  92.3–98.0%). Over static_feasible episodes: **190/190 = 100%**. Scripted V2 on the same
  seeds: 169/200 = 84.5%.
- **All 8 failures are the placements with no pose at all** (the library found none, even
  at 60°); the hand never closes, so the residual cannot help. The residual removed every
  rule-3 (non-precision) failure of the script and brought the grip ratio from r ≈ 8 into
  D6's band (median 2.5).
- *Caveats:* one training seed; selection seeds were used both for the stopping rule and
  for this number; object range A0 only. Not a test-seed result.

## R11. Stage B PREVIEW on the pilot checkpoint (2026-12-06, overnight step 4a; Stage B is not defined yet)

**Code:** ORCA commit **`1f43c9d`**. `eval_a.py --stageb`; pilot checkpoint
`pilot_A0_s0/model_3000000` (R10.2) and script V2 alone, both on the **200 selection
seeds**, object range A0.
- **Drop:** the table is removed instantly at 1.5 s instead of being lowered (D3's old task).
- **Push:** a force of 0.5, 1 or 2 N on the cube for 0.1 s at 3.0 s (inside the hold
  window), horizontal, in a random direction drawn from the episode seed. A0 cubes weigh
  0.2–1.0 N.
- **Held** = not dropped, and the thumb plus another tip in contact at the end.

| Condition | Script V2: held | Policy (3M): held | Paired: held only by script / only by policy | Exact McNemar |
|---|---|---|---|---|
| D3 lowering (reference) | 192/200 = 96.0% (92.3–98.0%) | 192/200 = 96.0% (92.3–98.0%) | 0 / 0 | p = 1 |
| Table dropped instantly | 192/200 = 96.0% | 192/200 = 96.0% | 0 / 0 | p = 1 |
| Push 0.5 N | 192/200 = 96.0% | 187/200 = 93.5% (89.2–96.2%) | 5 / 0 | p = 0.06 |
| Push 1 N | 192/200 = 96.0% | **168/200 = 84.0%** (78.3–88.4%) | 24 / 0 | **p = 1e-7** |
| Push 2 N | 176/200 = 88.0% (82.8–91.8%) | **112/200 = 56.0%** (49.1–62.7%) | 70 / 6 | **p = 6e-15** |

D6 headline success in the same runs (script / policy): drop 84.0% / 96.0%; push 0.5 N
84.5% / 90.0%; 1 N 83.5% / 75.0%; 2 N 72.5% / 46.0%. The 8 placements without a pose
fail in every condition.

- **Surprising: the trained residual is less robust to pushes than the script.** It learned
  to grip lightly (median r 2.5, inside D6's band, against the script's r ≈ 8), which the
  Stage A reward encourages. With less normal force, 1–2 N pushes slide the cube out.
- Dropping the table instantly makes no difference to either, at A0 masses.
- *Hypothesis, not tested:* Stage B will need perturbations during training, or a higher
  force band, if push robustness matters. D6's band (r 1.3–3) and robustness pull in
  opposite directions.

**R11b. The same runs in units of the object's weight** (2026-12-06; no new runs, from the R11 CSVs,
commit `1105fac`). Each episode's push in N divided by its m·g (A0 masses 20–100 g, so the three
fixed forces span 0.51–9.8·m·g). Held rate per bin, the 8 no-pose placements left out (they fail
in every condition); exact McNemar, paired on (seed, push).

| Push / (m·g) | Episodes | Script V2: held | Policy (3M): held | Held only by script / only by policy | Exact McNemar |
|---|---|---|---|---|---|
| 0.5–0.75 | 74 | 74/74 = 100% (95.1–100%) | 74/74 = 100% (95.1–100%) | 0 / 0 | p = 1 |
| 0.75–1.5 | 157 | 157/157 = 100% (97.6–100%) | 156/157 = 99.4% (96.5–99.9%) | 1 / 0 | p = 1 |
| 1.5–3 | 192 | 188/192 = 97.9% (94.8–99.2%) | 162/192 = 84.4% (78.6–88.8%) | 28 / 2 | p = 9e-7 |
| 3–6 | 118 | 110/118 = 93.2% (87.2–96.5%) | 67/118 = 56.8% (47.8–65.4%) | 47 / 4 | p = 2e-10 |
| 6–10 | 35 | 31/35 = 88.6% (74.0–95.5%) | 8/35 = 22.9% (12.1–39.0%) | 23 / 0 | p = 2e-7 |

- Below 1.5·m·g the residual policy is as robust as the script. The gap opens at 1.5·m·g and
  widens with the push. The script loses only 2–11% even at 3–10·m·g.
- Caveat: the bins mix push levels and masses (a 6–10·m·g bin is light cubes pushed with 1–2 N),
  and the bin sizes differ. A0 only. Input for D18.

### R10.3 A1 continuation `pilot_A1_from3M` (PILOT, overnight step 4b)

**Code:** ORCA commit **`54a5c54`**. From `pilot_A0_s0/model_3000000` (and its
observation statistics); object range **A1** (20–150 g, μ 0.6–1.2); same D16 config, 8
workers; at most 10M steps; same evaluation and stopping rules, on A1 selection seeds
(steps counted from the start of the continuation). Scripted V2 on A1, 200 selection seeds:
**171/200 = 85.5%** (95% CI 80.0–89.7%).

| Continuation steps | A1 selection success (100 seeds) | Wilson 95% CI | Failure phases | r, median |
|---|---|---|---|---|
| 0 (the A0 checkpoint) | 98/100 | 93.0–99.4% | approach 2 | 2.17 |
| 1M | 98/100 | 93.0–99.4% | approach 2 | 1.98 |
| 2M | 94/100 | 88–97% | hold 4, approach 2 | 2.27 |

- Stopped at 2M by "3 evaluations in a row ≥ 90%" (20 min).
- **Final: best checkpoint (1M) on all 200 A1 selection seeds: 192/200 = 96.0%** (95% CI
  92.3–98.0%); over static_feasible 100%. All 8 failures are the placements without a pose.
- **The A0 checkpoint already handled A1 objects** (98/100 before any A1 training); the
  continuation did not measurably change it.

## R12. Palm-up grasp cache, PROVISIONAL (2026-12-06, overnight step 4c; D14 PREP, does not scope D7)

**Code:** ORCA commit **`51fded0`**, `precision/palmup_cache.py`; out/`palmup_cache_provisional.{csv,txt}`.

**Setup:**
- The 594 valid palm-up three-finger poses (thumb + index + middle) from R5, cube side
  36 mm. Locked wrist, pad mesh, D12 contact settings.
- Palm-up mount as in `stagec.py`; R3 found it equals upstream's palm-up mount, mirrored for
  the left hand.
- Each finger is first re-seated: backed off along −Jᵀn until the pad mesh no longer
  penetrates, because R5 used the core hull.
- Then 1 s settle with fixed joint targets: the seated pose plus 0.075 rad along Jᵀn (D17's
  offset) for the three fingers.
- **Kept** if not dropped (within 20 mm), fingertip-only contact (D4/D4a, X = 20) over the
  last 0.9 s, all three tips touching at the end, and drift < 5 mm.
- Grid: mass 20/50/100/150 g × μ 0.5/0.8/1.2; 7,128 settles, 2.6 min, no numerical
  instability.

| Mass | μ 0.5 | μ 0.8 | μ 1.2 |
|---|---|---|---|
| 20 g | 229/594 = 38.6% | 270 = 45.5% | 277 = 46.6% |
| 50 g | 217 = 36.5% | 265 = 44.6% | 267 = 44.9% |
| 100 g | 203 = 34.2% | 258 = 43.4% | 266 = 44.8% |
| 150 g | 180 = 30.3% | 248 = 41.8% | 269 = 45.3% |

(Wilson 95% CIs are ±3.5–4 points; full table in the .txt.)
- **Poses kept at every mass and μ: 163/594**; at at least one: 310/594.
- Rejections:
  - **Non-precision contact** is the most common, in 155–252 settles per cell. A pose found
    statically on the core hull often touches with a proximal link once the pad mesh is
    seated and squeezed.
  - **Drops** grow with mass and lower μ: 28 at 20 g μ 1.2, up to 121 at 150 g μ 0.5.
  - Median drift is 2.8–6.1 mm, against the 5 mm bar. The squeeze alone moves the cube a
    few mm.
- Not used for anything yet (D14).

**R12b. One-finger lift on the cache (option (b) prep, D7a check 5; PROVISIONAL)** (2026-12-06, after the D19 runs).
**Code:** `precision/palmup_lift.py` (ORCA commit **`138dabc`**);
out/`palmup_lift_provisional.{csv,txt}`.
- **Poses:** the 163 cache poses kept at every mass and μ (R12). Same scene, re-seat and grid
  (4 masses × 3 μ).
- **Protocol per pose, grid point and finger:**
  - 1 s settle as in R12;
  - one finger's target moves 0.3 rad (inf-norm) back along −Jᵀn over 0.2 s;
  - the other two keep their targets (seated + 0.075 rad);
  - 1 s hold.
- **Kept if:** not dropped (within 20 mm), fingertip-only contact over the last 0.9 s, both remaining tips touching
  at the end, drift < 5 mm from the lift start.
- 5,868 sims, 142 s, 5 workers. No instability. All three tips were touching before every lift.

| Mass | μ | Lift index (thumb + middle hold) | Lift middle (thumb + index hold) | Lift thumb (control) |
|---|---|---|---|---|
| 20 g | 0.5 / 0.8 / 1.2 | 76% / 86% / 86% | 83% / 90% / 90% | 0% |
| 50 g | 0.5 / 0.8 / 1.2 | 63% / 83% / 84% | 75% / 87% / 86% | 0% |
| 100 g | 0.5 / 0.8 / 1.2 | 37% / 64% / 79% | 58% / 80% / 80% | 0% |
| 150 g | 0.5 / 0.8 / 1.2 | **19%** / 46% / 64% | **42%** / 64% / 70% | 0% |

(n = 163 per cell; Wilson 95% CIs ±5–8 points, in the .txt.)

- **Two-finger hold after a lift, per pose, at every mass and μ:**
  - index lifted: 31/163;
  - middle lifted: 63/163;
  - **both lifts (needed for a gait that alternates them): 8/163.**
- At ≥ 1 grid point: 141/163 (index lifted) and 148/163 (middle lifted).
- **Thumb lift: 0/163 everywhere**, as expected: index and middle touch the same face, so no opposing pair is left.
  The cube falls out (median drift 43–49 mm).
- **The lift fails mostly with heavy, low-μ cubes.** At 150 g μ 0.5 the cube drops in 74 (index lifted) and 33
  (middle lifted) of the 163 poses.
  - Failures are mostly non-precision contact or a drop. Median drift is 2.6–5.8 mm, close to the 5 mm bar.
- *Caveats:*
  - Fixed joint targets: the remaining two fingers do not squeeze harder when the third lets go. A controller
    could; this is a lower bound for what a policy can hold.
  - Static holds only: no rotation was attempted.
  - Option (b) stays a stretch goal (D7).

## R13. Stage A final runs (2026-12-06; D19)

### R13.0 Script V2 on the A2 object range (reference for D19)

**Code:** ORCA commit **`1105fac`** (the eval code of `1c0cc05`). `eval_a.py --stage A2 --script
'{"backoff": 0.15}'`; out/`stageA_eval_V2_A2{,_test}.{csv,txt}`.

| Seeds | D6 headline success | Over static_feasible | Held at the end | Failure phases |
|---|---|---|---|---|
| 200 selection | 167/200 = 83.5% (77.7–88.0%) | 165/190 = 86.8% (81.3–90.9%) | 190/200 = 95.0% | hold 25, approach 8 |
| 500 test | **418/500 = 83.6%** (80.1–86.6%) | 408/471 = 86.6% (83.3–89.4%) | 478/500 = 95.6% | hold 64, approach 17, closure 1 |

The selection CI (77.7–88.0%) is D19's step-0 check; the test rows are the paired comparator.


### R13.1 Run log (D19)

- **Seed 0** (11:52–12:46, evaluations included): ran to 6M steps without incident; peak job PSS about 11 GB.
- **Seed 1, first attempt: killed at 12:51** (5.5 min in, during training) by the **MemAvailable < 6 GB guard**
  (job PSS 11.1 GB; free memory fell to 5 GB). Cause: an interactive `view_a.py` viewer (1.8 GB) was started at
  the same time. Not a growth of the job. Per the retry rule (D19), seed 1 restarts **once from scratch** (2 min
  after the viewer closed); the killed run is kept as `runs_a/final_A_s1_killed1`. A second kill of seed 1 would
  stop the pipeline.
- **Seed 1, second attempt** (12:58–13:59): ran to 6M steps without incident.
- **Seed 2, first attempt: killed at 14:53** (≈ 5.7M steps, just before its last evaluation; 95/100 at 5M) by the
  MemAvailable < 6 GB guard. No viewer this time: the job stayed at 11 GB while other programs on the PC grew
  (Chrome ≈ 2.5 GB, gnome-software 1 GB, VS Code). Kept as `runs_a/final_A_s2_killed1`.
- **Seed 2, retry: killed at 14:56**, 57 s after the restart, during the workers' start-up peak (free memory
  5 GB). Kept as `runs_a/final_A_s2_killed2`. Other programs then held about 15 GB, against about 11 GB in the
  morning, so the 8-worker job (≈ 11 GB) no longer fitted above the 6 GB guard.
- **Pipeline stopped** under the retry rule (same seed killed twice).
- **Seed 2, third attempt** (Michalis: memory freed, guards unchanged), started 15:00:33 and **stopped by us at
  15:02** to apply the 4 GB guard (D19), folder `final_A_s2_stopped3`.
- **Seed 2, run with the 4 GB guard** (15:03–16:07): ran to 6M steps without incident; minimum free memory during
  the evaluations 10 GB. It reproduced the killed run exactly (same seed: 98/97/96/96/95 at 1–5M).

### R13.2 Stage A final result: three seeds (D19)

**Code:** ORCA commit **`1105fac`** (trainer, pipeline; the 4 GB guard of `cee175d` changes only the watchdog),
`orca_sim` `eee91be`; report `precision/final_a_report.py`, full text with all D10 metrics in
out/`stageA_final_report.txt`; per-episode CSVs out/`stageA_eval_final_s<seed>_{sel_<steps>,test}.csv`. Config D19:
D16 reward and PPO unchanged, script V2, curriculum A0 → A1 (step 0) → A2 (1M) in every seed, 8 workers, 6M steps
fixed.

**Checkpoint choice** (D6 success on the 200 A2 selection seeds; 100-seed in-training evaluation in brackets):

| Seed | 1M | 2M | 3M | 4M | 5M | 6M | Chosen |
|---|---|---|---|---|---|---|---|
| 0 | **95.5%** (97) | 95.0% (96) | 93.5% (95) | 93.5% (96) | 92.0% (94) | 91.5% (93) | 1M |
| 1 | **95.5%** (97) | 91.0% (94) | 91.5% (95) | 88.0% (87) | 89.0% (90) | 90.5% (93) | 1M |
| 2 | **96.0%** (98) | 95.0% (97) | 93.5% (96) | 92.0% (96) | 94.0% (95) | 92.0% (94) | 1M |

**Test: 500 A2 test seeds, the chosen checkpoint, once.**

| | D6 success, all | Over static_feasible | Strict | Failure phases | Paired vs script V2: only script / only policy | Exact McNemar |
|---|---|---|---|---|---|---|
| Script V2 (R13.0) | 418/500 = 83.6% (80.1–86.6%) | 408/471 = 86.6% (83.3–89.4%) | | hold 64, approach 17, closure 1 | | |
| Seed 0 | **481/500 = 96.2%** (94.1–97.6%) | 469/471 = 99.6% (98.5–99.9%) | 95.4% | approach 17, hold 2 | 0 / 63 | p = 2e-19 |
| Seed 1 | **482/500 = 96.4%** (94.4–97.7%) | 470/471 = 99.8% (98.8–100%) | 84.2% | approach 17, hold 1 | 0 / 64 | p = 1e-19 |
| Seed 2 | **481/500 = 96.2%** (94.1–97.6%) | 470/471 = 99.8% (98.8–100%) | 96.2% | approach 17, hold 2 | 0 / 63 | p = 2e-19 |
| **Pooled (1,500)** | **1444/1500 = 96.3%** (95.2–97.1%) | **1409/1413 = 99.7%** (99.3–99.9%) | 91.9% | approach 51, hold 5 | 0 / 190 | (pairs not independent) |

- **Spread across seeds:** 96.2%, 96.4%, 96.2% (mean 96.3%, SD 0.1 pp); over static_feasible 99.6–99.8%.
- **The policy never loses an episode the script wins** (0 in every seed). 17 of the 18–19 failures per seed are
  the **same 17 placements with no pose** (approach phase); 1–2 per seed fail in the hold.
- The pooled CI treats the 1,500 episodes as independent; they are not (the same 500 placements per seed).
- **D10 at the chosen checkpoints** (median [p10, p90] over hold-window episodes; per seed in the report):

| Metric | Seed 0 | Seed 1 | Seed 2 | Pooled |
|---|---|---|---|---|
| r (mean over the hold) | 4.3 [1.8, 11.5] | 4.0 [2.2, 7.3] | 5.3 [2.8, 10.6] | 4.5 [2.2, 9.8] |
| total force max (N) | 4.6 | 5.6 | 5.1 | 5.0 [3.2, 6.9] |
| slip in the hold (mm) | 0.9 | 0.9 | 0.7 | 0.8 [0.5, 2.0] |
| rotation in the hold (°) | 4.7 | 6.0 | 2.2 | 4.2 [1.4, 9.1] |
| drift in the hold (mm) | 1.3 | 2.2 | 1.0 | 1.3 [0.6, 3.2] |
| time to grasp (steps of 10 ms) | 78 | 52 | 63 | 62 [50, 84] |
| non-precision contact (any category, X = 15/20/25) | 0 | 0 | 0 | 0 |
| rule 4 (≤ 10 N) broken | 0 | 1 | 0 | 1 of 1,449 |

- **Finding: success falls with more training**, in all three seeds: 95.5–96.0% on the 200 selection seeds at 1M,
  down to 90.5–92.0% at 6M, while the median r of the 100-seed evaluations falls from about 4–5.5 to 1.5–2 and hold
  failures rise. All three choices are the **1M checkpoint, which trained on A0/A1 only** (A2 began at 1M).
  *Hypothesis (not tested):* D16's r-band penalty (r > 3 penalised) keeps pushing the grip lighter until some
  low-μ A2 cubes slip. Consequence: the chosen policies grip **above D6's band** (median r 4.5; D6's band is a reward
  term, not a success rule). Relevant for D18, which keeps this penalty.
- Seed 1's strict rate (84.2%) is lower than the other two (95–96%): short rule-2 gaps (one step), not failures.

## R14. Per-worker memory reduction (2026-12-06, D2 planned item; after the D19 runs)

**Code:** ORCA commit **`e3d253b`**: `precision/light_worker.py`, `light_vec.py`
(light SubprocVecEnv), `scene_cache.py` (.mjb cache, `precision/cache/`, git-ignored), `stage_a.py` (`use_mjb`, off by
default), `train_a.py` (`--light`, `--start-method`, `--stagger`; off by default), probes `memprobe.py`,
`equiv_check.py`. `orca_sim` is **not** modified (`eee91be`).

**Diagnosis (one process):**
- The Stage A env module imports no torch/SB3 (56 MB after imports).
- Building `StageAEnv` takes **1,148 MB PSS steady and 1,904 MB at peak**, while the compiled model is only 205 MB.
  - The scene has 41 meshes, 507k vertices and 1.09M faces.
  - `OrcaHandGrasp` compiles the scene **three times**: the base class's full scene, `build_model`'s index model,
    and the variant.
  - The XML compile leaves about **0.9 GB resident** that `malloc_trim` does not return.
- Loading the same compiled variant from a **.mjb** file: **256 MB steady, 451 MB peak, 0.18 s**.
- The env's extra `MjData` (`self.scratch`) is about 17 MB: not worth changing.
- SB3's `SubprocVecEnv` worker imports `stable_baselines3` in the child (its worker function and pickling wrapper
  live there), so **every worker also loaded torch**.

**Per worker, 3 workers, after 4,000 env steps** (`memprobe.py`; PSS = proportional share; peak = VmHWM):

| Config | PSS per worker | Peak RSS (start-up) | torch in worker | env steps/s (zero actions, 3 workers) |
|---|---|---|---|---|
| Before: SB3 worker, XML build, forkserver | 1,263 MB | 2,121 MB | yes | 2,848 |
| SB3 worker, XML, fork | 1,172 | 2,041 | yes | 2,702 |
| SB3 worker, XML, spawn | 1,298 | 2,112 | yes | 2,775 |
| (1) light worker, forkserver | 1,121 | 1,921 | no | 2,977 |
| (1) light worker, spawn | 1,109 | 1,929 | no | 2,754 |
| (1) light worker, fork | 1,179 | 2,056 | yes (inherited from the parent) | 3,025 |
| (3) .mjb, SB3 worker, forkserver | 397 | 647 | yes | 2,810 |
| **(1)+(3) light + .mjb, forkserver** | **244** | **450** | no | 3,064 |
| (1)+(3) light + .mjb, spawn | 246 | 452 | no | 2,737 |
| (1)+(3) light + .mjb, fork | 303 | 582 | yes (inherited) | 3,106 |

**Equivalence (every change gives identical episodes):**
- **Model:** XML-built vs .mjb-loaded, all 515 array and option fields **identical**.
- **Episodes:** 10 A2 selection seeds, with script V2 and with the seed-0 policy (D19 checkpoint, 1M). XML vs .mjb:
  **identical D10 metrics and an identical per-step hash** of observations and rewards.
- **Vec rollouts:** 3 workers × 1,200 random-action steps, seeded, with auto-resets. **Bit-identical** for SB3
  forkserver, light forkserver/fork/spawn, and light + .mjb forkserver/fork.

**PPO throughput and whole-job memory** (`train_a.py --throughput`: 96k PPO steps after a 24k warm-up; peak summed
PSS of main + workers; workers 1 s apart):

| Config | Workers | Peak job PSS | PPO steps/s |
|---|---|---|---|
| Before (D19 setup) | 8 | 11.5 GB | 2,193 |
| Light + .mjb | 8 | **3.6 GB** | 2,227 |
| Light + .mjb | 12 | 5.1 GB | 2,596 |
| Light + .mjb | **16** | **6.6 GB** | **3,037** |

- **Maximum within D2: 16 workers.** The limit is the **18 threads** (16 single-thread workers + 2 torch threads in
  the main process), not memory: 6.6 GB of the 20 GB.
- Throughput grows sublinearly (+38% for 2× workers). The PPO update in the main process is a fixed cost per sample.
- **Fork hang check:**
  - Real training run (`memtest_fork16`): light + .mjb, 16 workers, `fork`, A2, 1.8M steps, 14 min, **no hang**.
  - Exit 0; peak job PSS 4.8 GB; min free memory 13 GB.
  - Training 781 s for 1.8M steps including one 57 s evaluation (about 2,500 steps/s).
  - Not a result: one 1M evaluation gave 98/100, consistent with D19.
- *Note:* `fork` inherits the parent's torch, so its per-worker PSS is higher (303 MB vs 244). Its whole-job PSS
  was lower in the 14-minute run (4.8 GB at 16 workers) because inherited pages are shared. Both are far inside D2.
  `forkserver` stays the default (SB3 recommends it as thread-safe); fork and forkserver throughput were not compared
  under the same 16-worker test.
- **A different worker count changes PPO's rollout size** (n_steps 400 × workers). 16 workers is a config change for
  future runs (D2), not for D19. Keeping the 3,200-sample rollout with 16 workers would need n_steps 200.

### R14b. Training-level check: old vs new setup (2026-12-06; D2 amendment, condition d)

**Code:** `train_a.py --trace 102400` (per PPO update: SB3's `train/*` values, the mean of the last 100 episode
returns, the rollout reward sum, and the VecNormalize observation mean/var (hashes), count and return mean/var;
final policy-parameter hash). Config D19 (8 workers, seed 0, torch 2 threads, A2, script V2), 32 updates.
**Cache:** key `92afda01bc597b07bd29` (46 input files, 55 MB; 515 fields verified on rebuild).

| Run | Setup | Peak job PSS | Trace rows (64) vs old | Final parameters |
|---|---|---|---|---|
| old | SB3 workers, XML (`--no-light-workers --no-mjb`) | 11.4 GB | (reference) | `4516639894591227` |
| newA | light workers + .mjb (default) | 3.6 GB | **all identical** | `4516639894591227` |
| newB | same as newA, again | 3.6 GB | **all identical** (also to newA) | `4516639894591227` |

- **Losses, returns and VecNormalize statistics are bit-identical**, old vs new, and new vs new. Training is
  reproducible from run to run with the same seed on this PC (CPU, torch 2 threads).
- Also checked: the reward-term logging added to `stage_a.py` (per-episode sums `rterm_*` in the episode metrics)
  leaves episodes bit-identical: same per-step observation and reward hashes on 10 seeds, script and seed-0 policy.

### R13.3 Why later checkpoints are worse: failures and r by mass × μ, reward terms (2026-12-06)

**Code:** `eval_a.py` re-runs of each seed's **1M and 6M** checkpoints on the 200 A2 selection seeds, with the
per-episode reward-term sums added to `stage_a.py` (episodes bit-identical, R14b); out/`stageA_eval_rt_s<seed>_<steps>.csv`.
**Success counts reproduce R13.2 exactly** (191/183, 191/181, 192/184). Terciles over the 200 selection objects:
mass 67 / 107 g, μ 0.73 / 0.97. Pooled over the 3 seeds (600 episodes per checkpoint).

**Failure rate, excluding the 8 no-pose placements** (24 episodes; they fail at both checkpoints); n per cell 42–87:

| Mass \ μ | 1M: low μ | mid | high | 6M: low μ | mid | high |
|---|---|---|---|---|---|---|
| low mass | 0.0% | 0.0% | 3.5% | **17.5%** (10/57) | 3.4% | 1.8% |
| mid mass | 0.0% | 0.0% | 0.0% | 7.6% (5/66) | 3.0% | 1.5% |
| high mass | 0.0% | 0.0% | 0.0% | 5.8% (4/69) | 0.0% | 3.0% |

**Median r over the hold:**

| Mass \ μ | 1M: low μ | mid | high | 6M: low μ | mid | high |
|---|---|---|---|---|---|---|
| low mass | 4.71 | 7.60 | 9.54 | 1.59 | 2.03 | 2.57 |
| mid mass | 3.02 | 4.52 | 6.33 | 1.54 | 1.63 | 2.08 |
| high mass | 2.42 | 3.38 | 4.34 | 1.49 | 1.58 | 1.65 |

- At 1M the policy grips well above the band for light or high-μ cubes (r up to 9.5); 77% of episodes have r > 3.
  At 6M the grip is in or near the band everywhere (78% in 1.3–3; 12.5% below 1.3).
- **The 6M failures are mostly D6 rule 3** (correction 2026-12-06: **28** feasible episodes fail at 6M, all in the hold
  phase; 26 of them break rule 3 and 8 break rule 2, 6 both, so "34" counted rule violations, not episodes; 27 of the 28
  succeed at 1M; none
  dropped, none over F_max). They concentrate in **light, low-μ cubes** (17.5%), not heavy ones. *Hypothesis:* at
  r ≈ 1.5 the cube shifts in the pinch until a non-fingertip part touches it. The earlier hypothesis ("low-μ A2
  cubes slip and drop") is only half right: it is low μ, but light cubes and rule 3, not drops.

**Reward terms, mean per episode (sum over the episode), pooled:**

| Term | 1M | 6M | Change |
|---|---|---|---|
| hold | +187.4 | +195.8 | +8.4 |
| tip_contact | +64.4 | +65.2 | +0.8 |
| nonprec | −2.7 | −10.1 | −7.4 |
| **force_band** | **−56.4** | **−7.2** | **+49.2** |
| slip | −1.1 | −2.7 | −1.6 |
| spin | −3.9 | −6.6 | −2.6 |
| action_rate | −0.3 | −1.2 | −0.9 |
| drop | −0.8 | −0.8 | 0 (the no-pose placements) |
| success | +19.1 | +18.3 | −0.9 |
| **total** | **+205.8** | **+250.8** | **+45.0** |

- **The reward rises by 45 per episode while D6 success falls** (95.5% → about 91%). Almost all of the gain is the
  force-band term (+49): the policy is paid more for gripping inside the band than it loses through the extra
  failures (success bonus +20 once per episode; nonprec −1 per step for a few steps).
- Per seed the band term goes −51 / −55 / −63 at 1M to −8 / −4 / −9 at 6M.
- *Hypothesis:* the reward is misaligned with D6 because of the term weights. A band penalty summed over about 250
  hold steps outweighs a one-off success bonus of 20. Input for D20/D21 and for whether the band term stays in Stage B.

### R13.4 Does the cube slide or turn in the pinch before the first non-fingertip contact? (2026-12-06)

**Code:** `precision/slide_check.py` → `out/slide_check.csv`. The 28 feasible selection episodes that fail at 6M
(R13.3; 27 succeed at 1M) re-simulated with the 6M and the 1M checkpoint of the same training seed (deterministic,
success outcomes reproduce R13.3: 28 fail at 6M, 27 succeed at 1M). Reference: step 149, the last step before the
table lowers (pinch closed, cube on the table). Measured relative to it: cube translation and rotation (the hand is
fixed), and the slide of the thumb and index pad points over the cube (pad position in the cube frame). "Event" =
first non-fingertip contact (rule-3 flag, X = 20) from step 150 on; values are taken one step before it, for the 1M
checkpoint at the same step. Small sample (28 episodes, 3 training seeds): descriptive only.

**When the first non-fingertip contact happens (6M):**

| When | Episodes | Part touching (6M) | Same seed at 1M |
|---|---|---|---|
| already before the lowering (steps 38–66, approach/closing) | 6 | thumb base, proximal, tip outside X | 3 of the 6 also touch early at 1M, then lose the contact |
| during the lowering, 1.5–2.0 s (steps 151–202) | 9 | tip outside X 6, thumb base 2, tip dorsal 1 | 1 of 9 touches at 1M (step 215), still succeeds |
| in the hold window (steps 264–392) | 11 | thumb base 9, tip dorsal 2 | no contact |
| none; fails rule 2 only (thumb + tip lost at 3.0 s) | 2 | – | – |

**Movement before the event, 6M vs 1M at the same step** (median [range]):

| | First contact from step 150 on at steps 150–202 (13; 9 with a value, 4 already touching at 150) | | Event at step ≥ 250 (15: 11 first contacts in the hold, 2 whose early contact had ended, 2 rule-2 only) | |
|---|---|---|---|---|
| | 6M | 1M | 6M | 1M |
| cube translation, mm | 1.3 [0.0–3.1] | 1.4 [0.0–3.4] | 1.8 [0.5–9.3] | 3.4 [1.5–4.6] |
| cube rotation, deg | 4.0 [0.0–7.1] | 2.5 [0.0–7.7] | 4.6 [1.3–15.9] | **10.8** [2.7–17.0] |
| thumb pad slide on the cube, mm | 0.7 [0.0–2.0] | 0.4 [0.0–1.4] | 1.0 [0.5–8.5] | 1.0 [0.7–4.3] |
| index pad slide on the cube, mm | **2.1** [0.0–3.5] (> 1M in 7/9) | 0.6 [0.0–2.7] | **1.7** [0.5–6.0] (> 1M in 11/15) | 1.0 [0.6–2.6] |
| r | 2.2 | 3.7 | **1.2** | 4.0 |

By the end of the episode (median): index pad slide 4.7 mm at 6M vs 1.6 mm at 1M; thumb 3.7 vs 1.4 mm; cube
translation 6.4 vs 3.8 mm; rotation about the same (12 vs 13°).

**Findings (for the R13.3 hypothesis "at r ≈ 1.5 the cube shifts in the pinch until a non-fingertip part touches it"):**
- **Partly supported.** The pinch does slide more over the cube at 6M: the index pad has moved about 2× as far
  before the contact (1.7–2.1 vs 0.6–1.0 mm) and about 3× as far by the end.
- **But the cube itself does not move or turn more before the contact.** In the hold-window cases it has moved
  and turned *less* than with the 1M checkpoint on the same seed (4.6° vs 10.8°), and the 1M checkpoint never
  touches with anything but the fingertips. So "the cube rotates into the thumb base" is not what happens.
- 6 of the 28 touch with a non-fingertip part already before the lowering; that comes from the finger posture,
  not from slip.
- *Hypothesis (new, not tested):* with the lighter 6M grip (r ≈ 1.2 in the hold) the fingers slide over the cube and
  the thumb closes further, so its base reaches the cube; at 1M the higher squeeze keeps the pads in place. The
  hold-window contacts are mostly the thumb base (9 of 11).

### R13.5 What the script fails on, and how still the cube is held (2026-12-06; after Michalis watched both in the viewer)

**Trigger:** in the viewer the script alone held the cube "perfectly", and the PPO looked worse. Data:
`out/stageA_eval_V2_A2_test.csv` (script V2) and `out/stageA_eval_final_s<s>_test.csv` (chosen 1M checkpoints),
500 A2 test seeds, no new simulation.

**Why the script fails D6 (82 of 500):** 17 no pose (approach), 1 closure, 64 in the hold. Of the 64 hold failures,
**60 hold the cube to the end** (rule 1 lifted: all; rule 4: all) and fail **only rule 3**: for ≥ 5% of the hold a
non-fingertip part touches the cube, a fingertip contact outside the 20 mm zone (39) or the thumb base (22). The
cube does not move. So the script *holds* (lifted, thumb + another tip, not dropped) about **478/500 = 95.6%**;
the policy's D6 success is 481–482/500.

**What the policy adds:** the same holding rate, with the contacts moved onto the fingertip pads (rule 3). It does
not add holding.

**Stillness of the cube in the hold** (median, episodes where both succeed, n = 418; script vs policy):

| | script | seed 0 | seed 1 | seed 2 |
|---|---|---|---|---|
| rotation over the hold, deg | 1.9 | 5.0 | 6.2 | 2.2 |
| drift over the hold, mm | 0.32 | 1.40 | 2.25 | 0.96 |
| slip, mm | 0.68 | 0.88 | 0.94 | 0.72 |
| peak angular speed, rad/s | 0.03 | 0.11 | 0.17 | 0.03 |

- **The policy holds the cube less still than the script** (2–7× the drift), which is what Michalis saw in the viewer.
  D6 does not measure stillness, and D16 only penalises slip and spin weakly.
- The +12.6 pp of D6 success (R13.2) is therefore a contact-location gain (rule 3, the precision-grasp
  definition), not a holding gain. Whether that is the goal is a definition question for Michalis (D6 rule 3, X = 20 mm).
- At X = 25 mm the script reaches 425/500; most of its rule-3 contacts are not just beyond the 20 mm line.

### R13.6 Stage A re-scored under the amended D6 rule 3 (fingertip segment) (2026-12-06)

**Code:** `precision/rescore_r3a.sh`, `precision/r3a_report.py` → `out/stageA_r3A_report.txt`, CSVs
`out/stageA_eval_*_r3A.csv`. Same D19 checkpoints and seeds; episodes are deterministic, only rule 3 differs.
Rule 3 now fails only on contact by the palm, thumb base or a proximal/middle link (D6 amendment).

| | old rule 3 (pad within 20 mm) | **amended rule 3** |
|---|---|---|
| script V2, 500 test seeds | 418 = 83.6% (80.1–86.6) | **456 = 91.2%** (88.4–93.4) |
| script V2, over static_feasible | – | 446/471 = 94.7% |
| policy seed 0 / 1 / 2, test (chosen: 1M in all, unchanged) | 481 / 482 / 481 | **481 / 482 / 481** |
| policy pooled, test | 1444/1500 = 96.3% | **1444/1500 = 96.3%** (95.2–97.1) |
| only script / only policy (s0, s1, s2) | 0/63, 0/64, 0/63 | **0/25, 1/27, 0/25**; exact McNemar p = 6e-8, 2e-7, 6e-8 |

Selection success (200 seeds), new rule [old rule]:

| seed | 1M | 2M | 3M | 4M | 5M | 6M |
|---|---|---|---|---|---|---|
| 0 | 191 [191] | 190 [190] | 187 [187] | 190 [187] | 188 [184] | 186 [183] |
| 1 | 191 [191] | 182 [182] | 183 [183] | 183 [176] | 179 [178] | 182 [181] |
| 2 | 192 [192] | 190 [190] | 189 [187] | 188 [184] | 188 [188] | 187 [184] |

- The policy's own results do not change (it already kept contacts on the pads). The script gains 38 episodes.
- **The policy still beats the script, by about 5 points (96.3% vs 91.2%)**, and wins 25–27 paired episodes against
  0–1. Of the script's 44 remaining failures, 17 have no pose and 26 fail in the hold; **22 of those 26 still hold the
  cube but touch it with the thumb base** (≥ 5% of the hold). The policy's gain is now: keeping the thumb base off the
  cube.
- **The decline after 1M remains but is smaller:** 1M → 6M is −5, −9, −5 episodes (old rule: −8, −10, −8). 1M is still
  the chosen checkpoint in every seed.
- R13.5 still holds: the policy holds the cube less still than the script (rotation 2.2–6.2° vs 1.9°).

**D16 `nonprec` term now follows the amended rule** (Michalis, 2026-12-06): checked step by step on three selection
seeds (thumb base: still −1 per step; fingertip beyond 20 mm: no longer penalised, −357 → 0 on seed 100002).
`rule3="x20"` still reproduces D19 bit-identically (102,400-step trace, 64/64 rows, final parameters).

## R16. Robustness check: script vs policy under sim-to-real errors (D23; 2026-12-06)

**Code:** `precision/robust_check.sh`, `precision/robust_report.py` → `out/stageA_robust_report.txt`; CSVs
`out/stageA_eval_rob_<condition>_<script|s0|s1|s2>.csv`. 500 A2 test seeds, amended D6 (headline), script V2 and the
chosen D19 checkpoints (1M, seeds 0–2). Perturbations drawn per test seed from a separate RNG, so every condition is
paired with nominal and script with policy. Nominal episodes unchanged by the new code (two evaluations re-run: every
column identical except the logged `rterm_nonprec`, which changed with the D16 amendment). Policy = pooled over the 3
seeds (1500 episodes). McNemar = exact, script vs each policy seed (only script / only policy).

| Condition | Script | Δ | Policy (pooled) | Δ | per seed | McNemar s0 / s1 / s2 |
|---|---|---|---|---|---|---|
| none | 91.2% (88.4–93.4) | – | 96.3% (95.2–97.1) | – | 481 / 482 / 481 | 0/25, 1/27, 0/25 (p ≤ 2e-7) |
| pose 2 mm / 2° | 91.0% | −0.2 | 95.6% | −0.7 | 474 / 480 / 480 | 5/24, 2/27, 1/26 (p ≤ 5e-4) |
| pose 4 mm / 5° | 88.6% | −2.6 | 94.3% | −1.9 | 461 / 475 / 479 | 16/34 (p 0.02), 6/38, 2/38 |
| pose 6 mm / 8° | 84.4% (81.0–87.3) | −6.8 | 89.9% (88.3–91.4) | −6.3 | 426 / 460 / 463 | **48/52 (p 0.8)**, 18/56, 10/51 |
| joint-target noise 0.02 rad | **83.0%** (79.5–86.0) | **−8.2** | 94.3% (93.0–95.4) | −1.9 | 474 / 471 / 470 | 5/64, 8/64, 3/58 (p ≤ 6e-12) |
| joint-target noise 0.05 rad | **32.2%** (28.3–36.4) | **−59.0** | **57.4%** (54.9–59.9) | −38.9 | 284 / 302 / 275 | 23/146, 34/175, 31/145 (p ≤ 8e-19) |
| delay 10 ms | 91.2% | 0.0 | 96.1% | −0.2 | 480 / 480 / 481 | 0/24, 3/27, 0/25 |
| delay 20 ms | 91.2% | 0.0 | 93.6% | −2.7 | 472 / **454** / 478 | 6/22, **25/23 (p 0.9)**, 0/22 |
| mass/μ ±20% (policy observes the drawn value) | 91.6% | +0.4 | 96.2% | −0.1 | 481 / 482 / 480 | 0/23, 1/25, 1/23 |
| mass/μ ±40% | 91.2% | 0.0 | 95.7% | −0.5 | 480 / 479 / 477 | 0/24, 2/25, 1/22 |
| tip-force noise 0.1 N (policy only) | (91.2%) | – | 94.0% | −2.3 | 470 / 473 / 467 | 1/15, 1/18, 2/13 |
| tip-force noise 0.3 N (policy only) | (91.2%) | – | 93.9% | −2.3 | 471 / 473 / 465 | 0/15, 1/18, 2/11 |

Held to the end (not dropped, thumb + tip) under noise 0.05 rad: script 63%, policy 84%.

**Findings:**
- **Actuator noise is where the script is fragile and the policy is not:** at 0.02 rad the script loses 8 points and
  the policy 2; at 0.05 rad both collapse, but the policy keeps about 1.8× as many episodes (57% vs 32%) and holds
  far more cubes to the end (84% vs 63%). Here the closed loop clearly pays. The hypothesis "the script degrades
  faster under actuator noise" is supported.
- **Pose error hurts both about equally** (6 mm / 8°: −6.8 vs −6.3 points); the policy's lead stays about 5 points
  but becomes not significant for seed 0. The hypothesis "the script degrades faster under pose error" is **not**
  supported: the residual (±0.15 rad on the planned grasp) does not re-plan. *Hypothesis:* limited authority
  (see the saturation measurement, R17).
- **Delay does not affect the script at all** (it is open loop, so a delay only shifts the same trajectory). The
  policy loses up to 2.7 points at 20 ms; seed 1 loses its whole lead (454, McNemar 25/23).
- **Wrong mass/μ in the observation barely matters** (≤ 0.5 points at ±40%): the policy does not rely on them
  much. Observation noise on the tip forces costs the policy 2.3 points, independent of the level (0.1 or 0.3 N).
- Overall the policy keeps a lead over the script in 10 of 11 conditions (pooled), and its lead **grows** under
  actuator noise. The weak spots are pose error and delay, which Stage B randomisation should target.

## R15. Speed without changing the config (2026-12-06; item 5, approved test, about 50 min; no training job running)

**Code:** `train_a.py --bench/--profile/--trace/--pin-main/--pin-workers/--torch-threads`; `light_worker.py` profiling
(only with `ORCA_PROFILE=1`). D19 config (8 workers, A2, script V2), light workers + .mjb (D2 amendment).
Intel Core Ultra 7 155H: 6 P-cores with SMT (CPUs 0–11, 4.5–4.8 GHz), 8 E-cores (12–19, 3.8 GHz), 2 LP-E cores
(20–21). Temperatures from the `TCPU` and `x86_pkg_temp` thermal zones.

**a. Profile of one 8-worker job** (90 s, 2,239 PPO steps/s, 92.9 s wall):

| Share of wall time | s | % |
|---|---|---|
| simulation (mean worker busy time per step) | 33.3 | 36% |
| workers waiting for the slowest worker each step | 20.0 | 22% |
| communication between processes (pipes, pickling) | 13.7 | 15% |
| main process during rollouts (policy forward, VecNormalize, buffer, monitor) | 15.3 | 16% |
| PPO update (workers idle) | 10.6 | 11% |

**b. Torch threads and pinning, one job, 90 s each:**

| Option | PPO steps/s |
|---|---|
| torch 2 threads, unpinned (D19) | **2,239** |
| torch 1 thread | 2,207 |
| torch 4 threads | 2,091 |
| everything on the P-cores (0–11) | 2,226 |
| trainer 0–1, workers 2–11 (P-cores) | 2,121 |
| trainer 0–3 (P), workers 12–19 (E-cores) | 2,187 |
| torch 1 thread, trainer 0, workers 2–11 | 2,165 |

No option beats the D19 setting (spread about 7%, within run-to-run noise).

**c. Jobs side by side** (each job 8 workers, torch 2 threads, its own seed; `bench` windows of 600 s for three jobs
and 420 s for two; sysmon every 5 s, first sixth dropped):

| Jobs | PPO steps/s per job | Total | vs one job | CPU busy | TCPU | P-core clock | Job memory (all) | Min free |
|---|---|---|---|---|---|---|---|---|
| 1 (b, 90 s, started cool) | 2,239 | 2,239 | 1.00× | – | – | – | 3.6 GB | 14 GB |
| 2 (trace pair, 100k steps) | ≈ 1,600 | ≈ 3,140 | ≈ 1.40× | – | – | – | 7.1 GB | 9 GB |
| 2 (bench, 420 s; started 60 s after the 3-job run, hot) | 1,375 | 2,750 | 1.23× | 43% | **100 °C** | 2.56 GHz (min 1.48) | 7.0 GB | 9.9 GB |
| 3 (bench, 600 s) | 1,333 | **3,998** | **1.79×** | 64% | **100 °C** (pkg 103) | 2.66 GHz (min 2.07) | 10.4 GB | 6.2 GB |

- **The CPU runs at its thermal limit (100 °C) with two or three jobs**, and the P-cores drop from 4.5–4.8 GHz to
  about 2.6 GHz. **Throughput is thermally limited.**
- The runs are **not thermally matched**: the single job ran 90 s from cool; the 2-job bench started hot right after
  the 3-job run. So the 2-vs-3 comparison is biased against two jobs. The 2-job trace pair (1.40×) was shorter and
  cooler.
- Three jobs use 3 × (8 + 2) = 30 threads, two jobs 20, against D2's 18.

**d. Identical results** (same seed 0, 102,400 steps, all trace rows and final parameters vs the reference run with
torch 2 threads, alone):

| Option | Identical? |
|---|---|
| new setup, again (R14b) | yes |
| pinned (trainer 0–1, workers 2–11) | **yes** |
| next to a second training job (item 2) | **yes** (63 s instead of 44 s) |
| torch 1 thread | **no**: first differs at the first PPO update (step 3,200), in the losses (e.g. loss 0.7221040726 vs 0.7221038938) |
| torch 4 threads | **no**: same place (value loss, approx_kl) |

- The torch thread count changes the order of floating-point sums in the PPO update, so the runs diverge from the
  first update. Pinning and other jobs do not. **For results identical to the D19 config, each job must use torch
  2 threads.**
- Three jobs side by side were not traced. The same mechanism applies (results depend on the seed and the torch
  thread count, not on timing), but it was not measured.

# Decisions: precision grasping and in-hand manipulation

Every definition that a run depends on is written here **before** the run and is not changed
afterwards without approval. Each entry has a status:

- **DECIDED**: approved; date and who approved it.
- **PROPOSED**: written for approval; nothing that depends on it has been run.
- **OPEN**: a question that needs an answer first.
- **ON HOLD**: deliberately postponed.

Measured facts behind the proposals are in [RESULTS.md](RESULTS.md) (R0–R5).
From Phase 2 on, every result cites the commit it ran on. The code for
the definitions is in `grasp_rl/precision/`.

---

## D0. Approach (DECIDED, 2026-12-05, Michalis)

Not RL from scratch. We start from a **scripted precision grasp** and add a **residual RL
policy** on top of it (Stage A). Manipulation episodes (Stage C) start from a **cache of
stable fingertip grasps**. Reports state which parts are scripted and which are learned.

*Revised 2026-12-05 (Michalis):* the Stage C cache is **not** built from Stage A. Stage A is
palm-down; Stage C is palm-up (R5). How the palm-up cache is built is proposed in D14.

## D1. Working rules (DECIDED, 2026-12-05, Michalis)

- Definitions go in this file before any run that depends on them.
- Before any training run longer than 30 min, we write down the config, the expected
  runtime (from measured throughput) and go/no-go criteria, and wait for approval.
- Hypotheses are labelled as hypotheses until tested.
- Every result goes in RESULTS.md, with the config, seeds, number of evaluation episodes and
  95% CIs.
- Changes to a definition, the observation or action space, or simulator parameters need
  approval first.
- Nothing is committed until Michalis says so. *The approved Phase 1 state was committed on
  2026-12-05 at his instruction.*
- *Approvals for the night of 2026-12-06 (Michalis, overnight plan and its additions):* the
  D1 approval for the **Phase 3 pilot** (≤ 20M steps, D16), **FALLBACK 3B** (one variant),
  and the **A1 continuation** (step 4b, ≤ 10M steps), within the stated limits. Also the
  instruction to **commit after each step**. Decisions needed overnight follow the rules
  Michalis gave and are marked **PROVISIONAL (rule-based, Michalis to confirm)**.
- *Approval 2026-12-06 (Michalis, morning review):* the D1 approval for the **Stage A final
  runs (D19)**: 3 training seeds × 6M steps, 8 workers, run one after another. Overnight step
  4d (Stage 1b re-evaluation with the locked wrist) is **dropped**.

## D2. Compute budget (DECIDED, 2026-12-05, Michalis)

- At most 18 CPU threads (4 of 22 always left free) and 20 GB of RAM.
- ~~12 training workers is the standard~~ (power-grasp env, R0).
- **Stage A standard: 8 workers** (DECIDED, 2026-12-06, Michalis; memory). Measured
  (R10.1): one Stage A worker uses **1.3 GB steady and 2.15 GB at start-up**; the main
  process and overhead about 1.4 GB. 8 workers ≈ 12 GB. Other programs on the lab PC hold
  about 10 GB, so 10 workers were killed by the watchdog (5 GB free). Workers start 6 s apart.
- *Planned (Michalis, 2026-12-06; after the D19 runs, nothing during them):* **reduce per-worker memory**. CPU sits
  at 25–35% during training, so memory is the bottleneck. PSS per worker measured after each step:
  1. workers import only the env (mujoco, numpy): env construction in a light module, no torch/SB3 at module level;
  2. SubprocVecEnv start method: fork vs forkserver vs spawn (fork checked for hangs over a 10-minute run);
  3. the Stage A scene variant compiled once and saved as `.mjb`, loaded by the workers (aimed at the 2.15 GB
     start-up spike);
  4. duplicate models or MjData copies in the env.
  Check for each change: the same seed gives an identical episode (same D10 metrics) before and after. Then the
  maximum worker count within D2 and the measured steps/s. *Note:* a different worker count changes PPO's rollout
  size (n_steps × workers), so it is a config change for future runs, not for D19.
- **Amendment (DECIDED, 2026-12-06, Michalis): light workers + the `.mjb` scene cache are the default for all
  future runs** (evidence R14: 1,263 → 244 MB PSS per worker, start-up peak 2,121 → 450 MB, identical episodes).
  Conditions:
  a. *Cache safety:* the key is a content hash (no timestamps) of the scene XML and every included file
     (recursively), every mesh/texture/hfield/skin the spec references, the pad meshes the variant adds, the
     `scene_variants.py` source, the variant arguments (side, wrist, tip_collision and any future field, e.g. a
     palm-up mount) and the MuJoCo version. Any change gives a new key, so the cache is rebuilt automatically. Every
     rebuild is checked field by field against a fresh XML compile; on any difference the file is deleted and the
     run does not start. Each run's `config.json` logs the `.mjb` path and key (`precision/scene_cache.py`).
  b. Flags switch both off for debugging: `--no-light-workers`, `--no-mjb` (train_a.py); `--no-mjb` (eval_a.py,
     view_a.py).
  c. Default start method: **forkserver**.
  d. Training-level check (R14b): same seed, 8 workers, 102,400 steps, old vs new and new twice: **bit-identical**.
- **Worker count stays 8 with the D19 config for everything** (Michalis, 2026-12-06). Not 16 and not 16 with
  n_steps 200: shorter segments per worker change the data mix, so that is a different config.
- **Torch threads per job: fixed at 2 for all runs** (DECIDED, 2026-12-06, Michalis; `train_a.py --torch-threads 2`,
  the default). Results depend on the torch thread count (1 or 4 threads change the order of the float sums in the
  PPO update, so the run differs from the first update on), but **not on pinning and not on other jobs running at
  the same time** (R15d).
- **Parallel jobs (DECIDED, 2026-12-06, Michalis; amends the 18-thread limit and the "nothing alongside a heavy job"
  rule):** real runs may run as **three 8-worker jobs at once** (R15: 1.79× the throughput of one job; about 30
  threads; ~10.4 GB). **Either 1 or 3 jobs, never 2** (2 jobs: only 1.23–1.40×). Conditions:
  a. no tests or sweeps alongside (also not alongside a single job);
  b. the 4 GB free-memory guard (D19) and the 20 GB limit per job stay;
  c. each run logs the CPU temperature (TCPU, package) and the P-core clock every minute (`thermal.tsv` in the run
     folder);
  d. if a run is killed or the system becomes unstable: fall back to one job at a time and tell Michalis.
- Evaluation uses a separate, fixed set of environments (see D9).

## D3. How the object is lifted in Stage A (DECIDED, 2026-12-05, Michalis)

The hand stays fixed and the **table is lowered slowly**. Dropping the table all at once
(the old task) is the **Stage B perturbation test**. A movable mount is out of scope.

| Item | Value |
|---|---|
| Grasp phase | 0 – 1.5 s (150 steps), table at its normal height |
| Lowering | starts at 1.5 s, **4 cm/s** (0.4 mm per 10 ms step), linear |
| Final depth | **4 cm** below the start, reached at 2.5 s, then the table stays there |
| Hold window | 2.5 – 4.0 s (**T = 1.5 s**); episodes are 400 steps |

Phase 2 also checks that results don't depend on the lowering speed: 2 cm/s against 4 cm/s.
**Hypothesis until then:** 4 cm/s is slow enough to count as quasi-static.

## D4. Fingertip contact: the distal-X rule (DECIDED, 2026-12-05, Michalis)

A hand–object contact is a **fingertip contact** if both of these hold:

1. **Distal-X:** the contact point lies within the last **X = 20 mm** of the tip link,
   measured along the link's long axis (body-frame z) from the distal end of its collision
   hull.
2. **Pad side (D4a):** the contact normal, pointing from the finger to the object, is
   within **60°** of the pad normal (−x in the tip-link frame).

Every other hand–object contact is **non-precision**: palm, thumb base links, abduction
links, proximal phalanges, the tip link outside the distal X, and **`tip_dorsal`**
(distal-X passes but the pad-side condition fails). All Stage A results are reported at
X = 20 mm and at 15 and 25 mm.

**Pad-angle sensitivity (2026-12-05, Michalis).** The angle stays **60°**. The pinches found
in R4 sit at a median of 45° and a maximum of 60° from the pad normal, so **all Stage A
metrics are also reported with a 45° limit** as a sensitivity check.

*Re-measured 2026-12-05 on the Stage A/B scene (pad mesh, locked wrist; D12):* the geom
ids and z_tip are unchanged, because the pad mesh ends at the same distal point as the core
hull. The X = 15/20/25 mm regions are therefore unchanged. The pad mesh is wider: palm-side
extent −13.1 mm (index, middle, ring), −13.6 mm (pinky), against −8.0/−7.5 mm. The thumb
grows sideways instead (y ±10.2 mm against ±7.5 mm).

| Finger | Tip body (collision geom id) | z_tip | Fingertip region at X = 20 mm |
|---|---|---|---|
| Thumb | `left_T-DP` (9); a real distal phalanx, the thumb has an IP joint | 30.5 mm | z ≥ 10.5 mm |
| Index | `left_I-FingerTipAssembly` (15); intermediate + distal, fused | 45.3 mm | z ≥ 25.3 mm |
| Middle | `left_M-FingerTipAssembly_34af…` (20) | 45.3 mm | z ≥ 25.3 mm |
| Ring | `left_M-FingerTipAssembly_424a…` (25) (uses the M- meshes; identified by joint `r-pip`) | 45.3 mm | z ≥ 25.3 mm |
| Pinky | `left_P-FingerTipAssembly` (30) | 38.3 mm | z ≥ 18.3 mm |

**Basis for X = 20 mm (R1):**
- The real ORCA has no DIP joint on fingers 2–5.
- The silicone pad bulge covers the last ~20 mm of each tip link.
- The real fingertip sensor (one FSR, RP-C7.6-ST) sits inside that region.

### D4b. Pad collision shape (finding; resolved by D12, 2026-12-05)

The original scene's contacts use the convex hull of the inner black part, about 5–7 mm
inside the visible pad on fingers 2–5, and more at the thumb tip (R1). Upstream has not
fixed this (R3). From Stage A on, the tips collide with the whole fingertip-assembly mesh,
which reaches the pad surface (D12, R6.3).

**Note for a future student policy.** The real fingertip sensor is a single FSR at the pad
centre. At the pad angles our pinches use (median 45°, up to 60°; R4), contact is unlikely
to load the FSR centre. A policy trained on the privileged `tip_force` signal (D5) may get
little or no signal from the real sensor at those angles.

## D5. Tactile observations (DECIDED, 2026-12-05, Michalis)

The simulation has no sensors, and we are not adding sensor sites. These are computed from
MuJoCo contact data and labelled **privileged**:

- `tip_force[k]`: the sum of contact normal forces between the object and tip link k, over
  the contacts that pass D4 (distal-X and pad side) (N).
- `tip_contact[k]`: 1 if `tip_force[k]` ≥ 0.05 N.

## D6. Stage A success: precision pick (DECIDED with changes, 2026-12-05, Michalis)

**Headline success.** All of these hold over the hold window (2.5–4.0 s):

1. **Lifted:** the object's lowest point stays ≥ **h = 2 cm** above the table top at
   **every** step.
2. **Thumb + at least one other finger:** `tip_contact[thumb] = 1` and at least one other
   `tip_contact[k] = 1` on **≥ 95% of hold-window steps**.
3. **No non-precision contact:** no non-precision hand–object contact carrying ≥ 0.05 N on
   **≥ 95% of hold-window steps**.
4. **Force limit:** the total hand–object normal force stays ≤ **F_max = 10 N** at every
   step.
5. **Not dropped:** the episode did not end early.

**Amendment to rule 3 (DECIDED, 2026-12-06, Michalis; option A):** a contact anywhere on a **fingertip segment**
(the distal link of any finger, the thumb's included: pad beyond the X = 20 mm zone, side or back of the tip) no
longer counts as non-precision. Rule 3 now fails only on contact ≥ 0.05 N by the **palm, the thumb base (thumb links
below its distal segment) or a proximal/middle link of a finger**, on ≥ 5% of hold-window steps.
- *Why:* in the viewer the script's grasps that failed only rule 3 held the cube still and looked like proper
  fingertip grasps; most of those contacts were on the fingertip beyond the 20 mm line (R13.5). The old rule was
  too harsh.
- *Unchanged:* rules 1, 2, 4, 5. Rule 2 and the grip ratio r still count only pad contacts within X = 20 mm.
- *Also reported:* the old rule 3 (`success_X20`, and X = 15 / 25) next to the new headline.
- *Consequence for training:* the D16 success bonus (+20) follows the headline success, so it uses the new rule in
  any run trained from now on. The D16 per-step `nonprec` penalty (−1) **follows the amendment too** (DECIDED,
  2026-12-06, Michalis): −1 per step with a contact by the palm, thumb base or a proximal/middle link; contacts on a
  fingertip segment outside the 20 mm zone are no longer penalised. `rule3="x20"` keeps the D19 reward and metrics.
- *Code:* `stage_a.py` (`rule3="segment"`, the default; `rule3="x20"` reproduces the D19 runs exactly).

**Also reported:**
- The **strict** version, where rules 2 and 3 must hold on every hold-window step.
- Per episode, the **longest run of consecutive steps** that break rule 2, and the same for
  rule 3.

**Note on F_max (corrected 2026-12-06, Michalis).** F_max **can** be the binding limit in a
two-finger pinch. R2's static estimate (thumb at most about 4.2 N, so a total of at most
about 8.4 N) was a hypothesis and turned out wrong: in simulation the thumb + index total
reaches 10–13 N at the 0.15 rad closing offset and exceeded 10 N in 8 of 10 runs (R8.2). At
the 0.075 rad offset (D17) the largest total measured was 9.6 N.

**Grip-force ratio** (logged; D10):

  r = Σ fingertip normal forces / (m·g/μ)

r = 1 is the slip limit of an ideal pinch. The Stage A reward's force band is defined on r,
not on newtons: **1.3 ≤ r ≤ 3** (proposed by Michalis; the exact reward terms are fixed at
Phase 3).

## D7. Stage C success: in-hand rotation (ON HOLD 2026-12-05; option (a) chosen 2026-12-06, Michalis; definition PROPOSED in D7a)

Not scoped yet; stays on hold until **after Phase 2.1**. Stage C runs on **CPU MuJoCo** (no NVIDIA GPU on the lab PC); nothing from upstream's MJX branch is used. A 90° turn about the palm normal with fingertips only probably needs
finger gaiting, so three-finger grasps. Reachability results for the scoping are in R5:

- palm-up three-finger reachability;
- two-finger rotation about the pinch axis as an alternative.

Earlier proposal, kept for reference: θ ≥ 90° about the palm normal, d ≤ 2 cm drift, no
drop, fingertip-only contact, 6 s.

**Scoping options (PROPOSED for discussion, 2026-12-06; nothing run).** Both palm-up, locked wrist,
pad mesh, D12, cube side 36 mm, 10 ms control step. Compute at the Stage A rate of **≈ 2,200 PPO
steps/s** (8 workers; R10.2): **1M steps ≈ 7.6 min; 10M ≈ 1.3 h; 100M ≈ 12.6 h; 1B ≈ 5.3 days**,
per training seed. A 6 s episode is 600 steps, so ≈ 13,000 episodes per hour. Step budgets below
are **hypotheses**; none has been measured for these tasks.

*(a) Two-finger pivot about the pinch axis to 90°.* **Chosen by Michalis (2026-12-06), PROPOSED;
drafted in D7a below.** Option (b) stays a stretch goal.
- Start: palm-up thumb–index poses whose kinematic pivot range reaches ≥ 90° (R5: 39% of 300 poses,
  so about 300 of the 790 two-finger poses), then settled as in R12 (a two-finger cache, minutes).
- What turns the cube: the pinch axis is fixed by the two pads, so the cube turns only under a
  torque about that axis: **gravity** (relax the grip so the cube swings) or a **push from the middle
  finger**. With condim 4 (D12) the pads' torsional friction resists and holds the turn, which is
  what makes it controllable. Contacts do not change, so no gaiting.
- Success sketch: θ about the pinch axis ≥ 90°, both pads in contact throughout (D4/D4a), no drop,
  no non-precision contact, axis drift ≤ 1 cm, 6 s.
- Policy: a scripted reach-grip-relax + residual, as in Stage A, or full joint targets.
- Hypothesis: 20–50M steps per seed (≈ 2.5–6.3 h); 3 seeds ≈ 8–19 h. Closer to Stage A (same
  pinch, same rules); a smaller result (the turn is about the axis the pinch already defines).

*(b) Rotation about the palm normal with three-finger gaiting, from the 163-pose cache (R12).*
- Start: the 163 poses kept at every mass and μ (R12, PROVISIONAL; D14).
- R5: the three-finger pinch axis lies roughly along the palm (median 65° from the palm normal), so
  a turn about the palm normal moves the pinch axis itself. Past the joint limits this needs
  **regrasps**: lift one finger, keep the cube in a two-finger pinch, place it again. Each gait
  cycle needs a stable two-finger hold palm-up while the third finger moves.
- Success: the D7 reference above (θ ≥ 90° about the palm normal, drift ≤ 2 cm, no drop,
  fingertip-only, 6 s), plus a milestone: ≥ 45° with at most one regrasp.
- Hypothesis: contact switching from scratch is a long-horizon exploration problem, 200M–1B steps
  per seed (≈ 1–5 days), 3 seeds ≈ 3–16 days at this rate; feasible on this PC only with a
  **scripted gait** (finger order and timing) plus a residual, which would bring it closer to (a).
  Unknown: whether 2-finger palm-up holds of the cache poses survive a lifted third finger; a
  short static check (the R12 method, about 3 min, with one finger released) would answer it first.


### D7a. Stage C, option (a): palm-up two-finger pivot (PROPOSED draft, 2026-12-06; nothing run)

*Reviewed by Michalis 2026-12-06: draft accepted, stays PROPOSED. The **116-d observation is
APPROVED** (item below). Added on 2026-12-06: the closing-offset easing schedule, two prep checks
(middle-finger force, torsional resistance) and the μ_torsion sensitivity.*

Michalis chose option (a) on 2026-12-06. Before any multi-seed run: this draft, then a **one-seed pilot
(≤ 10M steps) to measure the real step budget**, approved separately.

**Scene.** Palm-up mount as in R5/R12, **wrist locked** (D15 revisit below), pad mesh, D12 contact
settings (condim 4, so the pads have torsional friction), cube side 36 mm to start (R5, R12), mass
20–150 g and μ 0.5–1.2 (the A2 range), no table.

**Start state.** A palm-up thumb–index pinch from a **two-finger cache**: the R5 two-finger poses
whose kinematic pivot range (R5, 5° steps) reaches **≥ 90° in one direction**, settled like R12
(re-seat, 1 s at the D17 offset 0.075 rad; kept if held, fingertip-only, drift < 5 mm). The pivot
direction is the one with the ≥ 90° range. Middle, ring and pinky start straight.

**Success definition (draft).** Episode **6 s** (600 steps of 10 ms).
- **θ** = rotation of the cube about the **initial pinch axis** (the line through the thumb and
  index contact points at t = 0, fixed in the palm frame): the signed angle, about that axis, of a
  cube-fixed vector perpendicular to it.
- Success when all of these hold:
  1. **θ ≥ 90°** on every step of the **last 0.5 s** (turned and held there);
  2. **not dropped**: the episode did not end early, and the thumb and index tips are both in
     contact on ≥ 95% of steps (D6 rule 2, with the thumb–index pair required);
  3. **fingertip-only contact**: no non-precision hand–object contact ≥ 0.05 N on ≥ 95% of steps
     (D4/D4a, X = 20 mm). The middle fingertip is a precision contact when it passes D4/D4a;
  4. **drift ≤ 2 cm**: the cube centre stays within 2 cm of its start at every step;
  5. total hand–object normal force ≤ F_max = 10 N (D6 rule 4).
- Also logged (D10-style): θ(t), time to 90°, **off-axis tilt** (angle between the cube-fixed axis
  and the initial axis), slip at each pad, r, contact categories, the strict version (rules 2, 3 on
  every step).

**Base controller (script) and residual.**
- Why not gravity: the pinch axis passes close to the centre of mass (R5 put the cube centre at the
  pads' midpoint), so gravity gives almost no torque about it. The turn needs a push.
- Script, joint-target waypoints (as Stage A):
  1. 0–0.5 s: hold the cached pinch (thumb, index at the seated pose + 0.075 rad along Jᵀn).
  2. 0.5–1.2 s: the **middle finger** moves to a contact point on a cube face next to the pinched
     faces, offset 10–15 mm from the pinch axis (lever arm), via the R4/R5 Jacobian solve.
  3. 1.2–1.5 s: **thumb and index ease** their closing offset (along Jᵀn, inf-norm) linearly from
     0.075 rad to **offset_ease** (schedule below), so the pinch resists the turn less.
  4. 1.5–4.5 s: the middle fingertip follows a **circular arc about the pinch axis** at a constant
     angular rate (90° plus a margin over 3.0 s), so it pushes the face round; thumb and index
     stay at offset_ease. If the arc leaves the middle finger's workspace before 90°, the script
     stops there (a reachability check comes first, below).
  5. 4.5–4.8 s: thumb and index **re-tighten** linearly back to 0.075 rad; the middle finger holds.
  6. 4.8–6 s: hold (success is judged over 5.5–6 s).
- **offset_ease, per object** ("the smallest offset that held in R8.2 for that object"): R8.2
  measured two loads, so it is interpolated on the required pinch force m·g/μ:
  - 50 g μ 1.0 (m·g/μ = 0.49 N) held at **0.025** rad; 150 g μ 0.5 (2.94 N) needed **0.075** rad
    (0.05 held 8/10);
  - offset_ease = 0.025 + (0.075 − 0.025)·(m·g/μ − 0.49)/(2.94 − 0.49), **clipped to
    [0.025, 0.075]**.
  - *Hypothesis:* R8.2 was palm-down, with gravity pulling the cube along the pads; palm-up and
    with the middle finger pushing, the load on the pinch differs. The residual (±0.15 rad) can
    move the thumb/index targets above or below this schedule.
- **Residual:** ±0.15 rad on the 16 actuators (D11a), as in Stage A: it can modulate the pinch
  force (the torsional friction that resists the turn), correct the middle finger's path, and use
  thumb/index rolling.
- **Observation: 116-d (APPROVED, 2026-12-06, Michalis):** D11's 111-d layout plus **θ as (sin θ,
  cos θ)** about the starting pinch axis and **that axis** (unit vector), both in the palm frame,
  both **privileged (P)**.
- Reward: drafted with the pilot proposal (progress in θ, the Stage A hold and contact terms).

**Prep checks before the pilot (minutes of compute each; after the Stage A seeds):**
1. Build the two-finger palm-up cache (above).
2. Middle-finger arc reachability per cached pose: the fraction whose arc reaches ≥ 90° with
   D4/D4a contact and no other link.
3. Static wrist torque in the palm-up mount (R7.3 method), logged for D15.
4. **Middle-finger force vs torsional resistance** (added 2026-12-06, Michalis). At the reachable
   middle-finger contact points 10–15 mm from the pinch axis (from check 2), the **maximum
   tangential push** the middle finger can produce, by statics (Jᵀf = τ, every joint within the
   0.3 N·m cap; the kp 2 servo reaches the cap only with a large target error, so the cap is the
   bound). Compare the torque it gives, F_t·d, with the **torsional resistance of the pinch,
   2·μ_torsion·N** (MuJoCo condim 4: each contact resists a twist up to μ_torsion·N, μ_torsion in
   metres; the object geom has **priority 1** (D12), so the **object's** friction values are used,
   not the max of the two geoms'), for the grip forces we use:
   N per pad from R9 (script, r ≈ 8) and R10 (policy, r ≈ 2.2–2.5), and from the eased offsets
   (N ≈ (1.4 N + 61 N/rad × offset)/2, R8.2 fit). Reported as the margin F_t·d / (2·μ_torsion·N)
   at the three μ_torsion values below.
5. (After all three Stage A seeds, for option (b); recorded in R12): the one-finger-lift check on
   the 163-pose cache.

**Torsional friction sensitivity (added 2026-12-06, Michalis).** The cube's torsional coefficient
**0.005** is MuJoCo's default, not a measurement. Stage C results (the pilot and any reported run)
are given at **μ_torsion ∈ {0.002, 0.005, 0.01}**, set on the **object geom** (`geom_friction[obj,
1]`; with priority 1 that is the value every hand–object contact uses). The **pilot trains at
0.005** (Michalis, 2026-12-06); evaluation at all three, on the same seeds (paired). Prep check 4
is also reported at all three.
- *Possible next step (not decided):* if the three-value evaluation shows strong sensitivity,
  **randomise μ_torsion per episode in [0.002, 0.01]** during training.

## D8. Stage A object range, curriculum and placement (DECIDED, 2026-12-05, Michalis)

**Curriculum (DECIDED, 2026-12-05, Michalis):**

| Stage | Mass | μ | Cube side |
|---|---|---|---|
| A0 (start) | 20–100 g | 0.8–1.2 | 34–40 mm |
| A1 | 20–150 g | 0.6–1.2 | 34–40 mm |
| A2 (full range) | 20–150 g | 0.5–1.2 | 34–40 mm |

Move to the next stage when the selection-seed success rate is ≥ **80%**. The force
margins in R2 (for example, the median pose holds ≥ 242 g at μ 0.5) are **static
hypotheses** until Phase 2 measures the forces in simulation.

**Cube placement, current (DECIDED, 2026-12-06, Michalis; D17):** centre **(0.1975, −0.0325) m
± 5 mm** in x and y, yaw **45° ± 10°**, side 34–40 mm, hand raise +0 mm. `static_feasible` =
a thumb–index pose exists at the **45° index starting-angle limit**. Coverage 93.5% (95% CI
91.8–94.9%; 1,000 fresh placements; R8.3).
- Placements without a pose (about 4–6%) **stay in** (DECIDED, 2026-12-06, Michalis).
  Success is always reported **over all episodes and over static_feasible**.

*History below.* **Cube placement (DECIDED, 2026-12-05, Michalis; superseded 2026-12-06).** Evidence in RESULTS.md R4. The first
proposal (yaw 50° ± 15°) reached only **83.1%** coverage, below the 90% bar. Approved
region:

- centre **(0.19, −0.04) m ± 5 mm** in x and y;
- yaw **45° ± 10°** (yaw = direction from the thumb face to the index face);
- side 34–40 mm.

**92.5%** of placements (95% CI 90.7–94.0%; 1,000 fresh placements) have at least one
thumb–index pose that passes D4 + D4a. *Re-run 2026-12-05 on the Stage A/B scene (pad mesh,
locked wrist; R7.1):* **98.1%** (95% CI 97.1–98.8%; 1,000 fresh placements, seed 3). The
region stays as approved. `static_feasible` comes from the R7.1 check.

- Placements are **not filtered**. Each episode logs a **`static_feasible`** flag, the
  result of the R4 placement check for that cube.
- Stage A success is reported **over all episodes** and **over the `static_feasible`
  episodes**.
- If the simulator settings chosen after Phase 2.1 change the collision geometry, the R4
  search is run again and the region is updated before the scripted baseline (Phase 2.2).
- *D17 (rule-based 2026-12-06, **confirmed by Michalis 2026-12-06**):* for Stage A the region is
  **shifted to centre (0.1975, −0.0325) ± 5 mm, yaw 45° ± 10°**, and `static_feasible` uses
  the **45° index starting-angle limit**: 93.5% coverage (R8.3). Hand-height variants
  (+5/+10 mm, table and cube lowered together) were allowed by amendment 8 but not used.

## D9. Evaluation protocol (DECIDED, 2026-12-05, Michalis)

| Item | Value |
|---|---|
| Selection seeds | `reset(seed=100_000 + i)`, i = 0…199 (**200 episodes**). Used only to choose checkpoints and configs. |
| Test seeds | `reset(seed=900_000 + i)`, i = 0…499 (**500 episodes**). Used only for reported numbers, and only for final configs. |
| Training seeds | 0, 1, 2 (**3 seeds** for every final config). SB3 seeds training envs `seed + worker`; no range overlaps the evaluation ranges. |
| Policy | deterministic (mean action) |
| Eval environments | a separate set, built fresh from the config. Observation normalisation is frozen. |
| CIs | **Wilson** 95% interval for every success rate |
| Paired comparisons (same test seeds) | **exact McNemar** on success/failure. **Paired bootstrap** (10 000 resamples) for continuous metrics. |
| Across training seeds | each seed, plus the pooled rate with a Wilson CI. The spread across seeds is reported separately. |

## D10. Logged physical metrics, per episode (DECIDED, 2026-12-05, Michalis)

All metrics are computed over the hold window and over the whole episode, at X = 15, 20 and
25 mm:

- max and mean normal force per finger (N);
- **grip-force ratio r** (D6): mean and maximum over the hold window;
- fraction of steps with any non-precision contact, split into: palm, thumb base, proximal,
  tip outside distal X, and `tip_dorsal`;
- **longest consecutive violation** of D6 rule 2 and of D6 rule 3 (steps);
- number of fingertip contacts (mean, minimum);
- **slip:** the tangential relative velocity at each fingertip contact, integrated into a
  slip distance per contact (mm). The episode value is the maximum over contacts.
  *Confirmed unchanged 2026-12-06 (Michalis).* The "slip" columns of the Phase 2 hold test
  (tip-body displacement in the cube frame) are a simpler test-only measure, not this metric;
- **slip onset (analysis threshold, recorded 2026-12-06, Michalis):** gross slip starts at
  the first step where the object's speed **in the palm frame**, averaged over **20 ms**
  (10 steps), exceeds **20 mm/s**. Used in the Coulomb check (R7.2). It replaced a
  displacement threshold (0.5–2 mm total movement), which fired on creep (0.2–1.5 mm/s).
  This threshold separates sliding from creep; it does not change the slip distance above;
- object rotation since the start of the hold window (deg), and object angular speed
  (max, rad/s);
- object drift relative to the palm (mm);
- **time to grasp:** the first step with the thumb and one other tip in contact;
- **time to lift:** the first step with the object bottom ≥ h above the table;
- failure phase: approach, closure, lift, hold, or rotation (Stage C).

## D11. Stage A teacher policy: observations and actions (DECIDED with changes, 2026-12-05, Michalis)

**Actions (D11a, DECIDED; wrist changed 2026-12-05, Michalis, see D15):**
- The wrist is **locked** for Stages A and B: the wrist joint and its actuator are removed
  from the scene variant (D15). There is no wrist action.
- The residual has **16 dimensions** (thumb 4, and abduction, MCP and PIP for each of the
  four fingers), scaled to **±0.15 rad**, added to the scripted joint targets.

**Observations.** All in the **palm frame** (`left_L-Carpals` body) unless noted. **(P)**
marks privileged information. *2026-12-05 (Michalis):* with the wrist locked (D15) there is
no wrist angle or velocity to observe, so the observation is back to **111-d**. (Briefly
113-d while the wrist was actuated.)

| Group | Size |
|---|---|
| joint positions (16 fingers) | 16 |
| joint velocities (16 fingers) | 16 |
| scripted target (this step) | 16 |
| previous residual action | 16 |
| object position (P) | 3 |
| object orientation as 6D rotation, the first two columns of R (P) | 6 |
| object linear velocity (P) | 3 |
| object angular velocity (P) | 3 |
| object half-extents (P) | 3 |
| **object mass (P)** | 1 |
| **object friction μ (P)** | 1 |
| fingertip pad points relative to the object, 5 × 3 (P) | 15 |
| `tip_force`, 5 (P, D5) | 5 |
| `tip_contact`, 5 (P, D5) | 5 |
| table height relative to the palm | 1 |
| time fraction | 1 |
| **Total** | **111** |

## D12. Simulator settings for Stages A and B (DECIDED, final 2026-12-06, Michalis)

**Final (2026-12-06, Michalis):** elliptic cone, condim 4, `impratio` 10, multi-CCD on, pad
mesh, MuJoCo 4.0.1. It was provisional pending the Coulomb sanity check. **Reason: R7.2.**
With `impratio` 10 the cube starts to slide at a median of 1.10× the Coulomb threshold
(lowest 0.94×, 10 poses), so the setting does not hold more than Coulomb friction allows.
`impratio` 1 lets go early, at up to **2×** the threshold (median 1.29×), and creeps 8×
faster.

**MuJoCo 4.0.1.** The scene is a variant built in memory from the unchanged
`scene_left_grasp.xml` (`orca_sim/scene_variants.py`; env options
`wrist="locked", tip_collision="pad"`).

| Item | Original scene (Phase 0/1, R6) | Stages A and B |
|---|---|---|
| Friction cone | pyramidal | **elliptic** |
| condim (tip geoms and object) | 3 | **4** |
| `impratio` | 1 | **10** |
| Multi-CCD | on (MuJoCo 4.0.1 default: a *disable* flag; found in Phase 2.1) | **on** |
| Tip collision geometry | inner core hull (`*-IP_IP`, `T-DP_T-DP`) | **pad mesh**: whole `*-FingerTipAssembly` / `T-DP` mesh (D4b) |
| Wrist | position servo, target 0 | **locked** (D15) |
| `noslip` | off | off |
| Timestep, frame skip | 2 ms, 5 | 2 ms, 5 |
| Finger actuators | position, kp 2, force limit 0.3 N·m | same |
| Object friction | (μ, 0.005, 0.0001), priority 1 | same |
| Mass randomisation | inertia scaled, no `mj_setConst` | inertia scaled, then **`mj_setConst`** (env fixed, unit-tested) |

**Evidence.**
- R6.2: the contact setting holds 34/34 poses at 50 g μ 1.0 and 150 g μ 0.5; the original
  holds 23/34 and 12/34.
- R7.2: **the Coulomb sanity check passed.** With `impratio` 10 the cube starts to slide at
  a median r/r_c = 1.10 (range 0.94–1.32, 10 poses), so it does not hold below the Coulomb
  limit (the bar was r < 0.8). `impratio` 1 slips early (median 1.29) and creeps 8× faster.
  `impratio` 10 stiffens friction; it does not add to it.
- R7.1: with the pad mesh, coverage of the D8 region is 98.1%.
- condim 4, not 6: no measurable difference, and condim 6 is slower.

**Cost:** about 1.2–1.5× wall time per simulated second. Training throughput (R0) is
re-measured before Phase 3.

**Pad mesh, switched 2026-12-05 (Michalis).** The R4 re-run took 7 min, under the 1 h
threshold. Limitation: the mesh is the rigid visual shape of the pad. It does not model
silicone compliance, so each fingertip contact is 1–4 points on a rigid surface, not a
deforming patch.

### D15. Wrist (DECIDED, 2026-12-05, Michalis)

**The wrist is locked for Stages A and B.** It is implemented as a scene variant: the
original scene file is untouched, and `scene_variants.build_model(..., wrist="locked")`
**deletes the wrist joint and its actuator** (and the wrist entries of the keyframe). The
hand is then rigidly fixed to the mount at wrist = 0, the joint's rest position.

Why removal and not a weld equality at 0:
- A weld is a soft constraint (solref/solimp). It would still deflect slightly under the
  0.3–0.46 N·m load and adds solver work.
- Removal is exact, removes one DoF and one actuator, and matches the 16-d action.

**Simplification:** the hand is mounted as if held by an arm. The real wrist would need
**≥ 0.91 N·m**. That is the measured static wrist torque for the hand plus a 150 g cube at
the worst Stage A pinch pose, **T = 0.455 N·m** (R7.3), with a 2× margin for acceleration
and squeeze transients. The simulated wrist servo is capped at 0.30 N·m with kp 2; even
uncapped, kp 2 sags 0.14 rad under the hand's own weight.

**Revisit for Stage C:** the palm-up mount loads the wrist differently (D7, D14).
*Revisited 2026-12-06 (Michalis): the wrist is **locked in the palm-up mount too** (Stage C,
D7a; R12 already used it).* Same scene variant, same simplification (the hand held by an arm). The
palm-up static wrist torque will be measured and logged (D7a prep 3); it does not change the
decision.

## D13. Phase 2 plan (DECIDED, 2026-12-05, Michalis)

Order: **2.1 (with 2.3) → stop for the D12 decision → R4 again if needed → 2.2.**

**2.1 Simulator validation.** Settings on the tip and object geoms:

| Setting | Cone | condim | `impratio` |
|---|---|---|---|
| baseline (current D12) | pyramidal | 3 | 1 |
| E4-1 | elliptic | 4 | 1 |
| E4-10 | elliptic | 4 | 10 |
| E6-1 | elliptic | 6 | 1 |
| E6-10 | elliptic | 6 | 10 |

**No pyramidal cone with `impratio` 10** (MuJoCo advises against it). Each setting runs
with the **`multiccd`** flag off and on, and with the default collision geometry and the
**pad-mesh variant**.

- **Pad-mesh variant (test only, approved 2026-12-05):** the tip collision geom uses the
  whole `*-FingerTipAssembly` mesh from `models/v2/left.mjcf`. Only the mesh is taken; that
  file's joints and ranges are not used. The default model stays unchanged.
- **Measured for every setting:**
  - the number of contact points per fingertip–object pair;
  - slip and spin of a held cube, under gravity and a small applied torque;
  - whether the 34 R2/R4 pinch poses still hold statically.
- **2.3 Mass randomisation**, checked in the same phase: when mass is randomised,
  `body_inertia` is scaled by the same factor and `mj_setConst` is called afterwards;
  `body_invweight0` is shown before and after.

**Then stop.** I propose D12 simulator settings; Michalis decides before 2.2.

**After the D12 decision.** If the chosen settings change the collision geometry, the R4
placement search is run again and the D8 region is updated before 2.2. *Done 2026-12-05
(R7.1): pad mesh chosen; coverage 98.1%; region unchanged.*

**Added 2026-12-05 (Michalis), done (R7):**
- the Coulomb sanity test of D12;
- the `mj_setConst` fix in the training env, with a unit test;
- a re-run of the hold test with the locked wrist and pad mesh, with the D4/D4a violations
  broken down by finger and type.

Then stop for review before 2.2.

**Added 2026-12-06 (Michalis): index pad-angle checks, before 2.2.** R7.4 found that the
index pad rolls a further 10–20° under squeeze, so poses that start above ~40° end past the
60° D4a limit. D4, D4a and D6 are **not** changed: a starting-angle limit would only choose
which poses the script aims for.

*Starting index pad angle* = the largest angle, over the index–cube contacts of the static
(re-seated) pose, between the contact normal (finger → cube) and the pad normal (D4a).

1. **Coverage with a starting-angle limit.** The R7.1 run (approved D8 region, 1,000 fresh
   placements, seed 4, pad mesh, locked wrist), with the extra condition that the index
   starting angle is ≤ **40°**, and separately ≤ **45°**. The thumb keeps the 60° limit.
   Wilson 95% CIs. Estimated 2 × 7 min, 6 workers.
2. **Pad rolling vs grip strength.** 10 of the 34 R2 poses, spread over the index starting
   angle (sorted, evenly spaced). R7.4 hold protocol (D12, D3 lowering) at the 50 g μ 1.0
   and 150 g μ 0.5 loads, with the closing offset (joint target past contact, along Jᵀn,
   inf-norm) at **0.025, 0.05, 0.075, 0.10 and 0.15 rad** (0.15 = R7.4). Per run: held,
   index angle at the end of the hold and its maximum over the hold, index-dorsal fraction,
   r (mean over the hold). Estimated 100 sims, under 5 min with 6 workers.

Then I propose (a) the starting-angle limit for the scripted grasp and for D8's
`static_feasible`, and (b) how the script sets its closing offset. Then 2.2.

**2.2 Scripted precision grasp.**
- Per placement: preshape → approach → close past contact, with enough position error to
  produce the grip force that R2 assumed.
- Log how far the cube moves on the table during closing.
- The script is tuned on the **selection seeds only** (D9).
- The go/no-go number is the **D6 headline success, ≥ 30%**, on the **500 test seeds**, with
  a Wilson CI and all D10 metrics.

Anything expected to run longer than 30 min is sent for approval first (D1).

## D17. Stage A scripted pinch: pose selection, closing offset, region (DECIDED, 2026-12-06, Michalis)

Decided overnight by the rules Michalis set (2026-12-06), not by judgement; **confirmed as
recorded by Michalis on 2026-12-06**: index limit 45°, fixed closing offset 0.075 rad, script
V2, the shifted region, hand raise +0. Evidence: R8, R9.

**Index starting-angle limit: 45°** (amendment 7, Michalis, 2026-12-06; replaces the first
overnight rule, under which 40° (30.4%) and 45° (50.6%) both missed 90% coverage, R8.1).
- R8.2 showed the 40° problem came from the 0.15 rad offset. In practice 45° admits poses up
  to the 42.x° facet (measured 42.6–43.2°).
- Check before STEP 2 (R8.4): the R7.4 hold test on all 34 poses at 0.075 rad. The 27 poses
  starting at or below the 42.x° facet have an index-dorsal fraction of **0.000** at both
  loads (bar: > 5% would mean 40°). **So 45° stands.**

**Region (FALLBACK 1A revised, amendment 8).** Search over centre shifts, yaw windows and
hand height (R8.3), then validation on fresh placements:
- **Stage A placement region: centre (0.1975, −0.0325) m ± 5 mm** (the approved centre
  shifted by +7.5 mm in x and y), **yaw 45° ± 10°**, sides 34–40 mm, **hand raise +0 mm**.
- Coverage at the 45° index limit: **93.5%** (95% CI 91.8–94.9%; 1,000 fresh placements),
  above the 80% target. The approved region covers 50.6% at 45°.
- Hand heights +5 and +10 mm were not measured: both sweeps were killed by the memory
  watchdog and not repeated within the 60-minute budget. The height option exists in code
  (`ORCA_HAND_RAISE_MM`, library `hand_raise_mm`) but is **not used** (+0 mm).
- **static_feasible** = a thumb–index pose exists at the 45° limit (D8).

**Closing offset (rule: the smallest offset that holds all tested poses at 150 g, μ 0.5 with
r ≥ 1.3; object-scaled only if it lowers the median final pad angle by ≥ 5°).**
- 0.025 held 1/10, 0.05 held 8/10, **0.075 held 10/10 with r ≥ 1.71**. So **fixed 0.075 rad**.
- The scaled alternative (the smallest offset that holds each load: 0.025 at 50 g, 0.075 at
  150 g) lowers the median final index angle from 51.6° to 47.2°, **4.4°**, under the 5° bar.
  So the offset is **fixed**.
- 0.075 is half of the R7.4 squeeze (0.15), which broke F_max = 10 N in 8/10 runs (R8.2).

**Scripted pinch (2.2).** Per episode:
- Pose: from a **pose library** (`placement.py library`): for each placement, the first
  thumb–index pose the R4 search finds at the chosen index limit (static_feasible = 1),
  else at D4a's 60° (static_feasible = 0), else none (the hand stays open).
- Joint-target waypoints (thumb and index; other fingers straight, thumb as in the open pose):
  open → **pre-pose** (contact pose backed off 0.30 rad along −Jᵀn, inf-norm) by 0.4 s →
  contact pose by 0.9 s → contact + **offset** along Jᵀn by 1.2 s, then held. n is the
  horizontal direction from the pad point to the cube centre.
- Evaluation placements are fixed per D9 seed (one draw of the region per seed). Training
  draws from a separate library of training placements (seed 7).
- **static_feasible (D8)** now means: a pose exists at the chosen index limit.
- **Script variant (STEP 2, rule: best D6 headline success on the selection seeds, ≤ 5
  variants): V2, pre-pose back-off 0.15 rad** (other timings as above). 84.5% on selection;
  the five variants are within noise of each other (83.0–84.5%; R9).

**Pilot compute.** One Stage A worker measured 2.15 GB at start-up and 1.4 GB after. 12
workers plus the main process exceed 20 GB, and 10 workers left only 5 GB free (killed by the
watchdog), so the pilot uses **8 workers**, started 6 s apart. *Now the Stage A standard (D2, 2026-12-06).*

## D16. Phase 3 pilot: residual PPO on Stage A (PROPOSED-PILOT, 2026-12-06; exploratory, not a reported result)

*Ran 2026-12-06 (approved for tonight, D1): stopped early at 3M steps (≥ 90% three times);
192/200 = 96.0% on selection seeds (R10.2). A1 continuation (step 4b) stopped at 2M; 96.0%
on A1 selection seeds (R10.3).* *2026-12-06 (Michalis): the reward and PPO settings are used
**unchanged** for the Stage A final runs (D19); the stopping rules below were for the pilot only.*

Written before the run, per the overnight plan (Michalis, 2026-12-06). Code:
`precision/stage_a.py` (env, reward, D6/D10 metrics), `precision/train_a.py` (training and
stopping rules).

**Reward per step** (weights; terms computed every step):

| Term | Weight | Reason |
|---|---|---|
| hold: thumb + another tip in contact (D6 rule 2) **and** lifted ≥ 2 cm (rule 1) | +1.0 | the task itself, every step |
| tip_contact: thumb + another tip in contact | +0.2 | keeps the pinch formed before and during the lift |
| non-precision contact ≥ 0.05 N (D6 rule 3, X = 20) | **−1.0** | strong: cancels the hold reward for that step |
| force band: amount r is outside [1.3, 3], capped at 5, from 1.5 s on | −0.1 | mild: the script alone gives r ≈ 5–15 on light cubes (R8.2), so a strong term would be a constant the policy cannot remove |
| slip: max over tips of the tangential contact speed × dt (mm per step), from 1.5 s, capped at 5 | −0.5 | D10 slip; discourages sliding |
| spin: object angular speed (rad/s), from 1.5 s, capped at 5 | −0.2 | discourages rotation in the pinch |
| action rate: ‖aₜ − aₜ₋₁‖² (residual units) | −0.05 | smooth residuals |
| drop (episode ends: cube on the lowered table or fallen) | −20 | |
| success at the end (D6 headline, X = 20) | +20 | |

**Setup:** 16-d residual, ±0.15 rad (D11a); mean output layer initialised to zero; 111-d
observation (D11), normalised (VecNormalize, clip 10; rewards normalised too); object range
**A0**; training seed 0. PPO: MLP 256-256, log-std init −1, n_steps 400 per worker, batch
2,400, 5 epochs, lr 3e-4, γ 0.99, GAE λ 0.95, clip 0.2. **8 workers** (memory; see below).
At most **20M steps**.

**Evaluation:** every 1M steps, deterministic, **100 selection seeds** (100000–100099), in
the main process; at the end the best checkpoint on all **200 selection seeds**. Test seeds
are never used.

**Stopping rules:** step-0 success outside the scripted baseline's CI → FALLBACK 3A (debug,
one retry); at 5M, > 10 pp below the scripted baseline → FALLBACK 3B (±0.075 rad, lr 1e-4);
after 8M, no improvement over 3 evaluations → stop; 3 evaluations in a row ≥ 90% → stop.

**Throughput and expected runtime (measured 2026-12-06, R10.1):** 1,402 PPO steps/s with 3
workers. A worker settles at 1.3 GB (2.16 GB at start-up); main process and overhead 1.4 GB.
A 10-worker start was killed by the memory watchdog at 61 s (5 GB free: other programs on
the PC hold about 10 GB). **The pilot uses 8 workers** (about 12 GB). Expected about 3,500
steps/s, so 20M steps ≈ 1.6 h of training plus about 15 min of evaluations.

**Amendment (DECIDED, 2026-12-06, Michalis):** the `nonprec` term (−1 per step) uses the amended D6 rule 3
(fingertip segment): it applies only to a contact ≥ 0.05 N by the palm, the thumb base or a proximal/middle link.
Applies to every run trained from now on; the D19 runs used the old term (pad within X = 20 mm).

## D19. Stage A final runs (DECIDED, 2026-12-06, Michalis; D1 approval)

Written before the runs. Code: `precision/train_a.py --fixed --curriculum A0,A1,A2 --eval-stage
A2`, `precision/eval_a.py`, pipeline `final_a.sh`, report `precision/final_a_report.py`.

| Item | Value |
|---|---|
| Env, reward, PPO | D16, unchanged (residual ±0.15 rad, zero-initialised mean layer, MLP 256-256, n_steps 400, batch 2,400, 5 epochs, lr 3e-4) |
| Script | V2 (D17), offset 0.075, 45° limit, current D8 region |
| Curriculum | D8: A0 → A1 → A2. Training starts on A0 and moves **one stage** when the 100-seed evaluation (A2 seeds, below) reaches **≥ 80%**; checked at every evaluation, including step 0 |
| Training seeds | 0, 1, 2, one after another. PPO seed = s; env RNG of worker i = 1000·s + i (so the three runs never share a stream; with D9's "s + worker" and 8 workers they would overlap) |
| Workers | 8 (D2) |
| Budget | **6M steps each, fixed**: no early stopping on success |
| Evaluation during training | every 1M steps (and at 0), deterministic, **100 A2 selection seeds** (100000–100099) |
| Checkpoint choice | after training, each checkpoint 1M…6M on the **200 A2 selection seeds**; highest D6 headline success wins (ties: the later checkpoint). Step 0 (= the script) is not a candidate |
| Report | the chosen checkpoint of each seed on the **500 A2 test seeds, once**. Wilson CIs, all D10 metrics, per seed and pooled (1,500 episodes; pooled CI treats them as independent although the test placements repeat across seeds); success over all and over static_feasible; **paired exact McNemar vs script V2** on the same A2 test seeds (418/500 = 83.6%, R13) |

**Stop and report** if:
- a seed's **step-0 check** fails: the step-0 success (100 A2 selection seeds) must lie inside the
  script V2 A2 selection CI, **77.7–88.0%** (167/200 = 83.5%, R13). The pipeline stops and does
  not start the next seed;
- the runs' memory goes **over 20 GB**: the summed PSS of the job's processes, sampled every
  5 s. The MemAvailable watchdog also stays on (6 GB; **4 GB from 2026-12-06 15:03**, below).

**Choices made when writing D19, accepted by Michalis (DECIDED, 2026-12-06):** the curriculum
gate and one-stage-per-evaluation reading (below); env seeds 1000·s + i; checkpoint candidates
1M–6M with ties to the later one; the 20 GB PSS guard plus the MemAvailable < 6 GB guard.

**Retry rule (DECIDED, 2026-12-06, Michalis):** if a seed is killed by a memory guard, wait 2 min
and restart **that seed once, from scratch** (the killed run folder is kept as
`final_A_s<s>_killed1`), then continue. Stop everything only if the **same seed is killed
twice**. Nothing else runs while a seed is training. (`final_a_retry.sh`; seed 0 had already started
under `final_a.sh`, so a supervisor applies the rule to it.)

*Seed 2 (Michalis, 2026-12-06, after the pipeline stopped at 14:56, R13.1):* memory freed (about 20 GB
available); **seed 2 run once more** with the D19 settings and guards unchanged (6 GB free-memory guard). If it is
killed again: stop, and report Stage A with **two seeds plus the gap** to D9's three.

**Free-memory guard lowered to 4 GB (DECIDED, 2026-12-06 15:03, Michalis; for all further runs).** Reason: the
job never grows (PSS flat at about 11 GB in every run); all three kills came from **other programs** on the PC and
the **worker start-up spike** (2.15 GB per worker for the first minute), not from the job. The **20 GB job limit
stays**. In the pipelines, `GUARD_GB` (env `ORCA_GUARD_GB`, default 4). The seed 2 attempt started at 15:00 with
the 6 GB guard was stopped at 15:02 (1 min after its step-0 check, folder `final_A_s2_stopped3`) to apply it, and seed 2
restarted from scratch: **one attempt**; if killed, Stage A is reported with two seeds plus the gap.

The curriculum is read as one stage per evaluation: the A2 script already scores ≥ 80%, so A0 → A1
is expected at step 0 and A1 → A2 at 1M (A2 is the hardest range, so ≥ 80% on A2 seeds implies the
D8 bar is met for the current stage).

**Expected runtime** (from the pilot, R10.2: about 2,200 steps/s with 8 workers, evaluations
included; start-up about 1 min): training ≈ 46–50 min per seed; checkpoint choice (6 × 200
episodes) and test (500) ≈ 4 min. **≈ 55 min per seed, ≈ 2.8 h for the three.**

## D20. Stage A ablation: PPO from scratch, no script (DECIDED, 2026-12-06, Michalis: approved as proposed, incl. the McNemar comparisons; runs as one of three parallel jobs, see the run plan after D22)

**Question:** what does the scripted pinch buy? Same task, reward, PPO and budget as D19, with the
script removed.

**What changes (an action-space change, so it needs approval under D1):**
- **Script:** none. The scripted target is held at the **open pose** for the whole episode (no pre-pose,
  contact or closing waypoints, and no pose from the library). The observation keeps D11's 111-d layout;
  its "scripted target" entries are then constant.
- **Action:** 16-d, a ∈ [−1, 1]. Joint target = clip(open pose + s_j·a_j, ctrlrange), with
  **s_j = the larger of (open − lower limit, upper limit − open) for actuator j**, so the full joint
  range is reachable and a = 0 is the open hand. It is the same code path as the residual with a
  per-joint scale instead of 0.15 rad.
- The mean output layer is still initialised to zero (the policy starts at the open hand); log-std
  init −1 as in D16, which here means exploration over about 37% of each joint's range.

**Unchanged:** D16 reward (all terms), D3 lowering, D6 success, D8 region and curriculum (A0 → A1 →
A2 at ≥ 80% on the 100-seed A2 evaluation, which a from-scratch policy may never reach, so it may stay
on A0), 8 workers, **6M steps fixed**, evaluation every 1M on 100 A2 selection seeds, checkpoint
chosen on 200 A2 selection seeds, the chosen checkpoint once on the **500 A2 test seeds**.
`static_feasible` is still reported (from the library, although the policy does not use it).

**Seeds:** **one training seed (0)**. It is an ablation, not a final config, so D9's three seeds are
not applied; if it reaches a non-trivial success (say > 20%), seeds 1 and 2 would be proposed.

**Report:** success over all and over static_feasible (Wilson CIs), D10 metrics, failure phases, and
paired exact McNemar against the D19 seed-0 checkpoint and against script V2 on the same test seeds.
Also the learning curve (100-seed evaluations).

**No step-0 check** (the open hand cannot succeed). Memory guards and the retry rule as in D19.

**Expected runtime:** as one D19 seed, **≈ 55 min** (episodes may end earlier on a drop; that does
not change steps/s much). *Hypothesis:* near 0% success at 6M steps (a precision pinch from an open
hand, with the −1 non-precision penalty, is a hard exploration problem at this budget).

**Code:** after seed 2 finishes, a `--no-script` option in `stage_a.py` / `train_a.py` / `eval_a.py`
(default off). Nothing is edited while the D19 seeds run, because they import these files.

## D21. Asymmetric force band (HYPOTHESIS; approved for one seed, 2026-12-06, Michalis)

**Why:** R13.3. With the D16 band term (−0.1 per unit of r outside 1.3–3) the reward rises from 1M to 6M (+45 per
episode, +49 of it from the band term) while D6 success falls; the 6M grips sit at r ≈ 1.5 and the extra failures
are light, low-μ cubes (rule 3). The band term pays for gripping *lighter*, and D6 does not.

**Change (reward only):** the D16 force-band term becomes asymmetric. Per step, from t ≥ 1.5 s as in D16:
`−0.5 · min(max(0, 1.3 − r), 5) − 0.02 · min(max(0, r − 3), 5)` (D16: `−0.1 · min(max(0, 1.3 − r) + max(0, r − 3), 5)`).
The cap of 5 units is kept from D16. All other D16 terms, D6, D8, the curriculum and PPO as D19.

**Hypothesis:** D6 success stays at the 1M level (≈ 95–96% on the selection seeds) through 6M, without the drop seen in
D19 (to ≈ 91%); the grip stays above r = 1.3 and drifts less towards it.

**Run:** seed 0, 6M steps fixed, `--reward '{"band_lo": -0.5, "band_hi": -0.02}'`; step-0 check as D19 (the step-0
policy is the script, unchanged).

## D22. No force-band penalty (HYPOTHESIS; PROPOSED → approved for one seed, 2026-12-06, Michalis)

**Change (reward only):** the force-band term is removed (weight 0). All other D16 terms unchanged. **D6 is
unchanged, including rule 4 (total contact force ≤ 10 N).** Note: rule 4 then appears in training only through the
success bonus (+20 once per episode); nothing else penalises a hard grip.

**Hypothesis:** as D21, D6 success stays at the 1M level through 6M; and D22 grips harder than D21 (higher median r
and total force).

**Run:** seed 0, 6M steps fixed, `--reward '{"force_band": 0.0}'`; step-0 check as D19.

## Run plan: D20, D21, D22 in parallel (DECIDED to run, 2026-12-06, Michalis; D1 numbers shown before the start)

- Three jobs at once (D2 parallel-jobs rule), each: seed 0, 8 workers, torch 2 threads, light workers + .mjb,
  forkserver, 6M steps fixed, curriculum A0 → A1 → A2 on the 100-seed A2 evaluation (≥ 80%), evaluation every 1M,
  env seed 1000·s + i. Run folders `runs_a/D20_noscript_s0`, `runs_a/D21_band_asym_s0`, `runs_a/D22_band_none_s0`.
- After training (each job on its own): the 1M–6M checkpoints on the 200 A2 selection seeds; the checkpoint chosen
  as in D19 (most successes, ties → the later); that checkpoint once on the 500 A2 test seeds.
- Guards as D19/D2: 20 GB PSS per job, 4 GB free memory. Retry rule changed by the fall-back rule: if any job is
  killed, all three stop and the unfinished runs restart **one at a time** from scratch (identical results, R15d);
  a run killed again is not restarted.
- **Report** (D20 as in its section). D21 and D22: the success curve at 1M/2M/4M/6M (200 selection seeds); median r and
  the failure table by mass × μ terciles at 1M and 6M (as R13.3); the reward-term breakdown; the median and 95th
  percentile of the total contact force over the hold; the chosen checkpoint; the chosen checkpoint on the 500 test
  seeds with exact McNemar against D19 seed 0 (`final_s0_test`).
- Stage B (D18) stays PROPOSED until these results answer the band question.
- **Update before the start (2026-12-06 ≈ 19:45; Michalis away for 2 h, asked for the next experiments to be
  pipelined):** all three runs train under the **amended D6 rule 3 and the amended D16 `nonprec` term** (the code
  defaults since 708e388 / 12a1195; D20 too). Their comparison D19 seed 0 was trained under the old rule, so a
  difference to D19 mixes the band change with the rule change. To separate them, a **fourth run `D19amend_s0`**
  (the D19 config unchanged, under the amended rule and term; seed 0, 6M, same pipeline) is queued **alone after the
  batch** (D2: 1 or 3 jobs). It adds no new definition; Michalis can cancel it. D21/D22 are then reported against
  both D19 seed 0 and `D19amend_s0`.
- Order (one chain, `logs/chain_20261206`): D23 robustness check (running) → action-saturation measurement
  (`sat_check.py`, ≈ 5 min, eval only) → D20 + D21 + D22 in parallel (≈ 1.5 h) → `D19amend_s0` alone (≈ 1 h).
- **D1 numbers (shown to Michalis before the start):** expected wall ≈ **1 h 25 min – 1 h 50 min** for all three
  (training 6M at ≈ 1,330 PPO steps/s per job with three jobs (R15c) ≈ 75 min, plus 7 in-run evaluations of
  ≈ 45 s each, then 6 selection evaluations (≈ 20–30 s each) and one test evaluation (≈ 1 min) per run; the upper
  end allows for more thermal throttling). Memory: a training job peaks at 3.5 GB PSS, an evaluation job at
  2.8 GB (measured 2026-12-06, .mjb), so three jobs ≤ ≈ 10.5 GB; with ≈ 17 GB available before the start, about
  6.5 GB stays free (guard 4 GB). Fall-back worst case: one at a time, ≈ 55 min each.
- Code: `precision/par3.sh` (pipelines, guards, thermal log, fall-back; smoke test and a forced-kill test passed
  2026-12-06); `--no-script` and `--reward` in `train_a.py` / `eval_a.py`; default config still bit-identical to
  D19 (102,400-step trace: 64/64 rows and final parameters identical to R14b).

## D23. Robustness check: script vs policy under sim-to-real errors (DECIDED to run, 2026-12-06, Michalis; evaluation only)

**Question:** is the script's lead in simulation (R13.6: script 91.2%, policy 96.3% under the amended D6) robust to the
errors a real hand has, or does it rely on exact state and ideal actuators? No training; nothing alongside.

**Episodes:** the 500 A2 test seeds (D9), the chosen D19 checkpoints (1M, seeds 0, 1, 2) and script V2, amended D6
(headline). Perturbations are drawn from a separate RNG per test seed (`seed`, 77), so the nominal episode draws are
unchanged and every condition is paired with the nominal one and across script/policy.

| Condition | Levels | What changes | Affects |
|---|---|---|---|
| cube pose error | 2 mm / 2°, 4 mm / 5°, 6 mm / 8° | the cube is placed off the planned pose by that distance (random horizontal direction) and yaw (random sign); the script plans, and the policy observes, the planned pose (object pose in the observation = true pose minus the error) | both |
| joint-target noise | σ = 0.02, 0.05 rad | Gaussian noise on every actuator target, each env step | both |
| actuation delay | 1, 2 env steps (10, 20 ms) | the target applied is the one from k steps earlier | both |
| mass / μ mismatch | ±20%, ±40% | true mass and μ = drawn value × U(1 − a, 1 + a) each; the observation keeps the drawn value; D6 and r use the true values | both (only the policy observes mass/μ) |
| fingertip-force noise | σ = 0.1, 0.3 N | Gaussian noise on the observed tip forces (and the contact flags derived from them); reward and D6 use the true forces | policy only (script does not observe) |

**Report:** per condition and level: success (Wilson CI) for the script and each policy seed, the change from nominal,
paired exact McNemar script vs policy, held-at-end rate. Hypothesis: the script degrades faster than the policy
under pose error and actuator noise (it is open loop); the policy may degrade under mass/μ mismatch and force noise
(it relies on those inputs).

**Code:** `stage_a.py` option `robust` (default none: identical episodes, checked before the run);
`eval_a.py --robust '{...}'`; `precision/robust_check.sh`; ≈ 42 evaluations, one at a time, 12 workers
(≤ 18 threads, ≈ 5 GB), expected ≈ 20–30 min.

## D18. Stage B: perturbations during the hold (PROPOSED, 2026-12-06; nothing run)

Motivation: R11 (preview, A0, pilot checkpoint). **Re-expressed in units of the object's weight**
(R11b): the policy holds as well as the script for pushes **< 1.5·m·g**, then falls behind: 84% vs
98% at 1.5–3·m·g, 57% vs 93% at 3–6·m·g, 23% vs 89% at 6–10·m·g (no-pose placements left out;
McNemar p ≤ 1e-6 in each of those bins). The residual learned a light grip (median r 2.5 against the
script's ≈ 8), which D6's band asks for.

**Conditions (evaluation):**

| Condition | Definition |
|---|---|
| Reference | D3 lowering, no perturbation (= Stage A) |
| Push k = 0.5, 1, 2 | a force of **k·m·g** on the cube's centre for **0.1 s**, horizontal, direction uniform on the circle; onset uniform in **2.7–3.5 s** (inside D6's hold window 2.5–4.0 s, leaving ≥ 0.4 s to recover). Direction and onset come from the episode seed |
| Table drop | the table is removed instantly at 1.5 s instead of lowered (D3's old task) |

Object range A2; D6 headline success and "held" are scored as in Stage A. The push is applied with
`xfrc_applied` (already in `stage_a.py`, today with fixed newtons and a fixed time; to change to
k·m·g and a random onset).

**Training (Michalis, 2026-12-06; stays PROPOSED until the Stage A report is in):**
- Continue from each seed's **Stage A chosen checkpoint** (D19) and its observation statistics,
  object range A2.
- Each training episode: with probability **0.5** a push of **k·m·g, k ~ U(0, 2.5)**, for 0.1 s,
  onset uniform in **2.7–3.5 s**, random horizontal direction; with probability **0.1** an instant
  table drop; otherwise unperturbed. (The two are exclusive: one draw per episode.)
- Reward: D16, except that the **r band penalty is paused for 0.5 s after each push starts**.
  Reason: a reactive squeeze raises r above 3 right after the push, and the band penalty would
  punish exactly the response Stage B wants. Everything else unchanged.
- Observation and action space unchanged (D11): object velocity, tip forces and contacts are
  already observed, so the push is visible to the policy without new inputs.
- **Budget: fixed 5M steps per seed** (≈ 40 min each at 2,200 steps/s), 3 seeds, 8 workers,
  no early stopping. Evaluation, checkpoint choice and reporting **as in D19**: every 1M on 100
  selection seeds; checkpoint chosen on 200 selection seeds; the chosen checkpoint on the 500 test
  seeds once, per condition.

**Metrics (per condition, per seed and pooled; Wilson CIs; exact McNemar vs the Stage A policy and
vs script V2 on the same seeds):**
- **Held rate** per push level (not dropped, thumb + another tip in contact at the end), and D6
  headline success.
- **Reactive grip:**
  - r_pre = median r over the 0.1 s before the onset;
  - r_post = median r over 0.2 s, starting when the push ends (0.1–0.3 s after the onset);
  - Δr = r_post − r_pre, and the ratio r_post / r_pre;
  - **t_rise** = time from the onset until r first reaches 1.2 × r_pre (censored at the episode
    end; reported as the median and the fraction that never rise).
  - The same for the script, which has no reaction by construction; it is the control.
- Cube displacement and rotation caused by the push (max over 0.5 s after the onset); D10 slip.
- **Unperturbed D6 success after Stage B training, paired against the seed's Stage A checkpoint**
  on the same test seeds (exact McNemar): the no-regression check.
- **Reactive or stiffer?** Report whether the response is a **rise of r after the push** (Δr > 0,
  finite t_rise) or a **higher steady grip** (r_pre itself above the Stage A policy's r, with
  Δr ≈ 0). If it is not reactive, a possible reason is the position servo: **kp = 2 with a
  0.3 N·m cap** limits how fast a joint-target change becomes tip force (*hypothesis*; the
  servo response time would be measured before concluding).

## D14. Stage C palm-up grasp cache (PROPOSED, 2026-12-05, Michalis)

The Stage C cache is built palm-up, not from Stage A:

1. Take the statically valid three-finger poses from R5 (594 at cube side 36 mm).
2. Settle each in simulation for **1 s** with fixed joint targets.
3. Keep a pose if the cube is **not dropped**, contact stays **fingertip-only** (D4), and the
   cube **drifts < 5 mm**.

Nothing is built before Phase 2.1 is done and D7 is scoped.

*Exception approved 2026-12-06 (Michalis):* the cache may be built tonight as **PREP**
(overnight step 4c). Its output is labelled **PROVISIONAL** and does not scope D7.

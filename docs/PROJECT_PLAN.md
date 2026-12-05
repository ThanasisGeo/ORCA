# Project plan: robust grasping of unknown objects with the ORCA touch hand

*Draft, 2026-11-12. A living document; update it as decisions change.*

## 1. Goal

Train a reinforcement-learning (RL) policy, in simulation, that lets the **ORCA v2 right hand with fingertip touch sensing** grasp objects it has never seen. "Unknown" means random **shape, size, mass and friction**, and later possibly **deformability**. The grasp must hold the object securely against gravity.

The second, equally important goal is **learning RL**. So we build in small steps, and each step should produce something that works and that we understand.

**Out of scope (for now):** a robot arm, cameras/vision, and running the policy on the real hand. Choices that make a later transfer to the real hand easier are welcome, though.

---

## 2. Task definition

```
   ┌──────────────┐  hand fixed in space, palm facing down
   │   ORCA hand  │
   └──┬─┬─┬─┬──┬──┘
      ╵ ╵ ╵ ╵  ╵
        ▄▄▄       ← random object
   ══════════════ ← table (removed during the episode)
```

One **episode** (one attempt), about 2.5 s:

| Phase | Time | What happens |
|---|---|---|
| Reset | t = 0 | Hand open, palm down. A random object is placed on the table within finger reach, with a random position offset. |
| Grasp | 0 – 1.5 s | The policy moves the fingers. |
| Hold test | 1.5 – 2.5 s | The table disappears (moved away or its collisions disabled). Gravity now pulls the object. |
| Result | t = 2.5 s | **Success** if the object is still within ~3 cm of its position relative to the palm. |

A harder test for later: instead of removing the table, apply gravity in 6 directions one after another. The object must survive all of them. This rejects "grasps" where the object is only resting on the fingers.

---

## 3. Design decisions

### 3.1 Control: position control with a force limit

**Action** = 17 target joint angles (one per motor), sent at 100 Hz (or 20–50 Hz with a larger `frame_skip`).

Why not torque control?

- It's **possible in MuJoCo**: change the `<position>` actuators to `<motor>` actuators and the action becomes a torque. orca_sim just doesn't ship it that way.
- **It's what the real hand uses.** `orca_core` runs the Feetech servos in `current_based_position` mode: they move toward a target angle, but the current (≈ force) is capped. The sim's `<position kp=2 forcerange="-1 1">` is the same idea: a target angle with a force cap.
- **It's easier to learn.** With position control, a random action is still a sensible pose, and the joints are naturally stable. With torque control, the policy must also learn to stop the fingers flopping around under gravity. That means more training time and more ways to fail.
- **The real hand is tendon-driven,** while the sim puts motors directly on the joints. Motor current on the real hand ≠ joint torque in the sim (tendon friction, spool radius, pretension). A raw-torque policy would transfer poorly; a position policy is more forgiving.

**Possible later upgrade (variable stiffness):** let the policy also choose each joint's stiffness (`kp`) or force cap. This is how a policy can learn "squeeze gently". It maps to the real hand's goal-current register.

### 3.2 Observations, and what the policy is allowed to know

Three groups:

| Group | Examples | Real hand has it? |
|---|---|---|
| **Proprioception** (the hand's own state) | joint angles, joint velocities, previous action | ✅ |
| **Touch** | per-fingertip contact force (MuJoCo `touch` sensors we add) | ✅ (Paxini sensors) |
| **Privileged** (only the sim knows) | exact object position/orientation, size, mass, friction | ❌ |

Plan for removing information:

1. **Everything visible:** the policy sees all three groups. This makes it easiest to get a first success.
2. **Asymmetric actor-critic:** the *critic* (only used during training) sees everything; the *actor* (the actual policy) sees only proprioception + touch + a rough object position. This needs a custom PPO setup or a library that supports it.
3. *(Optional)* **Teacher → student:** train a teacher on everything, then train a student on realistic inputs only, to imitate it.

Mass and friction are never given to the final policy; they are handled by **randomization** (§3.4).

### 3.3 Reward (first version)

| Term | Sign | Purpose |
|---|---|---|
| Fingertip–object distance | − | Get the fingers to the object |
| Number of fingertips in contact (touch > threshold) | + | Encourage wrapping around the object |
| Object stays near the palm after the table drops (per step) | + | The real goal, dense version |
| Success at the end of the episode | ++ | The real goal, sparse version |
| Action size / action change between steps | − (small) | Smooth, servo-friendly motion |
| **Excess grip force**: `Σ max(0, touch − threshold)` | − | **Only from Phase 4 on** (curriculum, see §4) |

The weights *will* need tuning. Log each term separately so we can see which one the agent is actually chasing.

### 3.4 Domain randomization (unknown objects)

At every reset, draw at random:

- **Shape:** box, sphere, cylinder, capsule; later random convex meshes (e.g. from YCB-style object sets)
- **Size:** within what the hand can physically grasp
- **Mass:** e.g. 20–300 g (check against the motors' force limit first)
- **Friction:** e.g. 0.3–1.2
- **Position:** a few cm in x/y, plus random yaw
- *Later:* motor strength and joint damping (makes transfer to the real hand easier), sensor noise

Widen these ranges **gradually** (curriculum): first one box, then random boxes, then all shapes.

---

## 4. Phases and milestones

Each phase has an exit criterion. Don't move on until it's met.

| # | Phase | Main work | Done when… |
|---|---|---|---|
| 0 | **RL warm-up** | Install PyTorch + Stable-Baselines3 + TensorBoard. Train PPO on `Pendulum-v1` and one MuJoCo task (e.g. `Hopper`). Learn to read the training curves. | We can explain what each curve in TensorBoard means. |
| 1 | **Grasp scene** | New scene: palm-down hand, table, one box. Add fingertip `touch` sensors. Check in the viewer that the fingers can reach and close on the box. | Manually setting a "close all fingers" pose holds the box after the table is removed (or we learn it can't, and adjust the object or hand height). |
| 2 | **Grasp env** | `OrcaHandRightGrasp` class (copied from the cube-orientation task): reset, table removal, reward, success flag in `info`. Two baselines: random actions and "close all fingers". Pass `check_env`. | Env runs at a usable speed with 16 parallel copies; baseline success rates recorded. |
| 3 | **First policy** | PPO, one fixed box, everything visible. | Success > 80%, better than the "close all fingers" baseline. |
| 4 | **Robustness** | Randomize size → mass → friction → shapes, one at a time. Add the grip-force penalty and raise its weight gradually. | Success > 70% on random objects *never seen in training*, with lower average grip force. |
| 5 | **Remove privileged info** | Asymmetric actor-critic; the actor only gets proprioception + touch (+ rough object position). | Success within ~10 percentage points of Phase 4. |
| 6 | **Stretch goals** | 6-direction gravity test; variable stiffness actions; deformable objects (MuJoCo soft bodies); fragile-object termination; transfer to the real hand. | Pick one based on interest. |

---

## 5. Tooling and compute

- **Simulator:** `orca_sim` (MuJoCo, CPU), v2 right hand. See `ORCA_SIM_GUIDE.md`.
- **RL library:** Stable-Baselines3 PPO to start: simple, well documented, good for learning. If we need more speed or asymmetric actor-critic, consider `rl_games`, `skrl`, or writing a small PPO ourselves (a great way to learn).
- **Compute:** the local PC (22 CPU cores, no NVIDIA GPU) running 16–20 parallel envs. Kaggle/Colab only make sense if we later switch to GPU simulation (MJX / MuJoCo Playground).
- **Experiment tracking:** TensorBoard; one folder per run, named by date and what changed. Keep a short `EXPERIMENTS.md` log: what we changed, why, and the result.
- **Reproducibility:** fixed seeds, save the config with each run, save checkpoints regularly.

---

## 6. How difficult is this?

**Honest answer: moderately hard overall. Each phase on its own is manageable, but the full goal is close to research-level.**

| Version of the task | Difficulty | Why |
|---|---|---|
| One known box, full information | 🟢 Moderate | Mostly env and reward engineering. A good first success. |
| Random size/mass/friction, simple shapes | 🟡 Harder | Needs more training and careful randomization and curriculum, but well-trodden. |
| Arbitrary shapes, no exact object pose, touch only | 🟠 Hard | The policy must "feel" its way to a grasp. Active research area; papers use large compute. |
| Deformable objects | 🔴 Research-level | Slow, finicky soft-body simulation; unclear what "a good grasp" even means. |
| Working on the real hand | 🔴 Hard (separate project) | Sim-to-real gap: tendons, friction, sensor differences. |

Things that make it **easier** than typical dexterous-manipulation research:
- No arm, no vision, and a fixed hand base, so the problem stays small.
- A static grasp-and-hold, not in-hand rotation (which is much harder).
- The table-removal test gives a clear, cheap success signal.

Main risks:
- **The servos may be too weak** (force cap ±1 in the sim) for heavier objects. Check this early (Phase 1).
- **Reward hacking:** the agent finds loopholes (e.g. pinning the object against the table). Watch videos of the policy regularly, not just the curves.
- **Training time:** grasping with randomization may need tens of millions of steps, possibly several hours to a day per run on CPU.
- **Touch-sensor mismatch:** MuJoCo `touch` ≠ the real Paxini sensors. This only matters if we go to hardware.

---

## 7. Reading list (in order)

1. Spinning Up in Deep RL (OpenAI): "Part 1: Key Concepts" and the PPO page. The best beginner intro.
2. Stable-Baselines3 docs: "Getting Started", "Tips and Tricks for RL", "Custom Environments".
3. *Learning Dexterous In-Hand Manipulation* (OpenAI, 2018): domain randomization, explained clearly.
4. *In-Hand Object Rotation via Rapid Motor Adaptation* (HORA, Qi et al., 2022): teacher-student with hidden mass/friction; code available.
5. *UniDexGrasp / UniDexGrasp++* (2023): grasping many unknown objects with teacher-student RL.
6. MuJoCo Playground: dexterous-hand tasks with reward designs we can borrow.

---

## 8. Open questions

- [ ] Right hand only, or also the left (mirrored) later?
- [ ] Control rate: 100 Hz (current default) or lower (20–50 Hz, often easier to learn)?
- [ ] Where exactly to put the touch sensors: fingertips only, or also phalanges and palm?
- [ ] Mass range: what can the simulated (and real) servos actually hold?
- [ ] Write our own PPO at some point, for learning purposes?

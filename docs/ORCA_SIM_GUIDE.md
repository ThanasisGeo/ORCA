# orca_sim: what's inside and how to use it

Notes for our RL grasping project. They cover what the `orca_sim` repo contains, how its pieces fit together, and the commands we'll use most. Written 2026-11-12 against the local clone in `orca_sim/`.

---

## 1. The big picture

`orca_sim` is a small Python package that wraps the ORCA hand's **MuJoCo** physics model in the **Gymnasium** API.

- **MuJoCo** is the physics engine. It reads an XML file (MJCF) that describes bodies, joints, motors and sensors, then simulates them.
- **Gymnasium** is the standard interface RL libraries expect: `reset()`, `step(action)` → `obs, reward, terminated, truncated, info`.

```
 XML files (what exists)          Python env (the rules of the game)        RL library (the learner)
 ─────────────────────────        ──────────────────────────────────        ─────────────────────────
 scenes/v2/scene_*.xml   ──────►  envs.py / task_envs.py               ──►  e.g. Stable-Baselines3 PPO
   includes models/v2/...           loads XML, defines obs, reward,
   (hand meshes, joints,            reset, termination
    actuators)
```

The repo has **no RL training code**. It only provides environments; we bring the learning algorithm ourselves.

---

## 2. Folder tour

```
orca_sim/
├── README.md               official intro
├── pyproject.toml          package metadata; deps: gymnasium, mujoco, numpy
├── random_policy.py        demo: load an env and send random actions (good smoke test)
├── tests/                  pytest tests (envs load, registry, versions)
└── src/orca_sim/
    ├── __init__.py         what you can import: OrcaHandRight, OrcaHandRightCubeOrientation, ...
    ├── versions.py         finds hand versions (v1, v2) and resolves scene file paths
    ├── registry.py         registers envs with gym, e.g. gym.make("OrcaHandRight-v2")
    ├── envs.py             BaseOrcaHandEnv + plain hand envs (no task, reward = 0)
    ├── task_envs.py        OrcaHandRightCubeOrientation: the one real task; our template
    ├── scenes/
    │   ├── v1/             scene_right.xml, scene_left.xml, scene_combined.xml, *_extended.xml, ...
    │   └── v2/             scene_right.xml, scene_left.xml, scene_combined.xml,
    │                       scene_right_cube_orientation.xml
    └── models/
        ├── v1/             older hand: *.mjcf + assets/mjcf/{left,right}/*.stl
        └── v2/             current hand
            ├── mjcf/orcahand_right.mjcf        meshes, defaults, actuators (motors)
            ├── mjcf/orcahand_right_body.xml    the body tree: links, joints, geoms
            ├── assets/scene.xml, options.xml   floor, lights, physics options
            └── assets/mjcf/right/*.stl         3D meshes (incl. *_Skin fingertip meshes)
```

### How a scene is built

A **scene** XML puts the pieces together, for example `scenes/v2/scene_right_cube_orientation.xml`:

```xml
<include file="../../models/v2/assets/scene.xml"/>        <!-- floor, lights -->
<include file="../../models/v2/assets/options.xml"/>      <!-- timestep etc. -->
<include file="../../models/v2/mjcf/orcahand_right.mjcf"/><!-- meshes + actuators -->
<worldbody>
  <body name="right_mount" pos="0 0 0.16" quat="...">     <!-- WHERE the hand sits / how it's rotated -->
    <include file="../../models/v2/mjcf/orcahand_right_body.xml"/>
  </body>
  <body name="task_cube" ...><freejoint/> ... </body>     <!-- a loose object -->
</worldbody>
```

To make a new task (such as palm-down grasping) you mostly **copy a scene**, change the `right_mount` pose, and add objects and a table.

---

## 3. Key facts about the v2 right hand (measured)

| Property | Value | Meaning |
|---|---|---|
| Actuators (`nu`) | 17 | 1 wrist + thumb (cmc, abd, mcp, pip) + 4 fingers × (abd, mcp, pip) |
| Joints (`nq`) | 17 | one hinge per actuator; the hand base is **fixed** (it can't move in space) |
| Sensors (`nsensor`) | **0** | no touch sensors in sim yet; we must add them (see §6) |
| Physics timestep | 0.002 s | 500 Hz physics |
| `frame_skip` | 5 | one `env.step()` = 5 physics steps = 0.01 s, so the policy acts at **100 Hz** |
| Actuator type | position servo, `kp=2`, `forcerange=-1..1` | the action is a **target joint angle**, not a torque |
| Raw sim speed (hand only, 1 core) | ~85× real time | before adding objects and contacts |

**Action** = 17 target joint angles, bounded by each actuator's `ctrlrange` (`env.action_space`).
**Default observation** (`BaseOrcaHandEnv`) = `qpos` + `qvel` (joint angles and velocities).

v1 and v2 also have 17 actuators each, but **the joints differ** (v1 has a thumb DIP and a different thumb/finger layout). A policy trained on one version will not work on the other.

---

## 4. The Python classes

### `BaseOrcaHandEnv` (`envs.py`)

Does the boring parts for every env:

- loads the scene XML → `self.model` (static description) and `self.data` (current state)
- builds `action_space` from actuator control ranges
- `step(action)`: clip action → `data.ctrl` → `mj_step` × `frame_skip` → returns obs/reward/...
- `render()`: `"human"` opens the MuJoCo viewer; `"rgb_array"` returns an image (for videos)

The hooks you override in a task: `_get_obs`, `_get_reward`, `_get_terminated`, `_get_truncated`, `_get_info`, and usually `reset`.

### `OrcaHandRightCubeOrientation` (`task_envs.py`): the template

Read this file carefully; our grasp env will follow the same structure.

| Piece | What it does |
|---|---|
| `__init__` | looks up the cube's freejoint and body IDs, stores the default hand pose |
| `reset` | sets hand pose + cube pose (with optional random jitter), zeroes velocities |
| `_get_obs` | joint qpos/qvel + cube red-face direction + alignment score |
| `_get_reward` | alignment (0..1) + small lift bonus − drop penalty |
| `_get_terminated` | success (red face up within 15°) **or** cube dropped |
| `_get_truncated` | time limit (200 steps = 2 s) |
| `_get_info` | debug values, incl. `is_success`, which many RL libraries log automatically |

---

## 5. Common workflows

All commands assume the conda env is active and you're in `orca_sim/`:

```bash
conda activate orca
cd ~/Documents/ORCA/orca_sim
```

(The package is installed in editable mode (`pip install -e .`), so edits under `src/orca_sim/` take effect immediately.)

### 5.1 Look at a hand / scene

```bash
python random_policy.py --env right --version v2               # random twitching, viewer
python random_policy.py --env right_cube_orientation           # the cube task
python -m mujoco.viewer --mjcf src/orca_sim/scenes/v2/scene_right.xml   # raw XML, no Python env
```

The raw viewer is the fastest way to check XML edits: it has sliders for every actuator, shows contacts (toggle in the left panel), and lets you drag bodies with Ctrl + right-click.

### 5.2 Use an env from Python

```python
from orca_sim import OrcaHandRightCubeOrientation

env = OrcaHandRightCubeOrientation(version="v2", render_mode="human")
obs, info = env.reset(seed=0)
for _ in range(500):
    action = env.action_space.sample()            # replace with policy(obs) later
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        obs, info = env.reset()
env.close()
```

Or through the gym registry:

```python
import gymnasium as gym
from orca_sim import register_envs
register_envs()
env = gym.make("OrcaHandRightCubeOrientation-v2")
```

### 5.3 Inspect the model (names, sizes, ranges)

```python
import mujoco
from orca_sim.versions import resolve_scene_path
m = mujoco.MjModel.from_xml_path(str(resolve_scene_path("scene_right.xml", version="v2")))
print(m.nu, m.nq, m.nsensor)
for i in range(m.nu):
    print(m.actuator(i).name, m.actuator_ctrlrange[i])
for i in range(m.ngeom):
    print(i, m.geom(i).name)       # find fingertip geoms for touch sensors
```

### 5.4 Run the tests

```bash
pip install pytest      # once
pytest                  # run after changing XML or env code
```

### 5.5 Check that a new env follows the Gym API

```python
from gymnasium.utils.env_checker import check_env
check_env(MyNewEnv())   # catches wrong obs shapes/dtypes, bad reset signatures, etc.
```

### 5.6 Record a video (no display needed, e.g. on a server)

```python
env = OrcaHandRightCubeOrientation(render_mode="rgb_array")
frames = []
obs, _ = env.reset()
for _ in range(200):
    obs, *_ = env.step(env.action_space.sample())
    frames.append(env.render())
# save with imageio:  imageio.mimsave("rollout.mp4", frames, fps=30)
```

On a headless machine set `MUJOCO_GL=egl` (GPU) or `MUJOCO_GL=osmesa` (CPU) before running.

### 5.7 Train (once RL libraries are installed)

```bash
pip install "stable-baselines3[extra]" tensorboard   # pulls in torch
```

```python
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
from orca_sim import OrcaHandRightCubeOrientation

vec_env = make_vec_env(OrcaHandRightCubeOrientation, n_envs=16, vec_env_cls=SubprocVecEnv)  # 16 parallel sims
model = PPO("MlpPolicy", vec_env, verbose=1, tensorboard_log="runs/")
model.learn(total_timesteps=5_000_000)
model.save("ppo_cube")
```

Watch the curves with `tensorboard --logdir runs/`.

---

## 6. Our grasp environment (added 2026-11-15)

| File | What |
|---|---|
| `src/orca_sim/scenes/v2/scene_right_grasp.xml` | palm-down hand, mocap table (top at z = 0.11), 4 cm cube, `open` keyframe, `side`/`front` cameras |
| `src/orca_sim/grasp_envs.py` | `OrcaHandRightGrasp`: reset with randomizable size/mass/friction/xy, table removed at step 150 of 250, reward v0, `obs_mode="full"/"proprio"` |
| `grasp_demo.py` | scripted "close the hand" baseline (also a way to watch the task) |
| registered in `__init__.py`, `registry.py`, `random_policy.py` | `gym.make("OrcaHandRightGrasp-v2")`, `python random_policy.py --env right_grasp` |

Measured: the scripted grasp holds a 4 cm cube up to ~100 g; a 5 cm cube up to ~300 g. Joint order in `qpos` (wrist, thumb, i, m, r, p) differs from actuator order (wrist, p, r, m, i, thumb); the env handles this with `_act_qpos`.

## 7. What we need to add for our project

| Missing piece | Where it goes |
|---|---|
| Touch sensors on fingertips (and maybe phalanges/palm) | new `<site>`s on the fingertip bodies in a copy of `orcahand_right_body.xml`, plus a `<sensor><touch site="..."/></sensor>` block |
| Palm-down hand + table + random objects | new scene `scenes/v2/scene_right_grasp.xml` |
| Grasp task logic (reward, table removal, randomization) | new class in `task_envs.py` (or our own file importing `BaseOrcaHandEnv`) |
| Training scripts | our own folder, outside the package |

**About touch sensors:** the real ORCA touch hand uses Paxini fingertip sensors (see `orca_core/orca_core/hardware/sensing/`). They report a **3-D resultant force per finger** plus many per-taxel forces (51–87 taxels per fingertip). MuJoCo's built-in `touch` sensor gives only the **normal force summed over a site region**. A good first approximation is one or a few touch sites per fingertip. For a closer match to the real 3-D force, we can later compute contact forces in Python (`mujoco.mj_contactForce`).

---

## 8. Glossary

| Term | Meaning |
|---|---|
| MJCF | MuJoCo's XML model format (`.xml` / `.mjcf`) |
| `model` / `data` | `MjModel` = fixed description; `MjData` = current state (positions, velocities, contacts, sensor readings) |
| `qpos` / `qvel` | all joint positions / velocities in one array (a freejoint adds 7 / 6 entries: xyz + quaternion) |
| `ctrl` | actuator commands (here: target joint angles) |
| site | an invisible marker frame on a body; used for sensors and measuring positions |
| freejoint | lets a body move freely in 6 DoF (used for objects) |
| episode | one attempt from `reset()` until `terminated` or `truncated` |
| terminated vs truncated | ended because of the task (success/failure) vs. ended because time ran out |
| vectorized env | many copies of the env running in parallel to collect data faster |

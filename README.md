# ORCA hand: learning to grasp in simulation

We train the ORCA v2 robotic hand (left hand, tendon-driven, 17 joints) to grasp and hold
objects it has not seen before. Training happens in simulation (MuJoCo), with reinforcement
learning (PPO, Stable-Baselines3).

The task: the hand is palm-down over a table with an object on it. It closes on the object,
then the table is removed. **Success = the object is still held 2.5 s later.** Objects vary
in shape, size, mass and friction. The policy is *residual*: it learns small corrections on
top of a hand-coded grasp, so it starts from something that already works.

## Next goal: precision grasping and in-hand manipulation (in progress)

The new goal is to hold the object **with the fingertips only** (no palm, no proximal
phalanges), and then turn it in the hand. We do **not** attempt this with RL from scratch.
A colleague doubts that pure RL can do it, and nothing here depends on that claim being
wrong. The approach:

1. **Stage A, precision pick.** A *scripted* fingertip pinch (computed from the object's
   faces with per-finger IK) does the grasp, and a *residual* PPO policy learns corrections
   on top. The table is lowered slowly until the object hangs from the fingertips.
2. **Stage B, perturbation.** The table is removed all at once, as in the original task.
3. **Stage C, in-hand rotation.** Episodes *start* from a cache of stable fingertip grasps
   produced in Stage A, so the policy doesn't have to discover a grasp before it can learn
   to rotate.

Results say which parts are scripted and which are learned. Definitions are in
[`DECISIONS.md`](DECISIONS.md), and every result, with seeds and confidence intervals, is in
[`RESULTS.md`](RESULTS.md). The precision-grasp tools are in `grasp_rl/precision/`.

## What's in this repo

| Folder | What it is |
|---|---|
| `orca_sim/` | The simulator: hand model, meshes, and our grasp environment (`OrcaHandGrasp`). A git submodule, see below. |
| `grasp_rl/` | Training, evaluation and diagnostic scripts, configs, and shared runs. **Start with [`grasp_rl/README.md`](grasp_rl/README.md).** |
| `docs/` | [`PROJECT_PLAN.md`](docs/PROJECT_PLAN.md) (goals, stages, design decisions) and [`ORCA_SIM_GUIDE.md`](docs/ORCA_SIM_GUIDE.md) (how the simulator works) |

## Setup

You need **Git** and **uv**. Everything runs on the CPU (no GPU needed). The project uses
Python 3.11; uv downloads it for you, so it doesn't matter which Python your system has.

Install uv once ([docs](https://docs.astral.sh/uv/getting-started/installation/)), then open a new terminal:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh                          # Linux
```
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"   # Windows
```

### Linux

```bash
git clone --recursive https://github.com/ThanasisGeo/ORCA.git
cd ORCA
uv venv --python 3.11 .venv
source .venv/bin/activate

uv pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu   # CPU build, much smaller
uv pip install -e orca_sim
uv pip install -r grasp_rl/requirements.txt
```

### Windows (PowerShell)

```powershell
git clone --recursive https://github.com/ThanasisGeo/ORCA.git
cd ORCA
uv venv --python 3.11 .venv
.venv\Scripts\activate

uv pip install -e orca_sim
uv pip install -r grasp_rl\requirements.txt
```

If PowerShell refuses to run the activate script, run once:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

**Every new terminal:** `cd ORCA` and activate the env again (`source .venv/bin/activate`
or `.venv\Scripts\activate`) before running anything.

Already have Python 3.11, or prefer conda? `python -m venv .venv` or a conda env with
`python=3.11` works too; use `pip` instead of `uv pip` in the lines above.

If you cloned without `--recursive`, `orca_sim/` is empty. Fix it with
`git submodule update --init`.

### Check that it works

```bash
cd orca_sim
pytest -q                      # should end with "50 passed" (or more)
cd ../grasp_rl
python evaluate.py --scripted-only configs/residual_cube_grip.yaml --render
```

The second command opens the MuJoCo viewer and shows the hand-coded grasp on 5 cubes. The
terminal prints each episode's object, mass and friction, and whether it was held. The
window closes by itself at the end.

## Useful commands

All from `grasp_rl/`, with the env active. `<run>` is a folder in `grasp_rl/runs/`, e.g.
`runs/residual_cube_gripPenalty_20261116-115513`. Details: [`grasp_rl/README.md`](grasp_rl/README.md).

**Watch** (MuJoCo viewer, real speed):

```bash
python evaluate.py runs/<run> --render --skip-scripted                      # trained policy, 5 random cubes
python evaluate.py runs/<run> --render                                      # scripted grasp first, then the policy
python evaluate.py runs/<run> --render --skip-scripted --objects primitives --episodes 10   # unseen shapes
python evaluate.py runs/<run> --render --skip-scripted --objects sphere,cylinder            # chosen shapes
```

`--objects` takes a set (`cube`, `cubes`, `boxes`, `primitives`) or object names separated by
commas. The list is in `orca_sim/src/orca_sim/grasp_objects.py`.

**Measure** (no window, prints numbers):

```bash
python evaluate.py runs/<run>                    # success per object, trained vs scripted, 100 episodes
python diagnose.py runs/<run>                    # mass x friction grid, adaptation, reaction -> runs/<run>/diagnose/
python min_grip.py runs/<run>                    # minimum grip/motor strength that still holds -> runs/<run>/diagnose/
python diagnose.py --scripted configs/residual_cube_grip.yaml   # same, for the scripted grasp
```

**Record a video** (saved in `grasp_rl/videos/`):

```bash
MUJOCO_GL=egl python evaluate.py runs/<run> --video        # Linux
python evaluate.py runs/<run> --video                      # Windows
```

**Train:**

```bash
python train.py configs/residual_cube_grip.yaml --steps 20000 --n-envs 2 --tag smoketest   # 1-minute check that training runs
python train.py configs/residual_cube_grip.yaml            # full run (4M steps, about 40 min on a fast laptop)
python train.py configs/residual_cube_grip.yaml --tag myidea   # adds "_myidea" to the run folder name
tensorboard --logdir runs                                  # second terminal -> http://localhost:6006
```

Press Ctrl+C to stop training early; the model so far is still saved. To try a change,
copy a config in `configs/`, edit it, and train with the copy. Every run keeps a copy of its
config, so results stay traceable.

## Windows notes

- Commands in `grasp_rl/README.md` written as `MUJOCO_GL=egl python ...` are Linux-only.
  On Windows, leave out `MUJOCO_GL=egl` and run the `python ...` part.
- Training starts its parallel simulators more slowly than on Linux, and runs somewhat
  fewer steps per second. Check the speed in the first minute of `train.py`.
- If something doesn't work natively, WSL2 (Ubuntu inside Windows) runs everything exactly
  as on Linux, including the viewer. Follow the Linux setup inside WSL2.

## The `orca_sim` submodule

`orca_sim/` is our fork of [orcahand/orca_sim](https://github.com/orcahand/orca_sim),
branch `grasp`, which adds the grasp environment. This repo stores a pointer to one exact
commit of it, so everybody runs the same environment.

> **Currently local only (2026-12-06).** This repo points to `orca_sim` commit **`eee91be`**
> (branch `precision-grasp`: the locked-wrist and pad-mesh scene variants, and the
> `mj_setConst` fix). That commit is **not pushed** to the fork yet, so on another machine
> `git submodule update` fails (the commit cannot be fetched) until it is. It will be pushed after
> Michalis has checked with Thanasis. Until then, the precision-grasp work (`DECISIONS.md`,
> `RESULTS.md` R6 onward) can only be reproduced on Michalis's machine.

**Getting updates:**

```bash
git pull
git submodule update --init      # moves orca_sim/ to the commit this repo points to
```

**Changing the environment** (rewards, objects, scenes): `orca_sim` is its own git repo, so
commit there first, then record the new pointer here.

```bash
cd orca_sim
git switch grasp                 # after "submodule update" you are on a detached commit
# ... edit, run pytest ...
git commit -am "describe the change"
git push                         # to ThanasisGeo/orca_sim

cd ..
git add orca_sim                 # ORCA now points to your new commit
git commit -m "Update orca_sim: describe the change"
git push
```

If you only push the ORCA repo and forget to push inside `orca_sim/`, others get a pointer
to a commit that doesn't exist on GitHub, and `submodule update` fails.

Changes to the scripted grasp (`orca_sim/src/orca_sim/grasp_policies.py`) change the base
that every trained policy builds on. Old runs then no longer behave the same. Discuss first,
and keep `pytest` passing: it checks that the scripted grasp still holds the reference cube.

## Shared runs

`grasp_rl/runs/` contains milestone runs: the trained model, its observation normalization
(`vecnormalize.pkl`), the exact config, TensorBoard logs, and the `diagnose/` plots.
Training checkpoints are not stored (git-ignored). Results of each milestone are summarized
in the reference table in `grasp_rl/README.md`.

Currently shared: `residual_cube_gripPenalty_20261116-115513` (Stage 1b: weaker motors,
grip penalty).

**Only commit runs worth sharing.** Each one is about 5 MB, and anything committed stays in
the git history forever, even if it's deleted later. Your other runs stay on your machine,
untracked.

- **Add only those runs:** `git add grasp_rl/runs/<run>`. Everything else stays untracked.
- **Avoid `git add -A` or `git add .` in `grasp_rl/`**, or you'll pick up every run.
- **Before committing, check what's staged** with `git status`.
- **Record each shared run** with a row in the reference table in `grasp_rl/README.md`:
  what changed, and the results from `diagnose.py`.

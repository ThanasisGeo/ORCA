"""Shared pieces: config loading, env construction, the residual wrapper, callbacks."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
import yaml
from gymnasium import spaces
from stable_baselines3.common.callbacks import BaseCallback

from orca_sim import OrcaHandGrasp, ScriptedGraspPolicy

RANGE_KEYS = ("object_mass", "object_friction")  # YAML [lo, hi] -> (lo, hi) range


# ---------------------------------------------------------------- config
def load_config(path: str | Path) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def env_kwargs_from(cfg: dict[str, Any]) -> dict[str, Any]:
    kwargs = dict(cfg["env"])
    for key in RANGE_KEYS:
        if isinstance(kwargs.get(key), list):
            kwargs[key] = tuple(kwargs[key])
    return kwargs


# ---------------------------------------------------------------- residual action wrapper
class ResidualActionWrapper(gym.Wrapper):
    """The policy outputs a correction in [-1, 1] per joint; the hand gets

        joint_target = scripted_grasp(t) + scale * correction

    With correction = 0 this is exactly the scripted grasp, so training starts from a
    policy that already works and only has to learn improvements. `scale` (rad) limits
    how far the policy can deviate from the script.
    """

    def __init__(self, env: OrcaHandGrasp, scale: float = 0.3, close_steps: int = 80) -> None:
        super().__init__(env)
        self.scale = scale
        self.scripted = ScriptedGraspPolicy(close_steps=close_steps)
        n = env.action_space.shape[0]
        self.action_space = spaces.Box(-1.0, 1.0, shape=(n,), dtype=np.float32)
        self._t = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.scripted.reset(self.env)
        self._t = 0
        return obs, info

    def step(self, action):
        correction = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        target = self.scripted.action(self._t) + self.scale * correction
        self._t += 1
        return self.env.step(target)  # the env clips to the joint limits

    def set_hold_tolerance(self, tolerance: float) -> None:
        """Change the hold/success tolerance (m) during training, e.g. from a curriculum.
        Only the hold reward and the success flag use it; the physics do not."""
        self.env.unwrapped.hold_tolerance = float(tolerance)


def make_env(cfg: dict[str, Any], render_mode: str | None = None) -> gym.Env:
    env = OrcaHandGrasp(render_mode=render_mode, **env_kwargs_from(cfg))
    # MuJoCo keeps the decoded hand meshes in a global asset cache (~350 MB) after compiling.
    # Each env is built once per process, so the cache is never reused: free it. With 16
    # SubprocVecEnv workers this is ~5.5 GB of RAM. Physics are unaffected.
    mujoco.mj_clearCache(mujoco.mj_getCache())
    res = cfg.get("residual")
    if res:
        env = ResidualActionWrapper(env, scale=res["scale"], close_steps=res.get("close_steps", 80))
    else:
        raise NotImplementedError("only the residual setup is implemented so far")
    n_stack = int(cfg.get("frame_stack", 1))
    if n_stack > 1:
        # The policy sees the last n_stack observations (oldest first) as one flat vector, so it can
        # read rates of change (object acceleration, growing finger load) that reveal mass and
        # friction, which are not in a single observation. At reset the history is filled with
        # copies of the first observation. Done here so train/evaluate/diagnose all get it.
        env = gym.wrappers.FlattenObservation(gym.wrappers.FrameStackObservation(env, n_stack))
    return env


# ---------------------------------------------------------------- callbacks
class RewardTermsLogger(BaseCallback):
    """Logs the per-episode sum of every reward term (weighted or not) to TensorBoard
    under terms/<name>. This is how you see WHAT the agent is optimizing."""

    def _on_training_start(self) -> None:
        self._sums = [defaultdict(float) for _ in range(self.training_env.num_envs)]
        self._finished: dict[str, list[float]] = defaultdict(list)

    def _on_step(self) -> bool:
        for i, (info, done) in enumerate(zip(self.locals["infos"], self.locals["dones"])):
            for k, v in info.get("reward_terms", {}).items():
                self._sums[i][k] += v
            if done:
                for k, v in self._sums[i].items():
                    self._finished[k].append(v)
                self._sums[i] = defaultdict(float)
        return True

    def _on_rollout_end(self) -> None:
        for k, values in self._finished.items():
            if values:
                self.logger.record(f"terms/{k}", float(np.mean(values)))
        self._finished = defaultdict(list)


class SaveVecNormalizeOnBest(BaseCallback):
    """Pass as EvalCallback(callback_on_new_best=...). Each time a new best_model.zip is
    saved, saves the observation-normalization statistics of that same moment next to it.

    Without this, best_model.zip (saved e.g. at 3.7M steps) was always loaded with
    vecnormalize.pkl from the END of training (e.g. 4.0M): the policy then sees inputs
    scaled differently from what it was trained on."""

    def __init__(self, path: Path | str) -> None:
        super().__init__()
        self.path = Path(path)

    def _on_step(self) -> bool:
        vec_normalize = self.model.get_vec_normalize_env()
        if vec_normalize is not None:
            vec_normalize.save(str(self.path))
        return True


def vecnormalize_path(run_dir: Path, which: str) -> Path:
    """The normalization file that belongs to `which` ("best_model" or "final_model")."""
    best = run_dir / "vecnormalize_best.pkl"
    if which == "best_model":
        if best.exists():
            return best
        print("  note: no vecnormalize_best.pkl in this run (trained before it existed): using\n"
              "  vecnormalize.pkl from the end of training, so best_model results may be too low.")
    return run_dir / "vecnormalize.pkl"


class RewardCurriculum(BaseCallback):
    """Change reward weights and/or the hold tolerance in stages, once the training success
    rate is high enough.

    Config example:
        curriculum:
          - {min_success: 0.8, weights: {grip_force: -0.02}}
          - {min_success: 0.8, weights: {grip_force: -0.05, table_contact: -0.1}}
          - {min_success: 0.7, hold_tolerance: 0.02}      # stricter success: moved < 2 cm
    Each stage waits until the success rate (last 100 training episodes, judged with the
    tolerance in force at the time) reaches min_success, then applies its `weights`
    (env.set_reward_weights) and/or `hold_tolerance` (env.set_hold_tolerance) to every
    training env and to the eval env.

    Each stage changes what the reward means, so mean returns from different stages are not
    comparable. If `eval_callback` is given, its best_mean_reward is reset at every stage, so
    best_model.zip is the best policy since the last stage change, not one from an easier stage.
    """

    def __init__(self, stages: list[dict[str, Any]], eval_env=None, eval_callback=None,
                 hold_tolerance: float | None = None) -> None:
        super().__init__()
        self.stages = stages
        self.eval_env = eval_env
        self.eval_callback = eval_callback
        self.hold_tolerance = hold_tolerance  # the starting value, only for logging
        self.stage = 0

    def _on_step(self) -> bool:
        return True

    def _apply(self, method: str, value) -> None:
        self.training_env.env_method(method, value)
        if self.eval_env is not None:
            self.eval_env.env_method(method, value)

    def _on_rollout_end(self) -> None:
        self.logger.record("curriculum/stage", self.stage)
        if self.hold_tolerance is not None:
            self.logger.record("curriculum/hold_tolerance", self.hold_tolerance)
        buf = self.model.ep_success_buffer
        if self.stage >= len(self.stages) or len(buf) < 50:
            return
        stage = self.stages[self.stage]
        if np.mean(buf) >= stage["min_success"]:
            if "weights" in stage:
                self._apply("set_reward_weights", stage["weights"])
            if "hold_tolerance" in stage:
                self._apply("set_hold_tolerance", stage["hold_tolerance"])
                self.hold_tolerance = float(stage["hold_tolerance"])
            if self.eval_callback is not None:
                self.eval_callback.best_mean_reward = -np.inf
            self.stage += 1
            self.model.ep_success_buffer.clear()  # judge the next stage on fresh episodes
            changes = {k: v for k, v in stage.items() if k != "min_success"}
            print(f"[curriculum] step {self.num_timesteps:,}: stage {self.stage} -> {changes}", flush=True)

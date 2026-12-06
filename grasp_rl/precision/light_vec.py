"""LightSubprocVecEnv: SB3's SubprocVecEnv with a worker that imports no torch/SB3 (light_worker.py).

Only the process start differs; every other method (step, reset, set_attr, ...) is SB3's own, and the worker loop is
a copy of SB3's, so behaviour is the same. Used by train_a.py --light-workers (D2 memory work, 2026-12-06).
"""

from __future__ import annotations

import multiprocessing as mp
from collections.abc import Callable

import gymnasium as gym
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.vec_env.base_vec_env import VecEnv

from light_worker import CloudpickleWrapper, worker


class LightSubprocVecEnv(SubprocVecEnv):
    def __init__(self, env_fns: list[Callable[[], gym.Env]], start_method: str | None = None):
        self.waiting = False
        self.closed = False
        n_envs = len(env_fns)
        if start_method is None:
            start_method = "forkserver" if "forkserver" in mp.get_all_start_methods() else "spawn"
        ctx = mp.get_context(start_method)
        self.remotes, self.work_remotes = zip(*[ctx.Pipe() for _ in range(n_envs)], strict=True)
        self.processes = []
        for work_remote, remote, env_fn in zip(self.work_remotes, self.remotes, env_fns, strict=True):
            process = ctx.Process(target=worker, args=(work_remote, remote, CloudpickleWrapper(env_fn)), daemon=True)
            process.start()
            self.processes.append(process)
            work_remote.close()
        self.remotes[0].send(("get_spaces", None))
        observation_space, action_space = self.remotes[0].recv()
        VecEnv.__init__(self, len(env_fns), observation_space, action_space)

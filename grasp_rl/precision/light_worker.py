"""Subprocess worker for LightSubprocVecEnv (light_vec.py). Imports no torch and no stable_baselines3, so a training
worker holds only the env (D2 memory work, 2026-12-06).

The worker loop is a copy of stable_baselines3.common.vec_env.subproc_vec_env._worker (SB3 2.x): same commands, same
auto-reset and info keys. SB3's version imports stable_baselines3 in the child (its CloudpickleWrapper and
is_wrapped live there), which pulls in torch.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import time
from typing import Any

import cloudpickle


class CloudpickleWrapper:
    """Same as SB3's CloudpickleWrapper, defined here so that unpickling it in the child does not import SB3."""

    def __init__(self, var: Any):
        self.var = var

    def __getstate__(self) -> Any:
        return cloudpickle.dumps(self.var)

    def __setstate__(self, var: Any) -> None:
        self.var = cloudpickle.loads(var)


def _is_wrapped(env, wrapper_class) -> bool:
    e = env
    while hasattr(e, "env"):
        if isinstance(e, wrapper_class):
            return True
        e = e.env
    return isinstance(e, wrapper_class)


def worker(remote: mp.connection.Connection, parent_remote: mp.connection.Connection,
           env_fn_wrapper: CloudpickleWrapper) -> None:
    parent_remote.close()
    env = env_fn_wrapper.var()          # gymnasium env (SB3's _patch_env is a no-op for these)
    reset_info: dict[str, Any] | None = {}
    prof = os.environ.get("ORCA_PROFILE") == "1"    # profiling only: adds info["_prof"] = (busy s, idle s)
    t_idle0 = time.perf_counter()
    while True:
        try:
            cmd, data = remote.recv()
            if cmd == "step":
                t0 = time.perf_counter()
                observation, reward, terminated, truncated, info = env.step(data)
                done = terminated or truncated
                info["TimeLimit.truncated"] = truncated and not terminated
                if done:
                    info["terminal_observation"] = observation
                    observation, reset_info = env.reset()
                if prof:
                    t1 = time.perf_counter()
                    info["_prof"] = (t1 - t0, t0 - t_idle0)
                    t_idle0 = t1
                remote.send((observation, reward, done, info, reset_info))
            elif cmd == "reset":
                maybe_options = {"options": data[1]} if data[1] else {}
                observation, reset_info = env.reset(seed=data[0], **maybe_options)
                remote.send((observation, reset_info))
            elif cmd == "render":
                remote.send(env.render())
            elif cmd == "close":
                env.close()
                remote.close()
                break
            elif cmd == "get_spaces":
                remote.send((env.observation_space, env.action_space))
            elif cmd == "env_method":
                method = env.get_wrapper_attr(data[0])
                remote.send(method(*data[1], **data[2]))
            elif cmd == "get_attr":
                remote.send(env.get_wrapper_attr(data))
            elif cmd == "has_attr":
                try:
                    env.get_wrapper_attr(data)
                    remote.send(True)
                except AttributeError:
                    remote.send(False)
            elif cmd == "set_attr":
                remote.send(setattr(env, data[0], data[1]))
            elif cmd == "is_wrapped":
                remote.send(_is_wrapped(env, data))
            else:
                raise NotImplementedError(f"`{cmd}` is not implemented in the worker")
        except EOFError:
            break
        except KeyboardInterrupt:
            break

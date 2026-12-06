"""Per-worker memory probe for Stage A training workers (D2 memory work, 2026-12-06).

    python precision/memprobe.py --method forkserver|fork|spawn [--n 3] [--steps 4000] [--light] [--mjb]

Starts N SubprocVecEnv workers exactly as train_a.py does (Stage A env, A2, script V2), steps them with zero
actions, and reports per worker: PSS (proportional share, what D2 limits), RSS, peak RSS (VmHWM: the start-up
spike) and whether libtorch is mapped. Also the total PSS of all workers. Then, with --steps, the same after
stepping (to see growth). No training.
  --light  workers run light_vec.LightSubprocVecEnv's worker (no SB3/torch import in the child)
  --mjb    the env loads the compiled Stage A scene from the .mjb cache (stage_a.MJB_CACHE)
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def proc_mem(pid):
    st = open(f"/proc/{pid}/status").read()
    g = lambda k: int([l for l in st.splitlines() if l.startswith(k)][0].split()[1]) / 1024
    pss = int([l for l in open(f"/proc/{pid}/smaps_rollup") if l.startswith("Pss:")][0].split()[1]) / 1024
    torch = any("libtorch" in l for l in open(f"/proc/{pid}/maps"))
    return dict(pss=pss, rss=g("VmRSS:"), hwm=g("VmHWM:"), torch=torch)


def children(pid):
    """All descendants (forkserver workers are children of the forkserver process)."""
    out, todo = [], [pid]
    while todo:
        q = todo.pop()
        try:
            for t in os.listdir(f"/proc/{q}/task"):
                kids = [int(c) for c in open(f"/proc/{q}/task/{t}/children").read().split()]
                out += kids
                todo += kids
        except FileNotFoundError:
            pass
    return out


def make(mjb, delay):
    def _f():
        import time as _t
        _t.sleep(delay)
        import sys as _s
        _s.path.insert(0, "/home/michalis/Documents/ece_ntua/9th/mechatronics/ORCA/grasp_rl/precision")
        from stage_a import StageAEnv
        return StageAEnv(split="train", stage="A2", script={"backoff": 0.15}, use_mjb=mjb) if mjb else \
            StageAEnv(split="train", stage="A2", script={"backoff": 0.15})
    return _f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="forkserver")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--light", action="store_true")
    ap.add_argument("--mjb", action="store_true")
    ap.add_argument("--delay", type=float, default=6.0)
    a = ap.parse_args()
    if a.light:
        from light_vec import LightSubprocVecEnv as V
    else:
        from stable_baselines3.common.vec_env import SubprocVecEnv as V
    t0 = time.time()
    venv = V([make(a.mjb, a.delay * i) for i in range(a.n)], start_method=a.method)
    venv.reset()
    t_build = time.time() - t0
    me = os.getpid()

    def snap(tag):
        kids = [c for c in children(me)]
        rows = {}
        for c in kids:
            try:
                rows[c] = proc_mem(c)
            except FileNotFoundError:
                pass
        # workers: children whose memory is large (the forkserver process itself is small)
        W = {k: v for k, v in rows.items() if v["rss"] > 150}
        tot = sum(v["pss"] for v in rows.values())
        print(f"[{tag}] main PSS {proc_mem(me)['pss']:.0f} MB; children {len(rows)}, workers {len(W)}; "
              f"total children PSS {tot:.0f} MB", flush=True)
        for k, v in W.items():
            print(f"   worker {k}: PSS {v['pss']:6.0f} MB  RSS {v['rss']:6.0f}  peak RSS {v['hwm']:6.0f}  torch {v['torch']}",
                  flush=True)
        return W, tot

    W0, tot0 = snap(f"built in {t_build:.0f} s")
    t1 = time.time()
    for _ in range(a.steps // a.n):
        venv.step_async(np.zeros((a.n, 16), dtype=np.float32))
        venv.step_wait()
    sps = (a.steps // a.n) * a.n / (time.time() - t1)
    W1, tot1 = snap(f"after {a.steps} env steps ({sps:.0f} env steps/s, zero actions)")
    res = dict(method=a.method, light=a.light, mjb=a.mjb, n=a.n,
               pss_mean=float(np.mean([v["pss"] for v in W1.values()])),
               pss_max=float(np.max([v["pss"] for v in W1.values()])),
               hwm_max=float(np.max([v["hwm"] for v in W1.values()])),
               rss_mean=float(np.mean([v["rss"] for v in W1.values()])),
               children_pss_total=tot1, torch=any(v["torch"] for v in W1.values()), build_s=t_build, env_sps=sps)
    print("RESULT " + json.dumps(res), flush=True)
    venv.close()


if __name__ == "__main__":
    main()

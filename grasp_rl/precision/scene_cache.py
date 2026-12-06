"""Compiled-scene cache for the Stage A/B env (D2 memory work, 2026-12-06).

Building OrcaHandGrasp(side="left", wrist="locked", tip_collision="pad") compiles the grasp scene from XML three
times (the base class's full scene, build_model's index model, the variant) and leaves about 0.9 GB resident per
process (1.15 GB steady, 1.9 GB peak, measured). Loading the same compiled variant from a .mjb file costs about
0.26 GB (0.45 GB peak).

    path = ensure_mjb()          # in the parent, before starting workers: compiles once if missing
    with cached_model(path):     # in each worker: OrcaHandGrasp(...) gets the .mjb model, no XML compile
        env = OrcaHandGrasp(side="left", wrist="locked", tip_collision="pad", ...)

The .mjb file is keyed by MuJoCo version, the orca_sim commit and the size/mtime of every file in the scene folder,
so a changed scene or MuJoCo makes a new file. orca_sim itself is not modified: during construction the names
`orca_sim.envs.mujoco` and `orca_sim.grasp_envs.build_model` are pointed at the cached model and restored after.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import subprocess
from pathlib import Path

import mujoco

CACHE_DIR = Path(__file__).resolve().parent / "cache"
SIDE, WRIST, TIP = "left", "locked", "pad"


def _key() -> str:
    from orca_sim.envs import resolve_scene_path

    scene = resolve_scene_path(f"scene_{SIDE}_grasp.xml")
    h = hashlib.sha256()
    h.update(mujoco.__version__.encode())
    h.update(f"{SIDE}/{WRIST}/{TIP}".encode())
    root = Path(__import__("orca_sim").__file__).resolve().parents[2]
    try:
        h.update(subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.encode())
    except OSError:
        pass
    for p in sorted(scene.parent.rglob("*")):
        if p.is_file():
            st = p.stat()
            h.update(f"{p.relative_to(scene.parent)}:{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest()[:16]


def ensure_mjb() -> Path:
    """Path of the compiled Stage A scene variant; compiles and saves it once if missing."""
    from orca_sim.envs import resolve_scene_path
    from orca_sim.scene_variants import build_model

    path = CACHE_DIR / f"grasp_{SIDE}_{WRIST}_{TIP}_{_key()}.mjb"
    if not path.exists():
        CACHE_DIR.mkdir(exist_ok=True)
        m = build_model(resolve_scene_path(f"scene_{SIDE}_grasp.xml"), SIDE, wrist=WRIST, tip_collision=TIP)
        tmp = path.with_suffix(f".tmp{os.getpid()}")
        mujoco.mj_saveModel(m, str(tmp))
        os.replace(tmp, path)
    return path


class _MujocoProxy:
    """Stands in for the `mujoco` module inside orca_sim.envs while the cached model is in use."""

    def __init__(self, model):
        self._model = model

        class _M:
            @staticmethod
            def from_xml_path(*_a, **_k):
                return model
        self.MjModel = _M

    def __getattr__(self, name):
        return getattr(mujoco, name)


@contextlib.contextmanager
def cached_model(path: str | Path):
    import orca_sim.envs as E
    import orca_sim.grasp_envs as G

    model = mujoco.MjModel.from_binary_path(str(path))
    old_mj, old_build = E.mujoco, G.build_model
    E.mujoco = _MujocoProxy(model)
    G.build_model = lambda *_a, **_k: model
    try:
        yield model
    finally:
        E.mujoco, G.build_model = old_mj, old_build

"""Compiled-scene cache for the Stage A/B env (D2 amendment, DECIDED 2026-12-06, Michalis).

Building OrcaHandGrasp(side="left", wrist="locked", tip_collision="pad") from XML compiles the scene three times and
leaves about 0.9 GB resident per process; loading the compiled variant from a .mjb file costs about 0.26 GB (R14).

    path = ensure_mjb()          # in the parent, before starting workers: rebuilds automatically if any input changed
    with cached_model(path):     # in each worker: OrcaHandGrasp(...) gets the .mjb model, no XML compile
        env = OrcaHandGrasp(side="left", wrist="locked", tip_collision="pad", ...)

Cache safety (D2 amendment, condition a):
- The key is a SHA-256 over the CONTENT of everything the model is built from: the scene XML and every file it
  includes (recursively), every mesh / texture / height field / skin file the spec references, the pad-mesh files
  scene_variants adds, the source of scene_variants.py, the variant arguments (side, wrist, tip_collision, and any
  extra variant fields passed in `variant`) and the MuJoCo version. No timestamps. Any change gives a new key, so a
  new file is built automatically.
- On every rebuild the saved file is loaded back and compared field by field (every array and option field)
  against a SECOND, fresh XML compile; if anything differs the file is deleted and ensure_mjb raises (the run does
  not start).
- key_of(path) gives the key; train_a.py writes path and key into each run's config.json.
orca_sim is not modified: during construction `orca_sim.envs.mujoco` and `orca_sim.grasp_envs.build_model` are
pointed at the cached model and restored after.
"""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
import os
import re
from pathlib import Path

import mujoco
import numpy as np

CACHE_DIR = Path(__file__).resolve().parent / "cache"
DEFAULT_VARIANT = dict(side="left", wrist="locked", tip_collision="pad")


def _includes(xml: Path, root_dir: Path, seen: set[Path]) -> None:
    """Add xml and every file it includes (recursively) to `seen`."""
    xml = xml.resolve()
    if xml in seen:
        return
    seen.add(xml)
    for f in re.findall(r'<include\s+file\s*=\s*"([^"]+)"', xml.read_text()):
        cands = [(xml.parent / f), (root_dir / f)]
        hit = next((c for c in cands if c.exists()), None)
        if hit is None:
            raise FileNotFoundError(f"include {f!r} in {xml} not found (tried {cands})")
        _includes(hit, root_dir, seen)


def _asset_files(scene: Path) -> set[Path]:
    """Files referenced by the parsed spec (meshes, textures, hfields, skins), resolved like MuJoCo does."""
    spec = mujoco.MjSpec.from_file(str(scene))
    base = scene.parent
    out = set()

    def res(sub, f):
        if not f:
            return
        p = Path(f)
        if not p.is_absolute():
            p = base / (sub or "") / f
        if not p.exists():
            raise FileNotFoundError(f"asset {f!r} not found at {p}")
        out.add(p.resolve())

    for m in spec.meshes:
        res(spec.meshdir, m.file)
    for t in spec.textures:
        res(spec.texturedir, t.file)
        for c in getattr(t, "cubefiles", []) or []:
            res(spec.texturedir, c)
    for h in spec.hfields:
        res(spec.meshdir, h.file)
    for s in spec.skins:
        res(spec.meshdir, s.file)
    return out


def _pad_files(scene: Path, side: str, tip_collision: str) -> set[Path]:
    from orca_sim import scene_variants as SV

    if tip_collision != "pad":
        return set()
    mdir = scene.resolve().parents[2] / "models" / "v2" / "assets" / "mjcf" / side     # as in scene_variants.py
    files = {(mdir / f).resolve() for f in SV.PAD_MESH.values()}
    missing = [f for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError(f"pad meshes not found: {missing}")
    return files


def cache_key(variant: dict | None = None) -> tuple[str, dict]:
    """(key, manifest): the key and what it covers (file count, bytes, variant, MuJoCo version)."""
    from orca_sim import scene_variants as SV
    from orca_sim.envs import resolve_scene_path

    v = dict(DEFAULT_VARIANT, **(variant or {}))
    scene = resolve_scene_path(f"scene_{v['side']}_grasp.xml")
    xmls: set[Path] = set()
    _includes(scene, scene.parent, xmls)
    files = sorted(xmls | _asset_files(scene) | _pad_files(scene, v["side"], v["tip_collision"]))
    h = hashlib.sha256()
    h.update(f"mujoco={mujoco.__version__}\n".encode())
    h.update(("variant=" + json.dumps(v, sort_keys=True) + "\n").encode())
    h.update(hashlib.sha256(inspect.getsource(SV).encode()).digest())
    nbytes = 0
    for f in files:
        data = f.read_bytes()
        nbytes += len(data)
        h.update(str(f.relative_to(scene.parents[2])).encode() if f.is_relative_to(scene.parents[2]) else str(f).encode())
        h.update(hashlib.sha256(data).digest())
    key = h.hexdigest()[:20]
    return key, dict(key=key, files=len(files), xml_files=len(xmls), bytes=nbytes, variant=v, mujoco=mujoco.__version__)


def _build(variant: dict):
    from orca_sim.envs import resolve_scene_path
    from orca_sim.scene_variants import build_model

    return build_model(resolve_scene_path(f"scene_{variant['side']}_grasp.xml"), variant["side"],
                       wrist=variant["wrist"], tip_collision=variant["tip_collision"])


def compare_models(a, b) -> tuple[int, list[str]]:
    """Field-by-field comparison: every numpy array attribute of MjModel and every option field."""
    diffs, n = [], 0
    for name in dir(a):
        if name.startswith("_"):
            continue
        try:
            va, vb = getattr(a, name), getattr(b, name)
        except Exception:
            continue
        if isinstance(va, np.ndarray):
            n += 1
            if va.shape != vb.shape or not np.array_equal(va, vb, equal_nan=True):
                diffs.append(name)
    for name in dir(a.opt):
        if not name.startswith("_"):
            va, vb = getattr(a.opt, name), getattr(b.opt, name)
            if isinstance(va, (int, float, np.ndarray)):
                n += 1
                if not np.array_equal(np.asarray(va), np.asarray(vb)):
                    diffs.append("opt." + name)
    return n, diffs


def ensure_mjb(variant: dict | None = None, verbose: bool = True) -> Path:
    """Path of the compiled scene variant for the current inputs; rebuilds (and verifies) if missing."""
    v = dict(DEFAULT_VARIANT, **(variant or {}))
    key, man = cache_key(v)
    path = CACHE_DIR / f"grasp_{v['side']}_{v['wrist']}_{v['tip_collision']}_{key}.mjb"
    if path.exists():
        return path
    CACHE_DIR.mkdir(exist_ok=True)
    m = _build(v)
    tmp = path.with_suffix(f".tmp{os.getpid()}")
    mujoco.mj_saveModel(m, str(tmp))
    del m
    loaded = mujoco.MjModel.from_binary_path(str(tmp))
    fresh = _build(v)                                   # a second, independent XML compile
    n, diffs = compare_models(loaded, fresh)
    if diffs:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"scene cache verification FAILED: .mjb differs from a fresh XML compile in {diffs}")
    os.replace(tmp, path)
    (path.with_suffix(".json")).write_text(json.dumps(dict(man, verified_fields=n, verified="identical"), indent=1))
    if verbose:
        print(f"scene cache rebuilt: {path.name} ({man['files']} input files, {man['bytes'] / 1e6:.0f} MB; "
              f"{n} fields verified identical against a fresh XML compile)", flush=True)
    return path


def key_of(path: str | Path) -> str:
    return Path(path).stem.rsplit("_", 1)[-1]


class _MujocoProxy:
    """Stands in for the `mujoco` module inside orca_sim.envs while the cached model is in use."""

    def __init__(self, model):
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

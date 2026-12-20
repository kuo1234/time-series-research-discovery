"""Raw score reconstruction and the per-series persistence boundary."""

import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[11]
sys.path[:0] = [str(HERE), str(HERE.parents[3]), str(HERE.parents[1])]
from cohort import sha, digest

PLAN_SHA = "a30eaf6e07e5f5d626b5099444f13e5b93557fc7"
NAMES = tuple(("A A00 A01 A10 A11 B B00 B01 B10 B11 C D D000 D001 D010 D011 "
               "D100 D101 D110 D111 v3_P align_MS within000 within111 "
               "local_P overview_P rot1 rot2 rot3").split())


def dump(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def atomic(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def manifest_hash(d):
    # Freeze the ordered roster separately from run status transitions.
    return sha(d.drop(columns="status").to_csv(index=False, lineterminator="\n").encode())


def read_manifest(path):
    import pandas as pd
    d = pd.read_csv(path, dtype={"key": str, "pair": str, "group": str})
    if d.seed.isna().all():
        d["seed"] = None
    return d


def code_hashes():
    paths = set(HERE.glob("*.py"))
    for module in tuple(sys.modules.values()):
        name = getattr(module, "__file__", None)
        if name:
            path = Path(name).absolute()
            if path.is_relative_to(ROOT) and path.is_file():
                paths.add(path)
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(paths)}


def verify_code(spec):
    for rel, expected in spec["code"].items():
        path = (ROOT / rel).resolve()
        if not path.is_relative_to(ROOT) or digest(path) != expected:
            raise ValueError("Implementation changed: " + rel)


def _finite_overview(sg, torch):
    # v1.2 (Owner-approved, before any R seal): near-constant series can give
    # negative cosine distances whose harmonic denominators cancel, so the M or
    # within grid holds +inf. Apply the author's own nan_to_num(nan/±inf -> 0)
    # rule, already used by sg.fuse and the D path, before the overview index
    # readouts (D000-D111, within000/111). Identity on finite grids, so every
    # finite case, including all of S1-S3, Q and SMOKE, is byte-for-byte unchanged.
    if getattr(sg.overview, "ad_v12_finite", False):
        return
    original = sg.overview

    def overview(g, code):
        return original(torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0), code)

    overview.ad_v12_finite = True
    sg.overview = overview


def project(tokens, windows, T, eu, v3):
    # Lazy imports keep receipt checks independent of torch and the old evaluator.
    import signals as sg
    import torch

    _finite_overview(sg, torch)
    if isinstance(tokens, Path):
        if digest(tokens) != tokens.with_suffix(".sha256").read_text().strip():
            raise ValueError("Token file hash mismatch")
        tokens = np.load(tokens, mmap_mode="c", allow_pickle=False)
    raw = torch.from_numpy(tokens)
    assert raw.shape == (windows, 225, 896) and raw.dtype == torch.float32
    p, m, large, within = sg.distances(raw, v3)
    out = sg.vectors(p, m, large, within, T, eu)
    if not v3:
        base = sg.fuse(large, m, p)
        shifted = sg.fuse(sg.shifted(large), sg.shifted(m), p)
        for x, grid in enumerate((base, shifted)):
            for z in (0, 1):
                g = grid.clone()
                g[:, -1] = 0.0 if z else base[:, -1]
                out[f"A{x}{z}"] = sg.ms.stitch(sg.ms.project(g.view(-1, 15, 15)), T, eu)
        np.testing.assert_array_equal(out["A11"], out["A"])
    return {k: np.ascontiguousarray(v, dtype="<f8") for k, v in out.items()}


def validate(points, T):
    if set(points) != set(NAMES):
        raise ValueError("Unexpected score names")
    for k, a in points.items():
        if (a.shape != (T,) or a.dtype.str != "<f8" or
                not a.flags.c_contiguous or not np.isfinite(a).all()):
            raise ValueError("Invalid score array: " + k)
    for k, alias in (("A", "A11"), ("B", "B11"), ("D", "D111")):
        if not np.array_equal(points[k], points[alias]):
            raise ValueError("Index equivalence failed: " + k)


def receipt(path, meta, points):
    validate(points, meta["T"])
    return dict(key=meta["key"], batch=meta["cohort"], T=meta["T"],
                windows=meta["windows"], input_sha256=meta["input_sha256"],
                npz_sha256=digest(path), scores={k: sha(points[k].tobytes(order="C")) for k in NAMES})


def store(work, meta, points):
    path = Path(work) / "local" / (meta["key"] + ".npz")
    path.parent.mkdir(exist_ok=True)
    if path.with_suffix(".json").exists() or (Path(work) / "seal.json").exists():
        raise FileExistsError("Refusing to replace completed series")
    validate(points, meta["T"])
    tmp = path.with_suffix(".npz.tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **{k: points[k] for k in NAMES})
    tmp.replace(path)
    atomic(path.with_suffix(".json"), dump(receipt(path, meta, points)))


def read(work, meta):
    path = Path(work) / "local" / (meta["key"] + ".npz")
    info = json.loads(path.with_suffix(".json").read_bytes())
    with np.load(path, allow_pickle=False) as f:
        if len(f.files) != len(NAMES) or set(f.files) != set(NAMES):
            raise ValueError("Invalid NPZ members")
        points = {k: f[k] for k in NAMES}
    if info != receipt(path, meta, points):
        raise ValueError("Receipt mismatch: " + meta["key"])
    return points

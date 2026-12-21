"""Raw score reconstruction and the per-series persistence boundary."""

import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[11]
sys.path[:0] = [str(HERE), str(HERE.parents[3]), str(HERE.parents[1])]
from cohort import sha, digest

PLAN_SHA = "75571b782863501b2086c51d63b6a76417d7c054"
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
    d = pd.read_csv(path, dtype={"key": str, "pair": str, "group": str}, keep_default_na=False,
                    na_values={"seed": [""]})
    if d.seed.isna().all():
        d["seed"] = None
    return d


def code_hashes():
    # Same inventory in registration, CUDA workers, CPU replay and export.
    paths = set(HERE.glob("*.py"))
    for prior in ("ad_validation", "tri_validation"):
        paths.update((HERE.parents[1] / prior / "driver").glob("*.py"))
    paths.update(HERE.parents[3] / rel for rel in (
        "cohort.py", "method.py", "review/audit.py", "review/points.py",
        "v3_orig/encode.py", "v3_orig/mp/signals.py", "v3_orig/multiscale.py", "v3_orig/trial.py"))
    paths.update([HERE.parents[4]/"rules.py", HERE.parents[5]/"experiment.py"])
    paths.update(HERE.parents[9]/"stage4/harness"/name for name in ("s4_nuisance.py", "s4_vit4ts.py"))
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


def count_grid(grid, readout, log):
    # Count once per input grid, before the repeated overview index reads.
    count = int((~grid.isfinite()).sum())
    if count:
        log[readout] = count


def project(tokens, windows, T, eu, v3, nonfinite=None):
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
    if v3 and nonfinite is not None:
        count_grid(m, "D", nonfinite)
        count_grid(within, "within", nonfinite)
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


def receipt(path, meta, points, nonfinite=None):
    validate(points, meta["T"])
    if nonfinite is None:
        nonfinite = {}
    if (not isinstance(nonfinite, dict) or set(nonfinite) - {"D", "within"} or
            any(type(n) is not int or not 0 < n <= meta["windows"] * 225 for n in nonfinite.values())):
        raise ValueError("Invalid nonfinite grid counts")
    return dict(key=meta["key"], batch=meta["cohort"], T=meta["T"],
                windows=meta["windows"], input_sha256=meta["input_sha256"],
                nonfinite=nonfinite,
                npz_sha256=digest(path), scores={k: sha(points[k].tobytes(order="C")) for k in NAMES})


def store(work, meta, points, nonfinite=None):
    path = Path(work) / "local" / (meta["key"] + ".npz")
    path.parent.mkdir(exist_ok=True)
    if path.with_suffix(".json").exists() or (Path(work) / "seal.json").exists():
        raise FileExistsError("Refusing to replace completed series")
    validate(points, meta["T"])
    tmp = path.with_suffix(".npz.tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **{k: points[k] for k in NAMES})
    tmp.replace(path)
    atomic(path.with_suffix(".json"), dump(receipt(path, meta, points, nonfinite)))


def read(work, meta, *, with_receipt=False):
    path = Path(work) / "local" / (meta["key"] + ".npz")
    raw = path.with_suffix(".json").read_bytes()
    info = json.loads(raw)
    with np.load(path, allow_pickle=False) as f:
        if len(f.files) != len(NAMES) or set(f.files) != set(NAMES):
            raise ValueError("Invalid NPZ members")
        points = {k: f[k] for k in NAMES}
    expected = receipt(path, meta, points, info.get("nonfinite"))
    if meta["cohort"] in ("S1", "S2", "S3", "Q", "R_P11", "R_EXT6") and "nonfinite" not in info:
        del expected["nonfinite"]
    if raw != dump(expected):
        raise ValueError("Receipt mismatch: " + meta["key"])
    return (points, info) if with_receipt else points

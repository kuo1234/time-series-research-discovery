"""neural-v1 shared definitions: roles, readouts, author counts, hashing and IO.

Nothing in this module reads truth. Label construction lives in nf_truth.py
(run inside the original AD-v1 / tri-v1 trees) and in nf_cohorts.truth().
"""
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri

HERE = Path(__file__).resolve().parent
NF = HERE.parent
PROTOCOL = NF / "protocol.json"
PLAN = json.loads(PROTOCOL.read_bytes())
PLAN_SHA = "316170be4bd7cd02781241558c13ffa87213b18f"
TRI_SHA = "4841f6ead653b90b6573fee5dd7906f076c95838"
AD_SHA = "0d9dfefc7d237371aa87cf4ea12958254e0640fb"
V2_SPEC_SHA = "75571b782863501b2086c51d63b6a76417d7c054"
WEIGHTS_SHA = "8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba"
EVALUATOR_SHA = "1bc86c8475c303c9232e96d3aaa0812ecd3908f3ddec391ec7caf962044626ae"

CHANNELS = ("A", "B", "D000", "local_P", "overview_P")
BLOCKS = ("block03", "block06", "block09", "block12")
ALPHAS = (0.1, 0.01, 0.001)
DIRECTIONS = ("F", "Bi")
SEEDS = tuple(PLAN["fit"]["model_seeds"])
PRIMARY_SEED = SEEDS[0]

ROLES = {
    "TRAIN": ("S1", "S2", "S3", "S4", "Q", "CLOSE"),
    "VAL": ("S5", "Q2"),
    "CAL": ("S6",),
}
LEGACY_SOURCE = {b: "ad" for b in ("S1", "S2", "S3", "Q")}
LEGACY_SOURCE.update({b: "tri" for b in ("S4", "S5", "S6", "CLOSE", "Q2")})
LEGACY = tuple(LEGACY_SOURCE)
TEST = ("S10", "S11", "S12", "CLOSE3", "Q4")
SMOKE = "SMOKE_NF"
EXCLUDED = tuple(PLAN["roles"]["excluded"])

# Training-free references. The frozen tri-v2 FULL arms (V2, V2_PICK, V2_QUIET95) live in nf_v2.
FREE = ("N0", "A3P", "N1", "Y", "N1_pre")
CORE_MODELS = ("N2", "N3", "N4", "N5", "N6")
N7_MODELS = ("N7", "N7_copy", "N7_mean")
SINGLE_SEED = ("N6_nohard", "N6_drop_A", "N6_drop_B", "N6_drop_D000",
               "N6_drop_local_P", "N6_drop_overview_P")
N7_SINGLE = ("N7_drop03", "N7_drop06", "N7_drop09")
DERIVED = ("N4_static",)


def runs_for(models, seeds=SEEDS):
    out = []
    for m in models:
        for s in (seeds if m in CORE_MODELS + N7_MODELS + DERIVED else (PRIMARY_SEED,)):
            out.append((m, s))
    return out


# --------------------------------------------------------------------- hashing
def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dump(obj) -> bytes:
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def atomic(path, data: bytes):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def array_sha(a) -> str:
    return sha(np.ascontiguousarray(a).tobytes(order="C"))


def write_csv(df, path):
    """Lossless float round trip; gzip if the name ends in .gz (mtime fixed)."""
    path = Path(path)
    buf = io.StringIO()
    df.to_csv(buf, index=False, float_format="%.17g", lineterminator="\n")
    raw = buf.getvalue().encode()
    if path.suffix == ".gz":
        out = io.BytesIO()
        with gzip.GzipFile(fileobj=out, mode="wb", mtime=0, filename="") as g:
            g.write(raw)
        raw = out.getvalue()
    atomic(path, raw)


def read_csv(path, **kw):
    return pd.read_csv(path, keep_default_na=False, na_values=[""], **kw)


# --------------------------------------------------------------------- readout
def Z(x):
    x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite score")
    if x.min() == x.max():
        return np.zeros_like(x)
    return (x - x.mean()) / x.std()


def F(x):
    return pd.Series(x, dtype=float).ewm(span=max(1, len(x) // 100), adjust=True).mean().to_numpy()


def Bi(x):
    return (F(x) + F(x[::-1])[::-1]) / 2


def smooth(x, direction):
    return F(x) if direction == "F" else Bi(x)


def q(x, alpha):
    return float(x.mean() + ndtri(1 - alpha) * x.std())


def runs(mask):
    e = np.flatnonzero(np.diff(np.r_[0, np.asarray(mask, dtype=np.int8), 0])).tolist()
    return list(zip(e[::2], e[1::2], strict=True))


def peak(x, a, b):
    return a + int(np.asarray(x[a:b]).argmax())


def U(ch):
    return Z(ch["local_P"]) + Z(ch["overview_P"]) + Z(ch["D000"])


def learned_input(ch, drop=None):
    """[T,5] float32: per-channel full-length Z, clipped to [-8,8]."""
    cols, const = [], []
    for k in CHANNELS:
        x = np.asarray(ch[k], dtype="<f8")
        if x.min() == x.max():
            const.append(k)
        z = Z(x)
        if drop == k:
            z = np.zeros_like(z)
        cols.append(np.clip(z, -8, 8))
    return np.stack(cols, 1).astype(np.float32), const


def free_scores(ch, direction):
    """Detector curves H and locator for the training-free arms (float64)."""
    A, B, D = (np.asarray(ch[k], dtype="<f8") for k in ("A", "B", "D000"))
    u = U(ch)
    sA = smooth(A, direction)
    out = {
        "N0": (sA, A),
        "A3P": (sA, u),
        "N1": (Z(sA) + Z(smooth(B, direction)), u),
        "Y": (Z(sA) + Z(smooth(D, direction)), u),
        "N1_pre": (smooth(Z(A) + Z(B), direction), u),
    }
    return out


def alarms_from(H, loc, alphas=ALPHAS):
    """Return {alpha: (threshold, [(a,b,peak), ...])}."""
    out = {}
    for alpha in alphas:
        thr = q(H, alpha)
        segs = [(a, b, peak(loc, a, b)) for a, b in runs(H > thr)]
        out[alpha] = (thr, segs)
    return out


def learned_alarms(d, p, direction, alphas=ALPHAS):
    d = np.asarray(d, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    if not (np.isfinite(d).all() and np.isfinite(p).all()):
        raise ValueError("nonfinite learned score")
    return alarms_from(smooth(d, direction), p, alphas)


# --------------------------------------------------------------------- scoring
def count(bounds, events):
    """Author counts (TP per intersecting pair, FP unmatched alarms, FN zero-coverage
    events) plus maximum one-to-one matching on half-open intervals."""
    graph = [[i for i, (a, b) in enumerate(bounds) if a < t and s < b] for s, t in events]
    tp = sum(map(len, graph))
    hit = set(i for g in graph for i in g)
    fp = len(bounds) - len(hit)
    fn = sum(1 for g in graph if not g)
    last, m = -1, 0
    for g in graph:  # intervals are sorted and disjoint, so edges never cross
        for i in g:
            if i > last:
                last, m = i, m + 1
                break
    return tp, fp, fn, m


def f1(tp, fp, fn):
    den = 2 * tp + fp + fn
    return (2 * tp / den) if den else 0.0


# --------------------------------------------------------------------- loading
def load_points(path, names=CHANNELS):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in names}


def env_info():
    import platform
    import scipy
    info = dict(python=platform.python_version(), architecture=platform.machine(),
                numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__)
    try:
        import torch
        info.update(torch=torch.__version__, cuda=torch.version.cuda)
    except ImportError:
        pass
    return info


def utc():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def ceil_rank(n, rho):
    return math.ceil((n + 1) * (1 - rho))

"""vlm_parallel_v1 agent VP shared helpers (no model, no truth).

Hashing, atomic writes, the literal N0 alarm rule (RUN.md section 1), the SHA selection keys,
and loading of the pinned nf.py. Imported by n0.py, propose.py and apply.py.
"""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
DIRECTIONS = ("F", "Bi")
ALPHAS = (0.1, 0.01, 0.001)
ASTR = {a: str(a) for a in ALPHAS}          # "0.1", "0.01", "0.001"
SALT = 62101
TILE = 60


def env(name):
    v = os.environ.get(name)
    if not v:
        raise RuntimeError(f"{name} not set; source env.sh first")
    return Path(v)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def sha_key(text):
    """SHA-256 of the ASCII string as a big-endian integer (sort key for the plan's SHA rules)."""
    return int.from_bytes(hashlib.sha256(text.encode("ascii")).digest(), "big")


def sha_first_byte(text):
    return hashlib.sha256(text.encode("ascii")).digest()[0]


def utc():
    return datetime.now(timezone.utc).isoformat()


def atomic_bytes(path, data):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def atomic_npz(path, arrays):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)


def dump(obj):
    return (json.dumps(obj, indent=1, sort_keys=True, allow_nan=False) + "\n").encode()


def load_nf():
    """The pinned edfcc627 nf.py (smooth, q, runs, peak, alarms_from)."""
    if "nf" in sys.modules:
        return sys.modules["nf"]
    p = str(env("NF_DRIVER"))
    if p not in sys.path:
        sys.path.append(p)
    import nf
    assert Path(nf.__file__).resolve().parent == env("NF_DRIVER").resolve()
    return nf


# ------------------------------------------------------------------ alarms (RUN.md section 1)
def alarm_fields(nf, H, a, prefix):
    """thr/seg/peak for the three alphas with the pinned nf.alarms_from: thr = mean + ndtri(1-alpha)
    * std(ddof=0), strict H > thr, maximal half-open runs, peak = earliest max of a in the run."""
    out = {}
    al = nf.alarms_from(H, a, ALPHAS)
    for alpha in ALPHAS:
        thr, segs = al[alpha]
        s = ASTR[alpha]
        out[f"thr__{prefix}{s}"] = np.float64(thr)
        out[f"seg__{prefix}{s}"] = np.asarray([(b, e) for b, e, _ in segs], np.int64).reshape(-1, 2)
        out[f"peak__{prefix}{s}"] = np.asarray([pk for _, _, pk in segs], np.int64)
    return out


def runs_at(H, a, thr):
    """Segments and peaks of H > thr for a given (old) threshold."""
    m = np.asarray(H > thr, np.int8)
    e = np.flatnonzero(np.diff(np.r_[0, m, 0]))
    segs = np.stack([e[::2], e[1::2]], 1).astype(np.int64).reshape(-1, 2)
    peaks = np.asarray([s + int(np.argmax(a[s:t])) for s, t in segs], np.int64)
    return segs, peaks


def curves(nf, a):
    """N0 per contract: a, T, H__F, H__Bi, thr/seg/peak__<d>__<alpha>."""
    a = np.ascontiguousarray(a, dtype="<f8")
    if a.ndim != 1 or not np.isfinite(a).all():
        raise ValueError("invalid A")
    out = {"a": a, "T": np.int64(len(a))}
    for d in DIRECTIONS:
        H = np.ascontiguousarray(nf.smooth(a, d), dtype="<f8")
        if H.shape != a.shape or not np.isfinite(H).all():
            raise ValueError("invalid H " + d)
        out["H__" + d] = H
        out.update(alarm_fields(nf, H, a, d + "__"))
    return out


def load_npz(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def check_seal(seal_path, root):
    """Verify every file listed in a SEAL/QUEUE_SEAL (paths relative to root)."""
    s = json.loads(Path(seal_path).read_bytes())
    for f, h in s["files"].items():
        if sha_file(Path(root) / f) != h:
            raise ValueError("sealed file changed: " + f)
    return s


def code_sha(names):
    return {n: sha_file(HERE / n) for n in names if (HERE / n).exists()}

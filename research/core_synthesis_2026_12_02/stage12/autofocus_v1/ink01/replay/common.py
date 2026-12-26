"""Minimal trusted replay helpers; no experiment launcher or remote transport."""
import datetime
import gzip
import hashlib
import json
import os
import pickle
from multiprocessing import get_context
from pathlib import Path as P

import numpy as np

if not __debug__:
    raise RuntimeError('Replay requires assertions enabled')


def sha(p):
    with open(p, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def load(p):
    return json.loads(P(p).read_bytes())


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def dump(p, j):
    p = P(p)
    assert not p.exists(), p
    q = p.with_suffix('.part')
    q.write_text(json.dumps(j, sort_keys=True, allow_nan=False, default=lambda x: x.tolist()))
    os.replace(q, p)


def readz(p):
    with np.load(p, allow_pickle=False) as z:
        return dict(z)


def intervals(y):
    return bounds(y.astype(bool))


def rng(k, j):
    return np.random.default_rng([4218402, int(hashlib.sha256(k.encode()).hexdigest()[:8], 16), j])


def bounds(x):
    return np.flatnonzero(np.diff(np.r_[0, x, 0])).reshape(-1, 2).tolist()

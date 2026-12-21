"""Role-whitelisted loaders. A process declares its role once; any other key aborts."""
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

import legacy
import nf

_ALLOWED = {
    "train": {"TRAIN"},
    "val": {"VAL"},
    "cal": {"CAL"},
}


def split_manifest():
    path = legacy.work() / "cpu" / "split_manifest.csv.gz"
    d = pd.read_csv(path, dtype={"key": str, "pair": str, "block": str, "widths": str,
                                 "const_channels": str}, keep_default_na=False)
    return d, nf.digest(path)


class Access:
    """Whitelist for one process. Records every batch actually opened."""

    def __init__(self, purpose):
        self.purpose = purpose
        self.allowed = _ALLOWED[purpose]
        self.split, self.split_sha = split_manifest()
        self.log = []

    def keys(self, batches):
        d = self.split[self.split.batch.isin(batches) & self.split.role.isin(self.allowed)]
        bad = set(batches) - set(nf.LEGACY)
        if bad:
            raise PermissionError(f"{self.purpose}: batch outside legacy synthetic roles {bad}")
        return d.sort_values(["batch", "key"]).reset_index(drop=True)

    def labels(self, batch, keys):
        path = legacy.work() / "labels" / f"{batch}.json.gz"
        with gzip.open(path) as f:
            lab = json.loads(f.read())
        out = {}
        for k in keys:
            rec = lab[k]
            if rec["role"] not in self.allowed:
                raise PermissionError(f"{self.purpose}: key {k} role {rec['role']}")
            out[k] = rec
        self.log.append(dict(purpose=self.purpose, batch=batch, kind="labels", n=len(keys),
                             file_sha256=nf.digest(path), split_sha256=self.split_sha))
        return out

    def points(self, batch, keys, layers=False, names=nf.CHANNELS):
        out = {}
        if layers:
            root = legacy.work() / "layers" / batch
        else:
            root = legacy.work() / "archives" / batch / "local"
        rows = self.split.set_index("key")
        for k in keys:
            if rows.at[k, "role"] not in self.allowed:
                raise PermissionError(f"{self.purpose}: key {k}")
            if layers:
                with np.load(root / f"{k}.npz", allow_pickle=False) as f:
                    out[k] = {b: f[b] for b in nf.BLOCKS}
            else:
                out[k] = nf.load_points(root / f"{k}.npz", names)
        self.log.append(dict(purpose=self.purpose, batch=batch, kind="layers" if layers else "points",
                             n=len(keys), file_sha256="per-key receipts", split_sha256=self.split_sha))
        return out


def layer_input(blocks, copy=False):
    """[T,4,5] float32 of per-block per-channel Z clipped to [-8,8]."""
    cols = []
    for b in nf.BLOCKS:
        src = blocks["block12"] if copy else blocks[b]
        per = []
        for j in range(5):
            per.append(np.clip(nf.Z(np.asarray(src[:, j], dtype="<f8")), -8, 8))
        cols.append(np.stack(per, 1))
    return np.stack(cols, 1).astype(np.float32)


def model_input(model, core=None, blocks=None):
    if model.startswith("N7"):
        return layer_input(blocks, copy=(model == "N7_copy"))
    drop = model[len("N6_drop_"):] if model.startswith("N6_drop_") else None
    x, _ = nf.learned_input(core, drop=drop)
    return x

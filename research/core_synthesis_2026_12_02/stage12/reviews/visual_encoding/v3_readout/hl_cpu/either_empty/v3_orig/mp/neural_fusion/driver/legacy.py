"""Read-only access to the original AD-v1 (0d9dfefc) and tri-v1 (4841f6ea) trees.

Each legacy batch's roster, inputs and truth come only from the version that
produced it (RUN.md A). Modules are loaded by file path under unique names so the
two trees never shadow each other. Environment: NF_WORK points at the run root
holding ad/ and tri/ (git archive of each commit's research/ tree).
"""
import importlib.util
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

import nf

MP_REL = ("research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/"
          "v3_readout/hl_cpu/either_empty/v3_orig/mp")


def work():
    return Path(os.environ["NF_WORK"]).resolve()


def tree(kind):
    return work() / kind / MP_REL


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@lru_cache(maxsize=None)
def cohorts(kind):
    if kind == "ad":
        return _load("nf_ad_cohorts", tree("ad") / "ad_validation/driver/cohorts.py")
    if kind == "tri":
        return _load("nf_tri_cohorts", tree("tri") / "tri_validation/driver/cohorts.py")
    raise ValueError(kind)


def module_for(batch):
    return cohorts(nf.LEGACY_SOURCE[batch])


def roster(batch):
    d = module_for(batch).manifest(batch)
    return d.drop(columns="status")


def inputs(batch):
    yield from module_for(batch).inputs(batch)


def truth(batch):
    """key -> dict(events=[(a,b)], side, T, pair, block, widths, ...)."""
    out = {}
    for key, v in module_for(batch).truth(batch).items():
        y = np.asarray(v["y"], bool)
        ev = nf.runs(y)
        assert ev == [tuple(e) for e in v["events"]] if "events" in v else True
        side = v.get("side", "injected" if ev else "normal")
        rec = {k: v[k] for k in v if k not in ("y",)}
        rec.update(events=[(int(a), int(b)) for a, b in ev], widths=[b - a for a, b in ev],
                   side=side, T=int(len(y)))
        out[key] = rec
    return out

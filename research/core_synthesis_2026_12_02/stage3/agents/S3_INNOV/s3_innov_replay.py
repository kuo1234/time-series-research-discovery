#!/usr/bin/env python3
"""Reproducible, CPU-only experiments for S3_INNOV; no CLIP forward passes."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.ndimage import median_filter

HERE = Path(__file__).resolve().parent
HARNESS = HERE.parents[1] / "harness"
sys.path.insert(0, str(HARNESS))
import s3_eval as E  # noqa: E402


def z(x):
    return E.robust_z(np.asarray(x, float))


def aligned_views(item):
    """Rows aligned to absolute T; NaN where a view does not cover a timestamp."""
    return E.view_matrix(item["lmp_views"])


PROFILE_CACHE = {}


def numeric_profile(item, m):
    key = (id(item), m)
    if key not in PROFILE_CACHE:
        PROFILE_CACHE[key] = E.pn.knn_profile(E.pn.prep(item["raw"]), m, 1)
    return PROFILE_CACHE[key]


def interp_grid_readout(grid, frac):
    """Patch-grid top-fraction row mean, then column interpolation to a 240-point view."""
    grid = np.asarray(grid, float)
    n, rows, cols = grid.shape
    k = max(1, int(np.ceil(rows * frac)))
    top = np.partition(grid, rows-k, axis=1)[:, rows-k:, :].mean(axis=1)
    centres = np.arange(cols) * 16 + 7.5
    dst = np.arange(240)
    return np.stack([np.interp(dst, centres, row) for row in top])


class Innov(E.Method):
    """Small, label-free transformations of already cached readouts."""

    def __init__(self, name, alpha=0.5):
        self.name, self.alpha = name, alpha
        self._cache = {}

    def fit(self, normal_items):
        if self.name.startswith("NUM_GATE"):
            q = float(self.name.split("Q", 1)[1].split("_", 1)[0]) / 100
            pool = np.concatenate([z(x["num"]) for x in normal_items])
            return {"num_gate": float(np.quantile(pool, q))}
        return {}

    def score(self, item, state):
        key = id(item)
        cache_key = (id(item), state.get("num_gate"))
        if cache_key not in self._cache:
            self._cache[cache_key] = self._compute(item, state)
        return self._cache[cache_key]

    def _compute(self, item, state):
        l = z(item["lmp"])
        if self.name == "LMP_Z":
            return l
        if self.name.startswith("LMP_Z_MED"):
            window = int(self.name.split("MED", 1)[1])
            return median_filter(l, size=window, mode="reflect")
        if self.name == "LMP_HF33":
            # Retain the broad ViT evidence; only add the positive short-scale innovation.
            return l + self.alpha * np.maximum(l - median_filter(l, size=33, mode="reflect"), 0)
        if self.name == "LMP_HF_MULTI":
            d9 = l - median_filter(l, size=9, mode="reflect")
            d33 = l - median_filter(l, size=33, mode="reflect")
            return l + self.alpha * np.maximum(np.maximum(d9, d33), 0)
        if self.name == "LMP_VIEW_Q75":
            M = aligned_views(item)
            Z = np.full_like(M, np.nan)
            for i in range(len(M)):
                ok = np.isfinite(M[i])
                Z[i, ok] = z(M[i, ok])
            with np.errstate(all="ignore"):
                q75 = np.nanquantile(Z, .75, axis=0)
            q75 = np.nan_to_num(q75, nan=0.0)
            return .75 * l + .25 * q75
        if self.name.startswith("VIEW_MIX_"):
            weight = self.alpha
            q = float(self.name.rsplit("_", 1)[-1]) / 100
            M = aligned_views(item)
            Z = np.full_like(M, np.nan)
            for i in range(len(M)):
                ok = np.isfinite(M[i])
                Z[i, ok] = z(M[i, ok])
            with np.errstate(all="ignore"):
                pooled = np.nanquantile(Z, q, axis=0)
            pooled = np.nan_to_num(pooled, nan=0.0)
            return (1-weight) * l + weight * pooled
        if self.name.startswith("VIEW_RAW_MIX_"):
            weight = self.alpha
            M = aligned_views(item)
            with np.errstate(all="ignore"):
                pooled = np.nanquantile(M, .75, axis=0)
            pooled = np.nan_to_num(pooled, nan=float(np.median(item["lmp"])))
            return (1-weight) * item["lmp"] + weight * pooled
        if self.name.startswith("COINCIDENT_DUAL"):
            n = z(item["num"])
            dl = np.maximum(l - median_filter(l, size=33, mode="reflect"), 0)
            dn = np.maximum(n - median_filter(n, size=33, mode="reflect"), 0)
            return l + self.alpha * np.sqrt(dl * dn)
        if self.name.startswith("LMP_NUM_MIX_"):
            weight = self.alpha
            n = z(item["num"])
            return (1-weight) * l + weight * n
        if self.name.startswith("LMP_NUM_MED"):
            window = int(self.name.split("MED", 1)[1].split("_", 1)[0])
            n = z(item["num"])
            fused = (1-self.alpha) * l + self.alpha * n
            return median_filter(fused, size=window, mode="reflect")
        if self.name.startswith("LMP_MP"):
            # Fixed, label-free multi-scale matrix profiles, all computed from the current raw series.
            if "MP16" in self.name:
                m = 16
            elif "MP32" in self.name:
                m = 32
            else:
                raise ValueError(self.name)
            n = z(numeric_profile(item, m))
            weight = self.alpha
            return (1-weight) * l + weight * n
        if self.name.startswith("NUM_GATE"):
            n = z(item["num"])
            return l + self.alpha * np.maximum(n - state["num_gate"], 0)
        if self.name.startswith("GRID_TOP_"):
            frac = float(self.name.rsplit("_", 1)[-1]) / 100
            g = (item["grid_P"] + item["grid_L"] + item["grid_M"]) / 3
            v = interp_grid_readout(g, frac)
            return z(E.stitch(v))
        if self.name.startswith("TILE_MIX_"):
            weight = self.alpha
            tile = z(E.stitch(item["tile_views"]))
            return (1-weight) * l + weight * tile
        if self.name == "LMP_NUM_POS":
            n = z(item["num"])
            return .75 * l + .25 * n
        if self.name == "LMP_NUM_HF":
            n = z(item["num"])
            dn = np.maximum(n - median_filter(n, size=33, mode="reflect"), 0)
            return l + self.alpha * dn
        if self.name == "LMP_P_POS":
            p = z(item["basep"])
            return .75 * l + .25 * p
        if self.name == "LMP_P_HF":
            p = z(item["basep"])
            dp = np.maximum(p - median_filter(p, size=33, mode="reflect"), 0)
            return l + self.alpha * dp
        raise ValueError(self.name)


def methods():
    out = dict(E.BASELINES)
    for n in ("LMP_Z", "LMP_HF33", "LMP_HF_MULTI", "LMP_VIEW_Q75",
              "LMP_NUM_POS", "LMP_NUM_HF", "LMP_P_POS", "LMP_P_HF"):
        out[n] = Innov(n, alpha=.5)
    for window in (3, 5):
        n = f"LMP_Z_MED{window}"
        out[n] = Innov(n)
    for q in (50, 75, 90, 100):
        for w in (.1, .2, .4):
            n = f"VIEW_MIX_{q}"
            out[f"{n}_W{int(w*100)}"] = Innov(n, alpha=w)
    for w in (.05, .1, .2, .4):
        n = f"VIEW_RAW_MIX_75_W{int(w*100)}"
        out[n] = Innov(n, alpha=w)
    for w in (.25, .5, 1.):
        n = f"COINCIDENT_DUAL_W{int(w*100)}"
        out[n] = Innov("COINCIDENT_DUAL", alpha=w)
    for w in (.05, .1, .15, .25, .4):
        n = f"LMP_NUM_MIX_W{int(w*100)}"
        out[n] = Innov(n, alpha=w)
    for window in (3, 5):
        for w in (.1, .25, .5):
            n = f"LMP_NUM_MED{window}_W{int(w*100)}"
            out[n] = Innov(n, alpha=w)
    for m in (16, 32):
        for w in (.1, .25, .5):
            n = f"LMP_MP{m}_W{int(w*100)}"
            out[n] = Innov(n, alpha=w)
    for q in (90, 95, 99):
        for w in (.1, .25, .5):
            n = f"NUM_GATE_Q{q}_W{int(w*100)}"
            out[n] = Innov(n, alpha=w)
    for frac in (5, 10, 25, 50):
        out[f"GRID_TOP_{frac}"] = Innov(f"GRID_TOP_{frac}")
    # Tile readouts exist only in DEV6; score fallback is unavailable for CONF2.
    # Created conditionally below in run().
    return out


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def input_hashes(dataset, items):
    if dataset == "conf2":
        paths = [E.CACHE / "conf2.npz"]
    else:
        paths = [E.I102 / "results/factorial" / f"{b}.npz" for b in E.bases_of(items)]
        paths += [E.H3 / "input_meta" / f"{b}.json" for b in E.bases_of(items)]
    return {str(p): sha256(p) for p in paths}


def run(dataset):
    PROFILE_CACHE.clear()
    t0 = time.time()
    items, labels = E.load_dev6() if dataset == "dev6" else E.load_cache("conf2")
    print(dataset, "items", len(items), "bases", len(E.bases_of(items)), "load_s", round(time.time()-t0, 2))
    mm = methods()
    if dataset == "dev6":
        for w in (.1, .2, .4):
            name = f"TILE_MIX_W{int(w*100)}"
            mm[name] = Innov(name, alpha=w)
    else:
        for name in [n for n in mm if n.startswith("GRID_TOP_")]:
            pass
        # Grid readout candidates are CONF2-only.
    if dataset == "dev6":
        mm = {n: m for n, m in mm.items() if not n.startswith("GRID_TOP_")}
    else:
        mm = {n: m for n, m in mm.items() if not n.startswith("TILE_MIX_")}
    # Remove the placeholder single-quantile view method; all view variants use W sweeps.
    df, taus = E.outer_lobo(items, labels, mm)
    summ = E.summary(df)
    print(E.fmt(summ, "WS"))
    print("\nDiagnostics")
    print(E.fmt(summ, "S"))
    print("\nbase-condition groups")
    print(summ[summ.group.isin(["N0", "N1", "BEN_LVL", "BEN_AMP", "SCOPE|BUMP16_a0.5",
                                 "SCOPE|VAR64_a0.06", "SCOPE|FREQ96_a0.1"])].to_string(index=False))
    OUT = HERE / "results"
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / f"{dataset}_conditions.csv", index=False)
    taus.to_csv(OUT / f"{dataset}_thresholds.csv", index=False)
    summ.to_csv(OUT / f"{dataset}_summary.csv", index=False)
    files = [OUT / f"{dataset}_conditions.csv", OUT / f"{dataset}_thresholds.csv",
             OUT / f"{dataset}_summary.csv"]
    try:
        package_versions = {p: importlib.metadata.version(p) for p in
                            ("numpy", "pandas", "scipy", "scikit-learn")}
    except importlib.metadata.PackageNotFoundError:
        package_versions = {}
    manifest = {
        "dataset": dataset,
        "model": "openai/gpt-6-luna",
        "variant": "not exposed in runtime metadata",
        "encode_forwards": 0,
        "gpu_seconds": 0,
        "bootstrap_n": E.BOOT_N,
        "bootstrap_seed": E.BOOT_SEED,
        "python": platform.python_version(),
        "packages": package_versions,
        "script_sha256": sha256(__file__),
        "input_sha256": input_hashes(dataset, items),
        "output_sha256": {str(p.name): sha256(p) for p in files},
    }
    (OUT / f"{dataset}_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return df, taus, summ


if __name__ == "__main__":
    print("model=openai/gpt-6-luna (variant not exposed by runtime); encode=0")
    print("python", platform.python_version(), "numpy", np.__version__, "pandas", pd.__version__,
          "scipy", scipy.__version__)
    print("script_sha256", sha256(__file__))
    for ds in (sys.argv[1:] or ["dev6", "conf2"]):
        run(ds)

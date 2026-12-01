"""Shared paths / helpers for the P3 erratum of P2 (CPU only; reads existing P2 files, writes only under erratum_p2/results)."""
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/Users/kuo/Desktop/code/tsrd-i98/research/i98_r2_wavelet_temporal_adapter/reviews")
P2 = ROOT / "p2"
OUT = ROOT / "p3" / "erratum_p2" / "results"
OUT.mkdir(parents=True, exist_ok=True)
TMP = Path("/private/var/folders/zy/ns3pgk4n6cx4gd97sxt8w77h0000gn/T/opencode/p3e")   # scp copy of kuo scores + vendored i94_eval.py (not in repo)
SCORES = TMP / "scores"
sys.path.insert(0, str(TMP))
EVAL_ROWS = P2 / "results" / "eval_rows_p2.csv.gz"
B = 10000


def load_rows():
    E = pd.read_csv(EVAL_ROWS, dtype={"seed": str, "readout": str})
    first = E.cond.str.split("|").str[0]
    E["fam"] = np.where(E.set.isin(["E1", "H1"]), first, E.cond)
    E.loc[E.cond.isin(["N0", "N1"]), "fam"] = "N"
    E.loc[E.cond.str.startswith("BEN"), "fam"] = "BEN"
    E["armro"] = E.arm + "|" + E.readout
    return E


SETS = {"H1-WS": ("H1", "WS"), "H1-W": ("H1", "W"), "H2-BURST": ("H2", "BURST"), "H2-FREQ": ("H2", "FREQ"), "H2-PHASE": ("H2", "PHASE"),
        "E1-WS": ("E1", "WS"), "E2-BURST": ("E2", "BURST"), "E2-FREQ": ("E2", "FREQ"), "E2-PHASE": ("E2", "PHASE")}


def boot(x, seed):
    """paired percentile bootstrap over bases (same as p2_analyze.boot): mean, 2.5%, 97.5%, n_pos, n"""
    x = np.asarray(x, float)
    bs = x[np.random.default_rng(seed).integers(0, len(x), size=(B, len(x)))].mean(1)
    return float(x.mean()), float(np.quantile(bs, .025)), float(np.quantile(bs, .975)), int((x > 0).sum()), len(x)


def seed_of(*parts):
    return 202612500000 + 2 * (zlib.crc32("|".join(parts).encode()) % 10_000_000)

"""Frozen model registry and NF_QUIET calibration lookup."""
import json
from pathlib import Path

import pandas as pd

import legacy
import nf


def root():
    return legacy.work() / "train"


def reg_path():
    return root() / "model_registry.csv"


def weights_path(row):
    return root() / "weights" / row["model"] / f"{int(row['seed'])}.safetensors"


def load(include=None):
    d = pd.read_csv(reg_path(), dtype=str, keep_default_na=False)
    if include is not None:
        d = d[d.model.isin(include)]
    rows = d.to_dict("records")
    for r in rows:
        if nf.digest(weights_path(r)) != r["weights_sha256"]:
            raise ValueError(f"weights changed: {r['model']} {r['seed']}")
    return rows


def sha():
    return nf.digest(reg_path())


def cal_path():
    return legacy.work() / "cal" / "calibration.csv"


def calibration(rho=0.05):
    d = pd.read_csv(cal_path(), dtype={"model_seed": str}, keep_default_na=False)
    d = d[(d.rho == rho)]
    d = d.assign(c=pd.to_numeric(d.c.where(d.status == "OK"), errors="coerce"))
    return d[["method", "model_seed", "direction", "c"]].astype({"model_seed": str})


def calibration_sha():
    return nf.digest(cal_path())

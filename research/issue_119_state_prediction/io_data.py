"""Data guards. Feature extractors do not accept labels or series IDs."""

import csv
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

CORE = Path("research/core_synthesis_2026_12_02")
ARCHIVE = Path("raw/TSB-AD-U.zip")
REPORT = CORE / "stage8/agents/S8_VLM/G0P_REPORT.json"
GROUPS = CORE / "stage4/data_manifests/groups_v1.csv"
CMDS = [("Y" + a + "_" + b, a.lower() + v) for a in "ABC" for b, v in [("p", "1"), ("m", "0")]]
DELAY = 2500


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def roster():
    assert digest(ARCHIVE) == "0c47020d3423723c70773736dbd800369f2b487328becbf339450d1ae5020961"
    assert digest(REPORT) == "1178249099062aada7af53b0f0a5e3f063b88d2fdc437269913ff2cba768f9c5"
    assert digest(GROUPS) == "24bc7a86fbdbeb32b117414389cd330461086b15b5dc476abbf74c877620fa29"
    with GROUPS.open() as f:
        hashes = {x["series_id"]: x["raw_sha256"] for x in csv.DictReader(f)}
    r = json.loads(REPORT.read_bytes())["per_sequence"]
    assert len(r) == 511
    return [
        (a["series_id"], a["length"], a["group_id"], hashes[a["series_id"] + ".csv"]) for a in r
    ]


def day_files():
    files = sorted(Path("raw/day").glob("*.csv"), key=lambda p: p.stem[-2:])
    assert [int(f.stem[-2:]) for f in files] == list(range(1, 12))
    return files


def read_day(path, labels=False):
    cols = ["part_id", "anomaly", "fault"] if labels else [s for pair in CMDS for s in pair]
    df = pd.read_csv(path, sep=";", usecols=["ts_plc"] + cols)
    t = pd.to_datetime(df.pop("ts_plc"), format="%d/%m/%Y %H:%M:%S,%f")
    df["t"] = ((t - t.iloc[0]).dt.total_seconds() * 1000).round().astype(int)
    assert df.t.is_monotonic_increasing
    return df


def motions(df):
    # One fixed-time observation per physical actuation. Both reference selection
    # and the first-order prior for step t exclude its own command and response.
    t = df.t.to_numpy()
    rows = []
    for j, (cmd, sensor) in enumerate(CMDS):
        starts = np.flatnonzero(df[cmd].diff().to_numpy() == 1)
        ends = np.flatnonzero(df[sensor].diff().to_numpy() == 1)
        p = np.searchsorted(ends, starts, side="right")
        for i, u in zip(starts, p, strict=True):
            if t[i] + DELAY > t[-1]:
                continue
            lag = t[ends[u]] - t[i] if u < len(ends) else DELAY + 1
            # Capped latency and binary reached indicator. Inputs after deadline
            # cannot change the vector. No part ID, fault code or batch metadata.
            feat = np.r_[
                np.eye(6)[j], min(lag, DELAY) / DELAY, float(lag <= DELAY and u < len(ends))
            ]
            rows.append((i, t[i] + DELAY, feat))
    rows.sort(key=lambda r: r[0])
    return (
        np.stack([r[2] for r in rows]),
        np.array([r[0] for r in rows]),
        np.array([r[1] for r in rows]),
    )

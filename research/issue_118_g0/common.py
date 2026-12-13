"""Paths and data boundaries for #118. Never use archive IDs to form predictions."""

import json
from hashlib import sha256

import pandas as pd


def dump(path, obj):
    path.write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
            default=lambda x: x.item(),
        )
        + "\n",
        encoding="utf-8",
    )


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_pool(path):
    # G0P contains labels. Only the caller-independent roster, length and starts
    # cross the boundary. Predictor never sees the report or per-series names.
    assert digest(path) == "1178249099062aada7af53b0f0a5e3f063b88d2fdc437269913ff2cba768f9c5"
    return [
        {
            "key": r["series_id"],
            "n": r["length"],
            "k": r["k_fixed"],
            "starts": [c["start"] for c in r["candidates"]],
        }
        for r in json.loads(path.read_bytes())["per_sequence"]
    ]


SIGNALS = [("Y" + a + "_" + b, a.lower() + v) for a in "ABC" for b, v in [("p", "1"), ("m", "0")]]


def read_day(path, outcomes=False):
    cols = ["ts_plc", "scan_id", "event_order"]
    cols += ["part_id", "anomaly", "fault"] if outcomes else [v for pair in SIGNALS for v in pair]
    x = pd.read_csv(path, sep=";", usecols=cols)
    t = pd.to_datetime(x.pop("ts_plc"), format="%d/%m/%Y %H:%M:%S,%f")
    x["t"] = ((t - t.iloc[0]).dt.total_seconds() * 1000).round().astype(int)
    assert x.t.is_monotonic_increasing and x.scan_id.is_monotonic_increasing
    # Consecutive rows from the same scan carry the same actuator/sensor state.
    if not outcomes:
        same = x.scan_id.diff() == 0
        assert not x.loc[:, cols[3:]].diff()[same].ne(0).any().any()
    return x

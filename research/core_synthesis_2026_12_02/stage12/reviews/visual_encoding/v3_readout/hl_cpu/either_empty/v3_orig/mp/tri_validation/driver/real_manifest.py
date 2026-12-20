"""Register previously exposed real series without opening annotations."""
import argparse
from pathlib import Path

import pandas as pd

import cohorts
import real
from cohort import sha

EXPOSURE = {
    "R_P11": "O1; PAPER11 (2026-12-19); V3 readout; previously exposed; exploratory only",
    "R_EXT6": "V3 readout; either_empty (2026-12-20); used for A+D candidate selection; exploratory only",
}
SHARE = "Public: derived point scores and aggregates only; no raw values or point labels"
SEMANTICS = {
    "Dodgers": "game-related traffic event proxy",
    "Genesis": "related channels on one device; shared event context",
    "Occupancy": "occupancy state; not equipment failure",
    "SensorScope": "correlated sensor channels",
    "CreditCard": "transaction order; fraud indicator; col_1",
    "GECCO": "water quality event; col_2",
}


def register(batch):
    keys, values = set(), set()
    for other in ("OLD", "SMOKE", *cohorts.FORMAL, *cohorts.REAL):
        d = cohorts.manifest(other)
        assert keys.isdisjoint(d.key) and values.isdisjoint(d.input_sha256)
        keys.update(d.key)
        values.update(d.input_sha256)
        if other == batch:
            roster = d
    records = []
    for m, _, extra in real.rows(batch):
        semantics = ("O1 timestamp intervals, inclusive endpoints; contiguous positive runs"
                     if batch == "R_P11" else "TSB-UAD positive runs; " + SEMANTICS[m["source"]])
        records.append(dict(batch=batch, source=m["source"], group=m["group"], key=m["key"],
                            name=extra["name"], T=m["T"], windows=m["windows"],
                            input_sha256=m["input_sha256"], raw_file_sha256=extra["raw_file_sha256"],
                            dev_overlap=extra["dev_overlap"], exposure=EXPOSURE[batch],
                            share_scope=SHARE, label_semantics=semantics))
    d = pd.DataFrame(records)
    assert d.key.equals(roster.key) and d.input_sha256.equals(roster.input_sha256)
    return d


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    p = argparse.ArgumentParser()
    p.add_argument("batch", choices=cohorts.REAL)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    data = register(args.batch)
    raw = data.to_csv(index=False, lineterminator="\n").encode()
    with args.out.open("xb") as stream:
        stream.write(raw)
    print(args.batch, len(data), "DEV overlap", data.dev_overlap.sum(), "SHA256", sha(raw))

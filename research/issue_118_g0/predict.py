"""Generate candidates with a projection containing signal channels only."""

import argparse
import csv
import json
import zipfile
from hashlib import sha256
from pathlib import Path

import numpy as np
from common import digest, dump, read_day, read_pool
from plc import calibrate, evaluate_inputs
from pulse import ARMS, METHODS, forecast, swap


def predict(raw, core, out):
    out.mkdir(exist_ok=True, parents=True)
    pool = core / "stage8/agents/S8_VLM/G0P_REPORT.json"
    manifest = core / "stage4/data_manifests/groups_v1.csv"
    archive = raw / "TSB-AD-U.zip"
    assert digest(archive) == "0c47020d3423723c70773736dbd800369f2b487328becbf339450d1ae5020961"
    assert digest(manifest) == "24bc7a86fbdbeb32b117414389cd330461086b15b5dc476abbf74c877620fa29"
    with manifest.open(encoding="utf-8") as f:
        hashes = {r["series_id"]: r["raw_sha256"] for r in csv.DictReader(f)}
    batches = sorted((raw / "day").glob("*.csv"), key=lambda p: p.stem[-2:])
    assert [int(p.stem[-2:]) for p in batches] == list(range(1, 12))
    limits = calibrate(read_day(batches[0]))
    print("Calibrated delay limits (ms)", limits, flush=True)
    day = []
    for path in batches:
        x = read_day(path)
        day.append(
            {
                "file": path.name,
                "sha": digest(path),
                "duration": int(x.t.iloc[-1]),
                "primary": evaluate_inputs(x, limits),
                "wide": evaluate_inputs(x, limits, 2),
            }
        )
    dump(out / "plc.json", day)
    roster = read_pool(pool)
    assert len(roster) == 511
    cropped = 0
    with zipfile.ZipFile(archive) as z, (out / "pulse.jsonl").open("w", encoding="utf-8") as f:
        for idx, m in enumerate(roster):
            name = m["key"] + ".csv"
            with z.open("TSB-AD-U/" + name) as stream:
                x = np.loadtxt(stream, skiprows=1, delimiter=",", usecols=0, dtype="<f8")
            assert sha256(x.tobytes()).hexdigest() == hashes[name], name
            if len(x) != m["n"]:
                assert len(x) > m["n"] == 40000
                cropped += 1
            blocks = forecast(x[: m["n"]])
            offers = {}
            for arm in ARMS:
                for method in METHODS:
                    alarms = [
                        b["start"] + b["fit"]["arms"][arm]["first"][method]
                        for b in blocks
                        if b["fit"] and method in b["fit"]["arms"][arm]["first"]
                    ]
                    offers[arm + "." + method] = {"alarms": alarms, "swap": swap(m, alarms)}
            f.write(
                json.dumps(
                    {"idx": idx, "blocks": blocks, "offers": offers},
                    separators=(",", ":"),
                    allow_nan=False,
                    default=lambda x: x.item(),
                )
                + "\n"
            )
            if idx % 100 == 0:
                print("Completed", idx + 1, flush=True)
    assert cropped == 17
    dump(
        out / "receipt.json", {f.name: digest(f) for f in [out / "plc.json", out / "pulse.jsonl"]}
    )
    print("Prediction receipt", (out / "receipt.json").read_text())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, default=Path("raw"))
    p.add_argument("--core", type=Path, default=Path("research/core_synthesis_2026_12_02"))
    p.add_argument("--out", type=Path, default=Path("out"))
    predict(**vars(p.parse_args()))

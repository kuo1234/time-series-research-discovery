"""Draw the preregistered, group-unique 40-series DEV-A pilot."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 202712071311
QUOTAS = {"MULTI": 25, "UCR": 10, "NONUCR": 5}
EXPOSED = {
    "169_Daphnet_id_1_HumanActivity_tr_9693_1st_20732",
    "140_MSL_id_1_Sensor_tr_530_1st_630",
    "145_MSL_id_6_Sensor_tr_530_1st_630",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=here / "e20_list.csv")
    parser.add_argument("--output", type=Path, default=here / "pilot40_list.csv")
    parser.add_argument("--record", type=Path, default=here / "pilot40_sampling.json")
    args = parser.parse_args()

    manifest = args.manifest.resolve()
    output = args.output.resolve()
    record = args.record.resolve()
    if output.exists() or record.exists():
        raise FileExistsError("refusing to overwrite an existing pilot sample or sampling record")

    df = pd.read_csv(manifest)
    if len(df) != 289 or not df["name"].astype(str).is_unique:
        raise RuntimeError("manifest must contain 289 unique DEV-A series")
    if df[["name", "group", "stratum"]].isna().any().any():
        raise RuntimeError("manifest contains null sampling fields")

    rng = np.random.default_rng(SEED)
    used_groups: set[str] = set()
    chosen: list[dict] = []
    for stratum, quota in QUOTAS.items():
        candidates = df[df["stratum"].astype(str) == stratum].reset_index(drop=True)
        take = 0
        for idx in rng.permutation(len(candidates)):
            row = candidates.iloc[int(idx)].to_dict()
            group = str(row["group"])
            if group in used_groups:
                continue
            used_groups.add(group)
            chosen.append(row)
            take += 1
            if take == quota:
                break
        if take != quota:
            raise RuntimeError(f"unable to fill {stratum} quota: got {take}, need {quota}")

    sample = pd.DataFrame(chosen)
    sample["previously_seen"] = sample["name"].astype(str).isin(EXPOSED)
    if len(sample) != 40 or sample["group"].astype(str).nunique() != 40:
        raise RuntimeError("sample must have 40 rows and 40 unique groups")
    if sample.groupby("stratum", sort=False).size().to_dict() != QUOTAS:
        raise RuntimeError("sample stratum quotas do not match preregistration")

    output.parent.mkdir(parents=True, exist_ok=True)
    record.parent.mkdir(parents=True, exist_ok=True)
    csv_tmp = output.with_name(output.name + f".{os.getpid()}.tmp")
    sample.to_csv(csv_tmp, index=False)
    os.replace(csv_tmp, output)
    payload = {
        "sampled_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": SEED,
        "quotas": QUOTAS,
        "manifest_path": str(manifest),
        "manifest_sha256": sha256(manifest),
        "algorithm": "stratified row permutations in MULTI,UCR,NONUCR order; scan and skip any globally used group until quota",
        "n_rows": len(sample),
        "n_unique_groups": int(sample["group"].astype(str).nunique()),
        "selected_by_stratum": {
            str(k): int(v) for k, v in sample.groupby("stratum", sort=False).size().items()
        },
        "previously_seen_names_selected": sample.loc[
            sample["previously_seen"], "name"
        ].astype(str).tolist(),
        "pilot40_list_path": str(output),
        "pilot40_list_sha256": sha256(output),
    }
    json_tmp = record.with_name(record.name + f".{os.getpid()}.tmp")
    json_tmp.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(json_tmp, record)
    print(json.dumps(payload, indent=2))
    print(sample[["name", "group", "stratum", "previously_seen"]].to_string(index=False))


if __name__ == "__main__":
    main()

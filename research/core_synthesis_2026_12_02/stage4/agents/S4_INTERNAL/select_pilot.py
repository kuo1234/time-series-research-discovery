#!/usr/bin/env python3
"""Group-stratified, label-free pilot selection from the DEV-A e20 list."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 202712070401
TARGET = {"MULTI": 27, "UCR": 10, "NONUCR": 3}


def main():
    import os

    src = Path(os.environ["S4_INTERNAL_LIST"])
    out = Path(os.environ["S4_INTERNAL_SAMPLE"])
    listing = pd.read_csv(src)
    assert len(listing) == 289, len(listing)
    assert listing["stratum"].value_counts().to_dict() == {
        "MULTI": 194, "UCR": 75, "NONUCR": 20
    }
    rng = np.random.default_rng(SEED)
    rows = []
    for stratum, n in TARGET.items():
        part = listing[listing.stratum == stratum]
        groups = np.asarray(sorted(part.group.unique(), key=str))
        assert len(groups) >= n, (stratum, len(groups), n)
        chosen = rng.choice(groups, size=n, replace=False)
        for group in chosen:
            group_rows = part[part.group == group].sort_values("name")
            row = group_rows.iloc[int(rng.integers(len(group_rows)))]
            rows.append(row)
    sample = pd.DataFrame(rows).sort_values(["stratum", "group", "name"]).reset_index(drop=True)
    assert len(sample) == 40 and sample.group.nunique() == 40
    out.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(out, index=False)
    manifest = {
        "seed": SEED,
        "target_by_stratum": TARGET,
        "n": len(sample),
        "n_groups": int(sample.group.nunique()),
        "input": str(src),
        "input_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
        "sample_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "stratum_counts": sample.stratum.value_counts().to_dict(),
        "group_unique": True,
        "labels_read": False,
    }
    out.with_name("pilot_selection_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Export only the 289 registered DEV-A E20 rows' event-length metadata."""
from pathlib import Path
import pandas as pd

ROOT = Path("/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02")
E20 = ROOT / "stage4/agents/S4_MAIN/e20_list.csv"
MANIFEST = ROOT / "stage4/data_manifests/dev_series_v1.csv"
OUT = ROOT / "stage5/agents/S5_P1/dev_a_event_lengths.csv"

names = set(pd.read_csv(E20)["name"].astype(str))
m = pd.read_csv(MANIFEST)
m["name"] = m["id"].astype(str).str.removeprefix("TSBADU::")
m = m[m["name"].isin(names)][["name", "event_count", "event_len_median"]]
if len(m) != 289 or set(m["name"]) != names:
    raise SystemExit(f"Expected exactly 289 E20 manifest rows; got {len(m)}")
OUT.parent.mkdir(parents=True, exist_ok=True)
m.sort_values("name").to_csv(OUT, index=False)
print(f"Wrote {len(m)} DEV-A E20 rows to {OUT}")

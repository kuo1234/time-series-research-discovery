#!/usr/bin/env python3
"""Validate and manifest the completed label-free S4_MUSC preflight artifacts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def main():
    candidates = pd.read_csv(HERE / "e20_list.csv")
    audit = pd.read_csv(HERE / "musc_cache_audit.csv")
    evaluation = pd.read_csv(HERE / "musc_eval_list.csv")
    if len(candidates) != 289 or candidates.name.nunique() != 289:
        raise RuntimeError("candidate list must contain exactly 289 unique series")
    if len(audit) != 289 or audit.series.nunique() != 289:
        raise RuntimeError("cache audit must contain exactly one row per candidate")
    if len(evaluation) != 289 or evaluation.name.nunique() != 289:
        raise RuntimeError("frozen evaluation cohort must contain all 289 unique series")
    if not audit.cache_valid.astype(bool).all() or not audit.e20_eligible.astype(bool).all():
        raise RuntimeError("preflight audit contains invalid cache or E20-ineligible series")

    e20_paths = sorted(HERE.glob("e20_s*.csv"))
    e20 = pd.concat([pd.read_csv(path, usecols=["series"]) for path in e20_paths], ignore_index=True)
    if len(e20) != 289 or e20.series.nunique() != 289:
        raise RuntimeError(f"E20 rows are incomplete or duplicated: rows={len(e20)} unique={e20.series.nunique()}")
    expected, observed = set(candidates.name.astype(str)), set(e20.series.astype(str))
    if expected != observed:
        raise RuntimeError("E20 result series do not exactly match frozen DEV-A list")

    pilot = pd.read_csv(HERE / "musc_pilot_list.csv")
    if len(pilot) != 20 or pilot.group.nunique() > 40:
        raise RuntimeError(f"pilot list violates cap: rows={len(pilot)} groups={pilot.group.nunique()}")
    if pilot.name.astype(str).tolist() != evaluation.name.astype(str).head(20).tolist():
        raise RuntimeError("pilot list is not the first 20 rows of the frozen cohort")

    metadata = {
        "status": "PASS",
        "candidate_rows": len(candidates),
        "candidate_groups": int(candidates.group.nunique()),
        "e20_rows": len(e20),
        "e20_unique_series": int(e20.series.nunique()),
        "evaluation_rows": len(evaluation),
        "evaluation_groups": int(evaluation.group.nunique()),
        "cache_files_present": int(audit.cache_exists.astype(bool).sum()),
        "cache_shape_finite_valid": int(audit.cache_valid.astype(bool).sum()),
        "cache_invalid": int((~audit.cache_valid.astype(bool)).sum()),
        "pilot_rows": len(pilot),
        "pilot_groups": int(pilot.group.nunique()),
        "strata": evaluation.groupby("stratum").agg(
            series=("name", "nunique"), groups=("group", "nunique")
        ).to_dict("index"),
        "sha256": {
            path.name: digest(path)
            for path in [HERE / "e20_list.csv", *e20_paths, HERE / "musc_cache_audit.csv",
                         HERE / "musc_eval_list.csv", HERE / "musc_pilot_list.csv"]
        },
    }
    (HERE / "musc_preflight_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

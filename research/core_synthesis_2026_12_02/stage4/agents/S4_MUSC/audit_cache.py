#!/usr/bin/env python3
"""Label-free audit of exact layer-12 cache availability for the frozen DEV-A list."""
from __future__ import annotations

import hashlib
import os
import sys
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lab  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-all", action="store_true", help="exit nonzero unless every frozen DEV-A series has cache")
    args = ap.parse_args()
    rows = []
    cache = Path(os.environ["S4LAB_CACHE"])
    source = pd.read_csv(HERE / "e20_list.csv")
    if source["name"].duplicated().any():
        raise RuntimeError("frozen DEV-A candidate list contains duplicate series")
    e20_root = Path(os.environ.get(
        "S4_MUSC_E20_DIR",
        str(Path.home() / "core2612/S4_MAIN/lab_remote/code"),
    ))
    e20_paths = sorted(e20_root.glob("e20_s*.csv"))
    if not e20_paths:
        raise RuntimeError(f"no E20 result tables found under {e20_root}")
    e20_series = set()
    e20_counts = {}
    for path in e20_paths:
        values = pd.read_csv(path, usecols=["series"])["series"].astype(str)
        for name in values:
            e20_counts[name] = e20_counts.get(name, 0) + 1
        e20_series.update(values)
    list_names = set(source["name"].astype(str))
    if not e20_series <= list_names:
        raise RuntimeError("E20 result table contains series outside the frozen DEV-A list")
    duplicate_e20 = sorted(name for name, count in e20_counts.items() if count != 1)
    e20_missing = sorted(list_names - e20_series)
    for _, row in source.iterrows():
        x, _y, _tr = lab.load_tsbad(str(row["name"]))
        if bool(row["crop"]):
            x = x[:40000]
        z = lab.own(x)
        starts = lab.starts_of(len(x), 240, 60)
        imgs = np.stack([lab.draw(z[s:s + 240]) for s in starts]).astype(np.uint8)
        digest = hashlib.sha256(np.ascontiguousarray(imgs).view(np.uint8)).hexdigest()
        path = cache / f"tok_{digest[:24]}_12.npz"
        cache_valid = False
        cache_reason = "missing"
        if path.is_file():
            try:
                with np.load(path) as z:
                    key_name = "L12" if "L12" in z.files else "12"
                    if key_name not in z.files:
                        cache_reason = f"missing_layer_key:{','.join(z.files)}"
                    else:
                        tokens = z[key_name]
                        expected_shape = (len(imgs), 225, 896)
                        if tokens.shape != expected_shape:
                            cache_reason = f"shape:{tokens.shape}"
                        elif not np.isfinite(tokens).all():
                            cache_reason = "non_finite_tokens"
                        else:
                            cache_valid = True
                            cache_reason = "ok"
            except Exception as exc:
                cache_reason = f"read_error:{type(exc).__name__}"
        rows.append({
            "series": row["name"], "group": row["group"], "stratum": row["stratum"],
            "n_windows": int(len(starts)), "image_sha256": digest,
            "cache_exists": path.is_file(), "cache_valid": cache_valid,
            "cache_reason": cache_reason, "cache_path": str(path),
            "e20_eligible": str(row["name"]) in e20_series,
        })
    out = pd.DataFrame(rows)
    out.to_csv(HERE / "musc_cache_audit.csv", index=False)
    evaluation = source[source.name.astype(str).isin(e20_series)].copy()
    ineligible = source[~source.name.astype(str).isin(e20_series)].copy()
    evaluation.to_csv(HERE / "musc_eval_list.csv", index=False)
    ineligible.to_csv(HERE / "musc_ineligible_list.csv", index=False)
    eligible_audit = out[out.e20_eligible]
    available = set(eligible_audit.loc[eligible_audit.cache_valid, "series"].astype(str))
    pilot = evaluation[evaluation.name.astype(str).isin(available)].head(20)
    pilot.to_csv(HERE / "musc_pilot_list.csv", index=False)
    print(
        f"candidate_rows={len(out)} e20_eligible={int(out.e20_eligible.sum())} "
        f"eligible_cache_files={int(eligible_audit.cache_exists.sum())} "
        f"eligible_cache_valid={int(eligible_audit.cache_valid.sum())} "
        f"eligible_cache_invalid={int((~eligible_audit.cache_valid).sum())} "
        f"e20_missing={len(e20_missing)} duplicate_e20_rows={len(duplicate_e20)}"
    )
    print(f"pilot_rows={len(pilot)} pilot_list={HERE / 'musc_pilot_list.csv'}")
    print(f"ineligible_rows={len(ineligible)} list={HERE / 'musc_ineligible_list.csv'}")
    if e20_missing:
        print(f"e20_missing_examples={e20_missing[:10]}")
    if duplicate_e20:
        print(f"e20_duplicate_examples={duplicate_e20[:10]}")
    if args.require_all and (e20_missing or duplicate_e20):
        raise SystemExit("E20 cohort preflight failed; no experiment was started")
    if args.require_all and len(source) != 289:
        raise SystemExit(f"frozen DEV-A candidate list row count is {len(source)}, expected 289")
    if args.require_all and not eligible_audit.cache_exists.all():
        raise SystemExit("eligible cache preflight failed; no experiment was started and no encoder was called")
    if args.require_all and not eligible_audit.cache_valid.all():
        raise SystemExit("cache integrity preflight failed; no experiment was started and no encoder was called")
    if len(pilot) < 20:
        raise SystemExit(f"pilot preflight failed: only {len(pilot)} exact cached rows available (need 20)")
    if args.require_all:
        import hashlib

        e20_manifest = {
            "candidate_rows": int(len(source)),
            "eligible_rows": int(len(evaluation)),
            "cache_valid_rows": int(eligible_audit.cache_valid.sum()),
            "cache_invalid_rows": int((~eligible_audit.cache_valid).sum()),
            "e20_files": [
                {
                    "path": str(path),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
                for path in e20_paths
            ],
            "candidate_list_sha256": hashlib.sha256((HERE / "e20_list.csv").read_bytes()).hexdigest(),
            "pilot_rows": int(len(pilot)),
            "pilot_groups": int(pilot.group.nunique()),
        }
        (HERE / "musc_preflight_metadata.json").write_text(
            json.dumps(e20_manifest, indent=2, ensure_ascii=False) + "\n"
        )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Post-result, label-free strict `_tr_`-only correction replay for 11 targets."""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

import pandas as pd

import pop_runner as pop

HERE = Path(__file__).resolve().parent
STRICT_SCORES = HERE / "strict_scores"
STRICT_RUNS = HERE / "strict_replay_series_manifest.csv"
STRICT_REFS = HERE / "strict_replay_reference_manifest.csv"


def strict_candidate_pool(target, deva, crop_map, length_cache):
    candidates = deva[
        deva["group_family"].eq(target["group_family"])
        & ~deva["group_id"].eq(target["group_id"])
    ].sort_values("series_id")
    pool = []
    for _, ref in candidates.iterrows():
        sid = str(ref["series_id"])
        match = re.search(r"_tr_(\d+)_", sid)
        if match is None:
            continue
        if sid not in length_cache:
            x = pop.load_data_only(sid, crop_map.get(sid, False))
            length_cache[sid] = len(x)
            del x
        starts = pop.lab.starts_of(length_cache[sid], pop.W, pop.STRIDE)
        train_end = int(match.group(1))
        pool.extend(
            (sid, int(start), str(ref["group_id"]))
            for start in starts
            if int(start) + pop.W <= train_end
        )
    return pool


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    started = time.time()
    STRICT_SCORES.mkdir(parents=True, exist_ok=True)
    targets, deva, crop_map = pop.target_rows()
    affected = targets[
        targets["group_family"].eq("UCR-linked-source")
        & targets["has_external_group"].astype(bool)
    ]
    if len(affected) != 11:
        raise RuntimeError(f"Expected 11 affected targets; found {len(affected)}")

    e20 = pd.read_csv(pop.E20_LIST)
    e20_ids = {str(name) + ".csv" for name in e20["name"]}
    length_cache = {}
    info_rows = []
    ref_rows = []
    original_score_dir = pop.SCORES
    original_builder = pop.build_candidate_pool
    try:
        pop.SCORES = STRICT_SCORES
        pop.build_candidate_pool = strict_candidate_pool
        for index, target in affected.iterrows():
            info, audit, status = pop.score_target(
                target, deva, crop_map, e20_ids, length_cache
            )
            info_rows.append(status)
            for ref in audit:
                ref["target_series_id"] = str(target["series_id"])
                ref["target_group_id"] = str(target["group_id"])
                ref["target_group_family"] = str(target["group_family"])
                ref["target_fallback"] = False
                ref_rows.append(ref)
            pd.DataFrame(info_rows).to_csv(STRICT_RUNS, index=False)
            pd.DataFrame(ref_rows).to_csv(STRICT_REFS, index=False)
            print(json.dumps({
                "i": len(info_rows),
                "n_targets": len(affected),
                "series_id": str(target["series_id"]),
                "status": status["status"],
                "candidate_pool_windows": status.get("n_pool_windows"),
                "selected_refs": status.get("n_selected_refs"),
                "actual_refs": status.get("n_actual_refs"),
                "new_forwards": status.get("new_forwards"),
            }), flush=True)
    finally:
        pop.SCORES = original_score_dir
        pop.build_candidate_pool = original_builder

    run = {
        "agent": "S4_POP",
        "analysis": "post-result strict _tr_-only pool replay",
        "status": "strict_scores_written_label_free",
        "utc_started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
        "wall_seconds": round(time.time() - started, 3),
        "n_targets": len(affected),
        "n_ok": sum(row.get("status") == "ok" for row in info_rows),
        "n_forward_agent": int(
            sum(row.get("new_forwards", 0) or 0 for row in info_rows)
        ),
        "device": pop.lab.DEVICE,
        "r_max": pop.R,
        "window": pop.W,
        "stride": pop.STRIDE,
        "pcw_lambda": pop.LAM,
        "pool_rule": "DEV-A, same family, different group, filename contains _tr_<n>_; .txt without marker excluded",
        "labels_read": False,
        "metric_outputs_read": False,
        "input_sha256": {
            str(pop.MANIFEST): sha_file(pop.MANIFEST),
            str(pop.SPLIT): sha_file(pop.SPLIT),
            str(pop.E20_LIST): sha_file(pop.E20_LIST),
            str(HERE / "strict_replay_note.md"): sha_file(
                HERE / "strict_replay_note.md"
            ),
            str(HERE / "strict_prefix_replay.py"): sha_file(
                HERE / "strict_prefix_replay.py"
            ),
            str(HERE / "pop_runner.py"): sha_file(HERE / "pop_runner.py"),
        },
    }
    (HERE / "strict_replay_run_manifest.json").write_text(
        json.dumps(run, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(run, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

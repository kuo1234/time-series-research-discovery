#!/usr/bin/env python3
"""Unlabeled F1 C×R cost pilot. Reads only x from the frozen E1 cohort."""

import argparse
import csv
import gc
import hashlib
import json
import resource
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from logic import (
    calibration,
    eligible_reference_counts,
    release_times,
    source_balanced_counts,
    window_layout,
)

HERE = Path(__file__).resolve().parent
COHORT = HERE / "cohort.csv"
CONFIG = HERE / "config.json"
SEED = 20271217
K_PILOT = 16
WINDOW = 240


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha(value):
    array = np.asarray(value)
    digest = hashlib.sha256()
    for start in range(0, len(array), 1 << 16):
        digest.update(np.ascontiguousarray(array[start:start + (1 << 16)]).view(np.uint8))
    return digest.hexdigest()


def read_cohort(config):
    if file_sha(COHORT) != config["cohort_sha256"]:
        raise RuntimeError("frozen E1 cohort SHA-256 mismatch")
    with COHORT.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != config["expected_e1_series"]:
        raise RuntimeError(f"expected 109 E1 rows, found {len(rows)}")
    if any(row["E"] != "1" for row in rows):
        raise RuntimeError("online cohort contains a non-E1 row")
    if len({row["group"] for row in rows}) != config["expected_e1_groups"]:
        raise RuntimeError("online cohort source-group count mismatch")
    return rows


def choose_donors(rows, target, counts, period, rng):
    chosen = []
    by_group = {}
    for row in rows:
        if row["group"] != target["group"]:
            by_group.setdefault(row["group"], []).append(row)
    for group, count in counts.items():
        candidates = sorted(by_group.get(group, []), key=lambda row: row["id"])
        selected = None
        for row in candidates:
            x = period.load(row["id"], field="x")
            starts = np.arange(0, len(x) - WINDOW + 1, 60, dtype=np.int64)
            prefix_ids = np.flatnonzero(starts + WINDOW <= int(row["train_end"]))
            if len(prefix_ids) >= count:
                selected = (row, starts, prefix_ids)
                break
        if selected is None:
            return None
        row, starts, prefix_ids = selected
        chosen_ids = np.sort(rng.choice(prefix_ids, size=count, replace=False))
        chosen.append({
            "row": row,
            "starts": starts[chosen_ids],
            "x_sha256": None,
        })
    return chosen


def encode_f1(x, starts, model, preprocess, output_path):
    import prefix as prefix_impl
    import cells

    windows = cells.window_normalize(x, starts, preprocess)
    import torch
    with torch.inference_mode():
        return prefix_impl.encode(
            model,
            starts,
            lambda selected: prefix_impl.render_windows(windows, selected),
            output_path,
        )


def score_query_range(features, joint_starts, reference_ids, start, stop):
    import prefix as prefix_impl

    return prefix_impl.grid(features, joint_starts, reference_ids, start, stop).mean(axis=1)


def run(out_dir):
    import torch
    import cells as K
    import encode_s7_tokens as enc
    import period
    import prefix as P
    import visual as v

    config = json.loads(CONFIG.read_text())
    rows = read_cohort(config)
    target = max(rows, key=lambda row: (int(row["T"]), row["id"]))
    x = period.load(target["id"], field="x")
    cut = int(target["train_end"])
    if len(x) != int(target["T"]):
        raise RuntimeError("target x length differs from frozen cohort")
    starts, prefix_ids, prefix_queries, test_ids = window_layout(len(x), cut)
    if len(prefix_ids) < K_PILOT or not len(test_ids):
        raise RuntimeError("longest E1 target cannot support the K=16 pilot")

    groups = sorted({row["group"] for row in rows})
    group_windows = {}
    for group in groups:
        candidates = [row for row in rows if row["group"] == group]
        group_windows[group] = max(
            (
                max(0, (min(int(row["train_end"]), int(row["T"])) - WINDOW) // 60 + 1)
                for row in candidates
            ),
            default=0,
        )
    counts = source_balanced_counts(
        groups, group_windows, K_PILOT, target_group=target["group"]
    )
    if counts is None or sum(counts.values()) != K_PILOT:
        raise RuntimeError("other E1 source groups cannot supply balanced K=16 donors")

    donor_rows = choose_donors(rows, target, counts, period, np.random.default_rng(SEED))
    if donor_rows is None:
        raise RuntimeError("unable to select prefix-only E1 donors from every source group")
    rng = np.random.default_rng(SEED)
    self_ids = np.sort(rng.choice(prefix_ids, size=K_PILOT, replace=False))
    self_starts = starts[self_ids]

    source_paths = {
        "cohort.csv": file_sha(COHORT),
        "config.json": file_sha(CONFIG),
        "prefix.py": file_sha(P.__file__),
        "cells.py": file_sha(K.__file__),
        "visual.py": file_sha(v.__file__),
        "encoder.py": file_sha(enc.__file__),
        "B0.py": file_sha(v.b0.__file__),
        "period.py": file_sha(period.__file__),
        "run_preflight.py": file_sha(__file__),
    }
    data_dir = period.SRC / "core/S4_BENCH/data/series"
    target_path = data_dir / f"{period.sha(target['id'])[:24]}.npz"
    donor_manifest = []
    for item in donor_rows:
        row = item["row"]
        item["x"] = period.load(row["id"], field="x")
        item["x_sha256"] = array_sha(item["x"])
        item["file_sha256"] = file_sha(data_dir / f"{period.sha(row['id'])[:24]}.npz")
        donor_manifest.append({
            "id": row["id"],
            "group": row["group"],
            "selected_starts": item["starts"].tolist(),
            "x_sha256": item["x_sha256"],
            "record_sha256": item["file_sha256"],
        })

    out_dir.mkdir(parents=True, exist_ok=False)
    scratch_dir = out_dir / "scratch"
    scratch_dir.mkdir()
    torch.cuda.reset_peak_memory_stats()
    begin = time.perf_counter()
    args = SimpleNamespace(
        harness_dir=v.HARNESS,
        upstream_src=v.ROOT / "src",
        expected_commit="0be0fc5",
        weights=v.ROOT / "model.pt",
    )
    if float(enc.MEMORY_FRACTION) > float(config["gpu_memory_fraction"]):
        raise RuntimeError("encoder GPU memory fraction exceeds frozen cap")
    torch_obj, _, _, model, preprocess, _, _, weight_sha, gate = enc.load_encoder(args)
    model_seconds = time.perf_counter() - begin

    t0 = time.perf_counter()
    target_tokens_path = scratch_dir / "target_f1_tokens.npy"
    target_tokens = encode_f1(x, starts, model, preprocess, target_tokens_path)
    target_encode_seconds = time.perf_counter() - t0

    t0 = time.perf_counter()
    donor_tokens, donor_hashes = [], []
    for index, item in enumerate(donor_rows):
        tokens = encode_f1(
            item["x"],
            item["starts"],
            model,
            preprocess,
            scratch_dir / f"donor_{index}_f1_tokens.npy",
        )
        donor_tokens.append(np.asarray(tokens).copy())
        donor_hashes.append(array_sha(tokens))
        del tokens
    donor_tokens = np.concatenate(donor_tokens, axis=0)
    donor_encode_seconds = time.perf_counter() - t0

    ref_ids = np.arange(K_PILOT, dtype=np.int64)
    self_bank_tokens = np.asarray(target_tokens[self_ids]).copy()
    target_offset = 2 * K_PILOT
    shifted_donor_starts = len(x) + WINDOW + np.arange(K_PILOT, dtype=np.int64) * WINDOW
    test_start = int(test_ids[0])
    arm_records = {}
    t0 = time.perf_counter()
    for c_name, fit_tokens in (("self", self_bank_tokens), ("cross", donor_tokens)):
        c_started = time.perf_counter()
        fit_starts = self_starts if c_name == "self" else shifted_donor_starts
        combined_tokens = np.concatenate(
            [fit_tokens, self_bank_tokens, np.asarray(target_tokens)],
            axis=0,
        )
        feat_path = scratch_dir / f"features_{c_name}.npy"
        features = v.prefix_pcw(combined_tokens, K_PILOT, feat_path, "cuda")
        pcw_fit_seconds = time.perf_counter() - c_started
        del combined_tokens
        for r_name, references in (
            ("self", np.arange(K_PILOT, 2 * K_PILOT, dtype=np.int64)),
            ("cross", ref_ids),
        ):
            # Rebuild starts because C's fit-source positions occupy the first K slots.
            current_starts = np.concatenate([fit_starts, self_starts, starts])
            readout_started = time.perf_counter()
            prefix_scores = score_query_range(
                features, current_starts, references, target_offset,
                target_offset + len(prefix_queries),
            )
            post_prefix_scores = score_query_range(
                features, current_starts, references,
                target_offset + len(prefix_queries),
                target_offset + len(starts),
            )
            test_scores = post_prefix_scores[
                test_start - len(prefix_queries):
            ]
            readout_seconds = time.perf_counter() - readout_started
            calibration_started = time.perf_counter()
            prefix_counts = eligible_reference_counts(
                starts[prefix_queries], current_starts[references]
            )
            valid_prefix = prefix_counts >= 3
            calibration_record = calibration(prefix_scores[valid_prefix])
            if calibration_record is None:
                raise RuntimeError(f"{c_name}/{r_name}: no finite prefix calibration")
            calibration_seconds = time.perf_counter() - calibration_started
            calibrated_test = (
                test_scores - calibration_record["median"]
            ) / calibration_record["scale"]
            alerts = int(np.sum(calibrated_test > calibration_record["threshold"]))
            releases = release_times(starts[test_ids])
            arm_records[f"F1_C{c_name}_R{r_name}_K{K_PILOT}"] = {
                "pcw_fit_seconds": pcw_fit_seconds,
                "prefix_and_test_readout_seconds": readout_seconds,
                "calibration_seconds": calibration_seconds,
                "readout_seconds_per_1000_scored_windows": (
                    readout_seconds * 1000 / (len(prefix_scores) + len(post_prefix_scores))
                ),
                "prefix_queries": int(len(prefix_scores)),
                "valid_prefix_queries": int(valid_prefix.sum()),
                "test_queries": int(len(test_scores)),
                "calibration": calibration_record,
                "test_score_sha256": array_sha(test_scores),
                "test_release_first": int(releases[0]),
                "test_release_last": int(releases[-1]),
                "test_alert_windows": alerts,
            }
        del features
        feat_path.unlink(missing_ok=True)
        torch.cuda.empty_cache()
    scoring_seconds = time.perf_counter() - t0
    if set(arm_records) != {
        f"F1_C{c}_R{r}_K{K_PILOT}" for c in ("self", "cross") for r in ("self", "cross")
    }:
        raise RuntimeError("incomplete C×R pilot")

    report = {
        "status": "COST_GATE_PENDING_REVIEW",
        "labels_read": False,
        "target": {
            "id": target["id"],
            "group": target["group"],
            "T": len(x),
            "train_end": cut,
            "record_sha256": file_sha(target_path),
            "x_sha256": array_sha(x),
            "F1_token_sha256": array_sha(target_tokens),
        },
        "donors": donor_manifest,
        "donor_token_sha256": donor_hashes,
        "K": K_PILOT,
        "balanced_donor_counts": counts,
        "weights_sha256": weight_sha,
        "encoder_gate": gate,
        "source_sha256": source_paths,
        "timing_seconds": {
            "model_load": model_seconds,
            "target_F1_encode": target_encode_seconds,
            "donor_F1_encode": donor_encode_seconds,
            "C_R_fit_and_scoring": scoring_seconds,
            "end_to_end": time.perf_counter() - begin,
            "target_encode_seconds_per_1000_windows": (
                target_encode_seconds * 1000 / len(starts)
            ),
            "end_to_end_seconds_per_1000_target_points": (
                (time.perf_counter() - begin) * 1000 / len(x)
            ),
        },
        "memory": {
            "gpu_fraction": float(enc.MEMORY_FRACTION),
            "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "gpu_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
            "process_peak_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
            "host_mem_available_bytes_after": int(
                Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]
            ) * 1024,
        },
        "arms": arm_records,
        "source_index_sha256": config["source_index_sha256"],
        "config_sha256": file_sha(CONFIG),
    }
    report_path = out_dir / "preflight.json"
    temp_path = report_path.with_suffix(".tmp")
    temp_path.write_text(json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temp_path.replace(report_path)
    del target_tokens, donor_tokens, model, preprocess
    gc.collect()
    shutil.rmtree(scratch_dir)
    print(json.dumps({key: report[key] for key in (
        "status", "target", "timing_seconds", "memory", "arms"
    )}, sort_keys=True), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=HERE / "out/preflight")
    args = parser.parse_args()
    run(args.out_dir.resolve())


if __name__ == "__main__":
    main()

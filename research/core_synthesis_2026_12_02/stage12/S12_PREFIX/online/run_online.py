#!/usr/bin/env python3
"""Resumable E1-only plus synthetic F1 online-prefix evaluation."""

import argparse
import fcntl
import gc
import hashlib
import json
import os
import resource
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from logic import (
    WINDOW,
    calibration,
    eligible_reference_counts,
    release_times,
    source_balanced_counts,
    window_layout,
)
from run_preflight import (
    SEED,
    array_sha,
    choose_donors,
    encode_f1,
    file_sha,
    read_cohort,
    score_query_range,
)
from synthetic_fixture import generate as generate_synthetic
from online_contracts import (
    clip_test_events,
    group_capacities,
    joint_reference_layout,
    k_levels,
    labels_to_events,
    score_metrics,
    source_ledger,
    validate_cost_gates,
)
from online_report import verify_completed, write_outputs

HERE = Path(__file__).resolve().parent
COHORT = HERE / "cohort.csv"
CONFIG = HERE / "config.json"


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    os.replace(temp, path)


def atomic_npz(path, arrays):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def signature_sha(signature):
    payload = json.dumps(signature, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def open_manifest(out_dir, signature):
    path = out_dir / "manifest.json"
    digest = signature_sha(signature)
    if path.exists():
        manifest = json.loads(path.read_text())
        if manifest.get("signature_sha256") != digest:
            raise RuntimeError("resume refused: manifest inputs or code SHA changed")
        return manifest
    manifest = {
        "status": "RUNNING",
        "signature": signature,
        "signature_sha256": digest,
        "completed": {},
    }
    atomic_json(path, manifest)
    return manifest


def save_item(out_dir, key, record, arrays):
    safe = hashlib.sha256(key.encode()).hexdigest()[:16]
    scores_rel = f"scores/{safe}.npz"
    record_rel = f"records/{safe}.json"
    scores_path, record_path = out_dir / scores_rel, out_dir / record_rel
    atomic_npz(scores_path, arrays)
    atomic_json(record_path, record)
    return {
        "id": record["id"],
        "scores_path": scores_rel,
        "scores_sha256": file_sha(scores_path),
        "record_path": record_rel,
        "record_sha256": file_sha(record_path),
    }


def donor_selections(rows, target, levels, period, capacities):
    groups = sorted(capacities)
    selections = {}
    cache = {}
    for k, requested_budgets in levels:
        requested = requested_budgets[0]
        if k < 3:
            selections[requested] = None
            continue
        if requested == 1500:
            selections[requested] = None
            continue
        counts = source_balanced_counts(
            groups, capacities, k, target_group=target["group"]
        )
        items = (
            choose_donors(
                rows, target, counts, period, np.random.default_rng(SEED)
            )
            if counts is not None else None
        )
        if items is None or sum(len(item["starts"]) for item in items) != k:
            selections[requested] = None
            continue
        selections[requested] = items
        for item in items:
            sid = item["row"]["id"]
            cache.setdefault(sid, {
                "row": item["row"],
                "starts": set(),
            })["starts"].update(map(int, item["starts"]))
    return selections, cache


def prepare_donor_tokens(donor_cache, period, model, preprocess, scratch_dir):
    for index, (sid, item) in enumerate(sorted(donor_cache.items())):
        item["x"] = period.load(sid, field="x")
        item["starts"] = np.asarray(sorted(item["starts"]), dtype=np.int64)
        item["x_sha256"] = array_sha(item["x"])
        data_dir = period.SRC / "core/S4_BENCH/data/series"
        record_path = data_dir / f"{period.sha(sid)[:24]}.npz"
        item["record_sha256"] = file_sha(record_path)
        item["tokens"] = encode_f1(
            item["x"], item["starts"], model, preprocess,
            scratch_dir / f"donor_{index:03d}.npy",
        )
        item["start_to_token"] = {
            int(start): i for i, start in enumerate(item["starts"])
        }


def donor_bank(items, donor_cache, target_length):
    token_batches, start_batches, manifest = [], [], []
    offset = 0
    for item in items:
        sid = item["row"]["id"]
        cached = donor_cache[sid]
        selected_starts = np.asarray(item["starts"], dtype=np.int64)
        token_ids = np.asarray(
            [cached["start_to_token"][int(start)] for start in selected_starts],
            dtype=np.int64,
        )
        token_batches.append(np.asarray(cached["tokens"][token_ids]).copy())
        shifted = target_length + WINDOW + np.arange(
            offset, offset + len(selected_starts), dtype=np.int64
        ) * WINDOW
        start_batches.append(shifted)
        offset += len(selected_starts)
        manifest.append({
            "id": sid,
            "group": item["row"]["group"],
            "selected_starts": selected_starts.tolist(),
            "x_sha256": cached["x_sha256"],
            "record_sha256": cached["record_sha256"],
        })
    return np.concatenate(token_batches), np.concatenate(start_batches), manifest


REASON_CODES = {0: "scoreable", 1: "legal_references_lt_3", 2: "nonfinite_score"}


def finish_arm(test_starts, prefix_scores, test_scores, valid_prefix, valid_test,
               test_counts, cal, events_test):
    """Shared per-arm record and per-window arrays (no fallback is ever applied)."""
    metrics = score_metrics(test_starts, test_scores, cal, events_test)
    alert_class = np.asarray(
        metrics.pop("online_alert_class", [-1] * len(test_starts)), dtype=np.int8
    )
    reason = np.zeros(len(test_starts), dtype=np.int8)
    reason[np.asarray(test_counts) < 3] = 1
    reason[(np.asarray(test_counts) >= 3) & ~np.asarray(valid_test)] = 2
    record = {
        "status": metrics["status"],
        "reason": metrics.get("reason"),
        "fallback": "none (unscoreable windows stay NaN; no zero-fill, no B0/fff)",
        "prefix_queries": int(len(prefix_scores)),
        "valid_prefix_queries": int(np.sum(valid_prefix)),
        "test_queries": int(len(test_scores)),
        "valid_test_queries": int(np.sum(valid_test)),
        "calibration": cal,
        "prefix_threshold_raw": (
            None if cal is None else cal["median"] + cal["threshold"] * cal["scale"]
        ),
        "metrics": metrics,
        "prefix_score_sha256": array_sha(prefix_scores),
        "test_score_sha256": array_sha(test_scores),
        "release_first": int(release_times(test_starts)[0]),
        "release_last": int(release_times(test_starts)[-1]),
        "window_reason_codes": REASON_CODES,
    }
    arrays = {
        "prefix": prefix_scores,
        "test": test_scores,
        "prefix_valid": np.asarray(valid_prefix),
        "test_valid": np.asarray(valid_test),
        "test_refs": np.asarray(test_counts, dtype=np.int32),
        "test_reason": reason,
        "test_alert_class": alert_class,
    }
    return record, arrays


def reference_arms(row, x, starts, prefix_ids, test_ids, events_test,
                   target_tokens, scratch_dir, model, preprocess, period):
    """Review 5 comparison arms on the plain (non-concatenated) layout.

    F1_ALL  F1 tokens, PCW on all prefix windows, R = b0.reference_ids(prefix)
            (= S12-PREFIX F1; causal).
    ppp_ALL prefix-fitted detrend/min-max, PCW and R from the prefix (= PREFIX ppp;
            causal).
    fff_OFFLINE full-series normalisation, official PCW and R over all windows;
            NON-CAUSAL, reported only as the offline reference.
    Besides causal window scores, each arm re-stitches PREFIX test points and
    compares them with the stored S12-PREFIX archive (score-only, E1 ids only),
    then recomputes the retrospective B0 1% event recall that PREFIX reported.
    """
    import cells
    import prefix as P
    import visual as v

    n, cut, first = len(x), int(row["train_end"]), len(prefix_ids)
    y_test = np.zeros(n - cut, dtype=np.uint8)
    for a, b in np.asarray(events_test, dtype=np.int64).reshape(-1, 2):
        y_test[a - cut:b - cut] = 1
    stored_path = (
        Path(v.ROOT).parent / "S12_PREFIX" / "scores" / f"{period.sha(row['id'])[:24]}.npz"
    )
    stored = {}
    if row.get("E") == "1" and stored_path.is_file():
        with np.load(stored_path) as archive:
            if str(archive["status"]) == "ok":
                stored = {key: np.asarray(archive[key]) for key in ("F1", "ppp", "fff")}
    test_starts = starts[test_ids]
    arms, arrays = {}, {}
    if first < 1 or not len(test_ids):
        for name in ("F1_ALL", "ppp_ALL", "fff_OFFLINE"):
            arms[name] = {"status": "unavailable", "reason": "no_prefix_or_test_windows"}
        return arms, arrays

    def tokens_for(name):
        if name == "F1_ALL":
            return target_tokens
        # Same raw x object as prefix.series(): no dtype conversion here.
        z = v.prefix_normalize(x, cut) if name == "ppp_ALL" else preprocess(x)
        import torch
        with torch.inference_mode():
            return P.encode(
                model, starts, lambda s, z=z: v.render(z, cells.W, s),
                scratch_dir / f"{name}_tokens.npy",
            )

    for name, c_mode, stored_key in (
        ("F1_ALL", "p", "F1"), ("ppp_ALL", "p", "ppp"), ("fff_OFFLINE", "f", "fff"),
    ):
        tokens = tokens_for(name)
        fit = first if c_mode == "p" else len(starts)
        refs = v.b0.reference_ids(first if c_mode == "p" else len(starts))
        temp = scratch_dir / f"pcw_{name}"
        temp.mkdir(exist_ok=True)
        features = P.pcw(tokens, c_mode, fit, temp)
        prefix_scores = np.asarray(
            score_query_range(features, starts, refs, 0, first), dtype=np.float64
        )
        test_scores = np.asarray(
            score_query_range(features, starts, refs, int(test_ids[0]), len(starts)),
            dtype=np.float64,
        )
        prefix_counts = eligible_reference_counts(starts[:first], starts[refs])
        test_counts = eligible_reference_counts(test_starts, starts[refs])
        valid_prefix = (prefix_counts >= 3) & np.isfinite(prefix_scores)
        valid_test = (test_counts >= 3) & np.isfinite(test_scores)
        prefix_scores[~valid_prefix] = np.nan
        test_scores[~valid_test] = np.nan
        cal = calibration(prefix_scores[valid_prefix])
        record, arm_arrays = finish_arm(
            test_starts, prefix_scores, test_scores, valid_prefix, valid_test,
            test_counts, cal, events_test,
        )
        record.update({
            "C": "prefix_all" if c_mode == "p" else "full_series",
            "R": "b0.reference_ids(prefix)" if c_mode == "p" else "b0.reference_ids(all)",
            "causal": c_mode == "p",
            "reference_count": int(len(refs)),
            "pcw_fit_windows": int(fit),
        })
        stitched = {"status": "unavailable"}
        try:
            points = P.test_points(features, starts, first, refs, n, cut)
            stitched = {
                "status": "ok",
                "points_sha256": array_sha(points),
                "prefix_archive": "missing" if stored_key not in stored else "present",
            }
            if stored_key in stored:
                diff = np.abs(points.astype(np.float64) - stored[stored_key].astype(np.float64))
                stitched["max_abs_diff_vs_prefix_archive"] = float(diff.max())
            if len(y_test) >= 240 and y_test.any():
                stitched["retro_b0_1pct_event_recall"] = float(
                    v.b0.fixed_candidate_budget_recall(
                        points, y_test, window=240, stride=60, nms_distance=120,
                        proportions=[.01],
                    )[0]["event_recall"]
                )
        except (AssertionError, ValueError, IndexError) as exc:
            stitched = {"status": "unavailable", "reason": f"{type(exc).__name__}: {exc}"}
        record["stitched_retro"] = stitched
        arms[name] = record
        for suffix, value in arm_arrays.items():
            arrays[f"{name}_{suffix}"] = value
        del features
        shutil.rmtree(temp, ignore_errors=True)
        if name != "F1_ALL":
            path = scratch_dir / f"{name}_tokens.npy"
            del tokens
            path.unlink(missing_ok=True)
    return arms, arrays


def unavailable_arms(requested, actual, reason, cross_status):
    records = {}
    for c_name in ("self", "cross"):
        for r_name in ("self", "cross"):
            records[f"F1_C{c_name}_R{r_name}_K{requested}"] = {
                "requested_K": requested,
                "actual_K": actual,
                "C": c_name,
                "R": r_name,
                "status": "unavailable",
                "reason": reason,
                "cross_source_status": cross_status,
            }
    return records


def score_target(
    row, x, events, label_sha, source, rows, capacities, period, model,
    preprocess, visual, scratch_dir, references=None,
):
    x = np.asarray(x).reshape(-1)
    cut = int(row["train_end"])
    starts, prefix_ids, prefix_queries, test_ids = window_layout(len(x), cut)
    levels = k_levels(len(prefix_ids))
    events_test = clip_test_events(events, cut, len(x))
    target_tokens = encode_f1(
        x, starts, model, preprocess, scratch_dir / "target_tokens.npy"
    )
    selections, donor_cache = donor_selections(
        rows, row, levels, period, capacities
    )
    if donor_cache:
        prepare_donor_tokens(donor_cache, period, model, preprocess, scratch_dir)

    arrays = {}
    arms = {}
    donor_manifest = {}
    for k, requested_budgets in levels:
        requested = requested_budgets[0]
        donor_items = selections.get(requested)
        cross_tokens = cross_starts = None
        donor_manifest[requested] = []
        if donor_items is not None:
            cross_tokens, cross_starts, donor_manifest[requested] = donor_bank(
                donor_items, donor_cache, len(x)
            )
        self_ids = (
            np.sort(np.random.default_rng(SEED).choice(prefix_ids, k, replace=False))
            if k >= 3 and len(prefix_ids) >= k else None
        )
        banks = {}
        if self_ids is not None:
            banks["self"] = (
                np.asarray(target_tokens[self_ids]).copy(), starts[self_ids]
            )
        if cross_tokens is not None:
            banks["cross"] = (cross_tokens, cross_starts)
        bank_sources = {
            "self": row["id"],
            "cross": [item["id"] for item in donor_manifest[requested]],
        }

        if k < 3 or not len(test_ids):
            for requested in requested_budgets:
                arms.update(unavailable_arms(
                    requested, k,
                    "K_below_3" if k < 3 else "no_test_windows",
                    "unavailable" if cross_tokens is None else "available",
                ))
            continue

        test_starts = starts[test_ids]
        unavailable_reason = {
            "self": (
                f"self_prefix_windows_{len(prefix_ids)}_lt_K_{k}"
                if len(prefix_ids) < k else "self_bank_not_built"
            ),
            "cross": (
                "not_run_by_design: K=1500 is self-only (config.factorial.K, "
                "ONLINE_PLAN §4/§7); donor capacity was not evaluated"
                if requested == 1500 else "balanced_donor_capacity_unavailable"
            ),
        }
        design_status = "not_run_by_design" if requested == 1500 else "unavailable"

        for c_name in ("self", "cross"):
            if c_name not in banks:
                for r_name in ("self", "cross"):
                    for requested in requested_budgets:
                        arms[f"F1_C{c_name}_R{r_name}_K{requested}"] = {
                            "requested_K": requested,
                            "actual_K": k,
                            "C": c_name,
                            "R": r_name,
                            "status": design_status if c_name == "cross" else "unavailable",
                            "reason": f"C_{c_name}: {unavailable_reason[c_name]}",
                        }
                continue

            fit_tokens, fit_starts = banks[c_name]
            # Concatenation order [fit | self? | cross? | target]; every offset is
            # derived from the actual segment lengths (Review 5 §4.1).
            segments = [(f"fit_{c_name}", fit_starts, bank_sources[c_name], fit_tokens)]
            token_batches = [fit_tokens]
            for bank_name in ("self", "cross"):
                if bank_name in banks:
                    token_batches.append(banks[bank_name][0])
                    segments.append((
                        bank_name, banks[bank_name][1], bank_sources[bank_name],
                        banks[bank_name][0],
                    ))
            token_batches.append(np.asarray(target_tokens))
            segments.append(("target", starts, row["id"], target_tokens))
            reference_ids, target_offset = joint_reference_layout(len(fit_starts), banks)
            test_query_start = target_offset + int(test_ids[0])
            test_query_stop = target_offset + len(starts)
            combined_tokens = np.concatenate(token_batches, axis=0)
            current_starts = np.concatenate([item[1] for item in segments])
            if len(combined_tokens) != len(current_starts):
                raise AssertionError("token and start concatenations differ in length")
            # Data digest: every segment's tokens sit exactly where the layout says.
            layout_ledger = source_ledger(
                segments, current_starts, {}, target_offset, test_query_stop,
                joint_tokens=combined_tokens,
            )
            feature_path = scratch_dir / f"features_{k}_{c_name}.npy"
            features = visual.prefix_pcw(combined_tokens, len(fit_starts), feature_path, "cuda")
            del combined_tokens

            for r_name in ("self", "cross"):
                if r_name not in banks:
                    for requested in requested_budgets:
                        arms[f"F1_C{c_name}_R{r_name}_K{requested}"] = {
                            "requested_K": requested,
                            "actual_K": k,
                            "C": c_name,
                            "R": r_name,
                            "status": design_status if r_name == "cross" else "unavailable",
                            "reason": f"R_{r_name}: {unavailable_reason[r_name]}",
                        }
                    continue
                refs = reference_ids[r_name]
                ledger = source_ledger(
                    [item[:3] for item in segments], current_starts, {r_name: refs},
                    target_offset, test_query_stop,
                )
                ledger["segment_token_sha256"] = {
                    seg["name"]: seg["token_sha256"] for seg in layout_ledger["segments"]
                }
                ledger["fit_index_range"] = [0, int(len(fit_starts))]
                prefix_scores = score_query_range(
                    features, current_starts, refs,
                    target_offset, target_offset + len(prefix_queries),
                )
                test_scores = score_query_range(
                    features, current_starts, refs,
                    test_query_start, test_query_stop,
                )
                prefix_counts = eligible_reference_counts(
                    starts[prefix_queries], current_starts[refs]
                )
                test_counts = eligible_reference_counts(
                    test_starts, current_starts[refs]
                )
                valid_prefix = (prefix_counts >= 3) & np.isfinite(prefix_scores)
                valid_test = (test_counts >= 3) & np.isfinite(test_scores)
                prefix_scores = np.asarray(prefix_scores, dtype=np.float64)
                test_scores = np.asarray(test_scores, dtype=np.float64)
                prefix_scores[~valid_prefix] = np.nan
                test_scores[~valid_test] = np.nan
                cal = calibration(prefix_scores[valid_prefix])
                base_record, arm_arrays = finish_arm(
                    test_starts, prefix_scores, test_scores, valid_prefix,
                    valid_test, test_counts, cal, events_test,
                )
                base_record.update({
                    "actual_K": k,
                    "C": c_name,
                    "R": r_name,
                    "source_ledger": ledger,
                })
                for requested in requested_budgets:
                    key = f"F1_C{c_name}_R{r_name}_K{requested}"
                    arms[key] = {"requested_K": requested, **base_record}
                    for suffix, value in arm_arrays.items():
                        arrays[f"{key}_{suffix}"] = value
            del features
            feature_path.unlink(missing_ok=True)
            import torch
            torch.cuda.empty_cache()

    if references is not None:
        extra_arms, extra_arrays = references(
            row, x, starts, prefix_ids, test_ids, events_test, target_tokens,
            scratch_dir,
        )
        arms.update(extra_arms)
        arrays.update(extra_arrays)
    if len(test_ids):
        ready = release_times(starts[test_ids])
        arrays["test_query_start"] = starts[test_ids]
        arrays["test_ready_at"] = ready
        # Main policy: a threshold decision is emitted the moment its window is
        # complete; no NMS look-ahead, no backfill to the window start.
        arrays["test_emitted_at"] = ready.copy()

    record = {
        "id": row["id"],
        "source": source,
        "group": row["group"],
        "E": row.get("E"),
        "T": int(len(x)),
        "train_end": cut,
        "events_test": events_test.tolist(),
        "label_sha256": label_sha,
        "target_x_sha256": array_sha(x),
        "target_token_sha256": array_sha(target_tokens),
        "donors_by_requested_K": donor_manifest,
        "arms": arms,
        "resource": {
            "gpu_peak_allocated_bytes": int(__import__("torch").cuda.max_memory_allocated()),
            "gpu_peak_reserved_bytes": int(__import__("torch").cuda.max_memory_reserved()),
            "process_peak_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        },
    }
    del target_tokens
    gc.collect()
    return record, arrays


def source_signature(config, weight_sha, cost_gate_sha256, prefix, cells, visual, enc, period,
                     approval=None):
    files = {
        "cohort.csv": COHORT,
        "config.json": CONFIG,
        "logic.py": HERE / "logic.py",
        "run_preflight.py": HERE / "run_preflight.py",
        "run_online.py": HERE / "run_online.py",
        "online_contracts.py": HERE / "online_contracts.py",
        "online_report.py": HERE / "online_report.py",
        "synthetic_fixture.py": HERE / "synthetic_fixture.py",
        "prefix.py": Path(prefix.__file__),
        "cells.py": Path(cells.__file__),
        "visual.py": Path(visual.__file__),
        "encoder.py": Path(enc.__file__),
        "B0.py": Path(visual.b0.__file__),
        "period.py": Path(period.__file__),
    }
    return {
        "sha256": {key: file_sha(path) for key, path in files.items()},
        "weight_sha256": weight_sha,
        "cost_gate_sha256": cost_gate_sha256,
        **({"future_replacement_approval": approval} if approval else {}),
        "cohort_sha256": config["cohort_sha256"],
        "source_index_sha256": config["source_index_sha256"],
    }


def run(out_dir, lock_held=False, gates=None, evidence=None):
    if lock_held:
        _run_locked(out_dir, gates, evidence)
        return
    lock_path = HERE / "resource.lock"
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("online resource.lock is busy") from exc
        _run_locked(out_dir, gates, evidence)


def check_evidence(evidence, weight_sha):
    """Review 6: re-validate the future-replacement evidence on every start/resume."""
    from approval import current_sources, verify_approval

    if evidence is None:
        raise RuntimeError("future-replacement approval is required (no evidence, no run)")
    fr_path, approval_path = map(Path, evidence)
    approval_sha = verify_approval(
        approval_path, fr_path, weights_sha=weight_sha, sources=current_sources()
    )
    return {
        "approval_sha256": approval_sha,
        "future_replacement_sha256": file_sha(fr_path),
    }


def _run_locked(out_dir, gate_dirs=None, evidence=None):
    config = json.loads(CONFIG.read_text())
    rows = read_cohort(config)
    if any(row["E"] != "1" for row in rows):
        raise RuntimeError("refusing to load labels outside the frozen E1 cohort")
    longest = max(rows, key=lambda row: (int(row["T"]), row["id"]))
    self_gate_dir, cross_gate_dir = gate_dirs or (
        HERE / "out/review4_k1500_self", HERE / "out/review4_k256_cross"
    )
    gates = validate_cost_gates(
        Path(self_gate_dir) / "preflight.json",
        Path(cross_gate_dir) / "preflight.json",
        expected_preflight_sha=file_sha(HERE / "run_preflight.py"),
        expected_config_sha=file_sha(CONFIG),
        expected_cohort_sha=file_sha(COHORT),
        expected_target_id=longest["id"],
        minimum_mem_available_bytes=int(config["minimum_mem_available_bytes"]),
        max_gpu_memory_fraction=float(config["gpu_memory_fraction"]),
    )
    import torch
    import cells
    import encode_s7_tokens as enc
    import period
    import prefix
    import visual

    capacities = group_capacities(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "scores").mkdir(exist_ok=True)
    (out_dir / "records").mkdir(exist_ok=True)
    (out_dir / "scratch").mkdir(exist_ok=True)

    args = SimpleNamespace(
        harness_dir=visual.HARNESS,
        upstream_src=visual.ROOT / "src",
        expected_commit="0be0fc5",
        weights=visual.ROOT / "model.pt",
    )
    if float(enc.MEMORY_FRACTION) > float(config["gpu_memory_fraction"]):
        raise RuntimeError("encoder GPU memory fraction exceeds frozen cap")
    _, _, _, model, preprocess, _, _, weight_sha, gate = enc.load_encoder(args)
    if weight_sha != gates["self"]["weights_sha256"]:
        raise RuntimeError("loaded encoder weights differ from the inspected cost gates")
    approval = check_evidence(evidence, weight_sha)
    signature = source_signature(
        config,
        weight_sha,
        {
            "self": gates["self_sha256"],
            "cross": gates["cross_sha256"],
        },
        prefix,
        cells,
        visual,
        enc,
        period,
        approval,
    )
    manifest = open_manifest(out_dir, signature)
    if manifest.get("status") == "COMPLETE":
        write_outputs(out_dir, manifest)
        return
    manifest.setdefault("encoder_gate", gate)
    manifest["labels_read_scope"] = "E1-only; synthetic labels generated from frozen fixture"
    manifest["source"] = "S12_FUSE/L E==1 cohort plus deterministic synthetic fixture"
    manifest["cost_gates"] = {
        "self_sha256": gates["self_sha256"],
        "cross_sha256": gates["cross_sha256"],
    }
    atomic_json(out_dir / "manifest.json", manifest)

    synthetic_spec = config["synthetic"]
    synthetic_x, synthetic_labels = generate_synthetic(synthetic_spec)
    work = [(row, "E1") for row in rows]
    synth_row = {
        "id": synthetic_spec["id"],
        "group": "__SYNTHETIC__",
        "E": "SYNTHETIC",
        "T": str(len(synthetic_x)),
        "train_end": str(synthetic_spec["train_end"]),
    }
    work.append((synth_row, "SYNTHETIC"))
    start_time = time.perf_counter()

    for index, (row, source) in enumerate(work, 1):
        key = f"{source}:{row['id']}"
        item_key = hashlib.sha256(key.encode()).hexdigest()[:16]
        existing = manifest["completed"].get(item_key)
        if existing:
            verify_completed(out_dir, existing)
            stale_scratch = out_dir / "scratch" / item_key
            if stale_scratch.exists():
                shutil.rmtree(stale_scratch)
            print(f"ONLINE_RESUME_SKIP {index}/{len(work)} {row['id']}", flush=True)
            continue

        if source == "E1":
            if row.get("E") != "1":
                raise RuntimeError("E1 label guard rejected non-E1 row")
            x = period.load(row["id"], field="x")
            if len(x) != int(row["T"]):
                raise RuntimeError(f"E1 x length differs from frozen cohort: {row['id']}")
            if row["id"] == longest["id"]:
                target_x_sha = array_sha(x)
                if any(
                    target_x_sha != gates[source]["target"]["x_sha256"]
                    for source in ("self", "cross")
                ):
                    raise RuntimeError("longest E1 target x SHA differs from cost gate")
            labels = period.load(row["id"], field="label")
            if len(labels) != len(x):
                raise RuntimeError(f"E1 x/label length mismatch: {row['id']}")
            events = labels_to_events(labels)
            label_sha = array_sha(labels)
        else:
            x = synthetic_x
            labels = synthetic_labels
            events = labels_to_events(labels)
            label_sha = array_sha(labels)

        safe = item_key
        scratch_dir = out_dir / "scratch" / safe
        if scratch_dir.exists():
            shutil.rmtree(scratch_dir)
        scratch_dir.mkdir()
        torch.cuda.reset_peak_memory_stats()
        begin = time.perf_counter()
        record, arrays = score_target(
            row, x, events, label_sha, source, rows, capacities, period,
            model, preprocess, visual, scratch_dir,
            references=lambda *a: reference_arms(
                *a, model=model, preprocess=preprocess, period=period
            ),
        )
        record["elapsed_seconds"] = time.perf_counter() - begin
        record["cohort_index"] = index
        entry = save_item(out_dir, key, record, arrays)
        manifest["completed"][item_key] = entry
        manifest["progress"] = {
            "completed": len(manifest["completed"]),
            "total": len(work),
            "last_id": row["id"],
        }
        atomic_json(out_dir / "manifest.json", manifest)
        shutil.rmtree(scratch_dir)
        gc.collect()
        print(
            f"ONLINE_FULL_PROGRESS {index}/{len(work)} {row['id']} "
            f"elapsed={record['elapsed_seconds']:.1f}s",
            flush=True,
        )

    manifest["status"] = "COMPLETE"
    manifest["end_to_end_seconds"] = time.perf_counter() - start_time
    atomic_json(out_dir / "manifest.json", manifest)
    write_outputs(out_dir, manifest)
    print(
        f"ONLINE_FULL_DONE series={len(manifest['completed'])} "
        f"report={out_dir / 'REPORT.md'}",
        flush=True,
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=HERE / "out/full_e1_synthetic_v1")
    parser.add_argument("--rebuild-only", action="store_true")
    parser.add_argument("--lock-held", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--self-gate", type=Path, default=HERE / "out/review4_k1500_self")
    parser.add_argument("--cross-gate", type=Path, default=HERE / "out/review4_k256_cross")
    parser.add_argument("--future-replacement", type=Path)
    parser.add_argument("--approval", type=Path)
    args = parser.parse_args(argv)
    return args


def main():
    args = parse_args()
    out_dir = args.out_dir.resolve()
    if args.rebuild_only:
        manifest = json.loads((out_dir / "manifest.json").read_text())
        for entry in manifest["completed"].values():
            verify_completed(out_dir, entry)
        write_outputs(out_dir, manifest)
        return
    run(out_dir, lock_held=args.lock_held,
        gates=(args.self_gate.resolve(), args.cross_gate.resolve()),
        evidence=(
            (args.future_replacement.resolve(), args.approval.resolve())
            if args.future_replacement and args.approval else None
        ))


if __name__ == "__main__":
    main()

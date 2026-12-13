#!/usr/bin/env python3
"""Build the frozen, label-free Stage 8 G1 packet manifest from lab2 artifacts.

This entrypoint intentionally imports only P5 identity/length metadata and reads
the H0_x30 member of score archives. It never opens a label file or a
label-derived HEADROOM metadata/metric member.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import zipfile
from typing import Mapping, Sequence

import numpy as np

from g0_ledger import (
    CANDIDATE_FRACTION_PERCENT,
    NMS_DISTANCE,
    STRIDE,
    WINDOW,
    Candidate,
    select_fixed_candidates,
)
from packet_contract import (
    MAX_OUTPUT_TOKENS,
    MODEL_ID,
    MODEL_REVISION,
    NUMERIC_EVIDENCE_BYTES_PER_CANDIDATE,
    NUMERIC_EVIDENCE_FIXED_BYTES,
    REPEAT_PACKET_COUNT,
    SYSTEM_PROMPT,
    seeded_repeat_ids,
)
from render_packet import GLOBAL_SIZE, LOCAL_SIZE, render_packet_images

SEED = 20261211
EXPECTED_SERIES = 511
EXPECTED_GROUPS = 381
DEV_PACKET_COUNT = 48
CALIBRATION_PACKET_COUNT = 16
DEV_GROUP_COUNT = 36
CALIBRATION_GROUP_COUNT = 12
MAX_MODEL_LEN = 8192
GLOBAL_IMAGE_SIZE = GLOBAL_SIZE
LOCAL_IMAGE_SIZE = LOCAL_SIZE
VISION_PATCH_SIZE = 14
VISION_SPATIAL_MERGE = 2
IMAGE_MARKER_TOKEN_UPPER_BOUND = 64
CHAT_TEMPLATE_TOKEN_UPPER_BOUND = 256
SYSTEM_PROMPT_HASH = hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()
FORBIDDEN_METADATA_KEYS = {
    "label",
    "labels",
    "ground_truth",
    "event_start",
    "event_end",
    "is_anomaly",
    "oracle",
    "metric",
    "metrics",
}


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _rank_key(seed: int, kind: str, value: str) -> str:
    return _sha256(f"stage8-packet-manifest-v1:{seed}:{kind}:{value}")


def _canonical_json(value) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select_label_free_rows(
    rows: Sequence[Mapping],
    *,
    seed: int = SEED,
    dev_packets: int = DEV_PACKET_COUNT,
    calibration_packets: int = CALIBRATION_PACKET_COUNT,
    dev_groups: int = DEV_GROUP_COUNT,
    calibration_groups: int = CALIBRATION_GROUP_COUNT,
) -> tuple[list[dict], list[dict], dict]:
    """Choose fixed packet rows and disjoint source groups using metadata only.

    Group order is SHA-256-ranked. The first cyclic group block satisfying the
    packet-capacity constraints is used; one sequence is selected per group,
    then remaining packet slots are sampled by an independent SHA-256 order.
    Group sizes and identity metadata are allowed; labels, scores, and signals
    are not accepted by this function.
    """
    required = {"series", "group_id", "stratum", "T", "n_windows", "crop"}
    if not rows:
        raise ValueError("metadata pool is empty")
    normalized = []
    seen_series = set()
    for row in rows:
        forbidden = FORBIDDEN_METADATA_KEYS & {str(key).lower() for key in row}
        if forbidden:
            raise ValueError(
                f"label/metric fields are forbidden in packet selection: {sorted(forbidden)}"
            )
        missing = required - set(row)
        if missing:
            raise ValueError(f"metadata row is missing fields: {sorted(missing)}")
        series = str(row["series"])
        group = str(row["group_id"])
        if not series or not group or series in seen_series:
            raise ValueError("series and group IDs must be nonempty; series must be unique")
        length = int(row["T"])
        windows = int(row["n_windows"])
        if length < WINDOW or windows < 1:
            raise ValueError(f"{series}: invalid metadata length/window count")
        seen_series.add(series)
        normalized.append(
            {
                "series": series,
                "group_id": group,
                "stratum": str(row["stratum"]),
                "T": length,
                "n_windows": windows,
                "crop": bool(row["crop"]),
            }
        )

    by_group: dict[str, list[dict]] = {}
    for row in normalized:
        by_group.setdefault(row["group_id"], []).append(row)
    group_order = sorted(
        by_group, key=lambda group: (_rank_key(seed, "group", group), group)
    )
    selected_groups = None
    selection_offset = None
    span = dev_groups + calibration_groups
    if span > len(group_order):
        raise ValueError("requested group count exceeds metadata pool")
    for offset in range(len(group_order)):
        block = [group_order[(offset + i) % len(group_order)] for i in range(span)]
        dev_group_ids = block[:dev_groups]
        calibration_group_ids = block[dev_groups:]
        dev_capacity = sum(len(by_group[group]) for group in dev_group_ids)
        calibration_capacity = sum(
            len(by_group[group]) for group in calibration_group_ids
        )
        if dev_capacity >= dev_packets and calibration_capacity >= calibration_packets:
            selected_groups = (dev_group_ids, calibration_group_ids)
            selection_offset = offset
            break
    if selected_groups is None:
        raise ValueError(
            "no label-free group block can supply the frozen D/C packet counts"
        )

    def choose_rows(group_ids: Sequence[str], count: int, split: str) -> list[dict]:
        mandatory = []
        remaining = []
        for group in group_ids:
            group_rows = sorted(
                by_group[group],
                key=lambda row: (_rank_key(seed, "series", row["series"]), row["series"]),
            )
            mandatory.append(group_rows[0])
            remaining.extend(group_rows[1:])
        if len(mandatory) > count:
            raise ValueError(f"{split}: more groups than packet slots")
        remaining.sort(
            key=lambda row: (_rank_key(seed, f"extra-{split}", row["series"]), row["series"])
        )
        selected = mandatory + remaining[: count - len(mandatory)]
        if len(selected) != count:
            raise ValueError(f"{split}: selected packet capacity is insufficient")
        selected.sort(
            key=lambda row: (_rank_key(seed, f"packet-{split}", row["series"]), row["series"])
        )
        return [{**row, "split": split} for row in selected]

    dev_rows = choose_rows(selected_groups[0], dev_packets, "D")
    calibration_rows = choose_rows(
        selected_groups[1], calibration_packets, "C"
    )
    if {row["group_id"] for row in dev_rows} & {
        row["group_id"] for row in calibration_rows
    }:
        raise AssertionError("D/C group leakage")
    receipt = {
        "seed": seed,
        "method": "cyclic SHA-256-ranked group block; mandatory one sequence per group; SHA-256 extras",
        "group_order": "sha256(stage8-packet-manifest-v1:{seed}:group:{group_id})",
        "series_order": "sha256(stage8-packet-manifest-v1:{seed}:series:{series_id})",
        "selection_offset_in_ranked_groups": selection_offset,
        "D_group_ids": selected_groups[0],
        "C_group_ids": selected_groups[1],
        "D_group_count": len({row["group_id"] for row in dev_rows}),
        "C_group_count": len({row["group_id"] for row in calibration_rows}),
        "D_packet_count": len(dev_rows),
        "C_packet_count": len(calibration_rows),
        "labels_read": False,
        "scores_used_for_sampling": False,
        "signals_read": False,
    }
    return dev_rows, calibration_rows, receipt


def _ceil_div(numerator: int, denominator: int) -> int:
    return (numerator + denominator - 1) // denominator


def _image_token_estimate(width: int, height: int) -> int:
    """Qwen3.5 patch-grid estimate; exact image tokens await processor validation."""
    effective_patch = VISION_PATCH_SIZE * VISION_SPATIAL_MERGE
    return _ceil_div(width, effective_patch) * _ceil_div(height, effective_patch)


def estimate_request_tokens(
    candidates: Sequence[Candidate],
    *,
    sequence_length: int,
    arm: str,
) -> dict:
    """Pre-model token estimate using a text-byte upper bound and image patch grid."""
    if arm not in {"B2", "V0", "V1"}:
        raise ValueError(f"unsupported token-estimate arm {arm!r}")
    if sequence_length < WINDOW:
        raise ValueError("sequence_length is too short")
    candidate_rows = [
        {"candidate_id": item.candidate_id, "start": item.start, "end": item.end}
        for item in candidates
    ]
    candidate_table = _canonical_json(candidate_rows).decode("utf-8")
    text_bytes = len(SYSTEM_PROMPT.encode("utf-8"))
    text_bytes += len(
        ("Candidate intervals [start,end), sample indices:\n" + candidate_table).encode(
            "utf-8"
        )
    )
    image_count = 0
    image_tokens = 0
    if arm in {"B2", "V1"}:
        prefix = (
            "Numeric evidence (use only these reported measurements):\n"
            if arm == "B2"
            else "Numeric evidence (same frozen evidence as B2):\n"
        )
        text_bytes += len(prefix.encode("utf-8"))
        text_bytes += NUMERIC_EVIDENCE_FIXED_BYTES
        text_bytes += len(candidates) * NUMERIC_EVIDENCE_BYTES_PER_CANDIDATE
    if arm in {"V0", "V1"}:
        image_count += 1
        image_tokens += _image_token_estimate(*GLOBAL_IMAGE_SIZE)
        text_bytes += len("Whole-sequence chart:".encode("utf-8"))
    if arm == "V1":
        image_count += len(candidates)
        image_tokens += len(candidates) * _image_token_estimate(*LOCAL_IMAGE_SIZE)
        text_bytes += len(candidates) * len("Fixed local crop for C000000:".encode("utf-8"))

    image_marker_bound = image_count * IMAGE_MARKER_TOKEN_UPPER_BOUND
    total_upper = (
        text_bytes
        + CHAT_TEMPLATE_TOKEN_UPPER_BOUND
        + image_tokens
        + image_marker_bound
        + MAX_OUTPUT_TOKENS
    )
    return {
        "arm": arm,
        "text_token_upper_bound_utf8_bytes": int(text_bytes),
        "image_token_estimate": int(image_tokens),
        "image_marker_token_upper_bound": int(image_marker_bound),
        "chat_template_token_upper_bound": CHAT_TEMPLATE_TOKEN_UPPER_BOUND,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "total_token_estimate": int(total_upper),
        "max_model_len": MAX_MODEL_LEN,
        "fits": bool(total_upper <= MAX_MODEL_LEN),
        "image_count": image_count,
        "vision_patch_size": VISION_PATCH_SIZE,
        "vision_spatial_merge": VISION_SPATIAL_MERGE,
        "estimator": "UTF-8 byte upper bound for text; ceil(image_px/28) Qwen patch-grid estimate; includes fixed template/image/output reserves",
        "requires_processor_validation_before_G1": True,
    }


def _score_writer_pids() -> list[int]:
    """Find active HEADROOM score writers without inspecting their data."""
    active = []
    proc = Path("/proc")
    if not proc.is_dir():
        raise RuntimeError("cannot verify score-writer process state on this host")
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            command = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode(
                "utf-8", errors="replace"
            )
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if "headroom_run.py" in command:
            active.append(int(entry.name))
    return sorted(active)


def _score_file_snapshot(score_dir: Path, expected_series: set[str]) -> dict:
    files = sorted(score_dir.glob("*.npz"))
    by_stem = {path.stem: path for path in files}
    if set(by_stem) != expected_series:
        missing = sorted(expected_series - set(by_stem))
        extra = sorted(set(by_stem) - expected_series)
        raise RuntimeError(
            f"H0 score artifact set is incomplete: {len(missing)} missing, "
            f"{len(extra)} unexpected"
        )
    temporary = sorted(score_dir.glob("*.tmp.npz"))
    if temporary:
        raise RuntimeError(f"temporary score files remain: {len(temporary)}")
    members_missing = []
    for series, path in by_stem.items():
        try:
            with zipfile.ZipFile(path) as archive:
                names = set(archive.namelist())
        except (OSError, zipfile.BadZipFile) as exc:
            raise RuntimeError(f"invalid score archive for {series}") from exc
        if not {"H0_x30.npy", "starts.npy"}.issubset(names):
            members_missing.append(series)
    if members_missing:
        raise RuntimeError(
            f"H0 score archives lack required members: {members_missing[:5]}"
        )
    return {
        "file_count": len(files),
        "filename_set_sha256": hashlib.sha256(
            "\n".join(sorted(by_stem)).encode("utf-8")
        ).hexdigest(),
        "stat_by_series": {
            series: {
                "size": path.stat().st_size,
                "mtime_ns": path.stat().st_mtime_ns,
                "inode": path.stat().st_ino,
            }
            for series, path in sorted(by_stem.items())
        },
        "temporary_file_count": len(temporary),
        "required_npz_members_present": True,
    }


def assert_score_artifacts_stable(
    score_dir: Path, expected_series: set[str], *, settle_seconds: float = 2.0
) -> dict:
    """Check full-pool filenames/members and stable stats before reading scores."""
    active_before = _score_writer_pids()
    if active_before:
        raise RuntimeError(f"HEADROOM score writer(s) still active: {active_before}")
    first = _score_file_snapshot(score_dir, expected_series)
    time.sleep(settle_seconds)
    active_after = _score_writer_pids()
    second = _score_file_snapshot(score_dir, expected_series)
    if active_after:
        raise RuntimeError(f"HEADROOM score writer(s) appeared: {active_after}")
    if first["stat_by_series"] != second["stat_by_series"]:
        raise RuntimeError("H0 score file stats changed during stability check")
    return {
        "status": "PASS_COMPLETE_STABLE_READ_ONLY",
        "score_dir": str(score_dir),
        "file_count": second["file_count"],
        "expected_series_count": len(expected_series),
        "filename_set_sha256": second["filename_set_sha256"],
        "temporary_file_count": second["temporary_file_count"],
        "required_npz_members_present": second["required_npz_members_present"],
        "stable_for_seconds": settle_seconds,
        "active_score_writers_before": active_before,
        "active_score_writers_after": active_after,
        "evaluator_may_still_be_running": True,
        "score_file_stats": second["stat_by_series"],
    }


def _read_h0_x30(score_dir: Path, series: str, expected_length: int) -> np.ndarray:
    """Read only H0_x30; never access the label-derived metadata_json member."""
    path = score_dir / f"{series}.npz"
    with np.load(path, allow_pickle=False) as archive:
        scores = np.asarray(archive["H0_x30"], dtype=np.float64)
    if scores.ndim != 1 or len(scores) != expected_length or not np.isfinite(scores).all():
        raise RuntimeError(f"{series}: H0_x30 has invalid shape or values")
    return scores


def _candidate_digest(candidates: Sequence[Candidate]) -> str:
    rows = [
        {"candidate_id": item.candidate_id, "start": item.start, "end": item.end}
        for item in candidates
    ]
    return hashlib.sha256(_canonical_json(rows)).hexdigest()


def _packet_id(series: str, start: int, end: int) -> str:
    return "S8P-" + _sha256(f"{SEED}:{series}:{start}:{end}")[:16]


def _split_candidates(
    row: Mapping, candidates: Sequence[Candidate], *, max_model_len: int
) -> list[dict]:
    """Greedily split only at gaps that leave every candidate window intact."""
    if max_model_len != MAX_MODEL_LEN:
        raise ValueError(
            "max_model_len is part of the frozen estimator; draft a new manifest to change it"
        )
    chronological = sorted(candidates, key=lambda item: (item.start, item.end, item.candidate_id))
    chunks: list[list[Candidate]] = []
    current: list[Candidate] = []
    for candidate in chronological:
        trial = current + [candidate]
        if all(
            estimate_request_tokens(
                trial, sequence_length=int(row["T"]), arm=arm
            )["fits"]
            for arm in ("B2", "V0", "V1")
        ):
            current = trial
        else:
            if not current:
                raise RuntimeError(
                    f"{row['series']}: one candidate cannot fit the frozen token budget"
                )
            chunks.append(current)
            current = [candidate]
            if not all(
                estimate_request_tokens(
                    current, sequence_length=int(row["T"]), arm=arm
                )["fits"]
                for arm in ("B2", "V0", "V1")
            ):
                raise RuntimeError(
                    f"{row['series']}: one candidate cannot fit the frozen token budget"
                )
    if current or not chunks:
        chunks.append(current)

    if len(chunks) == 1:
        packets = [(0, int(row["T"]), list(candidates))]
    else:
        boundaries = []
        for left, right in zip(chunks, chunks[1:]):
            left_end = max(item.end for item in left)
            right_start = min(item.start for item in right)
            if left_end > right_start:
                raise RuntimeError(
                    f"{row['series']}: token overflow cannot be split without cutting candidates"
                )
            boundaries.append((left_end + right_start) // 2)
        edges = [0, *boundaries, int(row["T"])]
        packets = []
        for index, chunk in enumerate(chunks):
            start, end = edges[index], edges[index + 1]
            if any(item.start < start or item.end > end for item in chunk):
                raise RuntimeError(f"{row['series']}: split boundary cuts a candidate")
            packets.append((start, end, chunk))

    output = []
    for start, end, packet_candidates in packets:
        packet_candidates = sorted(
            packet_candidates, key=lambda item: item.candidate_id
        )
        token_estimates = {
            arm: estimate_request_tokens(
                packet_candidates, sequence_length=end - start, arm=arm
            )
            for arm in ("B2", "V0", "V1")
        }
        if not all(item["fits"] for item in token_estimates.values()):
            raise RuntimeError(f"{row['series']}: emitted packet exceeds token limit")
        output.append(
            {
                "packet_id": _packet_id(str(row["series"]), start, end),
                "series_id": str(row["series"]),
                "group_id": str(row["group_id"]),
                "stratum": str(row["stratum"]),
                "split": str(row["split"]),
                "segment_start": start,
                "segment_end": end,
                "segment_length": end - start,
                "source_sequence_length": int(row["T"]),
                "n_windows": int(row["n_windows"]),
                "crop": bool(row["crop"]),
                "candidate_count": len(packet_candidates),
                "empty_candidate_packet": len(packet_candidates) == 0,
                "candidates": [
                    {
                        "candidate_id": item.candidate_id,
                        "start": item.start,
                        "end": item.end,
                    }
                    for item in packet_candidates
                ],
                "candidate_list_sha256": _candidate_digest(packet_candidates),
                "token_estimates": token_estimates,
                "candidate_boundary_rule": (
                    "fixed 240-point intervals; score-ranked selector IDs; "
                    "if token split is needed, chronological greedy chunks cut only "
                    "between non-overlapping candidate windows"
                ),
            }
        )
    return output


def build_manifest(
    metadata_rows: Sequence[Mapping],
    score_dir: Path,
    *,
    data_dir: Path,
    prereg_sha256: str,
    settle_seconds: float = 2.0,
) -> dict:
    if len(metadata_rows) != EXPECTED_SERIES:
        raise ValueError(f"expected {EXPECTED_SERIES} pool rows, got {len(metadata_rows)}")
    expected_series = {str(row["series"]) for row in metadata_rows}
    expected_groups = {str(row["group_id"]) for row in metadata_rows}
    if len(expected_groups) != EXPECTED_GROUPS:
        raise ValueError(
            f"expected {EXPECTED_GROUPS} source groups, got {len(expected_groups)}"
        )

    # This readiness receipt is established before any score vector is loaded.
    score_receipt = assert_score_artifacts_stable(
        score_dir, expected_series, settle_seconds=settle_seconds
    )
    dev_rows, calibration_rows, selection_receipt = select_label_free_rows(
        metadata_rows
    )
    selected_rows = dev_rows + calibration_rows
    selected_score_hashes: dict[str, str] = {}
    selected_candidates: dict[str, list[Candidate]] = {}
    selected_signals: dict[str, np.ndarray] = {}
    for row in selected_rows:
        scores = _read_h0_x30(score_dir, row["series"], int(row["T"]))
        selected_score_hashes[row["series"]] = hashlib.sha256(
            scores.astype("<f8", copy=False).tobytes(order="C")
        ).hexdigest()
        selected_candidates[row["series"]] = select_fixed_candidates(scores)
        selected_signals[row["series"]] = _read_signal(
            data_dir, row["series"], int(row["T"]), bool(row["crop"])
        )

    # Confirm selected reads did not overlap an unexpected score rewrite.
    if _score_writer_pids():
        raise RuntimeError("a HEADROOM score writer appeared during manifest construction")
    post_read_snapshot = _score_file_snapshot(score_dir, expected_series)
    if post_read_snapshot["stat_by_series"] != score_receipt["score_file_stats"]:
        raise RuntimeError("H0 score files changed while building the manifest")
    score_receipt["unchanged_after_selected_score_reads"] = True

    packets = []
    for row in selected_rows:
        packets.extend(
            _split_candidates(
                row,
                selected_candidates[row["series"]],
                max_model_len=MAX_MODEL_LEN,
            )
        )
    for packet in packets:
        rendered = render_packet_images(
            selected_signals[packet["series_id"]],
            packet["candidates"],
            segment_start=packet["segment_start"],
            segment_end=packet["segment_end"],
        )
        global_png = rendered["global_chart_png"]
        crops = rendered["candidate_crop_pngs"]
        if _png_size(global_png) != GLOBAL_IMAGE_SIZE:
            raise RuntimeError("renderer produced an unexpected global chart size")
        if any(_png_size(payload) != LOCAL_IMAGE_SIZE for payload in crops.values()):
            raise RuntimeError("renderer produced an unexpected candidate crop size")
        packet["image_artifacts"] = {
            "global_chart_sha256": hashlib.sha256(global_png).hexdigest(),
            "global_chart_bytes": len(global_png),
            "candidate_crop_sha256": {
                candidate_id: hashlib.sha256(payload).hexdigest()
                for candidate_id, payload in sorted(crops.items())
            },
            "candidate_crop_bytes": {
                candidate_id: len(payload)
                for candidate_id, payload in sorted(crops.items())
            },
        }

    if _score_writer_pids():
        raise RuntimeError("a HEADROOM score writer appeared during manifest construction")
    post_read_snapshot = _score_file_snapshot(score_dir, expected_series)
    if post_read_snapshot["stat_by_series"] != score_receipt["score_file_stats"]:
        raise RuntimeError("H0 score files changed while building the manifest")
    score_receipt["unchanged_after_selected_score_reads_and_signal_rendering"] = True

    packet_ids = [item["packet_id"] for item in packets]
    if len(packet_ids) != len(set(packet_ids)):
        raise AssertionError("packet IDs are not unique")
    repeated_ids = seeded_repeat_ids(packet_ids, REPEAT_PACKET_COUNT)
    nonempty = sum(not item["empty_candidate_packet"] for item in packets)
    repeated_nonempty = sum(
        not next(item for item in packets if item["packet_id"] == packet_id)[
            "empty_candidate_packet"
        ]
        for packet_id in repeated_ids
    )
    call_count = (nonempty + repeated_nonempty) * 3
    call_budget = {
        "model_arms": ["B2", "V0", "V1"],
        "unique_packet_count": len(packets),
        "nonempty_unique_packet_count": nonempty,
        "repeat_packet_count": len(repeated_ids),
        "nonempty_repeat_packet_count": repeated_nonempty,
        "planned_requests": call_count,
        "maximum": 216,
        "passes": call_count <= 216,
    }

    metadata_digest_rows = sorted(
        [
            {
                "series": str(row["series"]),
                "group_id": str(row["group_id"]),
                "stratum": str(row["stratum"]),
                "T": int(row["T"]),
                "n_windows": int(row["n_windows"]),
                "crop": bool(row["crop"]),
            }
            for row in metadata_rows
        ],
        key=lambda item: item["series"],
    )
    return {
        "schema": "S8_VLM_PACKET_MANIFEST_V1",
        "manifest_status": (
            "FROZEN_CANDIDATE_MANIFEST_READY"
            if call_budget["passes"]
            else "STOP_CALL_BUDGET_EXCEEDED"
        ),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "implementation": {
            "builder_sha256": _file_sha256(Path(__file__)),
            "candidate_selector_sha256": _file_sha256(
                Path(__file__).with_name("g0_ledger.py")
            ),
            "packet_contract_sha256": _file_sha256(
                Path(__file__).with_name("packet_contract.py")
            ),
            "renderer_sha256": _file_sha256(
                Path(__file__).with_name("render_packet.py")
            ),
            "system_prompt_sha256": SYSTEM_PROMPT_HASH,
        },
        "prereg": {
            "file": "stage8/PREREG_S8_VLM.md",
            "sha256": prereg_sha256,
            "version": "v1",
        },
            "selection": {
            **selection_receipt,
            "metadata_pool_series_count": len(metadata_rows),
            "metadata_pool_group_count": len(expected_groups),
            "metadata_pool_sha256": hashlib.sha256(
                _canonical_json(metadata_digest_rows)
            ).hexdigest(),
            "labels_read_by_manifest_code": False,
            "label_files_opened_by_manifest_code": False,
            "signal_files_opened_before_sampling": False,
            "signal_files_read_after_selection_for_frozen_images": True,
            "metric_files_opened_by_manifest_code": False,
        },
        "score_artifact_receipt": {
            **score_receipt,
            "arm_read": "H0_x30 only",
            "selected_score_vectors_read": sorted(selected_score_hashes),
            "selected_h0_x30_vector_sha256": selected_score_hashes,
            "label_derived_metadata_json_member_read": False,
            "owner_reported_full_evaluation_and_preflight_pass": True,
            "preflight_json_opened_by_manifest_code": False,
        },
        "packetization": {
            "candidate_selector": "stage8/agents/S8_VLM/g0_ledger.py::select_fixed_candidates",
            "window": WINDOW,
            "stride": STRIDE,
            "nms_start_distance": NMS_DISTANCE,
            "candidate_fraction_percent": CANDIDATE_FRACTION_PERCENT,
            "global_image_size_px": list(GLOBAL_IMAGE_SIZE),
            "local_image_size_px": list(LOCAL_IMAGE_SIZE),
            "system_prompt_sha256": SYSTEM_PROMPT_HASH,
            "renderer": {
                "file": "stage8/agents/S8_VLM/render_packet.py",
                "sha256": hashlib.sha256(
                    Path(__file__).with_name("render_packet.py").read_bytes()
                ).hexdigest(),
                "pillow_version": _pillow_version(),
                "global_size_px": list(GLOBAL_SIZE),
                "local_size_px": list(LOCAL_SIZE),
                "image_hashes_frozen": True,
            },
            "continuous_segment_rule": (
                "start with each full sequence; if any model arm exceeds the frozen "
                "token estimate, greedily split chronologically and only at gaps "
                "that do not cut candidate windows; never discard a candidate"
            ),
            "max_model_len": MAX_MODEL_LEN,
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "token_estimator": {
                "vision_patch_size": VISION_PATCH_SIZE,
                "spatial_merge": VISION_SPATIAL_MERGE,
                "image_token_formula": "ceil(width/28)*ceil(height/28)",
                "text_token_bound": "UTF-8 byte count plus 128 fixed bytes and 384 bytes per candidate numeric-evidence record",
                "chat_template_reserve": CHAT_TEMPLATE_TOKEN_UPPER_BOUND,
                "image_marker_reserve_per_image": IMAGE_MARKER_TOKEN_UPPER_BOUND,
                "output_reserve": MAX_OUTPUT_TOKENS,
                "processor_validation_required_before_G1": True,
            },
            "base_sequence_count_D": len(dev_rows),
            "base_sequence_count_C": len(calibration_rows),
            "final_packet_count_D": sum(item["split"] == "D" for item in packets),
            "final_packet_count_C": sum(item["split"] == "C" for item in packets),
            "repeat_packet_ids": repeated_ids,
            "packets": packets,
            "call_budget": call_budget,
        },
        "information_state": {
            "manifest_builder_reads_no_labels": True,
            "selection_is_independent_of_labels": True,
            "operator_had_pre_manifest_partial_label_output_exposure": True,
            "pre_manifest_exposure": (
                "At 2026-12-11T15:02:48+08:00, a prior progress-log read exposed "
                "one completed series row with n_events=2; recorded in the "
                "HEADROOM information-state ledger and must be disclosed in G0_REPORT."
            ),
            "owner_reported_HEADROOM_preflight_PASS_at_manifest_run": True,
            "preflight_values_not_read_for_packet_selection": True,
            "no_model_responses_or_VLM_calls_seen": True,
        },
    }


def _load_metadata_pool(headroom_code_dir: Path) -> list[dict]:
    headroom_dir = headroom_code_dir.resolve()
    stage6_dir = headroom_dir.parents[1]
    geo_dir = stage6_dir / "agents/S6_GEO"
    for code_dir in (headroom_dir, geo_dir):
        if str(code_dir) not in sys.path:
            sys.path.insert(0, str(code_dir))
    if not (geo_dir / "geo_run.py").is_file():
        raise FileNotFoundError(f"missing metadata pool reader: {geo_dir / 'geo_run.py'}")
    import geo_run  # imported only after constraining the path to the HEADROOM checkout

    pool = geo_run.load_pool()  # metadata-only P5 reader; no labels/signals/scores
    return pool[
        ["series", "group_id", "stratum", "T", "n_windows", "crop"]
    ].to_dict(orient="records")


def _read_signal(
    data_dir: Path, series: str, expected_length: int, crop: bool
) -> np.ndarray:
    """Read the raw Data column after selection; never access label files."""
    import pandas as pd

    frame = pd.read_csv(data_dir / f"{series}.csv", usecols=["Data"])
    values = frame["Data"].to_numpy(dtype=np.float64)
    if crop:
        values = values[:40_000]
    if (
        values.ndim != 1
        or len(values) != expected_length
        or not np.isfinite(values).all()
    ):
        raise RuntimeError(f"{series}: raw signal length/data do not match metadata")
    return values


def _png_size(payload: bytes) -> tuple[int, int]:
    if len(payload) < 24 or payload[:8] != b"\x89PNG\r\n\x1a\n":
        raise RuntimeError("renderer returned invalid PNG bytes")
    return int.from_bytes(payload[16:20], "big"), int.from_bytes(payload[20:24], "big")


def _pillow_version() -> str:
    import PIL

    return str(PIL.__version__)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--headroom-code",
        type=Path,
        default=Path.home()
        / "geo_pilot/research/core_synthesis_2026_12_02/stage6/agents/S6_HEADROOM",
    )
    parser.add_argument(
        "--score-dir",
        type=Path,
        default=Path.home() / "geo_pilot/headroom_a1_full/scores",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path.home()
        / "geo_pilot/core2612/S4_MAIN/lab_remote/sp/data/tsbadu/TSB-AD-U",
    )
    parser.add_argument("--prereg-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--settle-seconds", type=float, default=2.0)
    args = parser.parse_args()

    rows = _load_metadata_pool(args.headroom_code)
    manifest = build_manifest(
        rows,
        args.score_dir,
        data_dir=args.data_dir,
        prereg_sha256=args.prereg_sha256,
        settle_seconds=args.settle_seconds,
    )
    encoded = json.dumps(
        manifest, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False
    ).encode("utf-8") + b"\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(encoded)
    digest = hashlib.sha256(encoded).hexdigest()
    args.output.with_suffix(args.output.suffix + ".sha256").write_text(
        f"{digest}  {args.output.name}\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": manifest["manifest_status"],
                "manifest": str(args.output),
                "sha256": digest,
                "base_D": manifest["packetization"]["base_sequence_count_D"],
                "base_C": manifest["packetization"]["base_sequence_count_C"],
                "final_D": manifest["packetization"]["final_packet_count_D"],
                "final_C": manifest["packetization"]["final_packet_count_C"],
                "calls": manifest["packetization"]["call_budget"]["planned_requests"],
                "score_files": manifest["score_artifact_receipt"]["file_count"],
            },
            sort_keys=True,
        )
    )
    return 0 if manifest["packetization"]["call_budget"]["passes"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

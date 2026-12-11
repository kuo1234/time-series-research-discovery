#!/usr/bin/env python3
"""Build the label-blind S8-A1 recall candidate manifest v2.

The 64 packet identities and D/C split are inherited unchanged from frozen
manifest v1. For each packet, the candidate union is the 5%-budget selector
output; the first layer is the 1%-budget prefix and the second layer is the
remaining 5%-selected candidates. This builder never opens labels or metrics.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Mapping, Sequence

import numpy as np

import build_packet_manifest as v1
from g0_ledger import Candidate, CANDIDATE_FRACTION_PERCENT, select_fixed_candidates
from packet_contract import MAX_OUTPUT_TOKENS, MODEL_ID, MODEL_REVISION, REPEAT_PACKET_COUNT
from render_packet import GLOBAL_SIZE, LOCAL_SIZE, render_packet_images

TIER1_PERCENT = CANDIDATE_FRACTION_PERCENT
TIER2_SELECTOR_PERCENT = 5.0
MAX_MODEL_LEN = v1.MAX_MODEL_LEN
ARMS = ("B2", "V0", "V1")


def _canonical_json(value) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _candidate_rows(candidates: Sequence[Candidate]) -> list[dict]:
    return [
        {
            "candidate_id": str(item.candidate_id),
            "start": int(item.start),
            "end": int(item.end),
        }
        for item in candidates
    ]


def _candidate_hash(candidates: Sequence[Candidate]) -> str:
    return hashlib.sha256(_canonical_json(_candidate_rows(candidates))).hexdigest()


def _layer_hash(candidates: Sequence[Candidate], tier: str) -> str:
    return hashlib.sha256(
        _canonical_json(
            [
                {**row, "tier": tier}
                for row in _candidate_rows(candidates)
            ]
        )
    ).hexdigest()


def build_candidate_layers(
    tier1: Sequence[Candidate], tier5: Sequence[Candidate]
) -> tuple[list[Candidate], list[Candidate], list[dict]]:
    """Return the unchanged 1% layer and exactly the 5%-minus-1% layer.

    The fixed score ranking/NMS means 1% candidates must be an exact prefix of
    the 5% selection. Fail closed if that selector invariant is violated.
    """
    if not tier1 or not tier5:
        raise ValueError("both selector layers must contain at least one candidate")
    tier1_intervals = [(item.start, item.end) for item in tier1]
    tier5_intervals = [(item.start, item.end) for item in tier5]
    if len(set(tier1_intervals)) != len(tier1_intervals):
        raise ValueError("tier 1 contains duplicate candidate intervals")
    if len(set(tier5_intervals)) != len(tier5_intervals):
        raise ValueError("tier 5 contains duplicate candidate intervals")
    if len(tier5) < len(tier1):
        raise ValueError("5% selector returned fewer candidates than the 1% selector")
    for rank, candidate in enumerate(tier1):
        expanded = tier5[rank]
        if (
            (candidate.start, candidate.end) != (expanded.start, expanded.end)
            or candidate.candidate_id != expanded.candidate_id
        ):
            raise ValueError(
                "1% selector is not an exact prefix of the 5% selector output"
            )

    tier1_intervals_set = set(tier1_intervals)
    tier2 = [
        candidate
        for candidate in tier5
        if (candidate.start, candidate.end) not in tier1_intervals_set
    ]
    if len(tier1) + len(tier2) != len(tier5):
        raise AssertionError("candidate union does not equal the 5% selector output")
    rows = [
        {
            **_candidate_rows([candidate])[0],
            "tier": "T1" if (candidate.start, candidate.end) in tier1_intervals_set else "T2",
        }
        for candidate in tier5
    ]
    if len({row["candidate_id"] for row in rows}) != len(rows):
        raise ValueError("candidate IDs collide across frozen layers")
    return list(tier1), tier2, rows


def _verify_parent_manifest(
    parent_path: Path, expected_sha256: str
) -> tuple[dict, dict]:
    contents = parent_path.read_bytes()
    actual = hashlib.sha256(contents).hexdigest()
    if actual != expected_sha256:
        raise RuntimeError(
            f"parent manifest SHA mismatch: expected {expected_sha256}, got {actual}"
        )
    sidecar = parent_path.with_suffix(parent_path.suffix + ".sha256")
    if sidecar.is_file() and sidecar.read_text(encoding="utf-8").split()[0] != actual:
        raise RuntimeError("parent manifest SHA sidecar mismatch")
    parent = json.loads(contents)
    if parent.get("manifest_status") != "FROZEN_CANDIDATE_MANIFEST_READY":
        raise RuntimeError("parent manifest v1 is not frozen/ready")
    packetization = parent["packetization"]
    packets = packetization["packets"]
    if len(packets) != 64:
        raise RuntimeError(f"expected 64 frozen packets, found {len(packets)}")
    if (
        packetization["base_sequence_count_D"] != 48
        or packetization["base_sequence_count_C"] != 16
        or packetization["final_packet_count_D"] != 48
        or packetization["final_packet_count_C"] != 16
    ):
        raise RuntimeError("parent D/C packet allocation is not the frozen 48/16 split")
    packet_ids = [str(packet["packet_id"]) for packet in packets]
    if len(set(packet_ids)) != 64:
        raise RuntimeError("parent packet IDs are not unique")
    repeats = packetization["repeat_packet_ids"]
    if len(repeats) != REPEAT_PACKET_COUNT or not set(repeats) <= set(packet_ids):
        raise RuntimeError("parent repeat packet IDs are invalid")
    return parent, {"sha256": actual, "packet_count": len(packets)}


def _verify_metadata_identity(parent: Mapping, metadata_rows: Sequence[Mapping]) -> str:
    rows = sorted(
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
        key=lambda row: row["series"],
    )
    actual = hashlib.sha256(_canonical_json(rows)).hexdigest()
    expected = parent["selection"]["metadata_pool_sha256"]
    if actual != expected:
        raise RuntimeError("P5 metadata pool differs from frozen manifest v1")
    if len(metadata_rows) != 511 or len({row["group_id"] for row in rows}) != 381:
        raise RuntimeError("P5 metadata pool must remain 511 sequences / 381 groups")
    return actual


def _validate_packet_metadata(packet: Mapping, by_series: Mapping[str, Mapping]) -> None:
    series = str(packet["series_id"])
    if series not in by_series:
        raise RuntimeError(f"parent packet sequence missing from P5 metadata: {series}")
    row = by_series[series]
    expected = {
        "group_id": str(row["group_id"]),
        "stratum": str(row["stratum"]),
        "source_sequence_length": int(row["T"]),
        "n_windows": int(row["n_windows"]),
        "crop": bool(row["crop"]),
    }
    for key, value in expected.items():
        if packet[key] != value:
            raise RuntimeError(f"{packet['packet_id']}: frozen metadata mismatch for {key}")
    if (
        int(packet["segment_start"]) != 0
        or int(packet["segment_end"]) != int(row["T"])
        or int(packet["segment_length"]) != int(row["T"])
    ):
        raise RuntimeError(f"{packet['packet_id']}: A1 requires the unchanged full sequence")


def build_recall_manifest_v2(
    *,
    parent_manifest_path: Path,
    parent_manifest_sha256: str,
    prereg_sha256: str,
    headroom_code: Path,
    score_dir: Path,
    data_dir: Path,
    settle_seconds: float = 2.0,
) -> dict:
    started = time.monotonic()
    parent, parent_receipt = _verify_parent_manifest(
        parent_manifest_path, parent_manifest_sha256
    )
    metadata_rows = v1._load_metadata_pool(headroom_code)
    metadata_sha256 = _verify_metadata_identity(parent, metadata_rows)
    by_series = {str(row["series"]): row for row in metadata_rows}
    expected_series = set(by_series)
    score_receipt = v1.assert_score_artifacts_stable(
        score_dir, expected_series, settle_seconds=settle_seconds
    )

    packets = []
    score_vector_hashes = {}
    image_hash_counts = {"global": 0, "local": 0}
    for parent_packet in parent["packetization"]["packets"]:
        _validate_packet_metadata(parent_packet, by_series)
        series = str(parent_packet["series_id"])
        source_length = int(parent_packet["source_sequence_length"])
        scores = v1._read_h0_x30(score_dir, series, source_length)
        score_vector_hashes[series] = hashlib.sha256(
            scores.astype("<f8", copy=False).tobytes(order="C")
        ).hexdigest()
        tier1 = select_fixed_candidates(
            scores, fraction_percent=TIER1_PERCENT
        )
        tier5 = select_fixed_candidates(
            scores, fraction_percent=TIER2_SELECTOR_PERCENT
        )
        tier1, tier2, union_rows = build_candidate_layers(tier1, tier5)
        if _candidate_hash(tier1) != parent_packet["candidate_list_sha256"]:
            raise RuntimeError(
                f"{parent_packet['packet_id']}: layer-1 candidates differ from frozen v1"
            )
        parent_rows = [
            {
                "candidate_id": str(item["candidate_id"]),
                "start": int(item["start"]),
                "end": int(item["end"]),
            }
            for item in parent_packet["candidates"]
        ]
        if parent_rows != _candidate_rows(tier1):
            raise RuntimeError(
                f"{parent_packet['packet_id']}: layer-1 candidate order differs from v1"
            )

        estimates = {
            arm: v1.estimate_request_tokens(
                tier5,
                sequence_length=int(parent_packet["segment_length"]),
                arm=arm,
            )
            for arm in ARMS
        }
        signal = v1._read_signal(
            data_dir,
            series,
            source_length,
            bool(parent_packet["crop"]),
        )
        rendered = render_packet_images(
            signal,
            union_rows,
            segment_start=int(parent_packet["segment_start"]),
            segment_end=int(parent_packet["segment_end"]),
        )
        global_png = rendered["global_chart_png"]
        crops = rendered["candidate_crop_pngs"]
        if v1._png_size(global_png) != GLOBAL_SIZE:
            raise RuntimeError(f"{parent_packet['packet_id']}: global image size mismatch")
        if set(crops) != {row["candidate_id"] for row in union_rows}:
            raise RuntimeError(f"{parent_packet['packet_id']}: local crop set mismatch")
        if any(v1._png_size(payload) != LOCAL_SIZE for payload in crops.values()):
            raise RuntimeError(f"{parent_packet['packet_id']}: local image size mismatch")
        image_hash_counts["global"] += 1
        image_hash_counts["local"] += len(crops)

        packet = {
            "packet_id": str(parent_packet["packet_id"]),
            "parent_packet_id": str(parent_packet["packet_id"]),
            "series_id": series,
            "group_id": str(parent_packet["group_id"]),
            "stratum": str(parent_packet["stratum"]),
            "split": str(parent_packet["split"]),
            "segment_start": int(parent_packet["segment_start"]),
            "segment_end": int(parent_packet["segment_end"]),
            "segment_length": int(parent_packet["segment_length"]),
            "source_sequence_length": source_length,
            "n_windows": int(parent_packet["n_windows"]),
            "crop": bool(parent_packet["crop"]),
            "tier1_budget_percent": TIER1_PERCENT,
            "tier5_selector_budget_percent": TIER2_SELECTOR_PERCENT,
            "k_fixed_output_count": len(tier1),
            "tier1_candidate_count": len(tier1),
            "tier2_candidate_count": len(tier2),
            "candidate_count_union": len(union_rows),
            "empty_candidate_packet": len(union_rows) == 0,
            "tier1_candidates": _candidate_rows(tier1),
            "tier2_candidates": _candidate_rows(tier2),
            "candidates": union_rows,
            "tier1_candidate_list_sha256": _candidate_hash(tier1),
            "tier2_candidate_list_sha256": _candidate_hash(tier2),
            "tier2_membership_sha256": _layer_hash(tier2, "T2"),
            "union_candidate_list_sha256": _candidate_hash(tier5),
            "union_layered_list_sha256": hashlib.sha256(
                _canonical_json(union_rows)
            ).hexdigest(),
            "parent_tier1_candidate_list_sha256": str(
                parent_packet["candidate_list_sha256"]
            ),
            "token_estimates": estimates,
            "image_artifacts": {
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
            },
        }
        packets.append(packet)

    if v1._score_writer_pids():
        raise RuntimeError("a HEADROOM score writer appeared during v2 construction")
    final_snapshot = v1._score_file_snapshot(score_dir, expected_series)
    if final_snapshot["stat_by_series"] != score_receipt["score_file_stats"]:
        raise RuntimeError("H0 score files changed while building recall manifest v2")
    score_receipt["unchanged_after_selected_score_reads_and_image_rendering"] = True

    if len(packets) != 64:
        raise AssertionError("v2 changed the frozen packet count")
    if [item["packet_id"] for item in packets] != [
        item["packet_id"] for item in parent["packetization"]["packets"]
    ]:
        raise AssertionError("v2 changed packet identity/order")
    if [item["split"] for item in packets].count("D") != 48 or [
        item["split"] for item in packets
    ].count("C") != 16:
        raise AssertionError("v2 changed the frozen D/C packet split")
    if any(
        item["candidate_count_union"]
        != item["tier1_candidate_count"] + item["tier2_candidate_count"]
        for item in packets
    ):
        raise AssertionError("tier union arithmetic failed")

    repeat_ids = list(parent["packetization"]["repeat_packet_ids"])
    nonempty = sum(item["candidate_count_union"] > 0 for item in packets)
    repeat_nonempty = sum(
        next(packet for packet in packets if packet["packet_id"] == packet_id)[
            "candidate_count_union"
        ]
        > 0
        for packet_id in repeat_ids
    )
    planned_calls = 3 * (nonempty + repeat_nonempty)
    max_by_arm = {
        arm: max(packet["token_estimates"][arm]["total_token_estimate"] for packet in packets)
        for arm in ARMS
    }
    over_limit_by_arm = {
        arm: sum(not packet["token_estimates"][arm]["fits"] for packet in packets)
        for arm in ARMS
    }
    created = datetime.now(timezone.utc).isoformat(timespec="seconds").replace(
        "+00:00", "Z"
    )
    return {
        "schema": "S8_VLM_RECALL_PACKET_MANIFEST_V2",
        "manifest_status": "RECALL_CANDIDATE_MANIFEST_V2_READY_FOR_COMMIT",
        "created_utc": created,
        "purpose": (
            "Label-blind S8-A1 candidate-union freeze. This manifest does not "
            "authorize G0-prime or any model request before owner commit."
        ),
        "parent_manifest": {
            "path": str(parent_manifest_path),
            "sha256": parent_receipt["sha256"],
            "schema": parent["schema"],
            "packet_count_preserved": parent_receipt["packet_count"],
        },
        "prereg": {
            "file": "stage8/PREREG_S8_VLM.md",
            "commit": "8a5476d",
            "amendment": "S8-A1",
            "sha256": prereg_sha256,
        },
        "implementation": {
            "builder_sha256": _file_sha256(Path(__file__)),
            "base_manifest_builder_sha256": _file_sha256(
                Path(__file__).with_name("build_packet_manifest.py")
            ),
            "candidate_selector_sha256": _file_sha256(
                Path(__file__).with_name("g0_ledger.py")
            ),
            "packet_contract_sha256": _file_sha256(
                Path(__file__).with_name("packet_contract.py")
            ),
            "renderer_sha256": _file_sha256(
                Path(__file__).with_name("render_packet.py")
            ),
        },
        "information_state": {
            "labels_read": False,
            "label_files_opened": False,
            "metrics_read": False,
            "score_members_read": ["H0_x30 only"],
            "headroom_metadata_json_member_read": False,
            "selection_uses_labels_or_metrics": False,
            "selected_raw_signal_read_after_score_only_selection": True,
            "score_vector_sha256_by_series": score_vector_hashes,
        },
        "selection": {
            "metadata_pool_sha256": metadata_sha256,
            "packet_ids_inherited_unchanged": True,
            "D_packet_count": 48,
            "C_packet_count": 16,
            "D_group_count": 36,
            "C_group_count": 12,
            "D_C_group_ids_disjoint": True,
            "repeat_packet_ids": repeat_ids,
            "candidate_layer_rule": (
                "tier1 = the frozen 1%-budget selector result; tier2 = the "
                "5%-budget selector result minus tier1 by interval; tier1 must be "
                "an exact ID/interval prefix of the 5% result; union equals all "
                "5%-selected candidates"
            ),
        },
        "score_artifact_receipt": {
            **score_receipt,
            "arm_read": "H0_x30 only",
            "selected_score_vector_count": len(score_vector_hashes),
            "selected_score_vectors_read": sorted(score_vector_hashes),
            "label_derived_metadata_json_member_read": False,
        },
        "packetization": {
            "candidate_selector": "stage8/agents/S8_VLM/g0_ledger.py::select_fixed_candidates",
            "window": 240,
            "stride": 60,
            "nms_start_distance": 120,
            "tier1_candidate_fraction_percent": TIER1_PERCENT,
            "tier2_selector_fraction_percent": TIER2_SELECTOR_PERCENT,
            "tier2_is_5pct_selector_minus_tier1": True,
            "fixed_k_per_packet": True,
            "k_definition": "number of first-layer (1% selector) candidates in that packet",
            "union_equals_5pct_selector_result": True,
            "global_image_size_px": list(GLOBAL_SIZE),
            "local_image_size_px": list(LOCAL_SIZE),
            "renderer": {
                "file": "stage8/agents/S8_VLM/render_packet.py",
                "sha256": _file_sha256(
                    Path(__file__).with_name("render_packet.py")
                ),
                "global_chart_count": image_hash_counts["global"],
                "local_crop_count": image_hash_counts["local"],
                "image_hashes_frozen": True,
            },
            "token_estimator": {
                "source": "build_packet_manifest.py::estimate_request_tokens",
                "reference_max_model_len": MAX_MODEL_LEN,
                "max_output_tokens_reserved": MAX_OUTPUT_TOKENS,
                "arms": list(ARMS),
                "per_packet_all_candidate_estimates_included": True,
                "estimate_contract": (
                    "Comparison estimate using the v1 system-prompt byte count, "
                    "candidate table, numeric-evidence byte budget, image patch grid, "
                    "and 192-token output reserve; this is not the unfrozen G1-prime "
                    "exact-k prompt/output schema."
                ),
                "fixed_k_or_tier_instruction_overhead_included": False,
                "processor_validation_required_before_G1_prime": True,
                "note": (
                    "Estimates include all union candidate rows and all one-per-candidate "
                    "V1 local crops under the existing 1024x512/512x256 image dimensions. "
                    "They are sizing estimates only. Over-limit packets are reported, "
                    "not split and not reduced; prompt/output schema, max-model-len or "
                    "other token handling remains to be frozen before G1-prime."
                ),
                "maximum_total_tokens_by_arm": max_by_arm,
                "packets_over_reference_max_model_len_by_arm": over_limit_by_arm,
                "all_packets_fit_reference_max_model_len": not any(
                    over_limit_by_arm.values()
                ),
            },
            "base_packet_count": len(packets),
            "final_packet_count": len(packets),
            "final_packet_count_D": 48,
            "final_packet_count_C": 16,
            "tier1_candidate_total": sum(
                packet["tier1_candidate_count"] for packet in packets
            ),
            "tier2_candidate_total": sum(
                packet["tier2_candidate_count"] for packet in packets
            ),
            "union_candidate_total": sum(
                packet["candidate_count_union"] for packet in packets
            ),
            "max_k_per_packet": max(packet["k_fixed_output_count"] for packet in packets),
            "max_union_candidates_per_packet": max(
                packet["candidate_count_union"] for packet in packets
            ),
            "repeat_packet_ids": repeat_ids,
            "call_budget": {
                "model_arms": list(ARMS),
                "unique_packet_count": len(packets),
                "nonempty_unique_packet_count": nonempty,
                "repeat_packet_count": len(repeat_ids),
                "nonempty_repeat_packet_count": repeat_nonempty,
                "planned_requests": planned_calls,
                "maximum": 216,
                "passes": planned_calls <= 216,
            },
            "packets": packets,
        },
        "build_runtime_seconds": round(time.monotonic() - started, 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent-manifest", type=Path, required=True)
    parser.add_argument("--parent-sha256", required=True)
    parser.add_argument("--prereg-sha256", required=True)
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
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--settle-seconds", type=float, default=2.0)
    args = parser.parse_args()
    manifest = build_recall_manifest_v2(
        parent_manifest_path=args.parent_manifest,
        parent_manifest_sha256=args.parent_sha256,
        prereg_sha256=args.prereg_sha256,
        headroom_code=args.headroom_code,
        score_dir=args.score_dir,
        data_dir=args.data_dir,
        settle_seconds=args.settle_seconds,
    )
    encoded = json.dumps(
        manifest, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False
    ).encode("utf-8") + b"\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_bytes(encoded)
    os.replace(temporary, args.output)
    digest = hashlib.sha256(encoded).hexdigest()
    sidecar = args.output.with_suffix(args.output.suffix + ".sha256")
    sidecar.write_text(f"{digest}  {args.output.name}\n", encoding="utf-8")
    packetization = manifest["packetization"]
    print(
        json.dumps(
            {
                "status": manifest["manifest_status"],
                "manifest": str(args.output),
                "sha256": digest,
                "D_packets": packetization["final_packet_count_D"],
                "C_packets": packetization["final_packet_count_C"],
                "tier1_candidates": packetization["tier1_candidate_total"],
                "tier2_candidates": packetization["tier2_candidate_total"],
                "union_candidates": packetization["union_candidate_total"],
                "max_k": packetization["max_k_per_packet"],
                "max_union": packetization["max_union_candidates_per_packet"],
                "max_tokens": packetization["token_estimator"][
                    "maximum_total_tokens_by_arm"
                ],
                "over_limit_packets": packetization["token_estimator"][
                    "packets_over_reference_max_model_len_by_arm"
                ],
                "planned_requests": packetization["call_budget"]["planned_requests"],
                "score_files": manifest["score_artifact_receipt"]["file_count"],
                "labels_read": manifest["information_state"]["labels_read"],
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0 if packetization["call_budget"]["passes"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

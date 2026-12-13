#!/usr/bin/env python3
"""Analyze a completed frozen S8-A4 G1-prime call log."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics

import numpy as np


BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 20261213
MODEL_ARMS = ("B2", "V0", "V1")
ALL_ARMS = ("B0", "B1_prime", *MODEL_ARMS)
STRATA = ("UCR", "MULTI", "NONUCR")
A5_INTERPRETATION = (
    "V1 − B2 是「加入圖像證據的整套效果」，不是等資訊條件下的純視覺優勢。",
    "V1 − V0 同時增加了局部圖與數值證據。",
    "通過只代表探索性的可行性，不代表方法優勢或論文新意。",
)
A5_ORACLE_SCOPE = "固定候選聯集、固定 k、唯一事件召回下標籤知情的最佳化，不是普遍的上限。"
A5_ZERO_DELETION = "觀察到 0 次錯刪，不代表母體風險為 0。"
EXPECTED_MANIFEST_SHA256 = (
    "1dcb6650344f2a027629f75638899b4e2e54373620c10e8c3b8e5b070aebad94"
)
G0P_SHA256 = "1178249099062aada7af53b0f0a5e3f063b88d2fdc437269913ff2cba768f9c5"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def candidate_event_hits(candidate_rows, selected_ids, event_count: int) -> list[bool]:
    selected = set(selected_ids)
    if len(selected) != len(selected_ids):
        raise ValueError("duplicate selected candidate IDs")
    hits = [False] * event_count
    known_ids = set()
    for row in candidate_rows:
        candidate_id = str(row["candidate_id"])
        if candidate_id in known_ids:
            raise ValueError(f"duplicate candidate ID in G0-prime row: {candidate_id}")
        known_ids.add(candidate_id)
        if candidate_id not in selected:
            continue
        interval = row.get("event_index_range")
        if interval is None:
            continue
        left, right = map(int, interval)
        if not (0 <= left <= right < event_count):
            raise ValueError(f"invalid event-index interval: {interval!r}")
        for index in range(left, right + 1):
            hits[index] = True
    unknown = selected - known_ids
    if unknown:
        raise ValueError(f"selected IDs absent from candidate list: {sorted(unknown)}")
    return hits


def bootstrap_mean_ci(values, *, seed=BOOTSTRAP_SEED, replicates=BOOTSTRAP_REPLICATES):
    values = np.asarray(list(values), dtype=float)
    if values.size == 0:
        return None
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, values.size, size=(replicates, values.size))
    draws = values[indices].mean(axis=1)
    return {
        "lower_95": float(np.quantile(draws, 0.025)),
        "upper_95": float(np.quantile(draws, 0.975)),
        "replicates": int(replicates),
        "seed": int(seed),
        "clusters": int(values.size),
        "method": "group-cluster percentile bootstrap; resample groups with replacement",
    }


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _group_recall_by_arm(packet_rows, hit_vectors, *, arms=ALL_ARMS):
    by_group_arm = defaultdict(lambda: defaultdict(list))
    for packet in packet_rows:
        packet_id = packet["packet_id"]
        event_count = int(packet["event_count"])
        if event_count == 0:
            continue
        for arm in arms:
            hits = hit_vectors[(packet_id, arm)]
            by_group_arm[str(packet["group_id"])][arm].append(
                sum(hits) / event_count
            )
    return {
        group: {
            arm: float(statistics.mean(values))
            for arm, values in arm_values.items()
            if values
        }
        for group, arm_values in by_group_arm.items()
    }


def _effect(group_rows, arm_a: str, arm_b: str):
    paired = [
        row[arm_a] - row[arm_b]
        for row in group_rows.values()
        if arm_a in row and arm_b in row
    ]
    point = float(statistics.mean(paired)) if paired else None
    return {
        "group_equal_difference": point,
        "ci_95": bootstrap_mean_ci(paired),
        "groups": len(paired),
        "contrast": f"{arm_a} - {arm_b}",
    }


def _recall_turnover(packet_rows, hit_vectors, *, arms=ALL_ARMS):
    """Decompose recall differences on the same event and group denominators."""
    report = {}
    for arm in arms:
        groups = defaultdict(list)
        affected_groups = set()
        pooled_events = pooled_added = pooled_lost = baseline_hits = 0
        for packet in packet_rows:
            packet_id = packet["packet_id"]
            baseline = hit_vectors[(packet_id, "B0")]
            selected = hit_vectors[(packet_id, arm)]
            added = sum(not before and after for before, after in zip(baseline, selected))
            lost = sum(before and not after for before, after in zip(baseline, selected))
            group = packet["group_id"]
            events = len(baseline)
            groups[group].append((events, added, lost))
            if lost:
                affected_groups.add(group)
            pooled_events += events
            pooled_added += added
            pooled_lost += lost
            baseline_hits += sum(baseline)

        def group_equal(column, *, rate):
            means = []
            for rows in groups.values():
                values = (
                    [row[column] / row[0] for row in rows if row[0]]
                    if rate else [row[column] for row in rows]
                )
                if values:
                    means.append(statistics.mean(values))
            return statistics.mean(means) if means else None

        added_rate = group_equal(1, rate=True)
        lost_rate = group_equal(2, rate=True)
        report[arm] = {
            "group_equal": {
                "added_hits_mean_per_packet": group_equal(1, rate=False),
                "lost_hits_mean_per_packet": group_equal(2, rate=False),
                "added_hit_rate": added_rate,
                "lost_hit_rate": lost_rate,
                "net_recall_change": added_rate - lost_rate if added_rate is not None else None,
            },
            "pooled": {
                "events": pooled_events,
                "added_hits": pooled_added,
                "lost_hits": pooled_lost,
                "net_hits": pooled_added - pooled_lost,
                "net_recall_change": (
                    (pooled_added - pooled_lost) / pooled_events if pooled_events else None
                ),
            },
            "r_del_prime_counts": {
                "numerator": pooled_lost,
                "denominator": baseline_hits,
                "affected_groups": len(affected_groups),
            },
        }
    return {"packets": len(packet_rows), "groups": len(groups), "arms": report}


def _r_del_by_group(packet_rows, hit_vectors):
    by_group = defaultdict(lambda: [0, 0])
    raw_deleted = raw_baseline_hits = 0
    for packet in packet_rows:
        packet_id = packet["packet_id"]
        baseline = hit_vectors[(packet_id, "B0")]
        selected = hit_vectors[(packet_id, "V1")]
        for base_hit, selected_hit in zip(baseline, selected):
            if base_hit:
                raw_baseline_hits += 1
                by_group[str(packet["group_id"])][1] += 1
                if not selected_hit:
                    raw_deleted += 1
                    by_group[str(packet["group_id"])][0] += 1
    group_rates = [
        deleted / baseline
        for deleted, baseline in by_group.values()
        if baseline
    ]
    point = float(statistics.mean(group_rates)) if group_rates else None
    ci = (
        bootstrap_mean_ci(group_rates)
        if len(group_rates) >= 10
        else None
    )
    return {
        "raw_deleted_baseline_hit_events": raw_deleted,
        "raw_baseline_hit_events": raw_baseline_hits,
        "raw_rate": (
            raw_deleted / raw_baseline_hits if raw_baseline_hits else None
        ),
        "group_equal_rate": point,
        "groups_with_baseline_hit_events": len(group_rates),
        "affected_groups": sum(deleted > 0 for deleted, _ in by_group.values()),
        "zero_deletion_note": A5_ZERO_DELETION if raw_baseline_hits and not raw_deleted else None,
        "groups_with_all_baseline_hits_deleted": sorted(
            group for group, (deleted, baseline) in by_group.items()
            if baseline and deleted == baseline
        ),
        "ci_95": ci,
        "status": (
            "ESTIMABLE"
            if raw_baseline_hits and len(group_rates) >= 10
            else "NOT_ESTIMABLE"
        ),
    }


def _load_calls(calls_path: Path, plan: dict) -> tuple[list[dict], dict]:
    rows = [
        json.loads(line)
        for line in calls_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    planned = {
        int(item["call_index"]): item for item in plan.get("worklist", [])
    }
    if len(planned) != 216 or len(rows) != 216:
        raise RuntimeError(f"expected 216 planned and observed calls, got {len(planned)}/{len(rows)}")
    seen = set()
    for row in rows:
        index = int(row["call_index"])
        if index in seen or index not in planned:
            raise RuntimeError(f"duplicate or unknown call index: {index}")
        seen.add(index)
        item = planned[index]
        for key in ("packet_id", "arm", "repeat", "request_sha256"):
            if row.get(key) != item.get(key):
                raise RuntimeError(
                    f"call {index} disagrees with frozen plan at {key}"
                )
    if len(seen) != len(planned):
        raise RuntimeError("call log is missing a planned call")
    return rows, planned


def analyze(
    *,
    calls_path: Path,
    plan_path: Path,
    run_receipt_path: Path,
    g0p_report_path: Path,
    manifest_path: Path,
    output_json_path: Path,
    output_md_path: Path,
) -> dict:
    run_receipt = _read_json(run_receipt_path)
    if (
        run_receipt.get("status") != "COMPLETE"
        or run_receipt.get("completed_model_requests") != 216
        or run_receipt.get("retries") != 0
    ):
        raise RuntimeError("G1-prime run receipt is not a complete 216-call run")
    plan = _read_json(plan_path)
    if (
        plan.get("manifest_sha256") != EXPECTED_MANIFEST_SHA256
        or plan.get("planned_model_requests") != 216
    ):
        raise RuntimeError("request plan does not match the frozen manifest/budget")
    if sha256_file(calls_path) != run_receipt.get("calls_jsonl_sha256"):
        raise RuntimeError("call-log SHA-256 does not match completed run receipt")
    if sha256_file(plan_path) != run_receipt.get("request_plan_sha256"):
        raise RuntimeError("request-plan SHA-256 does not match completed run receipt")

    if sha256_file(g0p_report_path) != G0P_SHA256:
        raise RuntimeError("G0-prime report SHA-256 mismatch")
    if sha256_file(manifest_path) != EXPECTED_MANIFEST_SHA256:
        raise RuntimeError("manifest SHA-256 mismatch")
    manifest = _read_json(manifest_path)
    g0p = _read_json(g0p_report_path)
    if g0p.get("status") != "G0_PRIME_GATE_PASSES":
        raise RuntimeError("G0-prime report does not authorize the G1-prime analysis")
    unique_packets = {
        item["packet_id"]: item for item in manifest["packetization"]["packets"]
    }
    if len(unique_packets) != 64:
        raise RuntimeError(f"expected 64 unique packets, got {len(unique_packets)}")
    by_series = {
        str(row["series_id"]): row for row in g0p.get("per_sequence", [])
    }
    packets = {}
    for packet_id, metadata in unique_packets.items():
        seq = by_series.get(metadata["series_id"])
        if seq is None:
            raise RuntimeError(f"G0-prime report lacks {metadata['series_id']}")
        if str(seq["group_id"]) != metadata["group_id"]:
            raise RuntimeError(f"{packet_id}: manifest/G0-prime group_id mismatch")
        frozen_candidates = [
            {key: row[key] for key in ("candidate_id", "start", "end", "tier")}
            for row in seq["candidates"]
        ]
        if frozen_candidates != metadata["candidates"] or seq["k_fixed"] != metadata["k_fixed_output_count"]:
            raise RuntimeError(f"{packet_id}: manifest/G0-prime candidate contract mismatch")
        packets[packet_id] = {**metadata, **seq}

    calls, _planned = _load_calls(calls_path, plan)
    for call in calls:
        packet = packets[call["packet_id"]]
        if any(call[key] != packet[key] for key in ("series_id", "split")):
            raise RuntimeError("call metadata differs from the manifest")
        selected = call["selected_candidate_ids"]
        allowed = {row["candidate_id"] for row in packet["candidates"]}
        baseline = [row["candidate_id"] for row in packet["tier1_candidates"]]
        if len(selected) != packet["k_fixed"] or len(set(selected)) != len(selected) or not set(selected) <= allowed:
            raise RuntimeError("invalid exact-k selection in call log")
        if call["parse_status"] != "OK" and selected != baseline:
            raise RuntimeError("fallback did not restore B0")
    primary_calls = {
        (str(row["packet_id"]), str(row["arm"])): row
        for row in calls
        if not row["repeat"]
    }
    repeat_calls = {
        (str(row["packet_id"]), str(row["arm"])): row
        for row in calls
        if row["repeat"]
    }
    if len(primary_calls) != 64 * 3 or len(repeat_calls) != 8 * 3:
        raise RuntimeError("unique/repeat arm call counts do not match frozen design")

    hit_vectors = {}
    packet_metrics = {}
    for packet_id, packet in packets.items():
        candidates = packet["candidates"]
        event_count = int(packet["event_count"])
        b0_ids = [
            row["candidate_id"] for row in candidates if row.get("tier") == "T1"
        ]
        b1_ids = packet["b1_prime_selected_candidate_ids"]
        expected_k = int(packet["k_fixed"])
        if len(b0_ids) != expected_k or len(b1_ids) != expected_k:
            raise RuntimeError(f"{packet_id}: baseline arm did not select exact k")
        selections = {"B0": b0_ids, "B1_prime": b1_ids}
        for arm in MODEL_ARMS:
            selections[arm] = primary_calls[(packet_id, arm)]["selected_candidate_ids"]
        packet_metrics[packet_id] = {
            key: packet[key] for key in ("group_id", "series_id", "split", "event_count")
        }
        packet_metrics[packet_id]["arms"] = {}
        for arm, selected_ids in selections.items():
            hits = candidate_event_hits(candidates, selected_ids, event_count)
            hit_vectors[(packet_id, arm)] = hits
            selected_set = set(selected_ids)
            packet_metrics[packet_id]["arms"][arm] = {
                "event_hits": sum(hits),
                "unmatched_fp_candidates": sum(
                    row["candidate_id"] in selected_set and row["event_index_range"] is None
                    for row in candidates
                ),
            }
        if sum(hit_vectors[(packet_id, "B0")]) != int(packet["h0_hit_events"]):
            raise RuntimeError(f"{packet_id}: G0-prime B0 event hits disagree")
        if sum(hit_vectors[(packet_id, "B1_prime")]) != packet["b1_prime_hit_events"]:
            raise RuntimeError(f"{packet_id}: G0-prime B1-prime event hits disagree")

    split_reports = {}
    recall_turnover = {}
    for split in ("D", "C"):
        selected_packets = [
            packet for packet in packets.values() if packet["split"] == split
        ]
        recall_turnover[split] = {"ALL": _recall_turnover(selected_packets, hit_vectors)}
        for stratum in STRATA:
            members = [packet for packet in selected_packets if packet["stratum"] == stratum]
            recall_turnover[split][stratum] = _recall_turnover(members, hit_vectors)
        groups = _group_recall_by_arm(selected_packets, hit_vectors)
        group_packets = defaultdict(list)
        for packet in selected_packets:
            group_packets[packet["group_id"]].append(packet_metrics[packet["packet_id"]])
        split_reports[split] = {
            "packet_count": len(selected_packets),
            "group_count": len({str(packet["group_id"]) for packet in selected_packets}),
            "unique_event_recall_group_equal": {
                arm: (
                    float(statistics.mean(row[arm] for row in groups.values() if arm in row))
                    if any(arm in row for row in groups.values())
                    else None
                )
                for arm in ALL_ARMS
            },
            "contrasts": {},
            "group_support": {
                group: {
                    "packets": len(members),
                    "events": sum(row["event_count"] for row in members),
                    "recall_by_arm": groups.get(group),
                }
                for group, members in group_packets.items()
            },
            "unmatched_fp_candidates": {
                arm: {
                    "raw": sum(
                        row["arms"][arm]["unmatched_fp_candidates"]
                        for members in group_packets.values() for row in members
                    ),
                    "group_equal_mean_per_packet": statistics.mean(
                        statistics.mean(row["arms"][arm]["unmatched_fp_candidates"] for row in members)
                        for members in group_packets.values()
                    ),
                }
                for arm in ALL_ARMS
            },
        }
        if split == "D":
            for arm, ref in (
                ("V1", "B0"),
                ("V1", "B1_prime"),
                ("V1", "B2"),
                ("V0", "B0"),
                ("V1", "V0"),
                ("B2", "B0"),
            ):
                split_reports[split]["contrasts"][f"{arm}_minus_{ref}"] = _effect(
                    groups, arm, ref
                )
            split_reports[split]["r_del_prime"] = _r_del_by_group(
                selected_packets, hit_vectors
            )

    d_packets = [packet for packet in packets.values() if packet["split"] == "D"]
    d_calls = [
        row for row in calls
        if not row["repeat"] and str(row["packet_id"]) in {
            packet["packet_id"] for packet in d_packets
        }
    ]
    fallbacks = sum(row.get("parse_status") != "OK" for row in d_calls)
    fallback_packets = len({row["packet_id"] for row in d_calls if row["parse_status"] != "OK"})
    fallback_rate = fallback_packets / len(d_packets)
    repeats = []
    for packet_id in plan["repeat_packet_ids"]:
        for arm in MODEL_ARMS:
            repeat = repeat_calls[(str(packet_id), arm)]
            primary = primary_calls[(str(packet_id), arm)]
            repeats.append(
                {
                    "packet_id": str(packet_id),
                    "arm": arm,
                    "exact_selection_match": (
                        set(repeat["selected_candidate_ids"])
                        == set(primary["selected_candidate_ids"])
                    ),
                    "primary_parse_status": primary.get("parse_status"),
                    "repeat_parse_status": repeat.get("parse_status"),
                }
            )

    criteria = {
        "v1_minus_b0_gain_at_least_0_03": (
            split_reports["D"]["contrasts"]["V1_minus_B0"][
                "group_equal_difference"
            ]
            is not None
            and split_reports["D"]["contrasts"]["V1_minus_B0"][
                "group_equal_difference"
            ]
            >= 0.03
        ),
        "v1_minus_b0_ci_lower_above_zero": (
            split_reports["D"]["contrasts"]["V1_minus_B0"]["ci_95"] is not None
            and split_reports["D"]["contrasts"]["V1_minus_B0"]["ci_95"]["lower_95"] > 0
        ),
        "v1_beats_b1_prime_ci_lower_above_zero": (
            split_reports["D"]["contrasts"]["V1_minus_B1_prime"]["ci_95"] is not None
            and split_reports["D"]["contrasts"]["V1_minus_B1_prime"]["ci_95"]["lower_95"] > 0
        ),
        "v1_beats_b2_ci_lower_above_zero": (
            split_reports["D"]["contrasts"]["V1_minus_B2"]["ci_95"] is not None
            and split_reports["D"]["contrasts"]["V1_minus_B2"]["ci_95"]["lower_95"] > 0
        ),
        "r_del_prime_point_at_most_0_05": (
            split_reports["D"]["r_del_prime"]["group_equal_rate"] is not None
            and split_reports["D"]["r_del_prime"]["group_equal_rate"] <= 0.05
        ),
        "r_del_prime_ci_upper_below_0_05": (
            split_reports["D"]["r_del_prime"]["ci_95"] is not None
            and split_reports["D"]["r_del_prime"]["ci_95"]["upper_95"] < 0.05
        ),
        "fallback_rate_at_most_0_10": (
            fallback_rate is not None and fallback_rate <= 0.10
        ),
        "no_group_lost_all_baseline_hits": not split_reports["D"]["r_del_prime"][
            "groups_with_all_baseline_hits_deleted"
        ],
    }
    mandatory_inference_ready = (
        split_reports["D"]["group_count"] >= 20
        and split_reports["C"]["group_count"] >= 10
        and split_reports["D"]["group_count"] + split_reports["C"]["group_count"] >= 30
        and split_reports["D"]["r_del_prime"]["status"] == "ESTIMABLE"
    )
    point_directions = (
        split_reports["D"]["contrasts"]["V1_minus_B0"]["group_equal_difference"],
        split_reports["D"]["contrasts"]["V1_minus_B1_prime"]["group_equal_difference"],
        split_reports["D"]["contrasts"]["V1_minus_B2"]["group_equal_difference"],
    )
    if not criteria["fallback_rate_at_most_0_10"] or not criteria["no_group_lost_all_baseline_hits"]:
        analysis_status = "STOP_CURRENT_CONFIGURATION"
    elif (split_reports["D"]["r_del_prime"]["group_equal_rate"] is not None
          and not criteria["r_del_prime_point_at_most_0_05"]):
        analysis_status = "STOP_CURRENT_CONFIGURATION"
    elif not mandatory_inference_ready:
        analysis_status = "INCONCLUSIVE"
    elif all(criteria[key] for key in (
        "v1_minus_b0_gain_at_least_0_03",
        "v1_minus_b0_ci_lower_above_zero",
        "v1_beats_b1_prime_ci_lower_above_zero",
        "v1_beats_b2_ci_lower_above_zero",
        "r_del_prime_ci_upper_below_0_05",
    )):
        analysis_status = "PASS_G1_PRIME_FEASIBILITY"
    elif all(value is not None and value > 0 for value in point_directions):
        analysis_status = "INCONCLUSIVE"
    else:
        analysis_status = "STOP_CURRENT_CONFIGURATION"

    latencies = [float(row["latency_seconds"]) for row in calls]
    token_totals = [
        int(row["total_tokens"])
        for row in calls
        if row.get("total_tokens") is not None
    ]
    oracle = g0p["summary"]["oracle_rerank"]
    report = {
        "schema": "S8_VLM_G1_PRIME_ANALYSIS_V1",
        "status": analysis_status,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "preregistration": {
            "amendment": "S8-A4",
            "primary_endpoint": "D unique-event recall, group-equal, paired differences",
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_seed": BOOTSTRAP_SEED,
        },
        "inputs": {
            "manifest_sha256": plan["manifest_sha256"],
            "plan_sha256": sha256_file(plan_path),
            "calls_sha256": sha256_file(calls_path),
            "run_receipt_sha256": sha256_file(run_receipt_path),
            "g0p_report_sha256": sha256_file(g0p_report_path),
            "completed_model_requests": len(calls),
            "retries": run_receipt["retries"],
        },
        "support": {
            "D_packets": split_reports["D"]["packet_count"],
            "D_groups": split_reports["D"]["group_count"],
            "C_packets": split_reports["C"]["packet_count"],
            "C_groups": split_reports["C"]["group_count"],
            "unique_packets": len(unique_packets),
            "repeat_packets": len(plan["repeat_packet_ids"]),
        },
        "metrics": split_reports,
        "s8_a5_descriptive": {
            "recall_turnover_vs_B0": recall_turnover,
            "interpretation": A5_INTERPRETATION,
            "g0_prime_oracle": {
                "group_equal_recall_increment": oracle["group_equal_recall_increment"],
                "pooled_recall_increment": oracle["raw_recall_increment"],
                "interpretation": A5_ORACLE_SCOPE,
            },
        },
        "per_packet": packet_metrics,
        "technical": {
            "D_primary_model_calls": len(d_calls),
            "D_fallback_or_invalid_calls": fallbacks,
            "D_packets_with_fallback": fallback_packets,
            "D_packet_fallback_rate": fallback_rate,
            "all_call_fallback_count": sum(
                row.get("parse_status") != "OK" for row in calls
            ),
            "mean_latency_seconds": statistics.mean(latencies) if latencies else None,
            "median_latency_seconds": statistics.median(latencies) if latencies else None,
            "total_tokens_reported": sum(token_totals) if token_totals else None,
            "repeat_selection_stability": {
                "exact_matches": sum(row["exact_selection_match"] for row in repeats),
                "comparisons": len(repeats),
                "rows": repeats,
            },
        },
        "criteria": criteria,
        "classification_note": (
            "Feasibility only; this does not establish deployment safety or "
            "non-inferiority beyond the preregistered scope."
        ),
    }
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    markdown = [
        "# G1′ statistical analysis",
        "",
        f"**Status:** `{analysis_status}`",
        "",
        "This is a feasibility analysis under S8-A4, not a deployment-safety claim.",
        "",
        f"- D support: {split_reports['D']['packet_count']} packets / {split_reports['D']['group_count']} groups.",
        f"- C support: {split_reports['C']['packet_count']} packets / {split_reports['C']['group_count']} groups.",
        f"- Bootstrap: {BOOTSTRAP_REPLICATES:,} group-cluster replicates, seed {BOOTSTRAP_SEED}.",
        f"- D fallback/invalid responses: {fallback_packets}/{len(d_packets)} packets ({fallback_rate:.3%}); {fallbacks}/{len(d_calls)} calls."
        if fallback_rate is not None
        else "- D fallback/invalid responses: not estimable.",
        "",
        "| D contrast | Group-equal recall difference | 95% group-bootstrap CI |",
        "|---|---:|---:|",
    ]
    for name, contrast in split_reports["D"]["contrasts"].items():
        ci = contrast["ci_95"]
        ci_text = (
            f"[{ci['lower_95']:.4f}, {ci['upper_95']:.4f}]"
            if ci
            else "NOT_ESTIMABLE"
        )
        point = contrast["group_equal_difference"]
        markdown.append(
            f"| {contrast['contrast']} | {point:.4f} | {ci_text} |"
            if point is not None
            else f"| {contrast['contrast']} | NOT_ESTIMABLE | {ci_text} |"
        )
    r_del = split_reports["D"]["r_del_prime"]
    r_del_ci = r_del["ci_95"]
    markdown.extend(
        [
            "",
            f"- `R_del′` group-equal: {r_del['group_equal_rate']!r}; "
            f"raw {r_del['raw_deleted_baseline_hit_events']}/"
            f"{r_del['raw_baseline_hit_events']} B0-hit true events; "
            f"{r_del['affected_groups']} affected groups; status `{r_del['status']}`.",
            f"- `R_del′` 95% group-bootstrap CI: "
            f"[{r_del_ci['lower_95']:.4f}, {r_del_ci['upper_95']:.4f}]."
            if r_del_ci else "- `R_del′` 95% group-bootstrap CI: `NOT_ESTIMABLE`.",
            "- Criteria: " + ", ".join(
                f"`{key}`={value}" for key, value in criteria.items()
            ),
            "",
        ]
    )
    if r_del["zero_deletion_note"]:
        markdown.append(r_del["zero_deletion_note"])
    markdown.extend([
        "", "## S8-A5 描述性結果：相對 B0",
        "",
        "組等權命中數是組內每包平均後對組等權平均；召回差以所有真事件為分母，"
        "先算每包比率再對組等權平均。Pooled 為事件加總。C 為描述性結果。",
        "",
        "| Split | Stratum | Arm | 組等權新增／丟失（每包） | 組等權淨召回差 | Pooled 新增／丟失 | Pooled 淨召回差 | 丟失／B0 命中 | 受影響組數 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ])

    def format_value(value, spec):
        return format(value, spec) if value is not None else "—"

    for split, strata in recall_turnover.items():
        for stratum, scope in strata.items():
            for arm, values in scope["arms"].items():
                equal, pooled, deletion = (values[key] for key in ("group_equal", "pooled", "r_del_prime_counts"))
                markdown.append(
                    f"| {split} | {stratum} | {arm} | "
                    f"{format_value(equal['added_hits_mean_per_packet'], '.3f')} / "
                    f"{format_value(equal['lost_hits_mean_per_packet'], '.3f')} | "
                    f"{format_value(equal['net_recall_change'], '+.4f')} | "
                    f"{pooled['added_hits']} / {pooled['lost_hits']} | "
                    f"{format_value(pooled['net_recall_change'], '+.4f')} | "
                    f"{deletion['numerator']} / {deletion['denominator']} | {deletion['affected_groups']} |"
                )
    markdown.extend([
        "",
        *(f"- {statement}" for statement in A5_INTERPRETATION),
        f"- G0′ oracle 增量：組等權 {oracle['group_equal_recall_increment']:+.4f}；"
        f"pooled {oracle['raw_recall_increment']:+.4f}。{A5_ORACLE_SCOPE}",
        "",
        f"Machine-readable details: `{output_json_path.name}`.",
    ])
    output_md_path.write_text("\n".join(markdown) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calls", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--run-receipt", type=Path, required=True)
    parser.add_argument("--g0p-report", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(
        calls_path=args.calls,
        plan_path=args.plan,
        run_receipt_path=args.run_receipt,
        g0p_report_path=args.g0p_report,
        manifest_path=args.manifest,
        output_json_path=args.output_json,
        output_md_path=args.output_md,
    )
    print(json.dumps({"status": result["status"], "report": str(args.output_json)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

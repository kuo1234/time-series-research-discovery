"""Pure online PREFIX metric and cost-gate contracts."""

import hashlib
import json
from pathlib import Path

import numpy as np

from logic import (
    WINDOW,
    alerts_and_event_delays,
    joint_reference_layout,
    nms_top_budget,
    segment_layout,
    online_event_outcomes,
    release_times,
    top_fraction_indices,
)
from run_preflight import file_sha

K_BUDGETS = (3, 16, 64, 256, 1500)


def labels_to_events(labels):
    positive = np.asarray(labels).reshape(-1) > 0
    edges = np.flatnonzero(np.diff(np.r_[False, positive, False].astype(np.int8)))
    return edges.reshape(-1, 2).astype(np.int64)


def clip_test_events(events, train_end, length):
    edges = np.asarray(events, dtype=np.int64)
    if not edges.size:
        return np.empty((0, 2), dtype=np.int64)
    clipped = []
    for start, end in edges.reshape(-1, 2):
        start, end = max(int(start), int(train_end)), min(int(end), int(length))
        if start < end:
            clipped.append((start, end))
    return np.asarray(clipped, dtype=np.int64).reshape(-1, 2)


def score_metrics(starts, scores, calibration_record, events):
    starts = np.asarray(starts, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    events = np.asarray(events, dtype=np.int64).reshape(-1, 2)
    if len(starts) != len(scores):
        raise ValueError("test starts and scores must align")
    finite = np.isfinite(scores)
    result = {
        "test_windows": int(len(scores)),
        "scoreable_test_windows": int(finite.sum()),
        "test_event_count": int(len(events)),
    }
    if calibration_record is None:
        return {**result, "status": "unavailable", "reason": "no_prefix_calibration"}
    if not finite.any():
        return {
            **result,
            "status": "unavailable",
            "reason": "no_scoreable_test_windows",
        }

    calibrated = np.full(len(scores), np.nan, dtype=np.float64)
    calibrated[finite] = (
        scores[finite] - calibration_record["median"]
    ) / calibration_record["scale"]
    releases = release_times(starts)
    alerts, delays, normal_alerts, segments = alerts_and_event_delays(
        releases, calibrated, calibration_record["threshold"], events
    )
    overlaps = (
        (starts[:, None] < events[None, :, 1])
        & ((starts + WINDOW)[:, None] > events[None, :, 0])
        if len(events) else np.zeros((len(starts), 0), dtype=bool)
    )
    event_overlap = overlaps.any(axis=1) if len(events) else np.zeros(len(starts), bool)
    normal_valid = finite & ~event_overlap
    top = top_fraction_indices(scores, 0.01)
    top_hits = [
        bool(np.any(
            (starts[top] < end) & (starts[top] + WINDOW > start)
        ))
        for start, end in events
    ]
    event_hits = sum(delay is not None for delay in delays)
    online = online_event_outcomes(
        starts, calibrated, calibration_record["threshold"], events
    )
    statuses = [item["status"] for item in online["events"]]
    nms = nms_top_budget(starts, scores, 0.01, 120)
    nms_hits = [
        bool(np.any((starts[nms] < end) & (starts[nms] + WINDOW > start)))
        for start, end in events
    ]
    return {
        **result,
        "status": "scored",
        # Review 5 causal accounting (primary online numbers).
        "online_events": online["events"],
        "online_in_event": statuses.count("in_event"),
        "online_late": statuses.count("late"),
        "online_miss": statuses.count("miss"),
        "online_in_event_feasible_events": int(sum(
            item["in_event_feasible_scoreable"] > 0 for item in online["events"]
        )),
        "online_alerts": online["alerts"],
        "online_alert_segments": online["alert_segments"],
        "online_alerts_in_event": online["alerts_in_event"],
        "online_alerts_late_overlap": online["alerts_late_overlap"],
        "online_alerts_normal": online["alerts_normal"],
        "online_normal_alert_runs": online["normal_alert_runs"],
        "online_normal_windows": online["normal_windows"],
        "online_alerts_crediting_multiple_events": online["alerts_crediting_multiple_events"],
        "online_alert_class": online["alert_class"].tolist(),
        "retro_nms120_top1_event_hits": int(sum(nms_hits)),
        "retro_nms120_top1_selected": int(len(nms)),
        # Legacy (v2) any-overlap accounting: late overlaps counted as hits.
        "p99_alert_windows": int(alerts.sum()),
        "p99_alert_segments": int(segments),
        "p99_normal_alert_windows": int(normal_alerts),
        "p99_normal_windows": int(normal_valid.sum()),
        "p99_normal_alerts_per_1000": (
            float(normal_alerts * 1000 / normal_valid.sum())
            if normal_valid.any() else None
        ),
        "p99_event_hits": int(event_hits),
        "p99_event_delays": delays,
        "top1_selected_windows": int(len(top)),
        "top1_event_hits": int(sum(top_hits)),
        "top1_event_count": int(len(events)),
}
def k_levels(prefix_count):
    return [
        (min(requested, prefix_count) if requested == 1500 else requested, [requested])
        for requested in K_BUDGETS
    ]


def group_capacities(rows):
    return {
        group: max(
            (
                max(0, (min(int(row["train_end"]), int(row["T"])) - WINDOW) // 60 + 1)
                for row in rows if row["group"] == group
            ),
            default=0,
        )
        for group in sorted({row["group"] for row in rows})
    }


def _token_sha(tokens):
    digest = hashlib.sha256()
    tokens = np.asarray(tokens)
    for start in range(0, len(tokens), 64):
        digest.update(np.ascontiguousarray(tokens[start:start + 64]).view(np.uint8))
    return digest.hexdigest()


def source_ledger(segments, joint_starts, reference_ids, query_start, query_stop,
                  joint_tokens=None):
    """Check every reference/query index against the segment it must come from.

    ``segments``: ordered ``[(name, starts, source[, tokens])]`` exactly as
    concatenated. Reference ids must equal the bank's complete index sequence
    (no duplicates, no gaps; Review 6 §4.2); queries must stay in the target
    segment. With ``joint_tokens`` the data digest of every joint slice must
    equal the digest of the segment's own tokens. Raises on any mismatch.
    """
    offsets, total = segment_layout([(seg[0], len(seg[1])) for seg in segments])
    joint_starts = np.asarray(joint_starts, dtype=np.int64)
    if len(joint_starts) != total:
        raise AssertionError("joint start vector length differs from the concatenated segments")
    if joint_tokens is not None and len(joint_tokens) != total:
        raise AssertionError("joint token array length differs from the concatenated segments")
    entries = []
    for seg in segments:
        name, starts, src = seg[:3]
        offset, length = offsets[name]
        starts = np.asarray(starts, dtype=np.int64)
        if not np.array_equal(joint_starts[offset:offset + length], starts):
            raise AssertionError(f"segment {name} starts are not where the layout says")
        entry = {
            "name": name, "offset": offset, "length": length, "source": src,
            "starts_sha256": hashlib.sha256(np.ascontiguousarray(starts).view(np.uint8)).hexdigest(),
        }
        if joint_tokens is not None and len(seg) > 3:
            own = _token_sha(seg[3])
            if own != _token_sha(joint_tokens[offset:offset + length]):
                raise AssertionError(f"segment {name} token data differ from the joint slice")
            entry["token_sha256"] = own
        entries.append(entry)
    t0, tn = offsets["target"]
    if not (t0 <= query_start <= query_stop <= t0 + tn):
        raise AssertionError("query range leaves the target segment")
    ledger = {
        "segments": entries,
        "query_index_range": [int(query_start), int(query_stop)],
        "query_start_range": (
            [int(joint_starts[query_start]), int(joint_starts[query_stop - 1])]
            if query_stop > query_start else None
        ),
    }
    for bank, ids in reference_ids.items():
        offset, length = offsets[bank]
        ids = np.asarray(ids, dtype=np.int64)
        if not np.array_equal(np.sort(ids), np.arange(offset, offset + length)) \
                or len(np.unique(ids)) != len(ids):
            raise AssertionError(
                f"reference ids for {bank} are not the complete, duplicate-free {bank} segment"
            )
        ledger[f"ref_{bank}_index_range"] = [int(ids.min()), int(ids.max()) + 1]
    return ledger


def validate_cost_gates(
    self_path,
    cross_path,
    expected_preflight_sha,
    expected_config_sha=None,
    expected_cohort_sha=None,
    expected_target_id=None,
    minimum_mem_available_bytes=6 * 1024**3,
    max_gpu_memory_fraction=0.25,
):
    def load_gate(path):
        try:
            gate = json.loads(Path(path).read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"cost gate is missing or invalid: {path}") from exc
        if gate.get("status") != "COST_GATE_PENDING_REVIEW":
            raise RuntimeError(f"cost gate has unexpected status: {path}")
        if gate.get("labels_read") is not False:
            raise RuntimeError(f"cost gate is not label-free: {path}")
        return gate

    self_gate = load_gate(self_path)
    cross_gate = load_gate(cross_path)
    if self_gate.get("K") != 1500 or self_gate.get("self_only") is not True:
        raise RuntimeError("self cost gate must be self-only K=1,500")
    if cross_gate.get("K") != 256 or cross_gate.get("self_only") is not False:
        raise RuntimeError("cross cost gate must be K=256 with donor banks")
    if cross_gate.get("cross_source_status") != "tested":
        raise RuntimeError("cross cost gate did not test a balanced donor bank")
    if cross_gate.get("source_sha256", {}).get("run_preflight.py") != expected_preflight_sha:
        raise RuntimeError("cross cost gate was not produced by the current preflight code")

    for gate in (self_gate, cross_gate):
        if expected_config_sha and gate.get("config_sha256") != expected_config_sha:
            raise RuntimeError("cost gate config SHA differs from the frozen config")
        source = gate.get("source_sha256", {})
        if expected_cohort_sha and source.get("cohort.csv") != expected_cohort_sha:
            raise RuntimeError("cost gate cohort SHA differs from the frozen cohort")
        if expected_target_id and gate.get("target", {}).get("id") != expected_target_id:
            raise RuntimeError("cost gate target differs from the longest frozen E1 target")
        memory = gate.get("memory", {})
        if int(memory.get("host_mem_available_bytes_after", 0)) < minimum_mem_available_bytes:
            raise RuntimeError("cost gate leaves less than the required host memory")
        allocated = int(memory.get("gpu_peak_allocated_bytes", 0))
        reserved = int(memory.get("gpu_peak_reserved_bytes", 0))
        if allocated <= 0 or reserved < allocated:
            raise RuntimeError("cost gate GPU memory accounting is missing or inconsistent")
        fraction = float(memory.get("gpu_fraction", 1.0))
        if not np.isfinite(fraction) or fraction > max_gpu_memory_fraction:
            raise RuntimeError("cost gate exceeds the frozen GPU memory fraction")
        elapsed = float(gate.get("timing_seconds", {}).get("end_to_end", 0))
        if not np.isfinite(elapsed) or elapsed <= 0:
            raise RuntimeError("cost gate is missing end-to-end timing")

    for key in ("config_sha256", "source_index_sha256", "weights_sha256"):
        if self_gate.get(key) != cross_gate.get(key):
            raise RuntimeError("self and cross cost gates use different frozen inputs")
    self_sources = self_gate.get("source_sha256", {})
    cross_sources = cross_gate.get("source_sha256", {})
    if set(self_sources) != set(cross_sources):
        raise RuntimeError("cost gates record different source files")
    if any(
        self_sources[key] != cross_sources[key]
        for key in self_sources if key != "run_preflight.py"
    ):
        raise RuntimeError("cost gates use different source or model files")
    if self_gate.get("target", {}).get("id") != cross_gate.get("target", {}).get("id"):
        raise RuntimeError("self and cross cost gates use different targets")
    for key in ("x_sha256", "record_sha256"):
        if self_gate.get("target", {}).get(key) != cross_gate.get("target", {}).get(key):
            raise RuntimeError("self and cross cost gates use different target data")

    self_arms = self_gate.get("arms", {})
    if set(self_arms) != {"F1_Cself_Rself_K1500"}:
        raise RuntimeError("self cost gate must contain only Cself/Rself K=1,500")
    cross_arms = cross_gate.get("arms", {})
    expected_arms = {
        f"F1_C{c_name}_R{r_name}_K256"
        for c_name in ("self", "cross")
        for r_name in ("self", "cross")
    }
    if set(cross_arms) != expected_arms:
        raise RuntimeError("cross cost gate must contain all four C×R arms")

    for name, arm in (*self_arms.items(), *cross_arms.items()):
        if len(arm.get("test_score_sha256", "")) != 64:
            raise RuntimeError(f"cost gate arm lacks test-score SHA: {name}")
        if int(arm.get("valid_prefix_queries", 0)) <= 0:
            raise RuntimeError(f"cost gate arm has no valid prefix queries: {name}")
        if int(arm.get("test_queries", 0)) <= 0:
            raise RuntimeError(f"cost gate arm has no test queries: {name}")

    counts = cross_gate.get("balanced_donor_counts")
    donors = cross_gate.get("donors")
    if not isinstance(counts, dict) or sum(map(int, counts.values())) != 256:
        raise RuntimeError("cross cost gate donor quotas do not sum to K=256")
    if not isinstance(donors, list) or len(donors) != len(counts):
        raise RuntimeError("cross cost gate donor manifest does not match its quotas")
    donor_groups = set()
    for donor in donors:
        group = donor.get("group")
        starts = donor.get("selected_starts", [])
        if not group or group in donor_groups or group not in counts:
            raise RuntimeError("cross cost gate has an invalid donor group manifest")
        donor_groups.add(group)
        if group == cross_gate.get("target", {}).get("group"):
            raise RuntimeError("cross cost gate includes the target source group")
        if len(starts) != int(counts[group]) or len(set(starts)) != len(starts):
            raise RuntimeError("cross cost gate donor starts violate the frozen quota")
        for key in ("x_sha256", "record_sha256"):
            if len(donor.get(key, "")) != 64:
                raise RuntimeError(f"cross cost gate donor lacks {key}")
    if sum(len(donor.get("selected_starts", [])) for donor in donors) != 256:
        raise RuntimeError("cross cost gate donor manifest does not match K=256")

    return {
        "self": self_gate,
        "cross": cross_gate,
        "self_sha256": file_sha(self_path),
        "cross_sha256": file_sha(cross_path),
    }

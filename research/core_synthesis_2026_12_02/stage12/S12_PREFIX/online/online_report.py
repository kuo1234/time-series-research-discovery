"""Integrity-checked materialization of online PREFIX outputs."""

import csv
import gzip
import json
import os
from pathlib import Path

import numpy as np

from run_preflight import file_sha


def verify_completed(out_dir, entry):
    for key in ("scores", "record"):
        path = out_dir / entry[f"{key}_path"]
        if not path.is_file() or file_sha(path) != entry[f"{key}_sha256"]:
            raise RuntimeError(f"resume refused: completed {key} artifact is missing or changed")


def result_rows(out_dir, manifest):
    for key in sorted(manifest["completed"]):
        entry = manifest["completed"][key]
        verify_completed(out_dir, entry)
        yield entry, json.loads((out_dir / entry["record_path"]).read_text())


RESULT_FIELDS = [
    "id", "source", "group", "arm", "requested_K", "actual_K", "C", "R", "causal",
    "status", "reason", "prefix_queries", "valid_prefix_queries",
    "test_queries", "valid_test_queries", "test_event_count",
    "prefix_threshold_z", "prefix_threshold_raw", "calibration_median",
    "calibration_scale", "calibration_n",
    "online_in_event", "online_late", "online_miss", "online_in_event_feasible_events",
    "online_alerts", "online_alert_segments", "online_alerts_in_event",
    "online_alerts_late_overlap", "online_alerts_normal", "online_normal_alert_runs",
    "online_normal_windows", "online_alerts_crediting_multiple_events",
    "p99_event_hits", "p99_event_delays", "p99_alert_windows", "p99_normal_alert_windows",
    "p99_normal_windows", "top1_event_hits", "top1_event_count",
    "retro_nms120_top1_event_hits", "retro_nms120_top1_selected",
    "stitched_status", "stitched_retro_b0_1pct_event_recall",
    "stitched_max_abs_diff_vs_prefix_archive",
    "release_first", "release_last", "prefix_score_sha256", "test_score_sha256",
]
EVENT_FIELDS = [
    "id", "source", "group", "arm", "event_start", "event_stop", "status",
    "first_emitted_at", "delay", "after_end", "overlap_windows",
    "scoreable_overlap_windows", "in_event_feasible_windows",
    "in_event_feasible_scoreable",
]
SERIES_EVENT_FIELDS = ["id", "source", "group", "T", "train_end", "event_start", "event_stop"]
WINDOW_FIELDS = [
    "id", "arm", "query_start", "ready_at", "emitted_at", "score", "calibrated",
    "prefix_threshold_z", "available_refs", "reason", "alert", "alert_class",
]
ALERT_CLASS = {-1: "", 0: "in_event", 1: "late_overlap", 2: "normal"}
REASONS = {0: "scoreable", 1: "legal_references_lt_3", 2: "nonfinite_score"}


def _write_csv(path, fields, rows, compress=False):
    temp = path.with_name(path.name + ".tmp")
    opener = (lambda p: gzip.open(p, "wt", newline="", compresslevel=6)) if compress \
        else (lambda p: p.open("w", newline=""))
    with opener(temp) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def write_outputs(out_dir, manifest, windows=True):
    rows, events, window_rows, series_events = [], [], [], []
    for entry, record in result_rows(out_dir, manifest):
        series_base = {key: record[key] for key in ("id", "source", "group", "T", "train_end")}
        if record["events_test"]:
            for start, stop in record["events_test"]:
                series_events.append({**series_base, "event_start": start, "event_stop": stop})
        else:
            series_events.append({**series_base, "event_start": "", "event_stop": ""})
        arrays = np.load(out_dir / entry["scores_path"]) if windows else None
        for arm_name, arm in sorted(record["arms"].items()):
            metrics = arm.get("metrics", {})
            cal = arm.get("calibration") or {}
            stitched = arm.get("stitched_retro") or {}
            base = {"id": record["id"], "source": record["source"],
                    "group": record["group"], "arm": arm_name}
            rows.append({
                **base,
                **{name: arm.get(name) for name in (
                    "requested_K", "actual_K", "C", "R", "status", "reason",
                    "prefix_queries", "valid_prefix_queries", "test_queries",
                    "valid_test_queries", "release_first", "release_last",
                    "prefix_score_sha256", "test_score_sha256", "prefix_threshold_raw",
                )},
                "causal": arm.get("causal", True),
                "test_event_count": len(record["events_test"]),
                "prefix_threshold_z": cal.get("threshold"),
                "calibration_median": cal.get("median"),
                "calibration_scale": cal.get("scale"),
                "calibration_n": cal.get("n"),
                **{name: metrics.get(name) for name in RESULT_FIELDS if name.startswith(
                    ("online_", "p99_", "top1_", "retro_")
                ) and name != "p99_event_delays"},
                "p99_event_delays": json.dumps(metrics.get("p99_event_delays", [])),
                "stitched_status": stitched.get("status"),
                "stitched_retro_b0_1pct_event_recall": stitched.get("retro_b0_1pct_event_recall"),
                "stitched_max_abs_diff_vs_prefix_archive": stitched.get(
                    "max_abs_diff_vs_prefix_archive"
                ),
            })
            for event in metrics.get("online_events", []):
                events.append({**base, **{key: event.get(key) for key in EVENT_FIELDS[4:]}})
            if arrays is not None and arm.get("status") == "scored":
                scores = arrays[f"{arm_name}_test"]
                z = (scores - cal["median"]) / cal["scale"]
                for i, start in enumerate(arrays["test_query_start"]):
                    cls = int(arrays[f"{arm_name}_test_alert_class"][i])
                    window_rows.append({
                        "id": record["id"], "arm": arm_name,
                        "query_start": int(start),
                        "ready_at": int(arrays["test_ready_at"][i]),
                        "emitted_at": int(arrays["test_emitted_at"][i]),
                        "score": repr(float(scores[i])),
                        "calibrated": repr(float(z[i])),
                        "prefix_threshold_z": repr(float(cal["threshold"])),
                        "available_refs": int(arrays[f"{arm_name}_test_refs"][i]),
                        "reason": REASONS[int(arrays[f"{arm_name}_test_reason"][i])],
                        "alert": int(cls >= 0),
                        "alert_class": ALERT_CLASS[cls],
                    })
        if arrays is not None:
            arrays.close()
    _write_csv(out_dir / "results.csv", RESULT_FIELDS, rows)
    _write_csv(out_dir / "events.csv", EVENT_FIELDS, events)
    _write_csv(out_dir / "test_events.csv", SERIES_EVENT_FIELDS, series_events)
    if windows:
        _write_csv(out_dir / "windows.csv.gz", WINDOW_FIELDS, window_rows, compress=True)

    report = [
        "# Online PREFIX E1 + synthetic results (machine summary)",
        "",
        f"- Status: `{manifest['status']}`",
        f"- Completed series: {len(manifest['completed'])}",
        f"- Cohort SHA-256: `{manifest['signature']['cohort_sha256']}`",
        "- Primary: per-window threshold alerts emitted at `start+239`; events are",
        "  in-event / late (overlap, emitted after event end) / miss. `p99_*` columns",
        "  are the legacy any-overlap accounting kept for v2 comparison.",
        "- Tables for the review are rebuilt by `review5/tables.py` from",
        "  `results.csv` and `events.csv`.",
    ]
    report_path = out_dir / "REPORT.md"
    temp_report = report_path.with_suffix(".md.tmp")
    temp_report.write_text("\n".join(report) + "\n")
    os.replace(temp_report, report_path)

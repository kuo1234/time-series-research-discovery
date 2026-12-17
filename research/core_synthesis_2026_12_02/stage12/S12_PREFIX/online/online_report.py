"""Integrity-checked materialization of online PREFIX outputs."""

import csv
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
        yield json.loads((out_dir / entry["record_path"]).read_text())


def write_outputs(out_dir, manifest):
    rows = []
    fields = [
        "id", "source", "group", "requested_K", "actual_K", "C", "R",
        "status", "reason", "prefix_queries", "valid_prefix_queries",
        "test_queries", "valid_test_queries", "test_event_count",
        "p99_event_hits", "p99_event_recall", "p99_event_delays",
        "p99_alert_windows", "p99_alert_segments", "p99_normal_alert_windows",
        "p99_normal_windows", "p99_normal_alerts_per_1000",
        "top1_event_hits", "top1_event_count", "top1_event_recall",
        "release_first", "release_last", "prefix_score_sha256",
        "test_score_sha256",
    ]
    for record in result_rows(out_dir, manifest):
        for arm in record["arms"].values():
            metrics = arm.get("metrics", {})
            event_count = len(record["events_test"])
            rows.append({
                "id": record["id"],
                "source": record["source"],
                "group": record["group"],
                **{name: arm.get(name) for name in (
                    "requested_K", "actual_K", "C", "R", "status", "reason",
                    "prefix_queries", "valid_prefix_queries", "test_queries",
                    "valid_test_queries", "release_first", "release_last",
                    "prefix_score_sha256", "test_score_sha256",
                )},
                "test_event_count": event_count,
                "p99_event_hits": metrics.get("p99_event_hits"),
                "p99_event_recall": (
                    metrics["p99_event_hits"] / event_count
                    if event_count and metrics.get("p99_event_hits") is not None else None
                ),
                "p99_event_delays": json.dumps(metrics.get("p99_event_delays", [])),
                "p99_alert_windows": metrics.get("p99_alert_windows"),
                "p99_alert_segments": metrics.get("p99_alert_segments"),
                "p99_normal_alert_windows": metrics.get("p99_normal_alert_windows"),
                "p99_normal_windows": metrics.get("p99_normal_windows"),
                "p99_normal_alerts_per_1000": metrics.get("p99_normal_alerts_per_1000"),
                "top1_event_hits": metrics.get("top1_event_hits"),
                "top1_event_count": metrics.get("top1_event_count"),
                "top1_event_recall": (
                    metrics["top1_event_hits"] / metrics["top1_event_count"]
                    if metrics.get("top1_event_count")
                    and metrics.get("top1_event_hits") is not None else None
                ),
            })
    csv_path = out_dir / "results.csv"
    temp = csv_path.with_suffix(".csv.tmp")
    with temp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, csv_path)

    report = [
        "# Online PREFIX E1 + synthetic results",
        "",
        f"- Status: `{manifest['status']}`",
        f"- Completed series: {len(manifest['completed'])}",
        f"- Cohort SHA-256: `{manifest['signature']['cohort_sha256']}`",
        f"- Config SHA-256: `{manifest['signature']['sha256']['config.json']}`",
        "- E1 labels are used only for the frozen E==1 cohort; no E0 labels are read.",
        "- Main alerts are released per window at `start+239`; top-1% is retrospective only.",
        "- Results are exploratory, not independent confirmation or Part V evidence.",
        "",
        "| Source | Requested K | C | R | Scored series | Event hits / scored events (all events) | Median delay (points) | Normal alerts / 1000 windows |",
        "|---|---:|---|---|---:|---:|---:|---:|",
    ]
    aggregates = {}
    for row in rows:
        key = (row["source"], row["requested_K"], row["C"], row["R"])
        item = aggregates.setdefault(key, {
            "scored": 0, "hits": 0, "events_scored": 0,
            "events_total": 0, "delays": [],
            "normal_alerts": 0, "normal_windows": 0,
        })
        item["scored"] += int(row["status"] == "scored")
        item["events_total"] += int(row["test_event_count"] or 0)
        if row["status"] == "scored":
            item["hits"] += int(row["p99_event_hits"] or 0)
            item["events_scored"] += int(row["test_event_count"] or 0)
        try:
            item["delays"].extend(
                delay for delay in json.loads(row["p99_event_delays"]) if delay is not None
            )
        except (TypeError, json.JSONDecodeError):
            pass
        item["normal_alerts"] += int(row["p99_normal_alert_windows"] or 0)
        item["normal_windows"] += int(row["p99_normal_windows"] or 0)
    for key, item in sorted(aggregates.items(), key=lambda pair: (
        pair[0][0], int(pair[0][1]), pair[0][2], pair[0][3]
    )):
        source, budget, c_name, r_name = key
        delays = item["delays"]
        median_delay = float(np.median(delays)) if delays else None
        alert_rate = (
            item["normal_alerts"] * 1000 / item["normal_windows"]
            if item["normal_windows"] else None
        )
        report.append(
            f"| {source} | {budget} | {c_name} | {r_name} | {item['scored']} | "
            f"{item['hits']} / {item['events_scored']} ({item['events_total']}) | "
            f"{median_delay if median_delay is not None else '—'} | "
            f"{alert_rate if alert_rate is not None else '—'} |"
        )
    report.extend([
        "",
        "Raw window scores, per-series calibration, selected donor starts and SHA-256",
        "are stored in `scores/`, `records/` and `manifest.json`. Rebuild this table",
        "from the committed `run_online.py` using `--rebuild-only`.",
    ])
    report_path = out_dir / "REPORT.md"
    temp_report = report_path.with_suffix(".md.tmp")
    temp_report.write_text("\n".join(report) + "\n")
    os.replace(temp_report, report_path)

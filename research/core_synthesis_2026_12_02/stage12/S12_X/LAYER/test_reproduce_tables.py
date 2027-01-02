#!/usr/bin/env python3
"""Small standard-library self-check for group weighting and preregistered selection."""
import csv
import json
import tempfile
from pathlib import Path

import reproduce_tables as tables
from reproduce_tables import summarize


def demo():
    metrics = []
    baseline = {
        "a1": (0.0, 0.5, 0.4), "a2": (0.5, 0.4, 0.3), "b1": (1.0, 0.8, 0.7),
    }
    l4 = {
        "a1": (0.5, 0.6, 0.5), "a2": (0.5, 0.5, 0.4), "b1": (0.5, 0.7, 0.6),
    }
    l6 = {
        "a1": (0.5, 0.7, 0.6), "a2": (0.5, 0.6, 0.5), "b1": (0.5, 0.9, 0.8),
    }
    for arm, values in (("B0", baseline), ("B0+L4/mean", l4), ("B0+L6/mean", l6)):
        for sid, (recall, ap, vus) in values.items():
            metrics.append({
                "id": sid, "group_id": "gA" if sid.startswith("a") else "gB",
                "system": arm, "usable_ref": 1, "n_events": 1,
                "event_recall": recall, "ap": ap, "vus_pr": vus,
                "selected_windows": 1, "fully_normal_windows": 0,
                "normal_points": 100, "p99_false_points": 0,
                "p99_false_segments": 0, "readout_seconds": 1,
                "incremental_encode_views": 0, "encoded_views_shared": 10,
            })
    events = [{
        "system": "B0+L4/mean", "status": "recovered", "branch_usable": 1,
        "second_single_hit": 1, "fusion_only": 0,
    }]
    summary = summarize(metrics, events, {"a1": "100", "a2": "100", "b1": "100"})
    # Recall deltas: group A +.25, group B -.5, equally weighted -> -.125.
    assert abs(summary["systems"]["B0+L4/mean"]["delta_recall"] + .125) < 1e-12
    # L6 ties the recall difference and wins on the preregistered AP tie-break.
    assert summary["best_b0_plus_layer_mean"] == "B0+L6/mean"
    assert summary["systems"]["B0+L4/mean"]["recovered"] == 1
    print("reproduce_tables self-check passed")


def report_demo():
    with tempfile.TemporaryDirectory() as tmp:
        old_here = tables.HERE
        tables.HERE = Path(tmp)
        try:
            fields = (
                "id", "group_id", "system", "usable_ref", "branch_usable",
                "n_events", "event_recall", "ap", "vus_pr", "selected_windows",
                "fully_normal_windows", "normal_points", "p99_false_points",
                "p99_false_segments", "readout_seconds", "incremental_encode_views",
                "encoded_views_shared", "encode_seconds_shared",
                "peak_gpu_allocated_bytes", "peak_gpu_reserved_bytes",
                "calibration_fallback",
            )
            rows = []
            for sid, group, recall in (("a", "gA", .5), ("b", "gB", 1.0)):
                for system, value in (("B0", recall), ("B0+L4/mean", min(1, recall + .5))):
                    rows.append({
                        "id": sid, "group_id": group, "system": system,
                        "usable_ref": 1, "branch_usable": 1, "n_events": 1,
                        "event_recall": value, "ap": .5, "vus_pr": .4,
                        "selected_windows": 1, "fully_normal_windows": 0,
                        "normal_points": 10, "p99_false_points": 1,
                        "p99_false_segments": 1, "readout_seconds": 1,
                        "incremental_encode_views": 0, "encoded_views_shared": 4,
                        "encode_seconds_shared": 2, "peak_gpu_allocated_bytes": 1024,
                        "peak_gpu_reserved_bytes": 2048, "calibration_fallback": "",
                    })
            with (tables.HERE / "system_metrics.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            with (tables.HERE / "events.csv").open("w", newline="") as f:
                f.write("id,group_id,system,status,branch_usable,second_single_hit,fusion_only\n")
            with (tables.HERE / "pool.csv").open("w", newline="") as f:
                f.write("id,T\na,100\nb,100\n")
            (tables.HERE / "run.json").write_text(json.dumps({
                "n_pool": 2, "n_scored": 2, "n_groups": 2, "version": "test",
                "l12_parity_failures": [], "cache_root": str(tables.HERE / "cache"),
                "cuda_fraction": .25, "cuda_device": "test", "source_encoder": "test",
                "weights_sha256": "sha", "pool_csv_sha256": "sha", "python": "3.test",
                "numpy": "test", "torch": "test", "s4_metric_packages": {},
            }))
            tables.main()
            report = (tables.HERE / "REPORT.md").read_text()
            assert "凍結協定與實作" in report
            assert "執行環境與可重現性" in report
            assert "B0+L4/mean" in report

            outputs = ("REPORT.md", "summary.json")
            expected = {
                name: (
                    (tables.HERE / name).read_bytes(),
                    (tables.HERE / name).stat().st_mtime_ns,
                )
                for name in outputs
            }
            assert tables.main(["--check"]) == 0
            assert expected == {
                name: (
                    (tables.HERE / name).read_bytes(),
                    (tables.HERE / name).stat().st_mtime_ns,
                )
                for name in outputs
            }

            report_path = tables.HERE / "REPORT.md"
            appendix = "\n\n## P0 逐層歸因交接（PR #123）\nmanual handoff\n"
            report_path.write_bytes(expected["REPORT.md"][0] + appendix.encode())
            appended_report = (
                report_path.read_bytes(),
                report_path.stat().st_mtime_ns,
            )
            assert tables.main(["--check"]) == 0
            assert appended_report == (
                report_path.read_bytes(),
                report_path.stat().st_mtime_ns,
            )
            report_path.write_bytes(expected["REPORT.md"][0])

            for name in outputs:
                path = tables.HERE / name
                path.write_bytes(expected[name][0] + b"\nchanged\n")
                before_check = {
                    output: (
                        (tables.HERE / output).read_bytes(),
                        (tables.HERE / output).stat().st_mtime_ns,
                    )
                    for output in outputs
                }
                assert tables.main(["--check"]) != 0
                assert before_check == {
                    output: (
                        (tables.HERE / output).read_bytes(),
                        (tables.HERE / output).stat().st_mtime_ns,
                    )
                    for output in outputs
                }
                for output in outputs:
                    (tables.HERE / output).write_bytes(expected[output][0])
        finally:
            tables.HERE = old_here
    print("report rendering self-check passed")


if __name__ == "__main__":
    demo()
    report_demo()

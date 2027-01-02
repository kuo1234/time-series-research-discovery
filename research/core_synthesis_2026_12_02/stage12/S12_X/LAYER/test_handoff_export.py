#!/usr/bin/env python3
"""Small CPU checks for candidate ranks and E1 event interval export."""
import csv
import gzip
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

from handoff_export import (
    BASE_ARMS,
    FUSIONS,
    SYSTEMS,
    candidate_hits,
    candidate_maxima,
    candidate_means,
    events_from_labels,
    export,
    point_systems,
    requested_comparators,
    rank_nms,
    reference_ids,
    robust_test_segment,
    series_key,
    sha256_bytes,
    starts_for,
)


def demo():
    assert requested_comparators("L4") == ["B0_window_max", "L12", "W6"]
    assert requested_comparators("L6") == ["B0_window_max", "L12", "W6"]
    assert requested_comparators("L12") == ["B0_window_max", "W6"]
    assert requested_comparators("W6") == ["B0_window_max"]

    starts = np.array([100, 160, 220, 280], dtype=np.int64)
    scores = np.array([4.0, 3.0, 2.0, 2.0])
    order, before, after, blocked, selected = rank_nms(scores, starts, budget=2)
    assert order.tolist() == [0, 1, 2, 3]  # score tie resolves to earlier start
    assert before.tolist() == [1, 2, 3, 4]
    assert after.tolist() == [1, 0, 2, 0]
    assert blocked.tolist() == [-1, 100, -1, 220]
    assert selected.tolist() == [True, False, True, False]

    signal = np.arange(700, dtype=np.float64)
    means = candidate_means(signal, cut=100, right=700)
    maxima = candidate_maxima(signal, cut=100, right=700)
    assert means.shape == maxima.shape == (7,)
    assert means[0] == 219.5 and maxima[0] == 339
    assert events_from_labels([0, 1, 1, 0, 1], offset=100) == [(101, 103), (104, 105)]
    assert candidate_hits(
        np.array([100, 160, 220]), np.array([True, False, True]),
        [(150, 151), (461, 462)],
    ).tolist() == [True, False]

    z, meta = robust_test_segment(np.array([0, 1, 2, 3, 100, 101, 102, 103]), 4)
    assert meta["median"] == 101.5 and meta["iqr"] == 1.5
    assert np.allclose(z[4:], [-1, -1 / 3, 1 / 3, 1])

    points = {
        "B0": np.arange(8, dtype=np.float32),
        "L4": np.arange(8, dtype=np.float32) ** 2,
        "L6": np.arange(8, dtype=np.float32) ** 2,
        "L8": np.arange(8, dtype=np.float32) ** 2,
        "L10": np.arange(8, dtype=np.float32) ** 2,
        "L12": np.arange(8, dtype=np.float32),
        "M5": np.arange(8, dtype=np.float32) ** 2,
        "W6": np.arange(8, dtype=np.float32) ** 2,
    }
    usable = {name: True for name in points}
    systems, _ = point_systems(points, 4, usable)
    expected = (
        robust_test_segment(points["B0"], 4)[0]
        + robust_test_segment(points["L4"], 4)[0]
    ) / 2
    assert np.allclose(systems["B0+L4/mean"], expected)
    usable["L6"] = False
    systems, _ = point_systems(points, 4, usable)
    assert np.array_equal(systems["B0+L6/mean"], points["B0"])
    print("handoff export self-check passed")


def integration_demo():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        layer_dir, cache_dir = root / "layer", root / "cache"
        data_dir, out_dir = root / "series", root / "handoff"
        for path in (layer_dir, cache_dir, data_dir):
            path.mkdir()
        pool = []
        all_metrics, all_events, records = [], [], []
        runner_sha, weights_sha = "r" * 64, "w" * 64
        run_fingerprint = {
            "version": "fixture-run", "encoder": "fixture-encoder", "W": 240,
            "weights_sha256": weights_sha, "runner_sha256": runner_sha,
            "s7_readout_sha256": "s" * 64, "s4_harness_sha256": "h" * 64,
            "encoder_loader_sha256": "e" * 64, "xlib_sha256": "x" * 64,
            "a_run_contract_sha256": "a" * 64, "w6_readout_sha256": "b" * 64,
            "layers": [4, 6, 8, 10, 12], "dtype": "float32",
            "token_shape_per_view": [225, 896],
            "render": "Agg 240x240; whole-series preprocess; lw1; marker * .1; x=[s,s+W-1]",
            "batch_size": 32,
        }
        run_metadata = {
            **run_fingerprint, "source_encoder": run_fingerprint["encoder"],
            "n_pool": 109, "n_scored": 109, "n_groups": 9,
            "runner_sha256": runner_sha, "weights_sha256": weights_sha,
            "cuda_fraction": .25, "python": "3.fixture", "numpy": "fixture",
            "torch": "fixture", "cuda_device": "fixture",
            "s7_readout_sha256": run_fingerprint["s7_readout_sha256"],
            "s4_harness_sha256": run_fingerprint["s4_harness_sha256"],
            "encoder_loader_sha256": run_fingerprint["encoder_loader_sha256"],
            "xlib_sha256": run_fingerprint["xlib_sha256"],
            "a_run_contract_sha256": run_fingerprint["a_run_contract_sha256"],
            "w6_readout_sha256": run_fingerprint["w6_readout_sha256"],
        }
        length, cut = 2400, 600
        time_axis = np.arange(length, dtype=np.float64)
        for i in range(109):
            sid, group = f"synthetic::series-{i:03d}", f"g{i % 9}"
            pool.append({
                "id": sid, "group_id": group, "T": str(length),
                "train_end": str(cut), "P0": "60", "half": "dev", "stratum": "fixture",
            })
            labels = np.zeros(length, dtype=np.uint8)
            labels[710:755] = 1
            labels[1510:1535] = 1
            x = np.sin(time_axis / 17) + time_axis / length
            np.savez_compressed(
                data_dir / (series_key(sid)[:24] + ".npz"),
                id=np.asarray(sid), x=x, label=labels,
            )
            base = (np.sin(time_axis / (11 + i % 5)) + time_axis / length).astype(np.float32)
            scores = {"B0": base, "L12": base.copy()}
            for arm in ("L4", "L6", "L8", "L10", "M5", "W6"):
                scores[arm] = (
                    base + np.float32(.15) * np.sin(time_axis / (5 + len(arm) + i % 3))
                ).astype(np.float32)
            refs = reference_ids(len(starts_for(length)))
            eval_starts = cut + np.arange(0, length - cut - 240 + 1, 60, dtype=np.int64)
            legal_counts = (
                np.abs(starts_for(length)[refs][None, :] - eval_starts[:, None]) >= 240
            ).sum(1)
            assert np.all(legal_counts >= 3)
            timing = {
                "encode_seconds": 1.0, "shared_forward_views": len(starts_for(length)),
                "L12": {"parity_ok": True, "b0_store_max_abs": 0.0, "usable_ref": True},
                **{
                    arm: {
                        "usable_ref": True, "legal_test_lt3": 0,
                        "pcw_seconds": .1, "b0_readout_seconds": .2,
                    }
                    for arm in ("L4", "L6", "L8", "L10", "M5")
                },
                "W6": {"om_perm_seconds": .1},
            }
            usable = {arm: True for arm in BASE_ARMS}
            systems, calibration = point_systems(scores, cut, usable)
            cache_path = cache_dir / (series_key(sid)[:24] + ".npz")
            np.savez_compressed(cache_path, **scores)
            baseline_sha = hashlib.sha256((sid + "b0").encode()).hexdigest()
            record = {
                "id": sid, "baseline_sha256": baseline_sha,
                "calibration": calibration,
                "l12_parity_ok": True, "l12_b0_max_abs": 0.0,
            }
            records.append(record)
            fingerprint = {
                **run_fingerprint, "id": sid,
                "input_sha256": sha256_bytes(np.ascontiguousarray(x).tobytes()),
                "starts_sha256": sha256_bytes(starts_for(length).tobytes()),
            }
            meta = {
                "fingerprint": fingerprint, "baseline_sha256": baseline_sha,
                "scores_sha256": hashlib.sha256(cache_path.read_bytes()).hexdigest(),
                "timing_seconds": timing,
            }
            (cache_dir / (series_key(sid)[:24] + ".json")).write_text(json.dumps(meta))
            test_events = events_from_labels(labels[cut:], cut)
            for arm in SYSTEMS:
                means = candidate_means(systems[arm], cut, length)
                budget = int(np.ceil(len(means) / 100))
                selected = rank_nms(means, eval_starts, budget)[4]
                hits = candidate_hits(eval_starts, selected, test_events)
                branch_ok = (
                    True if arm == "B0" else
                    usable[FUSIONS[arm.rsplit("/", 1)[0]]] if "/" in arm else
                    usable["L6"] if arm == "W6" else
                    timing.get(arm, {}).get("usable_ref", arm == "L12")
                )
                all_metrics.append({
                    "id": sid, "group_id": group, "system": arm,
                    "usable_ref": int(arm == "B0" or "/" in arm or branch_ok),
                    "branch_usable": int(branch_ok), "n_events": len(test_events),
                    "event_recall": float(hits.mean()), "ap": ".5", "vus_pr": ".4",
                    "selected_windows": int(selected.sum()),
                    "fully_normal_windows": 0, "normal_points": int((labels[cut:] == 0).sum()),
                    "p99_false_points": 0, "p99_false_segments": 0, "p99_tau": 1,
                    "readout_seconds": .3, "calibration_fallback": "",
                    "encoded_views_shared": len(starts_for(length)),
                    "encode_seconds_shared": 1, "peak_gpu_allocated_bytes": 10,
                    "peak_gpu_reserved_bytes": 20,
                })
                if arm != "B0":
                    for event_index, (start, stop) in enumerate(test_events):
                        all_events.append({
                            "id": sid, "system": arm, "event_index": event_index + 1,
                            "event_start_test": start - cut,
                            "event_end_test": stop - cut,
                            "system_hit": int(hits[event_index]),
                        })

        def write_rows(path, rows):
            fields = list(dict.fromkeys(k for row in rows for k in row))
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)

        write_rows(layer_dir / "pool.csv", pool)
        write_rows(layer_dir / "system_metrics.csv", all_metrics)
        write_rows(layer_dir / "events.csv", all_events)
        (layer_dir / "REPORT.md").write_text("# LAYER report\n")
        (layer_dir / "run.json").write_text(json.dumps({
            **run_metadata, "cache_records": records,
            "pool_csv_sha256": hashlib.sha256((layer_dir / "pool.csv").read_bytes()).hexdigest(),
        }))
        exit_path = root / "exit.status"
        exit_path.write_text("0\n")
        index = export(layer_dir, cache_dir, data_dir, out_dir, exit_status=exit_path)
        assert index["pool_count"] == 109 and index["group_count"] == 9
        assert index["files"]["candidate_scores.f64le.bin"]["bytes"] > 0
        binary_index = json.loads((out_dir / "candidate_scores.index.json").read_text())
        assert len(binary_index["records"]) == 109 * 21
        binary = (out_dir / binary_index["data_file"]).read_bytes()
        for record in binary_index["records"]:
            chunk = binary[record["offset_bytes"]:record["offset_bytes"] + record["length_bytes"]]
            assert hashlib.sha256(chunk).hexdigest() == record["score_sha256"]
        assert sum(1 for _ in csv.DictReader((out_dir / "B_series_arms.csv").open())) == 109 * len(SYSTEMS)
        pairs = list(csv.DictReader((out_dir / "paired_group_results.csv").open()))
        assert len(pairs) == 18 * 9
        assert {row["comparator"] for row in pairs} == {"B0_window_max", "L12", "W6"}
        assert sum(1 for _ in csv.DictReader((out_dir / "leave_one_group_out.csv").open())) == 18 * 10
        with gzip.open(out_dir / "event_candidates.csv.gz", "rt") as stream:
            assert {"first_event_rank", "first_event_window", "kth_window"} <= set(
                next(csv.reader(stream))
            )
        assert "P0 逐層歸因交接" in (layer_dir / "REPORT.md").read_text()
        assert "逐件配對結果摘要" in (layer_dir / "REPORT.md").read_text()
        assert "W6" in (layer_dir / "REPORT.md").read_text()
        assert (layer_dir / "HANDOFF_INDEX.md").is_file()
    print("handoff export integration self-check passed")


if __name__ == "__main__":
    demo()
    integration_demo()

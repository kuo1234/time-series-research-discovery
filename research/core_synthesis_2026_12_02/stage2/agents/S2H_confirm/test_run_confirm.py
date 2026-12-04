from __future__ import annotations

import unittest

import numpy as np

import run_confirm as runner


class ConfirmPipelineTests(unittest.TestCase):
    def test_visibility_probe_counts_each_event(self):
        images = np.zeros((2, 240, 240), dtype=np.uint8)
        baseline = images.copy()
        images[0, :, 20:25] = 255
        images[1, :, 10:15] = 255
        events = [
            {"start": 20, "end": 24},
            {"start": 70, "end": 74},
        ]
        self.assertEqual(runner.plot_visibility_ok(images, baseline, events), 2)

    def test_bootstrap_summary_uses_base_as_unit(self):
        metric_rows = []
        for base, delta in (("b1", 1.0), ("b2", 2.0), ("b3", 3.0)):
            for method, value in (
                ("ZFUSE_NUM", 2.0),
                ("BASE_LMP", 1.0),
                ("BASE_P", 1.5),
                ("STITCHED_PRESERVE_DET_TRIM_NUM", 2.0 + delta),
            ):
                metric_rows.append({
                    "base": base,
                    "held_base": base,
                    "condition": "W|SPIKE4_a0.4",
                    "group": "W",
                    "position": "",
                    "scope": "SPIKE4_a0.4",
                    "method": method,
                    "tau": 1.0,
                    "weak_local_ap": value,
                    "far_point_1pct": 0.01,
                })
        freeze = {
            "candidate_methods": ["STITCHED_PRESERVE_DET_TRIM_NUM"],
            "bootstrap_seed": 73,
        }
        result = runner.summarize_outer_lobo(
            metric_rows, [], [], freeze
        )
        summary = next(
            row for row in result["metric_summary"]
            if row["group"] == "W"
            and row["method"] == "STITCHED_PRESERVE_DET_TRIM_NUM"
            and row["metric"] == "weak_local_ap"
        )
        self.assertEqual(summary["n_base"], 3)
        self.assertEqual(summary["mean"], 4.0)
        delta = next(
            row for row in result["paired_deltas"]
            if row["group"] == "W"
            and row["method"] == "STITCHED_PRESERVE_DET_TRIM_NUM"
            and row["control"] == "ZFUSE_NUM"
            and row["metric"] == "weak_local_ap"
        )
        self.assertEqual(delta["n_pos"], 3)
        self.assertEqual(delta["n_neg"], 0)

    def test_freeze_requires_owner_frozen_status(self):
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "freeze.json"
            path.write_text(json.dumps({"status": "DRAFT"}))
            with self.assertRaises(PermissionError):
                runner.read_freeze(path)

    def test_frozen_plan_requires_exact_count_and_fits_reserve(self):
        import json
        import tempfile
        from pathlib import Path

        base_ids = [
            {"family": family, "seed": seed}
            for family, seed in zip(
                ("ARMA21_T", "DUALDRIFT", "SMOOTH_SV"),
                (202701010001, 202701010002, 202701010003),
            )
        ]
        manifest = {
            "status": "FROZEN",
            "seed_namespace": "S2H:CONF2:v1",
            "base_ids": base_ids,
            "candidate_methods": ["STITCHED_PRESERVE_DET_TRIM_NUM"],
            "primary_method": "STITCHED_PRESERVE_DET_TRIM_NUM",
            "primary_endpoints": ["weak_local_ap"],
            "threshold_policy": "outer LOBO",
            "decision_rules": ["frozen before generation"],
            "bootstrap_seed": 7,
            "planned_encode_forwards": 3 * 27 * 21,
            "max_encode_forwards": runner.MAX_CONFIRM_FORWARD,
            "s2b_source_sha256": {"s2_harness.py": "test"},
            "s2c_source_sha256": {"i96_core.py": "test"},
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "freeze.json"
            path.write_text(json.dumps(manifest))
            self.assertEqual(runner.read_freeze(path)["planned_encode_forwards"], 1701)

            manifest["planned_encode_forwards"] += 1
            path.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                runner.read_freeze(path)


if __name__ == "__main__":
    unittest.main()

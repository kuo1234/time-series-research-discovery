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
        candidate_decisions = [
            row for row in result["followup2_decision_rows"]
            if row["candidate"] == "STITCHED_PRESERVE_DET_TRIM_NUM"
        ]
        self.assertEqual(len(candidate_decisions), 22)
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
            "planned_encode_forwards": 3 * runner.FORWARDS_PER_BASE,
            "max_encode_forwards": runner.MAX_BASES * runner.FORWARDS_PER_BASE,
            "s2b_source_sha256": {"s2_harness.py": "test"},
            "s2c_source_sha256": {"i96_core.py": "test"},
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "freeze.json"
            path.write_text(json.dumps(manifest))
            self.assertEqual(
                runner.read_freeze(path)["planned_encode_forwards"],
                3 * runner.FORWARDS_PER_BASE,
            )

            manifest["planned_encode_forwards"] += 1
            path.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                runner.read_freeze(path)

    def test_direct_plan_uses_canonical_remaining_and_balances_families(self):
        snapshot = {
            "summary": {
                "phase_caps": {
                    "confirm": {
                        "cap": 2520,
                        "remaining": 2520,
                        "used_or_reserved": 0,
                    }
                }
            }
        }
        four = runner.build_confirmation_plan(
            4, runner.METHOD_CANDIDATES, snapshot
        )
        self.assertEqual(four["planned_encode_forwards"], 4 * 567)
        self.assertEqual(four["family_counts"], {
            "ARMA21_T": 2, "DUALDRIFT": 1, "SMOOTH_SV": 1,
        })
        self.assertEqual(
            [row["seed"] for row in four["base_ids"]],
            [202701010001, 202701010002, 202701010003, 202701010004],
        )
        with self.assertRaisesRegex(ValueError, "at most 4 whole bases"):
            runner.build_confirmation_plan(
                5, runner.METHOD_CANDIDATES, snapshot
            )

        expanded = {
            "summary": {
                "phase_caps": {
                    "confirm": {"cap": 7000, "remaining": 7000},
                },
            },
        }
        twelve = runner.build_confirmation_plan(
            12, runner.METHOD_CANDIDATES, expanded
        )
        self.assertEqual(twelve["planned_encode_forwards"], 6804)
        self.assertEqual(set(twelve["family_counts"].values()), {4})

    def test_candidate_set_and_forward_math_are_explicit(self):
        self.assertEqual(runner.FORWARDS_PER_BASE, 567)
        self.assertEqual(
            runner.validate_candidate_methods(runner.METHOD_CANDIDATES),
            runner.METHOD_CANDIDATES,
        )
        with self.assertRaisesRegex(ValueError, "must be included"):
            runner.validate_candidate_methods(
                ["PRESERVE_VIEWEX_DET_TRIM_NUM"]
            )

    def test_runtime_gate_pins_versions_and_phase_r_venv(self):
        runner.validate_runtime_versions(runner.EXPECTED_RUNTIME_VERSIONS)
        wrong = dict(runner.EXPECTED_RUNTIME_VERSIONS)
        wrong["matplotlib"] = "3.11.0"
        with self.assertRaisesRegex(RuntimeError, "unverified S2H runtime"):
            runner.validate_runtime_versions(wrong)
        runner.validate_python_executable(
            str(runner.EXPECTED_PYTHON_EXECUTABLE)
        )
        with self.assertRaisesRegex(RuntimeError, "must run with"):
            runner.validate_python_executable("/usr/bin/python3")

    def test_scope_rows_are_summarized_separately_from_core_weak(self):
        rows = []
        for base in ("b1", "b2", "b3"):
            for method, value in (
                ("ZFUSE_NUM", 0.1),
                ("STITCHED_PRESERVE_DET_TRIM_NUM", 0.2),
            ):
                for condition, scope, metric_value in (
                    ("W|SPIKE4_a0.4", "SPIKE4_a0.4", value),
                    ("W|BUMP16_a0.5", "BUMP16_a0.5", 0.9),
                ):
                    rows.append({
                        "base": base,
                        "held_base": base,
                        "condition": condition,
                        "group": "W",
                        "position": "",
                        "scope": scope,
                        "method": method,
                        "tau": 1.0,
                        "weak_local_ap": metric_value,
                    })
        result = runner.summarize_outer_lobo(
            rows, [], [], {
                "candidate_methods": ["STITCHED_PRESERVE_DET_TRIM_NUM"],
                "bootstrap_seed": 17,
            },
        )
        core = next(
            row for row in result["metric_summary"]
            if row["group"] == "W"
            and row["method"] == "STITCHED_PRESERVE_DET_TRIM_NUM"
        )
        scope = next(
            row for row in result["metric_summary"]
            if row["group"] == "SCOPE|BUMP16_a0.5"
            and row["method"] == "STITCHED_PRESERVE_DET_TRIM_NUM"
        )
        self.assertAlmostEqual(core["mean"], 0.2)
        self.assertAlmostEqual(scope["mean"], 0.9)


if __name__ == "__main__":
    unittest.main()

import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from tools.route_b_gate import (
    CausalBudgetedRouter,
    _conformal_order_statistic,
    calibrate_gate,
    fit_normalizer,
    retrospective_diagnostic,
)


class RouteBGateTests(unittest.TestCase):
    def setUp(self):
        fit = {f"fit-{i}": [(0.0, 0.0), (1.0, 1.0)] for i in range(2)}
        calibration = {f"cal-{i}": [(0.1, 0.1), (0.2, 0.2)] for i in range(19)}
        self.normalizer = fit_normalizer(fit)
        self.gate = calibrate_gate(self.normalizer, calibration, alpha=0.05)

    def test_split_conformal_resolution_is_finite_sample_aware(self):
        self.assertEqual(_conformal_order_statistic(list(range(19)), 0.05), 18.0)
        self.assertEqual(_conformal_order_statistic(list(range(20)), 0.01), float("inf"))

    def test_fit_calibration_and_test_episode_overlap_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "fit/calibration episodes overlap"):
            calibrate_gate(self.normalizer, {"fit-0": [(0.1, 0.1)]})
        with self.assertRaisesRegex(ValueError, "test episodes overlap"):
            CausalBudgetedRouter(
                self.gate,
                test_episode_ids=["cal-0"],
                total_windows=1,
                total_image_budget=2,
            )

    def test_router_rejects_lookahead_and_out_of_order_windows(self):
        router = CausalBudgetedRouter(
            self.gate,
            test_episode_ids=["test-0", "test-1"],
            total_windows=2,
            total_image_budget=4,
        )
        t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
        with self.assertRaisesRegex(ValueError, "lookahead"):
            router.route(
                episode_id="test-0",
                window_id="w0",
                window_end=t0,
                features_available_at=t0 + timedelta(seconds=1),
                joint_score=0.0,
                cross_channel_residual=0.0,
            )
        router.route(
            episode_id="test-0",
            window_id="w0",
            window_end=t0,
            features_available_at=t0,
            joint_score=0.0,
            cross_channel_residual=0.0,
        )
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            router.route(
                episode_id="test-1",
                window_id="w1",
                window_end=t0,
                features_available_at=t0,
                joint_score=0.0,
                cross_channel_residual=0.0,
            )

    def test_budget_is_exactly_counted_and_missing_score_is_not_zero(self):
        router = CausalBudgetedRouter(
            self.gate,
            test_episode_ids=[f"test-{i}" for i in range(4)],
            total_windows=4,
            total_image_budget=8,
        )
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        decisions = []
        for index in range(4):
            now = start + timedelta(minutes=index)
            decisions.append(
                router.route(
                    episode_id=f"test-{index}",
                    window_id=f"w{index}",
                    window_end=now,
                    features_available_at=now,
                    joint_score=100.0,
                    cross_channel_residual=100.0,
                )
            )
        self.assertEqual([decision.route for decision in decisions], [
            "ESCALATE", "ESCALATE", "SKIPPED_BUDGET", "SKIPPED_BUDGET"
        ])
        self.assertEqual(router.image_equivalents_spent, 8)
        self.assertEqual(router.escalations_used, 2)
        self.assertIsNone(decisions[0].fine_score)
        unavailable = router.record_fine_score(decisions[0], None)
        self.assertEqual(unavailable.route, "FINE_UNAVAILABLE")
        self.assertIsNone(unavailable.fine_score)
        scored = router.record_fine_score(decisions[1], 0.0)
        self.assertEqual(scored.route, "FINE_SCORED")
        self.assertEqual(scored.fine_score, 0.0)

    def test_budget_must_cover_always_run_joint_stage(self):
        with self.assertRaisesRegex(ValueError, "cover the first-stage images"):
            CausalBudgetedRouter(
                self.gate,
                test_episode_ids=["test-0"],
                total_windows=2,
                total_image_budget=1,
            )

    def test_nonfinite_gate_features_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            self.normalizer.score(float("nan"), 0.0)

    def test_archived_diagnostic_is_descriptive_and_does_not_fit_on_losses(self):
        root = Path(__file__).resolve().parents[1]
        report = retrospective_diagnostic(
            root / "experiments/swat_p2_attempt2/results/metrics.json",
            root / "experiments/swat_p2_attempt2/results/vision.json",
        )
        self.assertEqual(report["status"], "RETROSPECTIVE_DESCRIPTIVE_ONLY")
        self.assertEqual(report["positive_q99_exceedances"], 0)
        self.assertEqual(report["normal_q99_exceedances"], 2)
        self.assertFalse(report["candidate_gate_fitted"])
        self.assertFalse(report["test_labels_used_for_threshold_selection"])
        self.assertTrue(all(not row["crosses_normal_q99"] for row in report["archived_i_full_joint_loss_cases"]))


if __name__ == "__main__":
    unittest.main()

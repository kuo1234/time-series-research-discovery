"""Unit tests verifying P0-B algebraic counterexamples and algorithmic contracts for CPD.
Run with: pytest research/cpd_conditional_phase_density/test_cpd.py
"""
import numpy as np
import pytest
from scipy.special import i0

from research.cpd_conditional_phase_density.generator import (
    make_pure_phase_scenario,
    make_multimodal_scenario,
    make_phase_drift_scenario,
    make_phase_independent_scenario,
    make_sparse_correlated_scenario,
    make_reference_contamination_scenario,
    make_point_vs_contextual_scenario,
    estimate_period_acf,
)
from research.cpd_conditional_phase_density.cpd_core import (
    circular_dist,
    logsumexp,
    von_mises_log_kde,
    conditional_phase_density_ratio,
    extract_window_patches,
    compute_all_arms_scores,
    project_patch_scores_to_points,
    evaluate_arm_metrics,
)


class TestAlgebraicCounterexamples:
    """P0-B Analytic and Hand Counterexamples."""

    def test_zero_distance_multiplicative_failure(self):
        """Counterexample 1:
        When shape is identical (S_knn = 0), multiplicative penalty S_knn * (1 + pen) = 0,
        failing to detect pure phase anomaly.
        Additive / CPD ratio correctly outputs non-zero anomaly score.
        """
        s_knn = 0.0
        # Phase is completely wrong (angular distance = pi)
        phase_penalty = 1.0  # normalized max penalty
        
        # Multiplicative arm
        s_mult = s_knn * (1.0 + 2.0 * phase_penalty)
        assert s_mult == 0.0, "Multiplicative penalty must fail when S_knn = 0"

        # Additive arm
        s_add = s_knn + 0.5 * phase_penalty
        assert s_add > 0.0, "Additive penalty must be non-zero even when S_knn = 0"

    def test_multimodal_normal_bimodal_modes(self):
        """Counterexample 2:
        Normal shapes occur at both 0 and pi.
        Single-mode resultant length R collapses to 0.
        Circular Von Mises KDE retains high density at both 0 and pi, and drops at pi/2.
        """
        # Reference phases: 50% at 0, 50% at pi
        ref_phases = np.array([0.0] * 50 + [np.pi] * 50)
        
        # Single-mode mean resultant length: R = |mean(exp(i * theta))|
        R = np.abs(np.mean(np.exp(1j * ref_phases)))
        assert R < 1e-10, "Mean resultant length R must collapse to 0 on balanced bimodal distribution"

        # Circular Von Mises KDE
        kappa = 5.0
        query_phases = np.array([0.0, np.pi, np.pi / 2.0])
        log_dens = von_mises_log_kde(query_phases, ref_phases, kappa=kappa)
        dens = np.exp(log_dens)

        # Mode at 0 and mode at pi should both have high density
        assert dens[0] > 0.3, "Density at mode 0 must be high"
        assert dens[1] > 0.3, "Density at mode pi must be high"
        assert abs(dens[0] - dens[1]) < 1e-6, "Symmetric bimodal modes must have equal density"
        
        # Quadrature phase pi/2 should have very low density
        assert dens[2] < 0.05, "Quadrature phase pi/2 must have low density"
        assert dens[0] / dens[2] > 10.0, "Modes should be at least 10x denser than quadrature valley"

    def test_uniform_phase_prior_correction_null(self):
        """Counterexample 3:
        When shape and phase are independent and reference phases are uniformly distributed,
        prior-corrected density ratio A_phase should be ~0 (within finite-sample estimation error).
        """
        rng = np.random.default_rng(42)
        # 1000 uniform reference phases
        universe_phases = rng.uniform(0, 2 * np.pi, size=1000)
        # Query at multiple test phases
        query_phases = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
        # Neighbors of shape z are also randomly/uniformly distributed
        neighbor_phases = rng.uniform(0, 2 * np.pi, size=(len(query_phases), 100))

        A_phase = conditional_phase_density_ratio(
            query_phases, neighbor_phases, universe_phases, kappa=2.0
        )
        # Should be close to 0 (ratio p_prior / p_cond ~ 1 => log ~ 0)
        assert np.max(np.abs(A_phase)) < 0.35, f"Prior-corrected A_phase should be near 0 on uniform, got max {np.max(np.abs(A_phase))}"

    def test_numerical_stability_large_kappa(self):
        """Test that Von Mises log KDE doesn't overflow or produce NaN even with large kappa."""
        theta_q = np.array([0.0, np.pi])
        theta_ref = np.array([0.0, 0.1, 0.2])
        for k in [1.0, 10.0, 50.0, 100.0]:
            log_dens = von_mises_log_kde(theta_q, theta_ref, kappa=k)
            assert not np.any(np.isnan(log_dens)), f"NaN detected at kappa={k}"
            assert not np.any(np.isinf(log_dens)), f"Inf detected at kappa={k}"


class TestGeneratorScenarios:
    """Verify that all 7 synthetic scenario generators produce valid outputs."""

    @pytest.mark.parametrize("scenario_func,name", [
        (make_pure_phase_scenario, "pure_phase"),
        (make_multimodal_scenario, "multimodal_normal"),
        (make_phase_drift_scenario, "phase_drift"),
        (make_phase_independent_scenario, "phase_independent"),
        (make_sparse_correlated_scenario, "sparse_correlated"),
        (make_reference_contamination_scenario, "reference_contamination"),
        (make_point_vs_contextual_scenario, "point_vs_contextual"),
    ])
    def test_generator_integrity(self, scenario_func, name):
        series = scenario_func(seed=101)
        assert series.scenario == name
        assert len(series.t) == len(series.x) == len(series.labels)
        assert not np.any(np.isnan(series.x))
        assert not np.any(np.isinf(series.x))
        assert np.sum(series.labels) > 0, "Scenario must contain injected anomalies"
        assert np.sum(series.labels == 0) > 0, "Scenario must contain normal background"
        assert series.period > 0
        assert series.estimated_period > 0


class TestPipelineExecution:
    """Verify end-to-end score calculation and evaluation metrics on synthetic data."""

    def test_end_to_end_smoke(self):
        series = make_pure_phase_scenario(seed=101, T=480, P=48)
        Z, window_starts, patch_indices = extract_window_patches(series.x, W=120, S=30, N_patches=8)
        assert Z.shape[0] > 0
        assert Z.shape[1] == 8
        
        scores = compute_all_arms_scores(
            Z, window_starts, patch_indices, period=series.estimated_period, OVL=2, k_nn=3
        )
        assert "window_knn_k3" in scores
        assert "cpd_ratio" in scores
        assert "hard_ppm" in scores

        for arm_name, s_arr in scores.items():
            assert not np.any(np.isnan(s_arr)), f"NaN in {arm_name}"
            pt_scores = project_patch_scores_to_points(s_arr, patch_indices, T=len(series.x))
            assert len(pt_scores) == len(series.x)
            metrics = evaluate_arm_metrics(pt_scores, series.labels, series.anomaly_type, series.scenario)
            assert 0.0 <= metrics["AP"] <= 1.0

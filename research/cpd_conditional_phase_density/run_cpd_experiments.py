"""Unified CPU runner for CPD (Conditional Phase Density) P0 mechanism verification.
Evaluates 7 scenarios across exploration and confirmation seeds.
Generates comprehensive JSON and CSV reports.
Strictly CPU only: no CLIP, no GPU, no real data.
"""
import json
import os
import pathlib
import time
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

from research.cpd_conditional_phase_density.generator import (
    generate_scenario_dataset,
    SyntheticSeries,
)
from research.cpd_conditional_phase_density.cpd_core import (
    extract_window_patches,
    compute_all_arms_scores,
    project_patch_scores_to_points,
    evaluate_arm_metrics,
)

SCENARIOS = [
    "pure_phase",
    "multimodal_normal",
    "phase_drift",
    "phase_independent",
    "sparse_correlated",
    "reference_contamination",
    "point_vs_contextual",
]

EXPLORATION_SEEDS = [101, 102, 103]
CONFIRMATION_SEEDS = [201, 202, 203, 204, 205]

ARMS = [
    "window_knn_k3",
    "hard_ppm",
    "rand_matched",
    "mult_phase_penalty",
    "add_linear_penalty",
    "uncorrected_circular_kde",
    "cpd_ratio",
    "score_fusion_baseline",
]


def run_single_series(
    series: SyntheticSeries,
    W: int = 240,
    S: int = 60,
    N_patches: int = 15,
    kappa: float = 5.0,
    K_phase_neighbors: int = 15,
    lambda_phase: float = 1.0,
) -> Dict[str, Dict[str, float]]:
    """Run all arms on a single synthetic series and evaluate metrics."""
    T = len(series.x)
    if T < 600:
        W = 120
        S = 30
        N_patches = 8
    
    Z, window_starts, patch_indices = extract_window_patches(
        series.x, W=W, S=S, N_patches=N_patches
    )
    
    scores = compute_all_arms_scores(
        Z,
        window_starts,
        patch_indices,
        period=series.estimated_period,
        OVL=3 if W == 240 else 2,
        k_nn=3,
        K_phase_neighbors=K_phase_neighbors,
        kappa=kappa,
        lambda_phase=lambda_phase,
    )

    arm_metrics = {}
    for arm_name in ARMS:
        patch_sc = scores[arm_name]
        pt_sc = project_patch_scores_to_points(patch_sc, patch_indices, T=T)
        m = evaluate_arm_metrics(pt_sc, series.labels, series.anomaly_type, series.scenario)
        arm_metrics[arm_name] = m

    return arm_metrics


def run_full_benchmark(
    seeds_dict: Dict[str, List[int]],
    output_dir: pathlib.Path,
    kappa: float = 5.0,
    K_phase_neighbors: int = 15,
    lambda_phase: float = 1.0,
) -> Tuple[pd.DataFrame, Dict]:
    """Run full benchmark across scenarios and seed partitions."""
    rows = []
    t0 = time.time()

    for partition, seeds in seeds_dict.items():
        print(f"--- Running Partition: {partition} (seeds: {seeds}) ---")
        for sc in SCENARIOS:
            print(f"  Evaluating Scenario: {sc}...")
            dataset = generate_scenario_dataset(sc, seeds)
            for series in dataset:
                arm_metrics = run_single_series(
                    series,
                    kappa=kappa,
                    K_phase_neighbors=K_phase_neighbors,
                    lambda_phase=lambda_phase,
                )
                for arm, metrics in arm_metrics.items():
                    row = {
                        "partition": partition,
                        "scenario": sc,
                        "seed": series.seed,
                        "arm": arm,
                        "AP": metrics["AP"],
                        "recall_at_95spec": metrics.get("recall_at_95spec", 0.0),
                        "FPR_normal": metrics.get("FPR_normal", 0.0),
                        "pure_phase_recall": metrics.get("pure_phase_recall", np.nan),
                        "pure_phase_sub_ap": metrics.get("pure_phase_sub_ap", np.nan),
                        "point_spike_recall": metrics.get("point_spike_recall", np.nan),
                        "contextual_phase_recall": metrics.get("contextual_phase_recall", np.nan),
                    }
                    rows.append(row)

    elapsed = time.time() - t0
    df = pd.DataFrame(rows)

    # Compute summary tables
    summary_by_arm_scenario = (
        df.groupby(["partition", "scenario", "arm"])[["AP", "recall_at_95spec", "FPR_normal"]]
        .mean()
        .reset_index()
    )

    # Compute overall deltas relative to window_knn_k3
    knn_df = df[df.arm == "window_knn_k3"].set_index(["partition", "scenario", "seed"])
    deltas = []
    for arm in ARMS:
        arm_df = df[df.arm == arm].set_index(["partition", "scenario", "seed"])
        delta_ap = arm_df["AP"] - knn_df["AP"]
        for (part, sc, seed), d_val in delta_ap.items():
            deltas.append({
                "partition": part,
                "scenario": sc,
                "seed": seed,
                "arm": arm,
                "delta_AP_vs_knn": d_val,
                "min_AP": arm_df.loc[(part, sc, seed), "AP"],
            })
    delta_df = pd.DataFrame(deltas)

    # Aggregated metrics for final decision gates
    gate_stats = {}
    for part in ["exploration", "confirmation"]:
        part_df = delta_df[delta_df.partition == part]
        gate_stats[part] = {}
        for arm in ARMS:
            sub = part_df[part_df.arm == arm]
            gate_stats[part][arm] = {
                "mean_delta_AP": float(sub["delta_AP_vs_knn"].mean()),
                "min_AP": float(sub["min_AP"].min()),
                "worst_delta_AP": float(sub["delta_AP_vs_knn"].min()),
                "scenario_means": {
                    sc: float(sub[sub.scenario == sc]["delta_AP_vs_knn"].mean())
                    for sc in SCENARIOS
                }
            }

    # Save outputs
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_dir / "cpd_per_scenario_results.csv", index=False)
    
    summary_dict = {
        "benchmark_elapsed_seconds": elapsed,
        "parameters": {
            "kappa": kappa,
            "K_phase_neighbors": K_phase_neighbors,
            "lambda_phase": lambda_phase,
            "arms": ARMS,
            "scenarios": SCENARIOS,
            "seeds": seeds_dict,
        },
        "gate_statistics": gate_stats,
    }
    with open(output_dir / "cpd_metrics_summary.json", "w") as f:
        json.dump(summary_dict, f, indent=2)

    print(f"Benchmark completed in {elapsed:.2f}s. Results written to {output_dir}")
    return df, summary_dict


def run_sensitivity_sweep(output_dir: pathlib.Path) -> pd.DataFrame:
    """Run parameter sensitivity grid over kappa, K, lambda on exploration seeds."""
    print("--- Running Sensitivity Sweep over (kappa, K, lambda) ---")
    kappas = [1.0, 2.0, 5.0, 10.0, 20.0]
    Ks = [5, 10, 15, 25]
    lambdas = [0.2, 0.5, 1.0, 2.0]
    
    sweep_rows = []
    # Test on key scenarios: pure_phase, multimodal_normal, phase_drift
    test_scenarios = ["pure_phase", "multimodal_normal", "phase_drift"]
    seeds = [101, 102]

    for kp in kappas:
        for K_nb in Ks:
            for lb in lambdas:
                for sc in test_scenarios:
                    dataset = generate_scenario_dataset(sc, seeds)
                    for series in dataset:
                        metrics = run_single_series(
                            series,
                            kappa=kp,
                            K_phase_neighbors=K_nb,
                            lambda_phase=lb,
                        )
                        sweep_rows.append({
                            "kappa": kp,
                            "K_neighbors": K_nb,
                            "lambda_phase": lb,
                            "scenario": sc,
                            "seed": series.seed,
                            "cpd_AP": metrics["cpd_ratio"]["AP"],
                            "knn_AP": metrics["window_knn_k3"]["AP"],
                            "delta_AP": metrics["cpd_ratio"]["AP"] - metrics["window_knn_k3"]["AP"],
                        })

    sweep_df = pd.DataFrame(sweep_rows)
    sweep_df.to_csv(output_dir / "cpd_sensitivity_analysis.csv", index=False)
    print(f"Sensitivity sweep saved to {output_dir / 'cpd_sensitivity_analysis.csv'}")
    return sweep_df


if __name__ == "__main__":
    out_dir = pathlib.Path(__file__).resolve().parent / "results"
    seeds = {
        "exploration": EXPLORATION_SEEDS,
        "confirmation": CONFIRMATION_SEEDS,
    }
    df, summary = run_full_benchmark(seeds, out_dir)
    sweep_df = run_sensitivity_sweep(out_dir)

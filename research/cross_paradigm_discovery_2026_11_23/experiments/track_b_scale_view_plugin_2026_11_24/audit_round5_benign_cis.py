#!/usr/bin/env python3
"""Supply the preregistered paired CIs omitted for full-domain benign guards.

This read-only audit imports the frozen runner, replays its evaluator in memory,
captures per-seed full-domain FAR/episode metrics, and applies the exact stored
10,000-resample generator-stratified bootstrap. It writes only a new addendum.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


HERE = Path(__file__).resolve().parent
RUNNER = HERE / "round5_scale_view_plugin.py"
RESULT = HERE / "round5_result.json"
METRICS = HERE / "round5_metrics_by_seed.json"
ENCODE = HERE / "encode_manifest.json"
PHASE0 = HERE / "phase0_preflight.json"
OUTPUT = HERE / "ROUND5_BENIGN_GUARD_CI_ADDENDUM.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_runner() -> Any:
    spec = importlib.util.spec_from_file_location("round5_frozen_runner", RUNNER)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot import the frozen Round 5 runner")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"preserving existing audit artifact: {OUTPUT}")
    frozen_result = json.loads(RESULT.read_text(encoding="utf-8"))
    encode = json.loads(ENCODE.read_text(encoding="utf-8"))
    phase0 = json.loads(PHASE0.read_text(encoding="utf-8"))
    metrics_artifact = json.loads(METRICS.read_text(encoding="utf-8"))
    runner_sha = sha256_file(RUNNER)
    if frozen_result.get("input_runner_sha256") != runner_sha:
        raise RuntimeError("runner hash differs from the frozen result")
    if encode.get("runner_sha256") != runner_sha or phase0.get("runner_sha256") != runner_sha:
        raise RuntimeError("runner hash differs across Phase 0, encode, and result")
    if frozen_result.get("status") != "SCALE_ONLY_EXPLAINS_GAIN":
        raise RuntimeError("unexpected frozen decision; this audit only covers the recorded Round 5 result")

    runner = load_runner()
    captured: list[tuple[str, dict[str, Any]]] = []
    original_metrics = runner.point_condition_metrics

    def capture_full_domain(scores: np.ndarray, threshold: float, condition: str,
                            domain: np.ndarray) -> dict[str, Any]:
        metrics = original_metrics(scores, threshold, condition, domain)
        domain_mask = np.asarray(domain, dtype=bool)
        if (condition in runner.BENIGN_CONDITIONS and domain_mask.shape == (runner.T,)
                and bool(domain_mask.all())):
            captured.append((condition, metrics))
        return metrics

    runner.point_condition_metrics = capture_full_domain
    replay = runner.run_evaluate()
    replay_summary = replay["summary"]
    if replay_summary["status"] != frozen_result["status"]:
        raise RuntimeError("in-memory replay changed the frozen decision")

    per_seed_rows = replay["per_seed"]["rows"]
    seed_order = [int(row["base_seed"]) for row in per_seed_rows]
    if seed_order != sorted(runner.TEST_SEEDS) or len(set(seed_order)) != 30:
        raise RuntimeError("test seed order differs from the frozen 30-seed cluster set")
    arm_names = sorted(replay_summary["arm_thresholds_q99"])
    expected_capture_count = len(seed_order) * len(arm_names) * len(runner.BENIGN_CONDITIONS) * 2
    if len(captured) != expected_capture_count:
        raise RuntimeError(f"expected {expected_capture_count} captured rows, got {len(captured)}")

    by_seed_arm: dict[int, dict[str, dict[str, dict[str, Any]]]] = {}
    offset = 0
    n_benign = len(runner.BENIGN_CONDITIONS)
    for seed in seed_order:
        by_seed_arm[seed] = {}
        for arm in arm_names:
            chunk = captured[offset:offset + 2 * n_benign]
            offset += 2 * n_benign
            first, repeated = chunk[:n_benign], chunk[n_benign:]
            first_conditions = [condition for condition, _ in first]
            repeated_conditions = [condition for condition, _ in repeated]
            if first_conditions != list(runner.BENIGN_CONDITIONS) or repeated_conditions != first_conditions:
                raise RuntimeError(f"benign metric capture order mismatch for seed={seed}, arm={arm}")
            if any(left != right for (_, left), (_, right) in zip(first, repeated)):
                raise RuntimeError(f"repeated full-domain metrics differ for seed={seed}, arm={arm}")
            by_seed_arm[seed][arm] = {condition: metrics for condition, metrics in first}

    generator_by_seed = {int(row["base_seed"]): row["generator"] for row in per_seed_rows}
    rng = np.random.default_rng(runner.BOOTSTRAP_SEED)
    generator_indices = [
        np.asarray([i for i, seed in enumerate(seed_order) if generator_by_seed[seed] == generator],
                   dtype=np.int64)
        for generator in runner.GENERATORS
    ]
    if [len(indices) for indices in generator_indices] != [10, 10, 10]:
        raise RuntimeError("expected ten independent test seeds per generator")
    bootstrap_indices = np.concatenate([
        rng.choice(indices, size=(10_000, len(indices)), replace=True)
        for indices in generator_indices
    ], axis=1)

    contrasts: dict[str, dict[str, Any]] = {}
    for condition in runner.BENIGN_CONDITIONS:
        contrasts[condition] = {}
        for metric_name, result_key in (
            ("point_false_positive_fraction", "point_far_increase"),
            ("contiguous_alert_episodes", "alert_episode_increase_per_series"),
        ):
            differences = np.asarray([
                by_seed_arm[seed]["S11"][condition][metric_name]
                - by_seed_arm[seed]["LMP_CAL"][condition][metric_name]
                for seed in seed_order
            ], dtype=np.float64)
            summary = runner.bootstrap_summary(differences, bootstrap_indices)
            expected_mean = frozen_result["benign_noninferiority"][condition][result_key]
            if not np.isclose(summary["mean"], expected_mean, rtol=0.0, atol=1e-12):
                raise RuntimeError(f"paired mean mismatch for {condition}/{metric_name}")
            contrasts[condition][metric_name] = summary

    artifact = {
        "schema": "round5-benign-guard-ci-audit-v1",
        "status": "PASS",
        "purpose": "Supplement the frozen evaluator's benign point-delta summaries with the protocol-required paired 95% CIs.",
        "source_protocol": "ROUND5_PROTOCOL.md with Amendments A1-A8",
        "input_runner_sha256": runner_sha,
        "input_encode_manifest_sha256": sha256_file(ENCODE),
        "input_phase0_sha256": phase0["runner_sha256"],
        "input_per_seed_metrics_sha256": sha256_file(METRICS),
        "frozen_decision_before_and_after_replay": frozen_result["status"],
        "replay_decision_unchanged": True,
        "evaluation_output_files_modified": False,
        "domain": "full 720-point series; benign FAR/episode gates use full-domain thresholds and masks",
        "paired_contrast": "S11 minus LMP_CAL, paired by independent test base seed",
        "bootstrap": {
            "resamples": 10_000,
            "seed": runner.BOOTSTRAP_SEED,
            "cluster_unit": "30 independent test base seeds",
            "stratification": {generator: 10 for generator in runner.GENERATORS},
            "interval": "percentile 95% CI",
        },
        "frozen_point_estimate_margins": {
            "point_far_increase_max": 0.01,
            "alert_episode_increase_per_series_max": 0.5,
        },
        "point_deltas_match_round5_result": True,
        "benign_contrasts": contrasts,
        "interpretation": "The original evaluator applied the frozen benign gates to paired mean deltas but omitted their CIs. This addendum fills the reporting gap; it does not tune thresholds or alter the A8 point-estimate decision.",
        "audit_script_sha256": sha256_file(Path(__file__)),
    }
    OUTPUT.write_text(json.dumps(artifact, indent=2, sort_keys=True, allow_nan=False) + "\n",
                      encoding="utf-8")
    print(json.dumps({"status": artifact["status"], "output": str(OUTPUT),
                      "conditions": len(contrasts), "arms": len(arm_names),
                      "bootstrap_resamples": 10_000}, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Custody-checked D-B evaluation and descriptive mechanism endpoints."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

HOME = Path.home()
P5_ROOT = HOME / "core2612/S5_P5"
P5_RESULTS = P5_ROOT / "results"
EVAL_ROOT = P5_RESULTS / "development_evaluation"
P4_ROOT = HOME / "core2612/S5_P4"
P4_EXTERNAL = P4_ROOT / "external"
P4_A1_ROOT = P4_ROOT / "A1"
P4_COHORTS = P4_ROOT / "inputs/incart_s5_cohorts_v1.csv"
P4_RECEIPT = P4_A1_ROOT / "freeze_receipt.json"
P4_ROSTER = HOME / "core2612/S5_DATA/incart_s5_unseal_roster_v1.csv"
P4_CUSTODIAN = HOME / "core2612/S5_DATA/unseal_incart_s5_after_score_freeze.py"
INCART_S5_LABELS = HOME / "core2612/S4_DATA/confirm_incart_v1/unsealed_s5/labels"
INCART_STAGE4_LABELS = HOME / "core2612/S4_DATA/confirm_incart_v1/unsealed/labels"
MCM_RELEASE_ROOT = HOME / "core2612/S4_DATA/confirm_v1/unsealed_mcm"
LINEAGE_SHA256 = "50bbd140ba2d78fdf6f34a89aa5343cdaefd14ef71ea477c3cde5d2321973142"
SEEDS = (20261208, 20261209, 20261210)
LEARNED_ARMS = ("EGR-old", "RR-gate-only", "RR-shuffle", "EGR-RR", "APP")
BASELINE_ARMS = (
    "RAW_k3",
    "RAW_x30",
    "PCW_k3",
    "PCW_x30",
    "FIXED",
    "FUSE2",
    "TD-k3",
    "LBO-k3",
)
BOOTSTRAPS = 10_000
BOOTSTRAP_SEED = 202712100504

for path in (
    P4_ROOT / "code",
    HOME / "core2612/S4_MAIN/lab_remote/code",
    HOME / "core2612/S5_P2/code",
    HOME / "core2612/S5_P3/code",
    P5_ROOT / "code",
):
    if str(path) not in __import__("sys").path:
        __import__("sys").path.insert(0, str(path))

import s5_p4 as p4  # noqa: E402
from p5_development import sha256_file, write_json  # noqa: E402
from p5_evaluation import (  # noqa: E402
    P5_EVAL_ROOT,
    _point_event_endpoints,
    _load_scores,
)


def _module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load frozen module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _score_key(record_id: str) -> str:
    return hashlib.sha256(record_id.encode("utf-8")).hexdigest()[:24]


def _validate_score_freeze(dataset: str) -> list[dict]:
    path = P5_RESULTS / f"db_{dataset.lower()}_scores_summary.json"
    if not path.is_file():
        raise RuntimeError(f"Missing D-B score freeze: {path}")
    summary = json.loads(path.read_text())
    expected = 75 if dataset == "INCART" else 55
    if (
        summary.get("status") != "PASS_DB_EXTERNAL_SCORES"
        or summary.get("dataset") != dataset
        or summary.get("n_records") != expected
        or summary.get("lineage_manifest_sha256") != LINEAGE_SHA256
        or summary.get("s1_expert_input_fix") is not True
        or summary.get("new_encoder_forwards") != 0
        or summary.get("external_labels_read") is not False
        or summary.get("metrics_computed") is not False
        or len(summary.get("records", [])) != expected
    ):
        raise RuntimeError(f"D-B {dataset} frozen score receipt failed")
    seen = set()
    for row in summary["records"]:
        record_id = str(row["record_id"])
        if record_id in seen:
            raise RuntimeError(f"D-B {dataset} score receipt repeats {record_id}")
        seen.add(record_id)
        if len(row["score_artifacts"]) != len(LEARNED_ARMS) * len(SEEDS):
            raise RuntimeError(f"D-B {dataset}/{record_id}: incomplete learned-score set")
        for arm in LEARNED_ARMS:
            for seed in SEEDS:
                item = row["score_artifacts"].get(f"{arm}/{seed}")
                if not item:
                    raise RuntimeError(f"D-B {dataset}/{record_id}: missing {arm}/{seed}")
                path = Path(item["path"])
                if not path.is_file() or sha256_file(path) != item["sha256"]:
                    raise RuntimeError(f"D-B score checksum mismatch: {path}")
                arrays = _load_scores(path)
                score = arrays.get("probabilities")
                uncovered = int(np.asarray(arrays.get("uncovered_points", -1)).item())
                if (
                    score is None
                    or score.shape != (int(row["length"]),)
                    or not np.isfinite(score).all()
                    or arrays.get("valid_windows", np.empty(0)).shape
                    != (int(row["n_windows"]),)
                    or uncovered != 0
                ):
                    raise RuntimeError(
                        f"D-B score artifact malformed or has uncovered points: {path}"
                    )
        baseline_path = Path(row["baseline_path"])
        if (
            not baseline_path.is_file()
            or sha256_file(baseline_path) != row["baseline_sha256"]
        ):
            raise RuntimeError(f"D-B baseline checksum mismatch: {baseline_path}")
        with np.load(baseline_path, allow_pickle=False) as archive:
            if set(archive.files) != set(BASELINE_ARMS):
                raise RuntimeError(f"D-B baseline method inventory mismatch: {baseline_path}")
            for arm in BASELINE_ARMS:
                score = np.asarray(archive[arm])
                if score.shape != (int(row["length"]),) or not np.isfinite(score).all():
                    raise RuntimeError(f"D-B baseline score malformed: {baseline_path}/{arm}")
    return summary["records"]


def _load_ensembles(dataset: str, receipt_rows: list[dict]):
    scores = {arm: {} for arm in (*LEARNED_ARMS, *BASELINE_ARMS)}
    details = {arm: {} for arm in LEARNED_ARMS if arm != "APP"}
    for row in receipt_rows:
        record_id = str(row["record_id"])
        for arm in LEARNED_ARMS:
            arrays = [
                _load_scores(Path(row["score_artifacts"][f"{arm}/{seed}"]["path"]))
                for seed in SEEDS
            ]
            mask = np.asarray(arrays[0]["valid_windows"], dtype=bool)
            if any(
                not np.array_equal(mask, np.asarray(item["valid_windows"], dtype=bool))
                for item in arrays[1:]
            ):
                raise RuntimeError(f"D-B {dataset}/{record_id}/{arm}: seed masks differ")
            scores[arm][record_id] = np.mean(
                np.stack([item["probabilities"] for item in arrays]),
                axis=0,
                dtype=np.float64,
            ).astype(np.float32)
            if arm == "APP":
                continue
            for key in (
                "gate_weights_by_query",
                "gate_entropy_by_query",
                "expert_logits_by_query",
                "weighted_logit_contributions_by_query",
                "query_indices",
                "query_starts",
            ):
                if any(key not in item for item in arrays):
                    raise RuntimeError(f"D-B {dataset}/{record_id}/{arm}: absent {key}")
                values = [np.asarray(item[key]) for item in arrays]
                if key in ("query_indices", "query_starts"):
                    if any(not np.array_equal(values[0], value) for value in values[1:]):
                        raise RuntimeError(
                            f"D-B {dataset}/{record_id}/{arm}: query geometry differs by seed"
                        )
                    details[arm].setdefault(record_id, {})[key] = values[0]
                else:
                    if any(value.shape != values[0].shape for value in values[1:]):
                        raise RuntimeError(
                            f"D-B {dataset}/{record_id}/{arm}: detail geometry differs"
                        )
                    details[arm].setdefault(record_id, {})[key] = np.mean(
                        np.stack(values), axis=0, dtype=np.float64
                    ).astype(np.float32)
        with np.load(row["baseline_path"], allow_pickle=False) as archive:
            for arm in BASELINE_ARMS:
                scores[arm][record_id] = np.asarray(archive[arm], dtype=np.float32)
    return scores, details


def _read_custodian_labels() -> tuple[dict[str, dict], dict]:
    evaluator = _module(
        "s5_p4_a1_evaluate_once_for_p5_db",
        P4_ROOT / "code/s5_p4_a1_evaluate_once.py",
    )
    custodian = evaluator.import_custodian(P4_CUSTODIAN)
    receipt_sha = evaluator.EXPECTED_S5_RECEIPT_SHA256
    validation = custodian.validate_score_receipt(
        receipt_path=P4_RECEIPT,
        expected_receipt_sha256=receipt_sha,
        base_root=HOME / "core2612",
        cohort_csv=P4_COHORTS,
        roster_path=P4_ROSTER,
        mcm_manifest_path=P4_EXTERNAL / "MCM/label_free_manifest.csv",
    )
    if (
        validation.get("status") != "PASS_RECEIPT"
        or sha256_file(P4_RECEIPT) != receipt_sha
    ):
        raise RuntimeError("Previously released P4 label receipt failed revalidation")

    cohorts = evaluator.read_csv_rows(P4_COHORTS)
    mcm_inventory = custodian.read_mcm_scored_inventory(
        P4_EXTERNAL / "MCM/label_free_manifest.csv"
    )
    provenance = evaluator.validate_label_provenance(
        custodian=custodian,
        receipt_sha256=receipt_sha,
        cohort_rows=cohorts,
        mcm_inventory=mcm_inventory,
    )
    labels: dict[str, dict] = {}
    for row in cohorts:
        record_id = str(row["record_id"])
        cohort = str(row["cohort"])
        unit = custodian.normalize_patient_id(row["patient_id"])
        if cohort in ("INCART-S", "INCART-P"):
            path = INCART_S5_LABELS / f"{record_id}.npz"
            expected_sha = provenance["s5_label_file_sha256"][f"labels/{record_id}.npz"]
            source = "INCART_S5_unseal_ledger"
        else:
            path = INCART_STAGE4_LABELS / f"{record_id}.npz"
            expected_sha = provenance["stage4_released_label_npz_sha256"][record_id]
            source = "Stage4_unsealed_labels_prefix"
        if not path.is_file() or sha256_file(path) != expected_sha:
            raise RuntimeError(f"INCART label hash mismatch: {record_id}")
        saved = evaluator.load_label_npz(
            path, required_fields={"label", "record_id", "patient_id"}
        )
        if (
            str(saved["record_id"].item()) != record_id
            or custodian.normalize_patient_id(saved["patient_id"].item()) != unit
        ):
            raise RuntimeError(f"INCART label identity mismatch: {record_id}")
        label = np.asarray(saved["label"], dtype=np.uint8)[:40_000]
        if label.shape != (40_000,) or not np.isin(label, (0, 1)).all():
            raise RuntimeError(f"INCART label shape/content is invalid: {record_id}")
        labels[record_id] = {
            "dataset": "INCART",
            "record_id": record_id,
            "unit": unit,
            "cohort": cohort,
            "labels": label,
            "source": source,
        }

    mcm_rows = evaluator.read_csv_rows(MCM_RELEASE_ROOT / "mcm_domain_map.csv")
    mcm_map = {str(row["series_id"]): row for row in mcm_rows}
    for series_id, metadata in mcm_inventory.items():
        series_id = str(series_id)
        path = MCM_RELEASE_ROOT / mcm_map[series_id]["label_npz"]
        expected_sha = provenance["mcm_label_npz_sha256"][series_id]
        if not path.is_file() or sha256_file(path) != expected_sha:
            raise RuntimeError(f"MCM label hash mismatch: {series_id}")
        saved = evaluator.load_label_npz(
            path, required_fields={"label", "series_id", "domain"}
        )
        label = np.asarray(saved["label"], dtype=np.uint8)
        domain = str(metadata["domain"])
        if (
            str(saved["series_id"].item()) != series_id
            or str(saved["domain"].item()) != domain
            or label.shape != (int(metadata["length"]),)
            or not np.isin(label, (0, 1)).all()
        ):
            raise RuntimeError(f"MCM label schema/identity mismatch: {series_id}")
        labels[series_id] = {
            "dataset": "MCM",
            "record_id": series_id,
            "unit": domain,
            "cohort": "MCM",
            "labels": label,
            "source": "mcm_domain_map.csv:label_npz",
        }
    return labels, provenance


def _unit_bootstrap(frame: pd.DataFrame, left: str, right: str, scope: str) -> dict:
    grouped = frame.groupby("unit", sort=True)[[left, right]].mean()
    differences = (grouped[left] - grouped[right]).to_numpy(dtype=np.float64)
    if not len(differences) or not np.isfinite(differences).all():
        raise RuntimeError(f"Invalid D-B unit bootstrap input: {scope}/{left}-{right}")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = differences[
        rng.integers(0, len(differences), size=(BOOTSTRAPS, len(differences)))
    ].mean(axis=1)
    loo = [
        float(np.delete(differences, index).mean())
        for index in range(len(differences))
        if len(differences) > 1
    ]
    return {
        "scope": scope,
        "left": left,
        "right": right,
        "n_units": int(len(differences)),
        "difference": float(differences.mean()),
        "ci_low_2_5": float(np.percentile(draws, 2.5)),
        "ci_high_97_5": float(np.percentile(draws, 97.5)),
        "leave_one_unit_out_min": min(loo) if loo else None,
        "leave_one_unit_out_max": max(loo) if loo else None,
        "bootstrap_replicates": BOOTSTRAPS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "unit_differences": differences.tolist(),
    }


def _point_details_from_external(
    details: dict[str, dict[str, np.ndarray]], length: int
) -> dict[str, np.ndarray]:
    starts = np.asarray(details["query_starts"], dtype=np.int64)
    gates = np.asarray(details["gate_weights_by_query"], dtype=np.float32)
    entropy = np.asarray(details["gate_entropy_by_query"], dtype=np.float32)
    experts = np.asarray(details["expert_logits_by_query"], dtype=np.float32)
    contributions = np.asarray(
        details["weighted_logit_contributions_by_query"], dtype=np.float32
    )
    n_experts = gates.shape[-1]
    gate_sum = np.zeros((length, n_experts), dtype=np.float64)
    expert_sum = np.zeros((length, n_experts), dtype=np.float64)
    contribution_sum = np.zeros((length, n_experts), dtype=np.float64)
    entropy_sum = np.zeros(length, dtype=np.float64)
    count = np.zeros(length, dtype=np.int32)
    for i, start in enumerate(starts):
        for column in range(15):
            lo = int(start) + column * 16
            hi = min(length, lo + 16)
            gate_sum[lo:hi] += gates[i, column]
            expert_sum[lo:hi] += experts[i, column]
            contribution_sum[lo:hi] += contributions[i, column]
            entropy_sum[lo:hi] += entropy[i, column]
            count[lo:hi] += 1
    covered = count > 0
    output = {
        "gate_weights": np.full((length, n_experts), np.nan, dtype=np.float32),
        "expert_logits": np.full((length, n_experts), np.nan, dtype=np.float32),
        "weighted_logit_contributions": np.full(
            (length, n_experts), np.nan, dtype=np.float32
        ),
        "gate_entropy": np.full(length, np.nan, dtype=np.float32),
    }
    output["gate_weights"][covered] = (
        gate_sum[covered] / count[covered, None]
    ).astype(np.float32)
    output["expert_logits"][covered] = (
        expert_sum[covered] / count[covered, None]
    ).astype(np.float32)
    output["weighted_logit_contributions"][covered] = (
        contribution_sum[covered] / count[covered, None]
    ).astype(np.float32)
    output["gate_entropy"][covered] = (
        entropy_sum[covered] / count[covered]
    ).astype(np.float32)
    return output


def evaluate_db() -> dict:
    inc_rows = _validate_score_freeze("INCART")
    mcm_rows = _validate_score_freeze("MCM")
    inc_scores, inc_details = _load_ensembles("INCART", inc_rows)
    mcm_scores, mcm_details = _load_ensembles("MCM", mcm_rows)
    score_sets = {"INCART": inc_scores, "MCM": mcm_scores}
    details_sets = {"INCART": inc_details, "MCM": mcm_details}
    label_rows, provenance = _read_custodian_labels()
    records_by_dataset = {
        dataset: set(next(iter(score_sets[dataset].values())))
        for dataset in ("INCART", "MCM")
    }
    for dataset in ("INCART", "MCM"):
        expected_labels = {
            record_id
            for record_id, row in label_rows.items()
            if row["dataset"] == dataset
        }
        if records_by_dataset[dataset] != expected_labels:
            raise RuntimeError(f"D-B {dataset} score/label key sets differ")

    metric_rows = []
    mechanism_rows = []
    gate_rows = []
    for dataset in ("INCART", "MCM"):
        scores = score_sets[dataset]
        details = details_sets[dataset]
        for record_id in sorted(records_by_dataset[dataset]):
            row = label_rows[record_id]
            labels = row["labels"]
            current = {arm: values[record_id] for arm, values in scores.items()}
            if any(score.shape != labels.shape for score in current.values()):
                raise RuntimeError(f"D-B {dataset}/{record_id}: score/label length mismatch")
            positives = int(labels.sum())
            if positives == 0 or positives == len(labels):
                continue
            metric_row = {
                "dataset": dataset,
                "record_id": record_id,
                "unit": row["unit"],
                "cohort": row["cohort"],
            }
            for arm, score in current.items():
                metric_row[f"{arm}_VUS_PR"] = float(p4.lab.vus_pr(score, labels, sw=100))
                metric_row[f"{arm}_AP"] = float(average_precision_score(labels, score))
            metric_rows.append(metric_row)

            for arm, score in current.items():
                endpoint = _point_event_endpoints(labels, score)
                events = endpoint.pop("event_boundary_errors")
                mechanism_rows.append(
                    {
                        "dataset": dataset,
                        "record_id": record_id,
                        "unit": row["unit"],
                        "cohort": row["cohort"],
                        "arm": arm,
                        **endpoint,
                        "events": events,
                    }
                )

            for arm, by_record in details.items():
                point_detail = _point_details_from_external(
                    by_record[record_id], len(labels)
                )
                n_experts = point_detail["gate_weights"].shape[-1]
                for label_class, mask in (
                    ("normal", labels == 0),
                    ("anomaly", labels == 1),
                ):
                    defined = mask & np.isfinite(point_detail["gate_entropy"])
                    if not defined.any():
                        continue
                    for expert_index in range(n_experts):
                        gate = point_detail["gate_weights"][defined, expert_index]
                        expert_logit = point_detail["expert_logits"][defined, expert_index]
                        contribution = point_detail[
                            "weighted_logit_contributions"
                        ][defined, expert_index]
                        gate_rows.append(
                            {
                                "dataset": dataset,
                                "record_id": record_id,
                                "unit": row["unit"],
                                "cohort": row["cohort"],
                                "arm": arm,
                                "label_class": label_class,
                                "expert_index": expert_index,
                                "n_points": int(defined.sum()),
                                "gate_weight_mean": float(gate.mean()),
                                "gate_weight_p50": float(np.quantile(gate, 0.50)),
                                "gate_weight_p95": float(np.quantile(gate, 0.95)),
                                "gate_entropy_mean": float(
                                    point_detail["gate_entropy"][defined].mean()
                                ),
                                "expert_logit_mean": float(expert_logit.mean()),
                                "weighted_logit_contribution_mean": float(
                                    contribution.mean()
                                ),
                            }
                        )

    frame = pd.DataFrame(metric_rows)
    scopes = {
        "INCART": frame[frame.dataset.eq("INCART")].copy(),
        "INCART-S": frame[
            frame.dataset.eq("INCART") & frame.cohort.eq("INCART-S")
        ].copy(),
        "MCM": frame[frame.dataset.eq("MCM")].copy(),
    }
    expected = {"INCART": (56, 27), "INCART-S": (34, 15), "MCM": (49, 8)}
    for scope, subset in scopes.items():
        n_records, n_units = expected[scope]
        if len(subset) != n_records or subset.unit.nunique() != n_units:
            raise RuntimeError(
                f"D-B {scope} eligible set does not match the registered common scope"
            )

    EVAL_ROOT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(EVAL_ROOT / "d_b_per_record_metrics.csv", index=False)
    pd.DataFrame(gate_rows).to_csv(EVAL_ROOT / "d_b_gate_diagnostics.csv", index=False)
    with (EVAL_ROOT / "d_b_mechanism_event_rows.jsonl").open("w") as stream:
        for row in mechanism_rows:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")

    contrasts = []
    point_differences = {}
    for scope, subset in scopes.items():
        point_differences[scope] = {}
        for candidate in ("EGR-RR", "EGR-old"):
            point_differences[scope][candidate] = {}
            for baseline in ("PCW_x30", "RAW_x30"):
                left = f"{candidate}_VUS_PR"
                right = f"{baseline}_VUS_PR"
                grouped = subset.groupby("unit", sort=True)[[left, right]].mean()
                point_differences[scope][candidate][baseline] = float(
                    (grouped[left] - grouped[right]).mean()
                )
                contrasts.append(_unit_bootstrap(subset, left, right, scope))
        # This is the preregistered D-B RR-selection condition.
        if scope == "INCART":
            contrasts.append(
                _unit_bootstrap(
                    subset,
                    "EGR-RR_VUS_PR",
                    "EGR-old_VUS_PR",
                    "INCART",
                )
            )
    pd.DataFrame(contrasts).to_csv(EVAL_ROOT / "d_b_group_bootstrap.csv", index=False)
    rr_inc = next(
        item for item in contrasts
        if item["scope"] == "INCART"
        and item["left"] == "EGR-RR_VUS_PR"
        and item["right"] == "EGR-old_VUS_PR"
    )
    g2_pass = {
        candidate: bool(
            point_differences["INCART"][candidate]["PCW_x30"] >= 0.0
            and point_differences["INCART-S"][candidate]["PCW_x30"] >= 0.0
            and point_differences["MCM"][candidate]["PCW_x30"] >= -0.03
        )
        for candidate in ("EGR-RR", "EGR-old")
    }

    mechanism_summary = {}
    for scope, subset in scopes.items():
        ids = set(subset.record_id.astype(str))
        for arm in (*LEARNED_ARMS, *BASELINE_ARMS):
            selected = [
                row
                for row in mechanism_rows
                if row["arm"] == arm and row["record_id"] in ids
            ]
            for endpoint in (
                "point_AP",
                "event_internal_coverage_mean",
                "event_boundary_error_mean_absolute_points",
                "halo_index_percentile_points",
            ):
                values = [row[endpoint] for row in selected if row[endpoint] is not None]
                mechanism_summary[f"{scope}/{arm}/{endpoint}"] = {
                    "mean_record_value": float(np.mean(values)) if values else None,
                    "n_defined_records": len(values),
                }
    write_json(EVAL_ROOT / "d_b_mechanism_summary.json", mechanism_summary)

    report = {
        "status": "PASS_DB_DEVELOPMENT_EVALUATION",
        "scope": "DEV-only 511-lineage-filtered models; INCART/INCART-S/MCM",
        "lineage_manifest_sha256": LINEAGE_SHA256,
        "s1_expert_input_fix": True,
        "seed_ensemble": "mean three-seed point probabilities before metric calculation",
        "descriptive_baseline_arms": list(BASELINE_ARMS),
        "decision_candidates": ["EGR-RR", "EGR-old"],
        "eligible_scope": {
            scope: {"records": len(subset), "units": int(subset.unit.nunique())}
            for scope, subset in scopes.items()
        },
        "G2_point_differences": point_differences,
        "G2_pass": g2_pass,
        "RR_selection_INCART": {
            **rr_inc,
            "passed": bool(rr_inc["difference"] >= 0.0),
        },
        "bootstrap": {
            "unit": "patient for INCART; MCM domain",
            "replicates": BOOTSTRAPS,
            "seed": BOOTSTRAP_SEED,
        },
        "contrasts": contrasts,
        "label_provenance": {
            "p4_score_receipt_sha256": sha256_file(P4_RECEIPT),
            "status": "PASS_RECEIPT_AND_UNSEAL_LEDGER_REVALIDATION",
            "provenance": provenance,
        },
        "gate_diagnostics_path": str(EVAL_ROOT / "d_b_gate_diagnostics.csv"),
        "mechanism_summary_path": str(EVAL_ROOT / "d_b_mechanism_summary.json"),
        "per_record_metrics_path": str(EVAL_ROOT / "d_b_per_record_metrics.csv"),
        "EDB_accessed": False,
        "labels_read": True,
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    write_json(P5_RESULTS / "d_b_evaluation.json", report)
    return report


if __name__ == "__main__":
    print(json.dumps(evaluate_db(), indent=2, sort_keys=True), flush=True)

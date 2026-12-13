#!/usr/bin/env python3
"""Audit full W2-Q training receipts for the R11 §11 execution report."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ARMS = ("Q0", "Q1", "Q2", "Q3")
SEEDS = (20261208, 20261209, 20261210)
FOLDS = (1, 2, 3, 4, 5)
LOSS_KEYS = (
    "L_AD",
    "L_nuisance",
    "L_context",
    "L_preserve",
    "total_loss",
)
PAIR_ARMS = {"Q2", "Q3"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _finite_stats(values: list[float]) -> dict:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0 or not np.isfinite(array).all():
        raise ValueError("training diagnostics contain empty or nonfinite values")
    return {
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "p95": float(np.quantile(array, 0.95)),
        "max": float(array.max()),
    }


def _audit_masks(assets_receipt: dict) -> dict:
    rows = assets_receipt.get("assets", [])
    if len(rows) != 40:
        raise ValueError("mask audit requires all 40 intervention assets")
    primary = {str(row["group"]) for row in rows if row["w1bp_primary"]}
    if len(primary) != 13:
        raise ValueError("mask audit requires the frozen 13 W1b' primary groups")
    checked = []
    for row in rows:
        group = str(row["group"])
        with np.load(Path(row["path"]), allow_pickle=False) as arrays:
            mask = np.asarray(arrays["w1a_valid_label_mask"], dtype=bool)
            labels = np.asarray(arrays["w1a_nuisance_labels"], dtype=np.uint8)
            benign_mask = np.asarray(
                arrays["w1a_benign_valid_label_mask"], dtype=bool
            )
            if (
                mask.shape != (1, 240)
                or labels.shape != (1, 240)
                or np.flatnonzero(~mask[0]).tolist() != [60]
                or int(labels[0, 60]) != 1
                or np.count_nonzero(labels) != 1
                or not benign_mask.all()
                or arrays["w1a_benign_labels"].any()
            ):
                raise ValueError(f"{group}: W1a nuisance/benign effective mask failed")
            w1bp_checked = False
            if group in primary:
                context_mask = np.asarray(
                    arrays["w1bp_valid_label_mask"], dtype=bool
                )
                context_labels = np.asarray(arrays["w1bp_labels"], dtype=np.uint8)
                if (
                    context_mask.shape != (4, 240)
                    or not context_mask.all()
                    or context_labels.shape != (4, 240)
                    or context_labels.any()
                ):
                    raise ValueError(f"{group}: W1b' valid-label mask failed")
                w1bp_checked = True
        checked.append(
            {
                "group": group,
                "asset_sha256": str(row["sha256"]),
                "nuisance_excluded_point_index": 60,
                "nuisance_invalid_points": 1,
                "benign_invalid_points": 0,
                "w1bp_valid_points": 4 * 240 if w1bp_checked else None,
                "status": "PASS",
            }
        )
    return {
        "status": "PASS",
        "groups": len(checked),
        "w1bp_primary_groups": len(primary),
        "rule": (
            "W1a +6sigma point at local index 60 is positive but excluded from "
            "L_nuisance; the remaining 239 points are valid; benign and all "
            "W1b' normal cells retain their labels and are fully valid."
        ),
        "rows": checked,
    }


def summarize(
    *,
    training_root: Path,
    assets_receipt_path: Path,
    rss_log: Path | None,
) -> dict:
    assets_receipt = json.loads(assets_receipt_path.read_text())
    if (
        assets_receipt.get("status") != "PASS_W2Q_INTERVENTION_ASSETS"
        or assets_receipt.get("encoded_groups") != 40
        or assets_receipt.get("w1bp_primary_encoded") != 13
    ):
        raise ValueError("intervention-asset receipt is not the frozen full receipt")
    asset_rows = assets_receipt["assets"]
    asset_by_group = {str(row["group"]): row for row in asset_rows}
    if len(asset_by_group) != 40:
        raise ValueError("intervention asset groups are not unique")

    task_rows = []
    step_rows_by_fold_arm: dict[tuple[int, str], list[dict]] = {}
    parameter_counts: dict[str, set[int]] = {arm: set() for arm in ARMS}
    task_by_key = {}
    for fold in FOLDS:
        for seed in SEEDS:
            for arm in ARMS:
                receipt_path = (
                    training_root
                    / f"fold{fold}"
                    / f"seed{seed}"
                    / f"{arm}.receipt.json"
                )
                receipt = json.loads(receipt_path.read_text())
                if (
                    receipt.get("status") != "PASS_TRAINED"
                    or receipt.get("mode") != "full"
                    or int(receipt.get("fold", -1)) != fold
                    or int(receipt.get("seed", -1)) != seed
                    or receipt.get("arm") != arm
                ):
                    raise ValueError(f"{receipt_path}: task identity/status mismatch")
                training = receipt.get("training", {})
                if (
                    training.get("status") != "PASS_TRAINED"
                    or int(training.get("epochs", -1)) != 10
                    or int(training.get("steps", -1))
                    != 10 * int(training.get("steps_per_epoch", -1))
                ):
                    raise ValueError(f"{receipt_path}: incomplete training contract")
                checkpoint = Path(receipt["checkpoint"])
                if (
                    not checkpoint.is_file()
                    or sha256_file(checkpoint) != receipt.get("checkpoint_sha256")
                ):
                    raise ValueError(f"{receipt_path}: checkpoint hash mismatch")
                history_path = Path(receipt["history"])
                if (
                    not history_path.is_file()
                    or sha256_file(history_path) != receipt.get("history_sha256")
                ):
                    raise ValueError(f"{receipt_path}: step-history hash mismatch")
                history = json.loads(history_path.read_text())
                if len(history) != int(training["steps"]):
                    raise ValueError(f"{receipt_path}: step-history length mismatch")
                for row in history:
                    if any(
                        key not in row or not math.isfinite(float(row[key]))
                        for key in (*LOSS_KEYS, "total_loss", "gradient_norm")
                    ):
                        raise ValueError(f"{receipt_path}: invalid loss/gradient row")
                parameter_count = int(training["parameter_count"])
                parameter_counts[arm].add(parameter_count)
                if len(parameter_counts[arm]) != 1:
                    raise ValueError(f"{arm}: parameter count changed across tasks")
                task_key = (fold, seed, arm)
                task_by_key[task_key] = receipt
                task_step_summary = {
                    "fold": fold,
                    "seed": seed,
                    "arm": arm,
                    "steps": len(history),
                    "steps_per_epoch": int(training["steps_per_epoch"]),
                    "parameter_count": parameter_count,
                    "gradient_clip_norm": training.get("gradient_clip_norm"),
                    "mean_losses": {
                        key: float(np.mean([float(row[key]) for row in history]))
                        for key in LOSS_KEYS
                    },
                    "gradient_norm": _finite_stats(
                        [float(row["gradient_norm"]) for row in history]
                    ),
                    "peak_cuda_allocated_bytes": int(
                        training["memory"]["peak_allocated_bytes"]
                    ),
                    "peak_cuda_reserved_bytes": int(
                        training["memory"]["peak_reserved_bytes"]
                    ),
                    "training_receipt_sha256": sha256_file(receipt_path),
                    "checkpoint": str(checkpoint),
                    "checkpoint_sha256": receipt["checkpoint_sha256"],
                    "history": str(history_path),
                    "history_sha256": receipt["history_sha256"],
                    "epoch_mean_losses": training["epoch_mean_losses"],
                    "teacher": training.get("teacher"),
                }
                eligible_context_groups = sorted(
                    group
                    for group, asset in asset_by_group.items()
                    if bool(asset["w1bp_primary"])
                    and int(asset["fold"]) != fold
                )
                if arm in PAIR_ARMS:
                    per_step = int(training["paired_samples_per_term_per_step"])
                    if per_step != 64:
                        raise ValueError(f"{receipt_path}: unexpected pair draws per step")
                    task_step_summary.update(
                        {
                            "eligible_context_groups": eligible_context_groups,
                            "eligible_context_group_count": len(eligible_context_groups),
                            "context_pair_draws_per_step": per_step,
                            "context_pair_draws_per_epoch": (
                                per_step * int(training["steps_per_epoch"])
                            ),
                            "context_pair_draws_total": (
                                per_step * int(training["steps"])
                            ),
                            "nuisance_pair_draws_total": (
                                per_step * int(training["steps"])
                            ),
                        }
                    )
                else:
                    task_step_summary.update(
                        {
                            "eligible_context_groups": [],
                            "eligible_context_group_count": 0,
                            "context_pair_draws_per_step": 0,
                            "context_pair_draws_per_epoch": 0,
                            "context_pair_draws_total": 0,
                            "nuisance_pair_draws_total": 0,
                        }
                    )
                task_rows.append(task_step_summary)
                step_rows_by_fold_arm.setdefault((fold, arm), []).extend(history)

    for fold in FOLDS:
        for seed in SEEDS:
            q1 = task_by_key[(fold, seed, "Q1")]
            for arm in ("Q2", "Q3"):
                teacher = task_by_key[(fold, seed, arm)]["training"].get("teacher")
                if (
                    not teacher
                    or teacher.get("sha256") != q1.get("checkpoint_sha256")
                    or Path(teacher["path"]) != Path(q1["checkpoint"])
                ):
                    raise ValueError(
                        f"fold{fold}/seed{seed}/{arm}: teacher is not frozen same-fold Q1"
                    )

    fold_arm = {}
    for (fold, arm), rows in sorted(step_rows_by_fold_arm.items()):
        fold_arm[f"fold{fold}/{arm}"] = {
            "steps_across_three_seeds": len(rows),
            "mean_losses": {
                key: float(np.mean([float(row[key]) for row in rows]))
                for key in LOSS_KEYS
            },
            "gradient_norm": _finite_stats(
                [float(row["gradient_norm"]) for row in rows]
            ),
        }

    context_pair_counts = {}
    for fold in FOLDS:
        asset_held_out = sorted(
            group
            for group, asset in asset_by_group.items()
            if bool(asset["w1bp_primary"]) and int(asset["fold"]) == fold
        )
        eligible = sorted(
            group
            for group, asset in asset_by_group.items()
            if bool(asset["w1bp_primary"]) and int(asset["fold"]) != fold
        )
        fold_rows = [
            row
            for row in task_rows
            if row["fold"] == fold and row["arm"] in PAIR_ARMS
        ]
        if len(fold_rows) != len(SEEDS) * len(PAIR_ARMS):
            raise ValueError(f"fold {fold}: incomplete Q2/Q3 context task inventory")
        context_pair_counts[str(fold)] = {
            "held_out_w1bp_primary_groups": asset_held_out,
            "held_out_group_count": len(asset_held_out),
            "eligible_train_context_groups": eligible,
            "eligible_train_context_group_count": len(eligible),
            "draws_per_optimizer_step_per_task": 64,
            "draws_per_epoch_per_task": fold_rows[0]["context_pair_draws_per_epoch"],
            "draws_per_task_10_epochs": fold_rows[0]["context_pair_draws_total"],
            "total_draws_across_Q2_Q3_and_three_seeds": sum(
                row["context_pair_draws_total"] for row in fold_rows
            ),
        }

    rss_peak = None
    if rss_log is not None:
        rss_rows = [
            json.loads(line)
            for line in rss_log.read_text().splitlines()
            if line.strip()
        ]
        if rss_rows:
            rss_peak = max(float(row["peak_rss_mib"]) for row in rss_rows)

    return {
        "status": "PASS_W2Q_FULL_TRAINING_DIAGNOSTICS",
        "training_receipt_count": len(task_rows),
        "expected_training_receipt_count": 60,
        "parameter_count_by_arm": {
            arm: next(iter(parameter_counts[arm])) for arm in ARMS
        },
        "task_rows": task_rows,
        "fold_arm_loss_gradient_summary": fold_arm,
        "context_pair_counts_by_fold": context_pair_counts,
        "teacher_identity": (
            "Q2 and Q3 use the frozen Q1 checkpoint and receipt from the same fold "
            "and seed; all 15 pairings hash-verified."
        ),
        "effective_label_masks": _audit_masks(assets_receipt),
        "peak_process_rss_mib": rss_peak,
        "rss_limit_mib": 11000,
        "assets_receipt_sha256": sha256_file(assets_receipt_path),
        "finished_utc": __import__("time").strftime(
            "%Y-%m-%dT%H:%M:%SZ", __import__("time").gmtime()
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-root", type=Path, required=True)
    parser.add_argument("--assets-receipt", type=Path, required=True)
    parser.add_argument("--rss-log", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(
        training_root=args.training_root,
        assets_receipt_path=args.assets_receipt,
        rss_log=args.rss_log,
    )
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite diagnostics: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    temporary.replace(args.output)
    print(
        json.dumps(
            {
                "status": result["status"],
                "training_receipt_count": result["training_receipt_count"],
                "parameter_count_by_arm": result["parameter_count_by_arm"],
                "peak_process_rss_mib": result["peak_process_rss_mib"],
                "output": str(args.output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

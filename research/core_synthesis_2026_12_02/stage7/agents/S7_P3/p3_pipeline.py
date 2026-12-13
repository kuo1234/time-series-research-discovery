#!/usr/bin/env python3
"""P3 adapters over the read-only S7-P2 data and nested-training pipeline."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Callable, Mapping, Sequence

import numpy as np

P2_DIR = Path(__file__).resolve().parent.parent / "S7_P2"
if str(P2_DIR) not in sys.path:
    sys.path.insert(0, str(P2_DIR))

import p2_data as data
import p2_pipeline as p2_pipeline
try:
    import p2_model as p2_model
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    p2_model = None
import p3_model
import p3_preflight


HERE = Path(__file__).resolve().parent
ARMS = p3_model.ARMS
SEEDS = p2_pipeline.SEEDS


class P3PipelineError(RuntimeError):
    """A P3 input, P2 parity, or nested-training contract was violated."""


def _validate_fit_config(*, seeds, recipe, device, synthetic: bool) -> None:
    if synthetic:
        return
    if p2_model is None:
        raise P3PipelineError("formal P3 fitting requires PyTorch and the P2 recipe")
    try:
        actual_seeds = tuple(map(int, seeds))
    except (TypeError, ValueError, OverflowError) as exc:
        raise P3PipelineError("formal P3 seed list is malformed") from exc
    if actual_seeds != tuple(map(int, SEEDS)):
        raise P3PipelineError("formal P3 must use the three registered seeds in order")
    if not str(device).lower().startswith("cuda"):
        raise P3PipelineError("formal P3 fitting is restricted to the guarded CUDA device")
    if recipe is not None:
        try:
            actual_recipe = recipe.receipt()
            expected_recipe = p2_model.DEFAULT_RECIPE.receipt()
        except (AttributeError, TypeError, ValueError) as exc:
            raise P3PipelineError("formal P3 recipe is malformed") from exc
        if actual_recipe != expected_recipe:
            raise P3PipelineError("formal P3 recipe differs from the frozen P2 recipe")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _is_sha256(value) -> bool:
    text = str(value or "").lower()
    return len(text) == 64 and all(char in "0123456789abcdef" for char in text)


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _write_json(path: Path, payload: Mapping) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(path.name + ".tmp")
    staged.write_text(
        json.dumps(
            _json_safe(dict(payload)),
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )
    staged.replace(path)
    return _file_sha256(path)


def _identity_for_fold(
    *,
    fold: int,
    records: Sequence[Mapping],
    inputs_by_id: Mapping[str, object],
    labels_by_id: Mapping[str, np.ndarray] | None,
    phase1_selection: Mapping,
) -> dict:
    folds = __import__("s7_p1").make_outer_folds(records)
    test_ids = sorted(map(str, folds[int(fold)]))
    train_ids = sorted(
        str(row["id"]) for row in records if str(row["id"]) not in set(test_ids)
    )
    if set(train_ids) | set(test_ids) != set(map(str, inputs_by_id)):
        raise P3PipelineError(f"fold {fold}: identity inputs do not cover the cohort")
    context_stats = {
        sid: data.validate_context_stats(inputs_by_id[sid].sequence_stats)
        for sid in inputs_by_id
    }
    scaler = data.SequenceStatsScaler.fit(train_ids, context_stats)
    transformed = {
        sid: scaler.transform(context_stats[sid])
        for sid in sorted(set(train_ids) | set(test_ids))
    }

    input_rows = {}
    for sid in sorted(set(train_ids) | set(test_ids)):
        item = inputs_by_id[sid]
        row = {
            "token_provenance_sha256": str(item.token_sha256),
            "token_array_sha256": data.array_sha256(np.asarray(item.tokens)),
            "expert_logits_sha256": data.array_sha256(
                np.asarray(item.expert_logits)
            ),
            "starts_sha256": data.starts_sha256(np.asarray(item.starts)),
            "sequence_stats_sha256": data.array_sha256(
                np.asarray(item.sequence_stats)
            ),
            "transformed_context_sha256": data.array_sha256(transformed[sid]),
            "expert_names": list(item.expert_names),
            "length": int(item.length),
            "n_windows": int(len(item.starts)),
        }
        if sid in train_ids:
            if labels_by_id is not None:
                if sid not in labels_by_id:
                    raise P3PipelineError(
                        f"fold {fold}: missing training labels for {sid}"
                    )
                labels = np.asarray(labels_by_id[sid]).reshape(-1)
                if (
                    labels.size != int(item.length)
                    or not np.isfinite(labels).all()
                    or not np.isin(labels, (0, 1)).all()
                ):
                    raise P3PipelineError(
                        f"fold {fold}/{sid}: invalid training label input"
                    )
                row["training_label_sha256"] = data.array_sha256(labels)
        input_rows[sid] = row
    identity = {
        "fold": int(fold),
        "train_ids": train_ids,
        "test_ids": test_ids,
        "train_ids_sha256": data.id_list_sha256(train_ids),
        "test_ids_sha256": data.id_list_sha256(test_ids),
        "context_scaler": scaler.receipt(),
        "context_scaler_fit_ids_sha256": data.id_list_sha256(scaler.fit_ids),
        "phase1_selection": dict(phase1_selection),
        "inputs_by_id": input_rows,
        "allowed_arm_differences": {
            "P3-RANK": "P2 BCE loss plus fixed event-vs-hard-normal pair loss",
            "P3-PATH": "P2 gate output plus local APP path and four-way gate",
        },
    }
    payload = json.dumps(
        _json_safe(identity), sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    identity["identity_sha256"] = hashlib.sha256(payload).hexdigest()
    return identity


def make_input_identity_receipt(
    *,
    records: Sequence[Mapping],
    phase1_result: Mapping,
    point_score_store,
    token_inputs_by_id: Mapping[str, Mapping],
    labels_by_id: Mapping[str, np.ndarray] | None = None,
    phase1_result_sha256: str | None,
    token_aggregate_receipt_sha256: str | None,
) -> dict:
    """Bind each fold's common inputs, before arm-specific training begins."""
    ids = [str(row["id"]) for row in records]
    if len(ids) != len(set(ids)) or not ids:
        raise P3PipelineError("P3 identity receipt requires unique nonempty IDs")
    pool = (p2_pipeline.token_pool_ids(ids, phase1_result)
            if "n_pool" in phase1_result["cohort"] else ids)
    if set(pool) != set(map(str, token_inputs_by_id)):
        raise P3PipelineError("P3 token inputs do not match the cohort")
    if not phase1_result_sha256 or not token_aggregate_receipt_sha256:
        # Synthetic runs identify themselves explicitly; formal runs may not
        # silently substitute local or partial inputs.
        if labels_by_id is None:
            raise P3PipelineError(
                "formal P3 input identity requires Phase-1 and token receipt SHAs"
            )
    fold_inputs = {}
    context_stats_by_scope = {}
    outer_folds = __import__("s7_p1").make_outer_folds(records)
    oof_rows = data.validate_phase1_oof(phase1_result, records)
    for fold in range(1, 6):
        built, _p1_scores, _b0_scores = data.build_nested_inputs(
            records,
            fold=fold,
            phase1_result=phase1_result,
            point_score_store=point_score_store,
            token_inputs_by_id=token_inputs_by_id,
        )
        if set(built) != set(ids):
            raise P3PipelineError(f"fold {fold}: P2 input builder omitted cohort IDs")
        context_stats_by_scope[f"fold_{fold}"] = {
            sid: item.sequence_stats for sid, item in built.items()
        }
        identity = _identity_for_fold(
            fold=fold,
            records=records,
            inputs_by_id=built,
            labels_by_id=labels_by_id,
            phase1_selection=data.phase1_outer_selection(
                phase1_result, fold, oof_rows, records
            ),
        )
        if set(identity["test_ids"]) != set(map(str, outer_folds[fold])):
            raise P3PipelineError(f"fold {fold}: outer assignment drifted")
        fold_inputs[str(fold)] = identity
    receipt = {
        "schema": "s7-p3-fold-input-identity-v1",
        "cohort_ids_sha256": data.id_list_sha256(ids),
        "phase1_result_sha256": phase1_result_sha256,
        "token_aggregate_receipt_sha256": token_aggregate_receipt_sha256,
        "context_receipt": data.make_context_stats_receipt(
            context_stats_by_scope,
            expected_ids=ids,
            phase1_result_sha256=phase1_result_sha256,
        ),
        "folds": fold_inputs,
        "heldout_labels_in_identity": False,
        "arm_specific_input_changes": {},
    }
    receipt["receipt_sha256"] = hashlib.sha256(
        json.dumps(
            _json_safe(receipt),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    return receipt


def validate_input_identity_against_p2(
    identity_receipt: Mapping,
    p2_training_receipt: Mapping,
) -> dict:
    """Require matching outer IDs, fixed experts, and train-only scaler scope."""
    p2_modes = p2_training_receipt.get("modes", ())
    if (
        p2_training_receipt.get("schema") != "s7-p2-nested-training-receipt-v1"
        or p2_training_receipt.get("status") != "PASS_TRAINED"
        or p2_training_receipt.get("outer_predictions_are_oof") is not True
        or tuple(map(int, p2_training_receipt.get("seeds", ())))
            != tuple(map(int, SEEDS))
        or not isinstance(p2_modes, (list, tuple))
        or any(not isinstance(mode, str) for mode in p2_modes)
        or "P2" not in p2_modes
        or len(set(p2_modes)) != len(p2_modes)
    ):
        raise P3PipelineError("comparison receipt is not a formal P2 nested receipt")
    if (
        identity_receipt.get("phase1_result_sha256")
        and identity_receipt.get("phase1_result_sha256")
            != p2_training_receipt.get("phase1_result_sha256")
    ):
        raise P3PipelineError("P2/P3 Phase-1 result SHA bindings differ")
    p2_token_receipt = p2_training_receipt.get("token_aggregate_receipt") or {}
    if (
        not _is_sha256(identity_receipt.get("phase1_result_sha256"))
        or not _is_sha256(identity_receipt.get("token_aggregate_receipt_sha256"))
    ):
        raise P3PipelineError(
            "P2/P3 identity diff requires Phase-1 and token aggregate SHA-256 bindings"
        )
    if (
        identity_receipt.get("token_aggregate_receipt_sha256")
        and identity_receipt.get("token_aggregate_receipt_sha256")
            != p2_token_receipt.get("sha256")
    ):
        raise P3PipelineError("P2/P3 token aggregate SHA bindings differ")
    if (
        p2_training_receipt.get("context_receipt")
        != identity_receipt.get("context_receipt")
    ):
        raise P3PipelineError("P2/P3 context-statistics receipt differs")
    if (
        identity_receipt.get("cohort_ids_sha256")
        != p2_training_receipt.get("cohort_ids_sha256")
    ):
        raise P3PipelineError("P2/P3 cohort ID fingerprints differ")
    if identity_receipt.get("phase1_result_sha256") is None:
        raise P3PipelineError("P2/P3 identity diff requires a bound Phase-1 result SHA")
    p2_folds = {
        str(row.get("fold")): row for row in p2_training_receipt.get("folds", ())
    }
    p3_folds = identity_receipt.get("folds", {})
    if (
        len(p2_training_receipt.get("folds", ())) != 5
        or set(p2_folds) != {str(fold) for fold in range(1, 6)}
        or set(p3_folds) != set(p2_folds)
    ):
        raise P3PipelineError("P2/P3 input identity receipts lack one or more folds")
    checks = []
    for fold in sorted(p2_folds, key=int):
        p2_row, p3_row = p2_folds[fold], p3_folds[fold]
        if (
            p2_row.get("train_ids_sha256") != p3_row.get("train_ids_sha256")
            or p2_row.get("test_ids_sha256") != p3_row.get("test_ids_sha256")
        ):
            raise P3PipelineError(f"fold {fold}: P2/P3 train/test IDs differ")
        p2_scaler = p2_row.get("context_scaler", {})
        p3_scaler = p3_row.get("context_scaler", {})
        if (
            p2_scaler.get("fit_ids_sha256")
            != p3_row.get("context_scaler_fit_ids_sha256")
            or p2_scaler.get("fit_ids") != p3_scaler.get("fit_ids")
            or p2_scaler.get("mean") != p3_scaler.get("mean")
            or p2_scaler.get("scale") != p3_scaler.get("scale")
        ):
            raise P3PipelineError(
                f"fold {fold}: P2/P3 context scaler inputs or parameters differ"
            )
        p2_names = p2_row.get("fixed_expert_names", {})
        p3_names = {
            sid: row["expert_names"]
            for sid, row in p3_row["inputs_by_id"].items()
            if sid in p3_row["test_ids"]
        }
        if not isinstance(p2_names, Mapping) or p2_names != p3_names:
            raise P3PipelineError(f"fold {fold}: P2/P3 fixed expert order differs")
        p2_selection = p2_row.get(
            "phase1_selection_applied_to_train_and_test", {}
        ).get("selection")
        if p2_selection != p3_row["phase1_selection"]:
            raise P3PipelineError(f"fold {fold}: P2/P3 Phase-1 outer choice differs")
        checks.append({
            "fold": int(fold),
            "train_ids_match": True,
            "test_ids_match": True,
            "scaler_fit_ids_match": True,
            "fixed_expert_order_match": True,
        })
    return {
        "schema": "s7-p3-p2-input-identity-diff-v1",
        "status": "PASS",
        "folds": checks,
        "comparison_p2_receipt_sha256": p2_training_receipt.get("receipt_sha256"),
    }


def _fit_seed(arm, kwargs, runtime_check, train_one, isolated):
    if kwargs.pop("mode") != "P2":
        raise P3PipelineError("unexpected shared pipeline mode")
    if isolated:
        from p3_isolated import fit_once
        return fit_once(arm, kwargs)
    if runtime_check is not None:
        kwargs["runtime_check"] = runtime_check
    if train_one is not None:
        return train_one(arm=arm, mode="P2", **kwargs)
    return p3_model.train_predict_seed(arm=arm, **kwargs)


def run_nested_training(
    *,
    arm: str,
    records: Sequence[Mapping],
    phase1_result: Mapping,
    point_score_store,
    token_inputs_by_id: Mapping[str, Mapping],
    labels_by_id: Mapping[str, np.ndarray],
    phase1_result_sha256: str | None = None,
    token_aggregate_receipt: Path | None = None,
    token_aggregate_receipt_sha256: str | None = None,
    expected_p2_training_receipt: Mapping | None = None,
    recipe=None,
    seeds: Sequence[int] = SEEDS,
    device: str = "cuda",
    output_dir: Path,
    train_one: Callable | None = None,
    allow_synthetic_context: bool = False,
    runtime_check: Callable[[], None] | None = None,
    isolated: bool = False,
    synthetic_preflight_receipt: Mapping | None = None,
) -> dict:
    """Run one P3 arm through the shared P2 fold/scaler/score orchestration."""
    if arm not in ARMS:
        raise ValueError(f"unknown P3 arm {arm!r}")
    _validate_fit_config(
        seeds=seeds, recipe=recipe, device=device, synthetic=allow_synthetic_context
    )
    if not allow_synthetic_context and train_one is not None:
        raise P3PipelineError(
            "formal P3 cannot replace the registered trainer with a custom callback"
        )
    if p2_model is None and train_one is None:
        raise RuntimeError("PyTorch is required for the registered P3 trainer")
    if allow_synthetic_context and len(records) == 589:
        raise ValueError("synthetic-context bypass is forbidden for the formal cohort")
    if not allow_synthetic_context and runtime_check is None:
        raise P3PipelineError(
            "formal P3 training must run under the P3 runner resource guard"
        )
    if not allow_synthetic_context and expected_p2_training_receipt is None:
        raise P3PipelineError(
            "formal P3 training must be paired with the completed P2 training receipt"
        )
    parameter_receipt = None
    checked_preflight = None
    if p3_model.torch is None:
        if not allow_synthetic_context:
            raise P3PipelineError("formal P3 training requires PyTorch")
    else:
        parameter_receipt = p3_model.parameter_count_receipt()
    if not allow_synthetic_context:
        try:
            checked_preflight = p3_preflight.validate_synthetic_preflight(
                dict(synthetic_preflight_receipt or {})
            )
        except (TypeError, ValueError) as exc:
            raise P3PipelineError(
                "formal P3 training requires a passing synthetic parameter/runtime preflight"
            ) from exc

    identity = make_input_identity_receipt(
        records=records,
        phase1_result=phase1_result,
        point_score_store=point_score_store,
        token_inputs_by_id=token_inputs_by_id,
        labels_by_id=labels_by_id,
        phase1_result_sha256=phase1_result_sha256,
        token_aggregate_receipt_sha256=token_aggregate_receipt_sha256,
    )
    input_diff = None
    if expected_p2_training_receipt is not None:
        input_diff = validate_input_identity_against_p2(
            identity, expected_p2_training_receipt
        )

    output_dir = Path(output_dir)

    def train_adapter(**kwargs):
        return _fit_seed(arm, kwargs, runtime_check, train_one, isolated)

    result = p2_pipeline.run_nested_training(
        records=records,
        phase1_result=phase1_result,
        point_score_store=point_score_store,
        token_inputs_by_id=token_inputs_by_id,
        labels_by_id=labels_by_id,
        phase1_result_sha256=phase1_result_sha256,
        token_aggregate_receipt=token_aggregate_receipt,
        recipe=recipe,
        seeds=seeds,
        modes=("P2",),
        device=device,
        output_dir=output_dir / arm,
        train_one=train_adapter,
        allow_synthetic_context=allow_synthetic_context,
    )
    base_receipt = result["receipt"]
    p3_receipt = {
        "schema": "s7-p3-nested-training-receipt-v1",
        "status": base_receipt["status"],
        "arm": arm,
        "phase1_result_sha256": phase1_result_sha256,
        "p2_token_aggregate_receipt": base_receipt.get("token_aggregate_receipt"),
        "p2_token_aggregate_receipt_sha256": token_aggregate_receipt_sha256,
        "p2_pipeline_receipt_sha256": base_receipt.get("receipt_sha256"),
        "input_identity": identity,
        "p2_input_identity_diff": input_diff,
        "parameter_count": parameter_receipt,
        "synthetic_preflight": checked_preflight,
        "training": base_receipt["training"],
        "folds": base_receipt["folds"],
        "score_files": base_receipt["score_files"],
        "baseline_score_files": base_receipt["baseline_score_files"],
        "outer_predictions_are_oof": True,
        "heldout_labels_passed_to_trainer": False,
        "seeds": list(map(int, seeds)),
        "recipe": base_receipt["recipe"],
        "code_sha256": {
            "p3_model.py": _file_sha256(HERE / "p3_model.py"),
            "p3_pipeline.py": _file_sha256(Path(__file__).resolve()),
            "p3_eval.py": _file_sha256(HERE / "p3_eval.py"),
            "p3_runner.py": _file_sha256(HERE / "p3_runner.py"),
            "p3_preflight.py": _file_sha256(HERE / "p3_preflight.py"),
            "PREREG_S7_P3.md": _file_sha256(
                HERE.parents[1] / "PREREG_S7_P3.md"
            ),
        },
    }
    receipt_path = output_dir / arm / "s7_p3_nested_training_receipt.json"
    p3_receipt["receipt_sha256"] = _write_json(receipt_path, p3_receipt)
    return {
        "receipt": p3_receipt,
        "scores_by_arm": result["scores_by_mode"]["P2"],
        "gates_by_arm": result["gates_by_mode"]["P2"],
        "baseline_scores": result["baseline_scores"],
        "expert_names_by_id": result["expert_names_by_id"],
        "identical_expert_slots_by_id": result["identical_expert_slots_by_id"],
    }


def train_final_models(
    *,
    arm: str,
    records: Sequence[Mapping],
    phase1_result: Mapping,
    point_score_store,
    token_inputs_by_id: Mapping[str, Mapping],
    labels_by_id: Mapping[str, np.ndarray],
    phase1_result_sha256: str | None = None,
    token_aggregate_receipt: Path | None = None,
    recipe=None,
    seeds: Sequence[int] = SEEDS,
    device: str = "cuda",
    output_dir: Path,
    train_one: Callable | None = None,
    allow_synthetic_context: bool = False,
    runtime_check: Callable[[], None] | None = None,
    isolated: bool = False,
    synthetic_preflight_receipt: Mapping | None = None,
) -> dict:
    """Full-pool final fitting through P2's original input and scaler builders."""
    if arm not in ARMS:
        raise ValueError(f"unknown P3 arm {arm!r}")
    _validate_fit_config(
        seeds=seeds, recipe=recipe, device=device, synthetic=allow_synthetic_context
    )
    if not allow_synthetic_context and train_one is not None:
        raise P3PipelineError(
            "formal P3 cannot replace the registered final trainer with a custom callback"
        )
    if not allow_synthetic_context and runtime_check is None:
        raise P3PipelineError(
            "formal P3 final training must run under the P3 runner resource guard"
        )
    parameter_receipt = None
    checked_preflight = None
    if p3_model.torch is None:
        if not allow_synthetic_context:
            raise P3PipelineError("formal P3 final training requires PyTorch")
    else:
        parameter_receipt = p3_model.parameter_count_receipt()
    if not allow_synthetic_context:
        try:
            checked_preflight = p3_preflight.validate_synthetic_preflight(
                dict(synthetic_preflight_receipt or {})
            )
        except (TypeError, ValueError) as exc:
            raise P3PipelineError(
                "formal P3 final training requires a passing synthetic preflight"
            ) from exc

    def train_adapter(**kwargs):
        return _fit_seed(arm, kwargs, runtime_check, train_one, isolated)

    result = p2_pipeline.train_final_models(
        records=records,
        phase1_result=phase1_result,
        point_score_store=point_score_store,
        token_inputs_by_id=token_inputs_by_id,
        labels_by_id=labels_by_id,
        phase1_result_sha256=phase1_result_sha256,
        token_aggregate_receipt=token_aggregate_receipt,
        recipe=recipe,
        seeds=seeds,
        modes=("P2",),
        device=device,
        output_dir=Path(output_dir) / arm,
        train_one=train_adapter,
        allow_synthetic_context=allow_synthetic_context,
    )
    receipt = {
        **result,
        "schema": "s7-p3-final-training-receipt-v1",
        "arm": arm,
        "base_p2_pipeline_schema": result.get("schema"),
        "heldout_labels_passed_to_trainer": False,
        "parameter_count": parameter_receipt,
        "synthetic_preflight": checked_preflight,
        "code_sha256": {
            "p3_model.py": _file_sha256(HERE / "p3_model.py"),
            "p3_pipeline.py": _file_sha256(Path(__file__).resolve()),
            "p3_eval.py": _file_sha256(HERE / "p3_eval.py"),
            "p3_runner.py": _file_sha256(HERE / "p3_runner.py"),
            "p3_preflight.py": _file_sha256(HERE / "p3_preflight.py"),
            "PREREG_S7_P3.md": _file_sha256(
                HERE.parents[1] / "PREREG_S7_P3.md"
            ),
        },
    }
    receipt_path = Path(output_dir) / arm / "s7_p3_final_training_receipt.json"
    receipt["receipt_sha256"] = _write_json(receipt_path, receipt)
    return receipt


__all__ = [
    "ARMS",
    "P3PipelineError",
    "make_input_identity_receipt",
    "run_nested_training",
    "train_final_models",
    "validate_input_identity_against_p2",
]

#!/usr/bin/env python3
"""Nested, source-group-safe S7 Phase-2 model fitting orchestration."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

import p2_data as data
try:
    import p2_model as model
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    model = None

HERE = Path(__file__).resolve().parent
MODES = ("P2", "APP", "gate-only")
SEEDS = (20261208, 20261209, 20261210)
PREDICTION_SCHEMA = "s7-p2-nested-predictions-v1"
TRAINING_SCHEMA = "s7-p2-nested-training-receipt-v1"


def _default_recipe():
    if model is None:
        return None
    return model.DEFAULT_RECIPE


def _mean_seed_probabilities(scores_by_seed):
    seeds = sorted(scores_by_seed)
    if not seeds:
        raise ValueError("cannot average an empty seed ensemble")
    ids = set(map(str, scores_by_seed[seeds[0]]))
    if any(set(map(str, scores_by_seed[seed])) != ids for seed in seeds):
        raise ValueError("seed score ID sets differ")
    output = {}
    for sid in sorted(ids):
        rows = [
            np.asarray(scores_by_seed[seed][sid], dtype=np.float32)
            for seed in seeds
        ]
        if any(row.shape != rows[0].shape for row in rows):
            raise ValueError(f"{sid}: seed probability shapes differ")
        output[sid] = np.mean(np.stack(rows).astype(np.float64), axis=0).astype(
            np.float32
        )
    return output


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _write_json(path: Path, value: Mapping) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(path.name + ".tmp")
    payload = json.dumps(
        _json_safe(dict(value)), indent=2, sort_keys=True, ensure_ascii=False,
        allow_nan=False,
    ) + "\n"
    staged.write_text(payload, encoding="utf-8")
    staged.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _save_score(path: Path, scores: Mapping[str, np.ndarray]) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(path.name + ".tmp")
    with staged.open("wb") as stream:
        np.savez(
            stream,
            **{str(sid): np.asarray(values, dtype=np.float32)
               for sid, values in sorted(scores.items())},
        )
        stream.flush()
    staged.replace(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return digest


def _train_fold_modes(
    *,
    fold: int | None,
    train_records: Sequence[Mapping],
    test_records: Sequence[Mapping],
    labels_by_id: Mapping[str, np.ndarray],
    inputs_by_id: Mapping[str, object],
    recipe,
    seeds: Sequence[int],
    modes: Sequence[str],
    device: str,
    output_dir: Path,
    train_one: Callable | None = None,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, dict[str, np.ndarray]], list[dict], dict]:
    train_ids = [str(row["id"]) for row in train_records]
    test_ids = [str(row["id"]) for row in test_records]
    context_stats_by_id = {
        str(sid): data.validate_context_stats(item.sequence_stats)
        for sid, item in inputs_by_id.items()
    }
    scaler = data.SequenceStatsScaler.fit(train_ids, context_stats_by_id)
    transformed = {
        sid: scaler.transform(context_stats_by_id[sid])
        for sid in set(train_ids) | set(test_ids)
    }
    labels_for_training = {sid: labels_by_id[sid] for sid in train_ids}
    scores_by_mode: dict[str, dict[str, np.ndarray]] = {}
    gates_by_mode: dict[str, dict[str, np.ndarray]] = {}
    training_rows = []
    fold_name = "final" if fold is None else f"fold_{int(fold)}"
    checkpoint_root = Path(output_dir) / "checkpoints" / fold_name
    if train_one is None:
        if model is None:
            raise RuntimeError("PyTorch is required for the registered P2 trainer")
        train_one = model.train_predict_seed
    for mode_name in modes:
        if mode_name not in MODES:
            raise ValueError(f"unregistered model mode {mode_name!r}")
        per_seed_scores = {}
        per_seed_gates = {}
        for seed in map(int, seeds):
            checkpoint = checkpoint_root / f"{mode_name}_seed_{seed}.pt"
            scores, gates, receipt = train_one(
                mode=mode_name,
                seed=seed,
                train_records=train_records,
                test_records=test_records,
                train_labels=labels_for_training,
                inputs_by_id=inputs_by_id,
                transformed_context_by_id=transformed,
                recipe=recipe,
                device=device,
                checkpoint_path=checkpoint,
            )
            if set(scores) != set(test_ids):
                raise RuntimeError(
                    f"{fold_name}/{mode_name}/{seed}: output IDs differ from test IDs"
                )
            per_seed_scores[seed] = scores
            per_seed_gates[seed] = gates
            receipt.update({
                "outer_fold": fold,
                "context_scaler": scaler.receipt(),
                "input_ids_sha256": data.id_list_sha256(train_ids + test_ids),
            })
            training_rows.append(receipt)
            for sid, values in scores.items():
                if (
                    np.asarray(values).shape != (int(inputs_by_id[sid].length),)
                    or not np.isfinite(values).all()
                ):
                    raise FloatingPointError(
                        f"{fold_name}/{mode_name}/{seed}/{sid}: invalid point output"
                    )
            seed_path = Path(output_dir) / "seed_scores" / fold_name / (
                f"{mode_name}_seed_{seed}.npz"
            )
            receipt["seed_score_file"] = str(seed_path)
            receipt["seed_score_sha256"] = _save_score(seed_path, scores)
        scores_by_mode[mode_name] = _mean_seed_probabilities(per_seed_scores)
        if mode_name != "APP":
            ids = set(test_ids)
            if any(set(per_seed_gates[seed]) != ids for seed in per_seed_gates):
                raise RuntimeError(f"{fold_name}/{mode_name}: gate ID sets differ")
            gates_by_mode[mode_name] = {
                sid: np.mean(
                    np.stack([
                        np.asarray(per_seed_gates[seed][sid], dtype=np.float64)
                        for seed in sorted(per_seed_gates)
                    ]),
                    axis=0,
                ).astype(np.float32)
                for sid in sorted(ids)
            }
    return scores_by_mode, gates_by_mode, training_rows, {
        "fit_ids": list(scaler.fit_ids),
        "fit_ids_sha256": data.id_list_sha256(scaler.fit_ids),
        "mean": scaler.mean.tolist(),
        "scale": scaler.scale.tolist(),
    }


def token_pool_ids(ids, phase1_result):
    """A5 masks observations for fitting, not for the A3 token coverage gate."""
    cohort = phase1_result["cohort"]
    zero = cohort.get("zero_event_removed_ids", [])
    failed = [row["id"] for row in cohort.get("excluded", [])]
    # A8-B: keep the full token integrity gate, outside the analysis cohort.
    omitted = cohort.get("a8_opportunity_excluded_ids", [])
    if omitted and (len(omitted) != 27 or len(ids) != 559 or
                    any("_OPPORTUNITY_" not in sid for sid in omitted)):
        raise ValueError("invalid A8 source exclusion")
    pool = list(ids) + zero + failed + omitted
    if (len(set(pool)) != len(pool) or cohort["n_retained"] != len(ids)
            or cohort["n_pool"] != len(pool)
            or cohort["n_zero_event_removed"] != len(zero)
            or cohort["n_excluded"] != len(failed)
            or len(failed) > len(pool) * data.s7.FAIL_CLOSED_MAX_FRACTION):
        raise ValueError("Phase-1 mask does not partition the eligible token pool")
    return pool


def run_nested_training(
    *,
    records: Sequence[Mapping],
    phase1_result: Mapping,
    point_score_store,
    token_inputs_by_id: Mapping[str, Mapping],
    labels_by_id: Mapping[str, np.ndarray],
    phase1_result_sha256: str | None = None,
    token_aggregate_receipt: Path | None = None,
    recipe=None,
    seeds: Sequence[int] = SEEDS,
    modes: Sequence[str] = MODES,
    device: str = "cuda",
    output_dir: Path,
    train_one: Callable | None = None,
    allow_synthetic_context: bool = False,
) -> dict:
    """Train 5 outer folds; test labels are never passed to the fold trainer."""
    ids = [str(row["id"]) for row in records]
    if recipe is None:
        recipe = _default_recipe()
    if not allow_synthetic_context and not phase1_result_sha256:
        raise ValueError(
            "real Phase-2 training must be bound to the frozen Phase-1 result SHA-256"
        )
    if len(ids) != len(set(ids)) or not ids:
        raise ValueError("nested Phase-2 cohort must have unique IDs")
    if allow_synthetic_context and len(ids) == 589:
        raise ValueError(
            "synthetic-context bypass is forbidden for the formal 589-ID cohort"
        )
    token_receipt = None
    if not allow_synthetic_context:
        if token_aggregate_receipt is None:
            raise ValueError(
                "real Phase-2 training requires the complete 589-ID token receipt"
            )
        token_receipt = data.validate_complete_token_aggregate_receipt(
            token_aggregate_receipt,
            expected_ids=token_pool_ids(ids, phase1_result),
            token_inputs_by_id=token_inputs_by_id,
        )
    missing = set(ids) - set(labels_by_id)
    if missing:
        raise ValueError(f"label loader misses {len(missing)} Phase-2 cohort IDs")
    missing = set(ids) - set(token_inputs_by_id)
    if missing:
        raise ValueError(f"token store misses {len(missing)} Phase-2 cohort IDs")
    oof_rows = data.validate_phase1_oof(phase1_result, records)
    # The aggregate receipt covers all cached tokens; nested inputs never do.
    token_inputs_by_id = {s: token_inputs_by_id[s] for s in ids}
    outer_folds = __import__("s7_p1").make_outer_folds(records)
    output_dir = Path(output_dir)
    all_scores = {name: {} for name in modes}
    all_gates = {name: {} for name in modes if name != "APP"}
    baseline_scores = {"P1": {}, "B0": {}}
    expert_names_by_id = {}
    identical_expert_slots_by_id = {}
    fold_receipts = []
    training_rows = []
    fold_assignments = {}
    context_stats_by_scope = {}

    for fold in range(1, 6):
        test_ids = set(map(str, outer_folds[fold]))
        if not test_ids:
            raise RuntimeError(f"outer fold {fold} contains no test IDs")
        train_records = [row for row in records if str(row["id"]) not in test_ids]
        test_records = [row for row in records if str(row["id"]) in test_ids]
        fold_inputs, p1_scores, b0_scores = data.build_nested_inputs(
            records,
            fold=fold,
            phase1_result=phase1_result,
            point_score_store=point_score_store,
            token_inputs_by_id=token_inputs_by_id,
        )
        if set(fold_inputs) != set(ids):
            raise RuntimeError(f"fold {fold}: expert inputs do not cover the cohort")
        if "a8_inputs" in phase1_result:
            expected = phase1_result["a8_inputs"][str(fold)]
            actual = {s: [data.array_sha256(p1_scores[s]), data.array_sha256(b0_scores[s])]
                      for s in ids}
            if expected != actual:
                raise ValueError(f"fold {fold}: selected expert inputs differ from Phase 1")
        if any(int(oof_rows[sid]["fold"]) != fold for sid in test_ids):
            raise RuntimeError(f"fold {fold}: Phase-1 selected experts are not OOF")
        context_stats_by_scope[f"fold_{fold}"] = {
            sid: fold_inputs[sid].sequence_stats for sid in ids
        }
        scores, gates, receipt_rows, scaler_receipt = _train_fold_modes(
            fold=fold,
            train_records=train_records,
            test_records=test_records,
            labels_by_id=labels_by_id,
            inputs_by_id=fold_inputs,
            recipe=recipe,
            seeds=seeds,
            modes=modes,
            device=device,
            output_dir=output_dir,
            train_one=train_one,
        )
        for mode_name in modes:
            overlap = set(all_scores[mode_name]) & set(scores[mode_name])
            if overlap:
                raise RuntimeError(f"duplicate OOF predictions: {sorted(overlap)[:3]}")
            all_scores[mode_name].update(scores[mode_name])
            if mode_name != "APP":
                all_gates[mode_name].update(gates[mode_name])
        for sid in test_ids:
            fold_assignments[sid] = fold
            baseline_scores["P1"][sid] = p1_scores[sid]
            baseline_scores["B0"][sid] = b0_scores[sid]
            expert_names_by_id[sid] = list(fold_inputs[sid].expert_names)
            identical_expert_slots_by_id[sid] = bool(
                np.array_equal(
                    fold_inputs[sid].expert_logits[..., 0],
                    fold_inputs[sid].expert_logits[..., 1],
                )
                and np.array_equal(
                    fold_inputs[sid].sequence_stats[:3],
                    fold_inputs[sid].sequence_stats[3:],
                )
            )
        baseline_path = output_dir / "baseline_scores" / f"fold_{fold}.npz"
        baseline_sha = _save_score(
            baseline_path,
            {f"P1::{sid}": p1_scores[sid] for sid in sorted(test_ids)}
            | {f"B0::{sid}": b0_scores[sid] for sid in sorted(test_ids)},
        )
        fold_receipts.append({
            "fold": fold,
            "train_ids": sorted(str(row["id"]) for row in train_records),
            "test_ids": sorted(test_ids),
            "train_ids_sha256": data.id_list_sha256(
                [str(row["id"]) for row in train_records]
            ),
            "test_ids_sha256": data.id_list_sha256(sorted(test_ids)),
            "phase1_oof_selection_rows_sha256": data.id_list_sha256(
                [
                    f"{fold}:{p1_scores[sid].shape[0]}:"
                    f"{oof_rows[sid]['selected_R']}:{oof_rows[sid]['selected_T']}:"
                    f"{oof_rows[sid]['selected_H']}"
                    for sid in sorted(test_ids)
                ]
            ),
            "phase1_selected_for_fold": {
                "R": oof_rows[sorted(test_ids)[0]]["selected_R"],
                "T": oof_rows[sorted(test_ids)[0]]["selected_T"],
                "H": oof_rows[sorted(test_ids)[0]]["selected_H"],
            },
            "phase1_selection_applied_to_train_and_test": {
                "selection": data.phase1_outer_selection(
                    phase1_result, fold, oof_rows, records
                ),
                "input_ids_sha256": data.id_list_sha256(ids),
            },
            "fixed_expert_names": {
                sid: list(fold_inputs[sid].expert_names) for sid in sorted(test_ids)
            },
            "baseline_score_file": str(baseline_path),
            "baseline_score_sha256": baseline_sha,
            "context_scaler": scaler_receipt,
            **({"a8_inputs": actual} if "a8_inputs" in phase1_result else {}),
        })
        training_rows.extend(receipt_rows)

    for mode_name in modes:
        if set(all_scores[mode_name]) != set(ids):
            raise RuntimeError(
                f"{mode_name}: OOF IDs differ from Phase-2 cohort "
                f"({len(all_scores[mode_name])} != {len(ids)})"
            )
    context_receipt = data.make_context_stats_receipt(
        context_stats_by_scope,
        expected_ids=ids,
        phase1_result_sha256=phase1_result_sha256,
    )
    data.require_context_stats_receipt(
        context_receipt,
        expected_ids=ids,
        context_stats_by_scope=context_stats_by_scope,
        expected_phase1_result_sha256=phase1_result_sha256,
    )
    score_files = {}
    for mode_name, scores in all_scores.items():
        path = output_dir / "oof_scores" / f"{mode_name}.npz"
        score_files[mode_name] = {
            "path": str(path),
            "sha256": _save_score(path, scores),
        }
    gate_files = {}
    for mode_name, gates in all_gates.items():
        path = output_dir / "gate_means" / f"{mode_name}.npz"
        gate_files[mode_name] = {
            "path": str(path),
            "sha256": _save_score(path, gates),
        }
    receipt = {
        "schema": TRAINING_SCHEMA,
        "status": "PASS_SYNTHETIC_ONLY" if allow_synthetic_context else "PASS_TRAINED",
        "cohort_ids": sorted(ids),
        "cohort_ids_sha256": data.id_list_sha256(ids),
        "phase1_result_schema": phase1_result.get("schema"),
        "phase1_result_sha256": phase1_result_sha256,
        "token_aggregate_receipt": token_receipt,
        "context_receipt": dict(context_receipt),
        "folds": fold_receipts,
        "training": training_rows,
        "score_files": score_files,
        "gate_files": gate_files,
        "baseline_score_files": {},
        "expert_names_by_id": expert_names_by_id,
        "identical_expert_slots_by_id": identical_expert_slots_by_id,
        "recipe": recipe.receipt() if recipe is not None else {
            "synthetic_injected_trainer": True,
        },
        "seeds": list(map(int, seeds)),
        "modes": list(modes),
        "outer_predictions_are_oof": True,
        "heldout_labels_passed_to_trainer": False,
        "heldout_ids_sha256_by_fold": {
            str(fold): data.id_list_sha256(
                [sid for sid, observed_fold in fold_assignments.items()
                 if observed_fold == fold]
            )
            for fold in range(1, 6)
        },
    }
    for baseline_name, scores in baseline_scores.items():
        path = output_dir / "oof_scores" / f"{baseline_name}.npz"
        receipt["baseline_score_files"][baseline_name] = {
            "path": str(path),
            "sha256": _save_score(path, scores),
        }
    receipt["receipt_sha256"] = _write_json(
        output_dir / "s7_p2_nested_training_receipt.json", receipt
    )
    return {
        "receipt": receipt,
        "scores_by_mode": all_scores,
        "gates_by_mode": all_gates,
        "baseline_scores": baseline_scores,
        "expert_names_by_id": expert_names_by_id,
        "identical_expert_slots_by_id": identical_expert_slots_by_id,
    }


def train_final_models(
    *,
    records: Sequence[Mapping],
    phase1_result: Mapping,
    point_score_store,
    token_inputs_by_id: Mapping[str, Mapping],
    labels_by_id: Mapping[str, np.ndarray],
    phase1_result_sha256: str | None = None,
    token_aggregate_receipt: Path | None = None,
    recipe=None,
    seeds: Sequence[int] = SEEDS,
    modes: Sequence[str] = MODES,
    device: str = "cuda",
    output_dir: Path,
    train_one: Callable | None = None,
    allow_synthetic_context: bool = False,
) -> dict:
    """Train final deployable seeds on all retained IDs and P1's full-pool choice."""
    ids = [str(row["id"]) for row in records]
    if recipe is None:
        recipe = _default_recipe()
    if allow_synthetic_context and len(ids) == 589:
        raise ValueError(
            "synthetic-context bypass is forbidden for the formal 589-ID cohort"
        )
    if not allow_synthetic_context and not phase1_result_sha256:
        raise ValueError(
            "real final training must be bound to the frozen Phase-1 result SHA-256"
        )
    token_receipt = None
    if not allow_synthetic_context:
        if token_aggregate_receipt is None:
            raise ValueError(
                "real final training requires the complete 589-ID token receipt"
            )
        token_receipt = data.validate_complete_token_aggregate_receipt(
            token_aggregate_receipt,
            expected_ids=token_pool_ids(ids, phase1_result),
            token_inputs_by_id=token_inputs_by_id,
        )
    inputs, _p1_scores, _b0_scores = data.build_final_inputs(
        records,
        phase1_result=phase1_result,
        point_score_store=point_score_store,
        token_inputs_by_id=token_inputs_by_id,
    )
    final_context_stats = {
        sid: inputs[sid].sequence_stats for sid in ids
    }
    context_stats_by_scope = {"final": final_context_stats}
    context_receipt = data.make_context_stats_receipt(
        context_stats_by_scope,
        expected_ids=ids,
        phase1_result_sha256=phase1_result_sha256,
    )
    data.require_context_stats_receipt(
        context_receipt,
        expected_ids=ids,
        context_stats_by_scope=context_stats_by_scope,
        expected_phase1_result_sha256=phase1_result_sha256,
    )
    scores, gates, training_rows, scaler_receipt = _train_fold_modes(
        fold=None,
        train_records=records,
        test_records=[],
        labels_by_id=labels_by_id,
        inputs_by_id=inputs,
        recipe=recipe,
        seeds=seeds,
        modes=modes,
        device=device,
        output_dir=Path(output_dir) / "final",
        train_one=train_one,
    )
    receipt = {
        "schema": "s7-p2-final-training-receipt-v1",
        "status": (
            "PASS_SYNTHETIC_ONLY" if allow_synthetic_context else "PASS_TRAINED"
        ),
        "cohort_ids_sha256": data.id_list_sha256(ids),
        "phase1_result_sha256": phase1_result_sha256,
        "token_aggregate_receipt": token_receipt,
        "phase1_final_selection": phase1_result["final"]["selected"],
        "fixed_expert_names": {
            sid: list(inputs[sid].expert_names) for sid in sorted(inputs)
        },
        "context_receipt": dict(context_receipt),
        "context_scaler": scaler_receipt,
        "training": training_rows,
        "seeds": list(map(int, seeds)),
        "modes": list(modes),
        "external_transfer_evaluation_performed": False,
    }
    receipt["receipt_sha256"] = _write_json(
        Path(output_dir) / "final" / "s7_p2_final_training_receipt.json", receipt
    )
    return receipt


__all__ = [
    "MODES",
    "run_nested_training",
    "train_final_models",
]

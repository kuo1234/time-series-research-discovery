#!/usr/bin/env python3
"""Fold-safe Phase 2 inputs backed by the frozen S7-A4/S7-P1 artifacts."""
from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
P1_DIR = HERE.parent / "S7_P1"
P1_EVAL_DIR = HERE.parent / "S7_A4"
for _directory in (P1_DIR, P1_EVAL_DIR):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

import s7_p1 as s7  # noqa: E402
import s7_a4_eval as a4  # noqa: E402


TOKEN_SCHEMA = "s7-p2-column-token-v1"
CONTEXT_SCHEMA = "s7-p2-ctx44-input-v1"
TOKEN_DTYPE = np.dtype(np.float16)
WINDOW = 240
STRIDE = 60
N_COLS = 15
COL_POINTS = 16
D_TOKEN = 896
CONTEXT_DIM = 12


class P2InputError(RuntimeError):
    """An input artifact cannot be safely used in Phase 2."""


class ContextStatsSpecificationError(P2InputError):
    """The preregistration does not define the required 12-D context inputs."""


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def array_sha256(value: np.ndarray) -> str:
    data = np.ascontiguousarray(value)
    return sha256_bytes(data.view(np.uint8).tobytes())


def id_list_sha256(ids: Sequence[str]) -> str:
    return sha256_bytes("\n".join(sorted(map(str, ids))).encode("utf-8"))


def id_file_stem(series_id: str) -> str:
    return hashlib.sha256(str(series_id).encode("utf-8")).hexdigest()[:24]


@dataclass
class P2SeriesInput:
    """One sequence's model inputs; hidden_mean is refreshed per trained model."""

    tokens: np.ndarray
    expert_logits: np.ndarray
    starts: np.ndarray
    length: int
    sequence_stats: np.ndarray
    token_sha256: str
    expert_names: tuple[str, ...]
    hidden_mean: np.ndarray | None = None


@dataclass(frozen=True)
class SequenceStatsScaler:
    """Standardize 12-D sequence context using only the current train IDs."""

    mean: np.ndarray
    scale: np.ndarray
    fit_ids: tuple[str, ...]

    @classmethod
    def fit(
        cls,
        train_ids: Sequence[str],
        values_by_id: Mapping[str, np.ndarray],
    ) -> "SequenceStatsScaler":
        ids = tuple(sorted(map(str, train_ids)))
        if not ids:
            raise P2InputError("cannot fit sequence-context scaler on no IDs")
        missing = set(ids) - set(map(str, values_by_id))
        if missing:
            raise P2InputError(f"context statistics missing IDs: {sorted(missing)[:5]}")
        rows = np.stack([validate_context_stats(values_by_id[sid]) for sid in ids])
        mean = rows.mean(axis=0, dtype=np.float64).astype(np.float32)
        scale = rows.std(axis=0, dtype=np.float64).astype(np.float32)
        scale[scale < 1e-8] = 1.0
        return cls(mean=mean, scale=scale, fit_ids=ids)

    def transform(self, values: np.ndarray) -> np.ndarray:
        values = validate_context_stats(values)
        result = (values - self.mean) / self.scale
        if not np.isfinite(result).all():
            raise FloatingPointError("non-finite transformed sequence context")
        return result.astype(np.float32)

    def receipt(self) -> dict:
        return {
            "fit_ids_sha256": id_list_sha256(self.fit_ids),
            "n_fit_ids": len(self.fit_ids),
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "fit_ids": list(self.fit_ids),
            "fit_scope": "outer training partition only",
        }


def validate_context_stats(values: np.ndarray) -> np.ndarray:
    stats = np.asarray(values, dtype=np.float32)
    if stats.shape != (CONTEXT_DIM,) or not np.isfinite(stats).all():
        raise P2InputError(
            f"ctx44 context stats must be 12 finite values, got {stats.shape}"
        )
    return stats


def require_context_stats_receipt(
    receipt: Mapping,
    *,
    expected_ids: Sequence[str],
    expected_input_sha256: str | None = None,
    expected_phase1_result_sha256: str | None = None,
    allow_synthetic: bool = False,
) -> None:
    """Fail closed until the preregistered meaning of the 12 context values is fixed.

    PREREG_S7_P2 names P5's 12-D/44-D context but does not say how P5's four
    per-arm (mean/std/skew) triplets map to the Phase-2 two-expert inputs.  A
    real run therefore needs a main-model-approved, data-bound receipt.  Tests
    may explicitly bypass this requirement with synthetic-only artifacts.
    """
    if allow_synthetic and receipt.get("synthetic_only") is True:
        return
    if receipt.get("schema") != CONTEXT_SCHEMA:
        raise ContextStatsSpecificationError(
            "12-D ctx44 semantics are unresolved; expected an approved "
            f"{CONTEXT_SCHEMA} receipt"
        )
    if receipt.get("semantics_approved_by") != "main_model":
        raise ContextStatsSpecificationError(
            "ctx44 semantics require explicit main-model approval"
        )
    ids = tuple(sorted(map(str, expected_ids)))
    if receipt.get("ids_sha256") != id_list_sha256(ids):
        raise P2InputError("context receipt ID fingerprint differs from the cohort")
    if expected_input_sha256 is not None and (
        receipt.get("input_sha256") != expected_input_sha256
    ):
        raise P2InputError("context receipt input fingerprint is stale")
    if expected_phase1_result_sha256 is not None and (
        receipt.get("phase1_result_sha256") != expected_phase1_result_sha256
    ):
        raise P2InputError("ctx44 input is not bound to the frozen Phase-1 result")
    if not isinstance(receipt.get("definition"), str) or not receipt["definition"].strip():
        raise P2InputError("approved context receipt lacks a feature definition")


def load_context_bundle(
    context_dir: Path,
    expected_ids: Sequence[str],
    *,
    expected_phase1_result_sha256: str | None = None,
    allow_synthetic: bool = False,
) -> tuple[dict[str, np.ndarray], dict]:
    """Load per-ID 12-D arrays and their approved frozen receipt."""
    context_dir = Path(context_dir)
    receipt_path = context_dir / "context_receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    ids = sorted(map(str, expected_ids))
    hashes = receipt.get("artifact_sha256_by_id")
    if not isinstance(hashes, dict) or set(map(str, hashes)) != set(ids):
        raise P2InputError("ctx44 receipt lacks a complete per-ID artifact hash map")
    input_fingerprint = sha256_bytes(json.dumps(
        {sid: hashes[sid] for sid in ids},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8"))
    require_context_stats_receipt(
        receipt,
        expected_ids=ids,
        expected_input_sha256=input_fingerprint,
        expected_phase1_result_sha256=expected_phase1_result_sha256,
        allow_synthetic=allow_synthetic,
    )
    values = {}
    for sid in ids:
        path = context_dir / f"{id_file_stem(sid)}.npy"
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != hashes[sid]:
            raise P2InputError(f"{sid}: ctx44 artifact missing or SHA-256 mismatch")
        values[sid] = validate_context_stats(
            np.load(path, allow_pickle=False)
        )
    return values, receipt


def point_scores_to_column_rank_logits(
    point_scores: np.ndarray,
    starts: np.ndarray,
) -> np.ndarray:
    """P5 rank-logit transform applied to 16-point columns of each 240 window.

    P5's ``grid_max`` has one value per window/column.  The S7 expert source is
    a point-score vector, so the corresponding column value is its max across
    the same 16 points before applying P5's average-tie rank and logit formula.
    """
    from scipy.stats import rankdata

    score = np.asarray(point_scores, dtype=np.float64).reshape(-1)
    starts = np.asarray(starts, dtype=np.int64)
    if not np.isfinite(score).all() or not len(starts):
        raise P2InputError("expert point score/start array is empty or non-finite")
    columns = np.empty((len(starts), N_COLS), dtype=np.float64)
    for index, start in enumerate(starts):
        stop = int(start) + WINDOW
        if start < 0 or stop > len(score):
            raise P2InputError("expert score does not cover a complete model window")
        columns[index] = score[int(start):stop].reshape(N_COLS, COL_POINTS).max(axis=1)
    ranks = np.stack(
        [
            rankdata(columns[:, col], method="average") - 1.0
            for col in range(N_COLS)
        ],
        axis=1,
    )
    p = (ranks + 0.5) / float(len(starts))
    logits = np.log(p / (1.0 - p)).astype(np.float32)
    if not np.isfinite(logits).all():
        raise FloatingPointError("P5 rank-logit transform produced non-finite values")
    return logits


def selected_phase1_for_id(
    oof_rows: Mapping[str, Mapping],
    series_id: str,
    *,
    fold: int,
) -> dict[str, str | None]:
    row = oof_rows.get(str(series_id))
    if row is None:
        raise P2InputError(f"{series_id}: absent from Phase-1 outer OOF rows")
    if int(row.get("fold", -1)) != int(fold):
        raise P2InputError(
            f"{series_id}: Phase-1 OOF fold {row.get('fold')} != expected {fold}"
        )
    return {
        "R": row.get("selected_R"),
        "T": row.get("selected_T"),
        "H": row.get("selected_H"),
    }


def validate_phase1_oof(
    phase1_result: Mapping,
    records: Sequence[Mapping],
) -> dict[str, Mapping]:
    if phase1_result.get("schema") != "s7-a4-phase1-result-v1":
        raise P2InputError("input is not a completed S7-A4 Phase-1 result")
    rows = phase1_result.get("outer", {}).get("oof")
    if not isinstance(rows, list) or not rows:
        raise P2InputError("Phase-1 result has no outer OOF rows")
    by_id = {str(row.get("id")): row for row in rows}
    if len(by_id) != len(rows):
        raise P2InputError("Phase-1 OOF rows repeat an ID")
    record_by_id = {str(row["id"]): row for row in records}
    if set(by_id) != set(record_by_id):
        raise P2InputError(
            "Phase-1 OOF IDs must exactly equal the frozen Phase-2 common cohort"
        )
    expected_folds = s7.make_outer_folds(records)
    for sid, row in by_id.items():
        record = record_by_id[sid]
        actual = int(row.get("fold", -1))
        expected = next(
            (fold for fold, ids in expected_folds.items() if sid in ids), None
        )
        if actual != expected:
            raise P2InputError(
                f"{sid}: Phase-1 fold {actual} != frozen S7 fold {expected}"
            )
        if str(row.get("group_id")) != str(record["group_id"]):
            raise P2InputError(f"{sid}: Phase-1 group provenance differs")
    return by_id


def phase1_outer_selection(
    phase1_result: Mapping,
    fold: int,
    oof_rows: Mapping[str, Mapping],
    records: Sequence[Mapping],
) -> dict[str, str | None]:
    audit_rows = phase1_result.get("outer", {}).get("fold_audit")
    if not isinstance(audit_rows, list):
        raise P2InputError("Phase-1 result lacks outer fold selection audit")
    matches = [row for row in audit_rows if int(row.get("fold", -1)) == int(fold)]
    if len(matches) != 1 or not isinstance(matches[0].get("selected"), dict):
        raise P2InputError(f"Phase-1 outer fold {fold} selection is absent/ambiguous")
    selected = {key: matches[0]["selected"].get(key) for key in ("R", "T", "H")}
    expected_ids = set(map(str, s7.make_outer_folds(records)[int(fold)]))
    for sid in expected_ids:
        row = oof_rows[sid]
        from_oof = {
            "R": row.get("selected_R"),
            "T": row.get("selected_T"),
            "H": row.get("selected_H"),
        }
        if from_oof != selected:
            raise P2InputError(
                f"{sid}: Phase-1 OOF choice differs from outer fold {fold} audit"
            )
    return selected


def build_nested_inputs(
    records: Sequence[Mapping],
    *,
    fold: int,
    phase1_result: Mapping,
    point_score_store,
    token_inputs_by_id: Mapping[str, Mapping],
    context_stats_by_id: Mapping[str, np.ndarray],
) -> tuple[dict[str, P2SeriesInput], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Build fold-k inputs using its train-only Phase-1 choice for every ID."""
    oof_rows = validate_phase1_oof(phase1_result, records)
    selection = phase1_outer_selection(phase1_result, fold, oof_rows, records)
    inputs: dict[str, P2SeriesInput] = {}
    phase1_scores: dict[str, np.ndarray] = {}
    b0_scores: dict[str, np.ndarray] = {}
    fixed_count = None
    for row in records:
        sid = str(row["id"])
        token_item = token_inputs_by_id[sid]
        starts = np.asarray(token_item["starts"], dtype=np.int64)
        length = int(token_item["length"])
        tokens = np.asarray(token_item["tokens"])
        if tokens.dtype not in (np.float16, np.float32):
            raise P2InputError(f"{sid}: unsupported token dtype {tokens.dtype}")
        if tokens.shape != (len(starts), N_COLS, D_TOKEN):
            raise P2InputError(f"{sid}: invalid column-token shape {tokens.shape}")
        expected_starts = np.arange(0, max(0, length - WINDOW + 1), STRIDE)
        if not np.array_equal(starts, expected_starts):
            raise P2InputError(f"{sid}: token view starts differ from S7 geometry")
        phase1_score = np.asarray(
            point_score_store.combination_score(sid, selection), dtype=np.float32
        )
        b0_score = np.asarray(point_score_store.b0(sid), dtype=np.float32)
        if phase1_score.shape != (length,) or b0_score.shape != (length,):
            raise P2InputError(f"{sid}: selected Phase-1/B0 point score length mismatch")
        experts = [("P1", phase1_score)]
        # The preregistration calls for one expert, not a duplicate, when the
        # Phase-1 outer selection itself is B0.
        if selection != {"R": None, "T": None, "H": None}:
            experts.append(("B0", b0_score))
        expert_names = tuple(name for name, _ in experts)
        if fixed_count is None:
            fixed_count = len(experts)
        elif fixed_count != len(experts):
            raise P2InputError(
                f"fold {fold}: Phase-1 selected fixed-expert count is inconsistent"
            )
        logits = np.stack(
            [point_scores_to_column_rank_logits(values, starts) for _, values in experts],
            axis=-1,
        )
        stats = validate_context_stats(context_stats_by_id[sid])
        inputs[sid] = P2SeriesInput(
            tokens=np.asarray(tokens, dtype=np.float16 if tokens.dtype == np.float16 else np.float32),
            expert_logits=logits,
            starts=starts,
            length=length,
            sequence_stats=stats,
            token_sha256=str(token_item["token_sha256"]),
            expert_names=expert_names,
        )
        phase1_scores[sid] = phase1_score
        b0_scores[sid] = b0_score
    return inputs, phase1_scores, b0_scores


def build_final_inputs(
    records: Sequence[Mapping],
    *,
    phase1_result: Mapping,
    point_score_store,
    token_inputs_by_id: Mapping[str, Mapping],
    context_stats_by_id: Mapping[str, np.ndarray],
) -> tuple[dict[str, P2SeriesInput], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Build full-pool training inputs from the frozen Phase-1 final choice."""
    if phase1_result.get("schema") != "s7-a4-phase1-result-v1":
        raise P2InputError("input is not a completed S7-A4 Phase-1 result")
    selected = phase1_result.get("final", {}).get("selected")
    if not isinstance(selected, dict):
        raise P2InputError("Phase-1 result lacks its full-pool final selection")
    inputs: dict[str, P2SeriesInput] = {}
    phase1_scores: dict[str, np.ndarray] = {}
    b0_scores: dict[str, np.ndarray] = {}
    for row in records:
        sid = str(row["id"])
        token_item = token_inputs_by_id[sid]
        starts = np.asarray(token_item["starts"], dtype=np.int64)
        length = int(token_item["length"])
        selection = {key: selected.get(key) for key in ("R", "T", "H")}
        phase1_score = np.asarray(
            point_score_store.combination_score(sid, selection), dtype=np.float32
        )
        b0_score = np.asarray(point_score_store.b0(sid), dtype=np.float32)
        experts = [("P1", phase1_score)]
        if selection != {"R": None, "T": None, "H": None}:
            experts.append(("B0", b0_score))
        logits = np.stack(
            [point_scores_to_column_rank_logits(values, starts) for _, values in experts],
            axis=-1,
        )
        inputs[sid] = P2SeriesInput(
            tokens=np.asarray(token_item["tokens"]),
            expert_logits=logits,
            starts=starts,
            length=length,
            sequence_stats=validate_context_stats(context_stats_by_id[sid]),
            token_sha256=str(token_item["token_sha256"]),
            expert_names=tuple(name for name, _ in experts),
        )
        phase1_scores[sid] = phase1_score
        b0_scores[sid] = b0_score
    return inputs, phase1_scores, b0_scores


def load_column_token(token_dir: Path, series_id: str) -> dict:
    """Load and hash-check one encoder output without accepting raw 225 tokens."""
    token_dir = Path(token_dir)
    stem = id_file_stem(series_id)
    token_path = token_dir / f"{stem}.npy"
    meta_path = token_dir / f"{stem}.json"
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    if metadata.get("schema") != TOKEN_SCHEMA or metadata.get("id") != str(series_id):
        raise P2InputError(f"{series_id}: token receipt schema/ID mismatch")
    tokens = np.load(token_path, mmap_mode="r", allow_pickle=False)
    if (
        tokens.ndim != 3
        or tokens.shape[1:] != (N_COLS, D_TOKEN)
        or tokens.dtype not in (np.float16, np.float32)
        or list(tokens.shape) != metadata.get("token_shape")
        or array_sha256(tokens) != metadata.get("token_sha256")
    ):
        raise P2InputError(f"{series_id}: token array fails its receipt")
    starts = np.asarray(metadata.get("view_starts"), dtype=np.int64)
    if len(starts) != len(tokens):
        raise P2InputError(f"{series_id}: token starts do not cover token windows")
    return {
        "tokens": tokens,
        "starts": starts,
        "length": int(metadata["series_length"]),
        "token_sha256": str(metadata["token_sha256"]),
        "metadata": metadata,
    }


__all__ = [
    "CONTEXT_DIM",
    "CONTEXT_SCHEMA",
    "ContextStatsSpecificationError",
    "P2InputError",
    "P2SeriesInput",
    "SequenceStatsScaler",
    "TOKEN_SCHEMA",
    "array_sha256",
    "build_final_inputs",
    "build_nested_inputs",
    "id_file_stem",
    "id_list_sha256",
    "load_context_bundle",
    "load_column_token",
    "point_scores_to_column_rank_logits",
    "phase1_outer_selection",
    "require_context_stats_receipt",
    "validate_context_stats",
    "validate_phase1_oof",
]

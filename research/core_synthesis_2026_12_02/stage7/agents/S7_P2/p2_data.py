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


TOKEN_SCHEMA = "s7-p2-column-token-v2"
TOKEN_AGGREGATE_SCHEMA = "s7-p2-column-token-aggregate-receipt-v2"
CONTEXT_SCHEMA = "s7-p2-grid-context-receipt-v1"
CONTEXT_A1_COMMIT_SHA = "beffae02c5667df870f8b6ab31ae396b203b29a1"
CONTEXT_DEFINITION = (
    "P5 grid_context_stats: for each fixed expert [outer-fold Phase-1 "
    "combination, B0], compute per-window/per-column grid_max as the maximum "
    "of each 16-point segment; flatten the sequence grid and append population "
    "mean, population std (ddof=0), and standardized third moment (zero when "
    "std=0). Concatenate the two expert triplets in that order."
)
TOKEN_DTYPE = np.dtype(np.float16)
WINDOW = 240
STRIDE = 60
N_COLS = 15
COL_POINTS = 16
D_TOKEN = 896
CONTEXT_DIM = 6


class P2InputError(RuntimeError):
    """An input artifact cannot be safely used in Phase 2."""


class ContextStatsSpecificationError(P2InputError):
    """The serialized context receipt does not attest the frozen S7-P2-A1."""


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(value: np.ndarray) -> str:
    data = np.ascontiguousarray(value)
    return sha256_bytes(data.view(np.uint8).tobytes())


def id_list_sha256(ids: Sequence[str]) -> str:
    return sha256_bytes("\n".join(sorted(map(str, ids))).encode("utf-8"))


def id_file_stem(series_id: str) -> str:
    return hashlib.sha256(str(series_id).encode("utf-8")).hexdigest()[:24]


def starts_sha256(starts: np.ndarray) -> str:
    return array_sha256(np.asarray(starts, dtype=np.int64))


def window_order_sha256(starts: np.ndarray) -> str:
    value = {
        "order": "ascending_view_index_then_phase1_start",
        "phase1_starts": np.asarray(starts, dtype=np.int64).tolist(),
    }
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return sha256_bytes(payload)


def validate_complete_token_aggregate_receipt(
    receipt_path: Path,
    *,
    expected_ids: Sequence[str],
    token_inputs_by_id: Mapping[str, Mapping],
    expected_count: int = 589,
) -> dict:
    """Fail closed unless the content-bound aggregate covers every P2 token."""
    path = Path(receipt_path).expanduser().resolve(strict=True)
    try:
        payload = path.read_bytes()
        receipt = json.loads(payload)
    except (OSError, json.JSONDecodeError) as exc:
        raise P2InputError("cannot read complete P2 token aggregate receipt") from exc
    ids = set(map(str, expected_ids))
    if (
        len(ids) != expected_count
        or set(map(str, token_inputs_by_id)) != ids
        or receipt.get("schema") != TOKEN_AGGREGATE_SCHEMA
        or receipt.get("status") != "complete"
        or int(receipt.get("n_requested", -1)) != expected_count
        or int(receipt.get("n_complete", -1)) != expected_count
        or receipt.get("ids_sha256") != id_list_sha256(sorted(ids))
        or len(str(receipt.get("manifest_sha256", ""))) != 64
    ):
        raise P2InputError(
            "P2 training requires a complete 589-ID token aggregate receipt"
        )
    entries = receipt.get("entries")
    if not isinstance(entries, list) or len(entries) != expected_count:
        raise P2InputError("P2 token aggregate receipt has an incomplete ID list")
    by_id = {str(row.get("id")): row for row in entries if isinstance(row, Mapping)}
    if len(by_id) != expected_count or set(by_id) != ids:
        raise P2InputError("P2 token aggregate receipt IDs are missing/duplicated")

    required_sha_fields = (
        "token_file_sha256",
        "token_metadata_file_sha256",
        "token_sha256",
        "raw_series_sha256",
        "normalized_series_sha256",
        "png_bytes_sha256",
        "decoded_image_sha256",
        "renderer_sha256",
        "renderer_program_sha256",
        "weights_sha256",
        "phase1_starts_sha256",
        "window_order_sha256",
    )
    observed_weights = set()
    observed_encoders = set()
    observed_renderers = set()
    observed_renderer_files = set()
    for sid in sorted(ids):
        entry = by_id[sid]
        token_item = token_inputs_by_id[sid]
        metadata = token_item.get("metadata")
        if not isinstance(metadata, Mapping):
            raise P2InputError(f"{sid}: token input lacks its per-ID provenance")
        for field in required_sha_fields:
            value = str(entry.get(field, "")).lower()
            if len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value):
                raise P2InputError(f"{sid}: token aggregate lacks valid {field}")
        starts = np.asarray(token_item.get("starts"), dtype=np.int64)
        token = np.asarray(token_item.get("tokens"))
        phase1_starts = metadata.get("phase1_starts")
        render_provenance = entry.get("image_render_provenance")
        length = int(token_item.get("length", -1))
        expected_starts = np.arange(0, max(0, length - WINDOW + 1), STRIDE)
        if (
            token.dtype != np.float16
            or entry.get("token_dtype") != "float16"
            or entry.get("token_shape") != list(token.shape)
            or entry.get("token_sha256") != array_sha256(token)
            or token_item.get("token_sha256") != entry.get("token_sha256")
            or entry.get("token_file_sha256") != metadata.get("token_file_sha256")
            or entry.get("token_metadata_file_sha256")
                != token_item.get("metadata_file_sha256")
            or len(starts) != len(token)
            or length <= 0
            or not np.array_equal(starts, expected_starts)
            or not isinstance(phase1_starts, Mapping)
            or phase1_starts.get("view_starts") != starts.tolist()
            or phase1_starts.get("sha256") != starts_sha256(starts)
            or entry.get("phase1_starts") != {
                "source": phase1_starts.get("source"),
                "view_starts": starts.tolist(),
                "sha256": starts_sha256(starts),
            }
            or entry.get("phase1_starts_sha256") != starts_sha256(starts)
            or entry.get("view_starts") != starts.tolist()
            or entry.get("window_order")
                != "ascending_view_index_then_phase1_start"
            or entry.get("window_order_sha256") != window_order_sha256(starts)
            or entry.get("decoded_image_sha256") != metadata.get(
                "decoded_image_sha256"
            )
            or entry.get("png_bytes_sha256") != metadata.get("png_bytes_sha256")
            or int(entry.get("n_png_frames", -1)) != len(starts)
            or int(metadata.get("n_png_frames", -1)) != len(starts)
            or entry.get("decoded_image_sha256") != entry.get("image_sha256")
            or entry.get("renderer_sha256") != metadata.get("renderer_sha256")
            or entry.get("renderer_program_sha256")
                != metadata.get("renderer_program_sha256")
            or entry.get("weights_sha256") != metadata.get("weights_sha256")
            or entry.get("raw_series_sha256")
                != metadata.get("raw_series_sha256")
            or entry.get("normalized_series_sha256")
                != metadata.get("normalized_series_sha256")
            or metadata.get("manifest_sha256") != receipt.get("manifest_sha256")
            or entry.get("series_length") != length
            or not isinstance(render_provenance, Mapping)
            or render_provenance.get("mode") != "pinned_arm64_render_cache"
            or str(render_provenance.get("host", "")).split(".", 1)[0]
                != "spark-3994"
            or str(render_provenance.get("architecture", "")).lower()
                not in {"aarch64", "arm64"}
            or render_provenance.get("renderer_program_sha256")
                != entry.get("renderer_program_sha256")
        ):
            raise P2InputError(
                f"{sid}: token aggregate does not bind fp16 tokens, renderer, "
                "input, PNG/decode, window order, weights, and Phase-1 starts"
            )
        for field in ("cache_file_sha256", "cache_receipt_sha256"):
            value = str(render_provenance.get(field, "")).lower()
            if len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value):
                raise P2InputError(f"{sid}: token receipt lacks valid {field}")
        observed_weights.add(entry["weights_sha256"])
        observed_encoders.add(entry.get("encoder_version"))
        observed_renderers.add(entry["renderer_program_sha256"])
        observed_renderer_files.add(entry["renderer_sha256"])
    # The encoder serializes cache-builder revisions as a sorted list when
    # batches differ. The underlying S4 renderer must still be identical.
    programs = sorted(observed_renderers)
    if (
        len(observed_weights) != 1
        or len(observed_encoders) != 1
        or receipt.get("weights_sha256") != next(iter(observed_weights))
        or receipt.get("encoder_version") != next(iter(observed_encoders))
        or receipt.get("renderer_program_sha256")
            != (programs[0] if len(programs) == 1 else programs)
        or len(observed_renderer_files) != 1
        or receipt.get("renderer_sha256") != next(iter(observed_renderer_files))
    ):
        raise P2InputError(
            "P2 token pool encoder, renderer or cache-builder inventory mismatch"
        )
    return {
        "path": str(path),
        "sha256": sha256_bytes(payload),
        "schema": receipt["schema"],
        "status": receipt["status"],
        "n_complete": expected_count,
        "ids_sha256": receipt["ids_sha256"],
    }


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
    """Standardize six fixed-expert context values using only train IDs."""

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
            f"S7-P2-A1 context stats must be 6 finite values, got {stats.shape}"
        )
    return stats


def point_scores_to_grid_max(
    point_scores: np.ndarray,
    starts: np.ndarray,
) -> np.ndarray:
    """Return P5 grid_max values [n_windows,15] from a point-score sequence."""
    score = np.asarray(point_scores, dtype=np.float64).reshape(-1)
    starts = np.asarray(starts, dtype=np.int64)
    if not np.isfinite(score).all() or not len(starts):
        raise P2InputError("expert point score/start array is empty or non-finite")
    columns = np.empty((len(starts), N_COLS), dtype=np.float64)
    for index, start in enumerate(starts):
        stop = int(start) + WINDOW
        if start < 0 or stop > len(score):
            raise P2InputError("expert score does not cover a complete model window")
        columns[index] = score[int(start):stop].reshape(
            N_COLS, COL_POINTS
        ).max(axis=1)
    return columns


def grid_context_stats(grid_max_by_expert: Sequence[np.ndarray]) -> np.ndarray:
    """Mirror P5 ``grid_context_stats`` for the two fixed Phase-2 experts."""
    if len(grid_max_by_expert) != 2:
        raise P2InputError("S7-P2-A1 context requires exactly two fixed expert slots")
    output = []
    for values in grid_max_by_expert:
        x = np.asarray(values, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != N_COLS or not x.size:
            raise P2InputError(
                f"grid_max must have shape [n_windows,15], got {x.shape}"
            )
        if not np.isfinite(x).all():
            raise P2InputError("grid_max contains non-finite values")
        x = x.reshape(-1)
        mean = float(x.mean())
        std = float(x.std(ddof=0))
        skew = float(np.mean(((x - mean) / std) ** 3)) if std > 0 else 0.0
        output.extend((mean, std, skew))
    result = np.asarray(output, dtype=np.float32)
    return validate_context_stats(result)


def _context_scope_sha256(
    values_by_id: Mapping[str, np.ndarray],
    expected_ids: Sequence[str],
) -> str:
    ids = sorted(map(str, expected_ids))
    if set(map(str, values_by_id)) != set(ids):
        raise P2InputError("context receipt scope IDs differ from the cohort")
    payload = {
        sid: validate_context_stats(values_by_id[sid]).tolist()
        for sid in ids
    }
    return sha256_bytes(json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8"))


def make_context_stats_receipt(
    context_stats_by_scope: Mapping[str, Mapping[str, np.ndarray]],
    *,
    expected_ids: Sequence[str],
    phase1_result_sha256: str | None,
) -> dict:
    """Create the data-bound receipt for the frozen S7-P2-A1 feature definition."""
    ids = sorted(map(str, expected_ids))
    if not context_stats_by_scope:
        raise P2InputError("context receipt requires at least one named scope")
    scope_hashes = {
        str(scope): _context_scope_sha256(values, ids)
        for scope, values in sorted(context_stats_by_scope.items())
    }
    identity = {
        "a1_commit_sha": CONTEXT_A1_COMMIT_SHA,
        "phase1_result_sha256": phase1_result_sha256,
        "ids_sha256": id_list_sha256(ids),
        "context_stats_sha256_by_scope": scope_hashes,
    }
    return {
        "schema": CONTEXT_SCHEMA,
        **identity,
        "definition": CONTEXT_DEFINITION,
        "feature_dim": CONTEXT_DIM,
        "n_fixed_experts": 2,
        "fixed_expert_slots": ["outer_phase1_selection", "B0"],
        "input_sha256": sha256_bytes(json.dumps(
            identity, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")),
    }


def require_context_stats_receipt(
    receipt: Mapping,
    *,
    expected_ids: Sequence[str],
    context_stats_by_scope: Mapping[str, Mapping[str, np.ndarray]],
    expected_phase1_result_sha256: str | None,
) -> None:
    """Verify A1 commit attestation and hashes for every fold/final context."""
    expected = make_context_stats_receipt(
        context_stats_by_scope,
        expected_ids=expected_ids,
        phase1_result_sha256=expected_phase1_result_sha256,
    )
    if receipt.get("schema") != CONTEXT_SCHEMA:
        raise ContextStatsSpecificationError(
            f"expected S7-P2-A1 context receipt schema {CONTEXT_SCHEMA}"
        )
    if receipt.get("a1_commit_sha") != CONTEXT_A1_COMMIT_SHA:
        raise ContextStatsSpecificationError(
            "context receipt does not attest the S7-P2-A1 commit"
        )
    for key in (
        "phase1_result_sha256",
        "ids_sha256",
        "context_stats_sha256_by_scope",
        "definition",
        "feature_dim",
        "n_fixed_experts",
        "fixed_expert_slots",
        "input_sha256",
    ):
        if receipt.get(key) != expected[key]:
            raise P2InputError(f"context receipt {key} differs from frozen inputs")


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

    columns = point_scores_to_grid_max(point_scores, starts)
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
        b0_score = np.asarray(point_score_store.b0(sid), dtype=np.float32)
        if selection == {"R": None, "T": None, "H": None}:
            # A1 keeps both fixed-expert slots and makes the values identical.
            phase1_score = b0_score.copy()
        else:
            phase1_score = np.asarray(
                point_score_store.combination_score(sid, selection),
                dtype=np.float32,
            )
        if phase1_score.shape != (length,) or b0_score.shape != (length,):
            raise P2InputError(f"{sid}: selected Phase-1/B0 point score length mismatch")
        experts = [("P1", phase1_score), ("B0", b0_score)]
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
        stats = grid_context_stats([
            point_scores_to_grid_max(values, starts)
            for _, values in experts
        ])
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
        b0_score = np.asarray(point_score_store.b0(sid), dtype=np.float32)
        if selection == {"R": None, "T": None, "H": None}:
            phase1_score = b0_score.copy()
        else:
            phase1_score = np.asarray(
                point_score_store.combination_score(sid, selection),
                dtype=np.float32,
            )
        experts = [("P1", phase1_score), ("B0", b0_score)]
        logits = np.stack(
            [point_scores_to_column_rank_logits(values, starts) for _, values in experts],
            axis=-1,
        )
        stats = grid_context_stats([
            point_scores_to_grid_max(values, starts)
            for _, values in experts
        ])
        inputs[sid] = P2SeriesInput(
            tokens=np.asarray(token_item["tokens"]),
            expert_logits=logits,
            starts=starts,
            length=length,
            sequence_stats=stats,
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
        or tokens.dtype != np.float16
        or list(tokens.shape) != metadata.get("token_shape")
        or array_sha256(tokens) != metadata.get("token_sha256")
        or metadata.get("token_dtype") != "float16"
        or file_sha256(token_path) != metadata.get("token_file_sha256")
    ):
        raise P2InputError(f"{series_id}: token array fails its receipt")
    starts = np.asarray(metadata.get("view_starts"), dtype=np.int64)
    if len(starts) != len(tokens):
        raise P2InputError(f"{series_id}: token starts do not cover token windows")
    phase1_starts = metadata.get("phase1_starts")
    if (
        not isinstance(phase1_starts, Mapping)
        or phase1_starts.get("view_starts") != starts.tolist()
        or phase1_starts.get("sha256") != starts_sha256(starts)
        or metadata.get("phase1_starts_sha256") != starts_sha256(starts)
        or metadata.get("window_order")
            != "ascending_view_index_then_phase1_start"
        or metadata.get("window_order_sha256") != window_order_sha256(starts)
        or int(metadata.get("n_png_frames", -1)) != len(starts)
        or metadata.get("decoded_image_sha256") != metadata.get("image_sha256")
    ):
        raise P2InputError(
            f"{series_id}: token receipt lacks complete image/window provenance"
        )
    for field in (
        "raw_series_sha256",
        "normalized_series_sha256",
        "png_bytes_sha256",
        "decoded_image_sha256",
        "renderer_sha256",
        "renderer_program_sha256",
        "weights_sha256",
        "token_file_sha256",
    ):
        value = str(metadata.get(field, "")).lower()
        if len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value):
            raise P2InputError(f"{series_id}: token receipt lacks valid {field}")
    provenance = metadata.get("image_render_provenance")
    if (
        not isinstance(provenance, Mapping)
        or provenance.get("mode") != "pinned_arm64_render_cache"
        or str(provenance.get("host", "")).split(".", 1)[0] != "spark-3994"
        or str(provenance.get("architecture", "")).lower()
            not in {"aarch64", "arm64"}
        or provenance.get("renderer_program_sha256")
            != metadata.get("renderer_program_sha256")
    ):
        raise P2InputError(f"{series_id}: token receipt lacks pinned ARM64 renderer")
    for field in ("cache_file_sha256", "cache_receipt_sha256"):
        value = str(provenance.get(field, "")).lower()
        if len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value):
            raise P2InputError(f"{series_id}: token receipt lacks valid {field}")
    return {
        "tokens": tokens,
        "starts": starts,
        "length": int(metadata["series_length"]),
        "token_sha256": str(metadata["token_sha256"]),
        "metadata_file_sha256": file_sha256(meta_path),
        "metadata": metadata,
    }


__all__ = [
    "CONTEXT_DIM",
    "CONTEXT_A1_COMMIT_SHA",
    "CONTEXT_DEFINITION",
    "CONTEXT_SCHEMA",
    "ContextStatsSpecificationError",
    "P2InputError",
    "P2SeriesInput",
    "SequenceStatsScaler",
    "TOKEN_SCHEMA",
    "array_sha256",
    "build_final_inputs",
    "build_nested_inputs",
    "grid_context_stats",
    "id_file_stem",
    "id_list_sha256",
    "make_context_stats_receipt",
    "point_scores_to_grid_max",
    "load_column_token",
    "point_scores_to_column_rank_logits",
    "phase1_outer_selection",
    "require_context_stats_receipt",
    "starts_sha256",
    "validate_complete_token_aggregate_receipt",
    "window_order_sha256",
    "validate_context_stats",
    "validate_phase1_oof",
]

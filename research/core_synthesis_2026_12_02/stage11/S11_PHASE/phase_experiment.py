#!/usr/bin/env python3
"""Score-only S11 phase-reconstruction probe; see PLAN.md for frozen design."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

WINDOW = 240
STRIDE = 60
COLUMN = 16
CELL = 4
PHASES = (0, 4, 8, 12)
TRUE_WIDTH = 16
WRONG_WIDTH = 12
SMOOTHNESS = 1.0
RIDGE = 1e-8
BOOTSTRAPS = 10_000
SEED = 20261215
METHODS = ("zero", "linear", "phase_w16", "wrong_w12")


def starts_of(length: int, window: int = WINDOW, stride: int = STRIDE) -> np.ndarray:
    starts = list(range(0, max(length - window, 0) + 1, stride))
    if not starts:
        raise ValueError(f"series shorter than one window: T={length}")
    if starts[-1] + window < length:
        starts.append(length - window)
    return np.asarray(starts, dtype=np.int64)


def cover_set(starts: np.ndarray, point: int) -> tuple[int, ...]:
    return tuple(int(s) for s in starts if s <= point < s + WINDOW)


def candidate_status(
    t: int, length: int, starts: np.ndarray
) -> tuple[bool, str]:
    if not (0 < t < length):
        return False, "outside"
    left = cover_set(starts, t - 1)
    right = cover_set(starts, t)
    if left != right:
        return False, "coverage_changes"
    if len(left) != 4 or any(s % STRIDE for s in left):
        return False, "not_four_regular_windows_or_tail"
    crossings = [
        s
        for s in left
        if (t - s) // COLUMN != (t - 1 - s) // COLUMN
        and 0 < t - s < WINDOW
        and (t - s) % COLUMN == 0
    ]
    if len(crossings) != 1:
        return False, "crossing_count_not_one"
    if t % CELL:
        return False, "not_on_four_point_grid"
    return True, "eligible"


def legal_positions(length: int, starts: np.ndarray) -> tuple[np.ndarray, dict[str, int]]:
    legal: list[int] = []
    counts: dict[str, int] = {}
    for t in range(1, length):
        ok, reason = candidate_status(t, length, starts)
        counts[reason] = counts.get(reason, 0) + 1
        if ok:
            legal.append(t)
    return np.asarray(legal, dtype=np.int64), counts


def synthetic_r3(length: int, starts: np.ndarray) -> np.ndarray:
    """Average synthetic, window-specific column values over actual coverage."""
    columns = {
        int(s): np.asarray([1000 * i + j * j + 3 * j for j in range(15)], float)
        for i, s in enumerate(starts)
    }
    result = np.zeros(length, dtype=float)
    count = np.zeros(length, dtype=np.int64)
    for s in starts:
        for p in range(int(s), min(int(s) + WINDOW, length)):
            result[p] += columns[int(s)][(p - int(s)) // COLUMN]
            count[p] += 1
    covered = count > 0
    result[covered] /= count[covered]
    return result


def toy_check() -> dict:
    regular = np.asarray([0, 60, 120, 180], dtype=np.int64)
    ok, reason = candidate_status(236, 420, regular)
    assert ok and reason == "eligible"
    r = synthetic_r3(420, regular)
    jump = float(4 * (r[236] - r[235]))
    crossing_start = 60
    column = (236 - crossing_start) // COLUMN
    expected = float(
        column**2 + 3 * column - ((column - 1) ** 2 + 3 * (column - 1))
    )
    assert np.isclose(jump, expected, atol=1e-12), (jump, expected)

    changed = np.asarray([0, 60, 120, 180, 240], dtype=np.int64)
    ok_changed, _ = candidate_status(240, 480, changed)
    assert not ok_changed

    with_tail = np.asarray([0, 60, 120, 180, 240, 261], dtype=np.int64)
    ok_tail, reason_tail = candidate_status(277, 501, with_tail)
    assert not ok_tail and reason_tail == "not_four_regular_windows_or_tail"

    return {
        "accepted_invariant_coverage_t236": True,
        "accepted_jump_times_four": jump,
        "accepted_expected_column_jump": expected,
        "rejected_changed_coverage_t240": True,
        "rejected_appended_tail_t277": True,
    }


def design_matrix(positions: np.ndarray, n_cells: int, width: int):
    from scipy.sparse import coo_matrix

    if width % CELL:
        raise ValueError("assumed width must be a multiple of the four-point cell")
    m = width // CELL
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for i, t in enumerate(positions):
        k = int(t) // CELL
        if k - m < 0 or k + m > n_cells:
            raise ValueError(f"position {t} is outside width-{width} latent support")
        weight = 1.0 / m
        for j in range(k - m, k):
            rows.append(i)
            cols.append(j)
            vals.append(-weight)
        for j in range(k, k + m):
            rows.append(i)
            cols.append(j)
            vals.append(weight)
    return coo_matrix(
        (vals, (rows, cols)), shape=(len(positions), n_cells), dtype=np.float64
    ).tocsr()


def fit_inverse(
    positions: np.ndarray, values: np.ndarray, length: int, width: int
) -> np.ndarray:
    from scipy.sparse import diags, eye
    from scipy.sparse.linalg import spsolve

    n_cells = (length + CELL - 1) // CELL
    if n_cells < 3 or len(positions) == 0:
        return np.zeros(n_cells, dtype=np.float64)
    a = design_matrix(positions, n_cells, width)
    d2 = diags(
        (
            np.ones(n_cells - 2),
            -2.0 * np.ones(n_cells - 2),
            np.ones(n_cells - 2),
        ),
        (0, 1, 2),
        shape=(n_cells - 2, n_cells),
        format="csc",
    )
    hessian = (a.T @ a + SMOOTHNESS * (d2.T @ d2) + RIDGE * eye(n_cells)).tocsc()
    rhs = np.asarray(a.T @ values).reshape(-1)
    return np.asarray(spsolve(hessian, rhs), dtype=np.float64)


def forward_values(x: np.ndarray, positions: np.ndarray, width: int) -> np.ndarray:
    return np.asarray(design_matrix(positions, len(x), width) @ x).reshape(-1)


def _sequence_predictions(
    r3: np.ndarray, legal: np.ndarray, phase: int
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    # Targets are constructed here for scoring only; the inverse receives visible rows.
    all_y = 4.0 * (r3[legal] - r3[legal - 1])
    y_by_t = dict(zip(legal.tolist(), all_y.tolist()))
    legal_set = set(legal.tolist())
    target = np.asarray(
        [
            t
            for t in legal
            if t % COLUMN == phase and t - CELL in legal_set and t + CELL in legal_set
        ],
        dtype=np.int64,
    )
    masked = np.asarray([t for t in legal if t % COLUMN == phase], dtype=np.int64)
    visible = np.asarray([t for t in legal if t % COLUMN != phase], dtype=np.int64)
    visible_y = np.asarray([y_by_t[int(t)] for t in visible], dtype=np.float64)

    x16 = fit_inverse(visible, visible_y, len(r3), TRUE_WIDTH)
    pred16 = forward_values(x16, target, TRUE_WIDTH)
    x12 = fit_inverse(visible, visible_y, len(r3), WRONG_WIDTH)
    pred12 = forward_values(x12, target, WRONG_WIDTH)
    y_target = np.asarray([y_by_t[int(t)] for t in target], dtype=np.float64)
    linear = np.asarray(
        [(y_by_t[int(t - CELL)] + y_by_t[int(t + CELL)]) / 2.0 for t in target],
        dtype=np.float64,
    )
    predictions = {
        "zero": np.zeros(len(target), dtype=np.float64),
        "linear": linear,
        "phase_w16": pred16,
        "wrong_w12": pred12,
    }
    return predictions, target, y_target, x16


def _group_bootstrap(
    rows: list[dict], phase: int, rng: np.random.Generator
) -> dict:
    frame = pd.DataFrame([r for r in rows if r["phase"] == phase])
    if frame.empty:
        return {"groups": 0, "status": "no_heldout_positions"}
    group_means = frame.groupby("group", sort=True)[list(METHODS)].mean()
    n_groups = len(group_means)
    result: dict[str, object] = {
        "groups": n_groups,
        "series": int(frame["series"].nunique()),
        "heldout_positions": int(frame["n_targets"].sum()),
        "group_weighted_mae": {
            method: float(group_means[method].mean()) for method in METHODS
        },
        "paired_delta_mae_model_minus_baseline": {},
    }
    if n_groups < 10:
        result["status"] = "fewer_than_10_paired_source_groups"
        return result
    draws = rng.integers(0, n_groups, size=(BOOTSTRAPS, n_groups))
    deltas: dict[str, dict[str, float | list[float]]] = {}
    for baseline in ("zero", "linear", "wrong_w12"):
        paired = (group_means["phase_w16"] - group_means[baseline]).to_numpy()
        boots = paired[draws].mean(axis=1)
        deltas[baseline] = {
            "mean": float(paired.mean()),
            "ci95": [float(v) for v in np.quantile(boots, [0.025, 0.975])],
        }
    result["paired_delta_mae_model_minus_baseline"] = deltas
    result["status"] = "ok"
    return result


def _event_metrics(
    score: np.ndarray, labels: np.ndarray, valid: np.ndarray
) -> dict[str, float | int | None]:
    from sklearn.metrics import average_precision_score

    idx = np.flatnonzero(valid)
    y = np.asarray(labels[idx] > 0, dtype=np.int8)
    s = np.asarray(score[idx], dtype=np.float64)
    if len(idx) == 0 or np.unique(y).size < 2:
        ap: float | None = None
    else:
        ap = float(average_precision_score(y, s))
    budget = int(np.ceil(0.01 * len(idx)))
    # Stable index tie-break; both methods get exactly the same alert count.
    order = np.lexsort((idx, -s))
    alarms = np.zeros(len(score), dtype=bool)
    if budget:
        alarms[idx[order[:budget]]] = True

    padded = np.r_[False, labels > 0, False]
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    events = list(zip(edges[::2], edges[1::2]))
    valid_prefix = np.r_[0, np.cumsum(valid.astype(np.int64))]
    full_events = [
        (int(a), int(b))
        for a, b in events
        if b > a and valid_prefix[b] - valid_prefix[a] == b - a
    ]
    matched = []
    for a, b in full_events:
        hits = np.flatnonzero(alarms[a:b])
        if len(hits):
            matched.append(abs(int(a + hits[0]) - a))
    return {
        "ap": ap,
        "alerts": budget,
        "events_evaluable": len(full_events),
        "events_hit": len(matched),
        "event_recall": float(len(matched) / len(full_events)) if full_events else None,
        "matched_event_start_abs_error": (
            float(np.mean(matched)) if matched else None
        ),
        "missed_events": len(full_events) - len(matched),
    }


def _event_followup(
    scores_dir: Path,
    pool: pd.DataFrame,
    labels_dir: Path,
    phases: tuple[int, ...],
) -> dict:
    out: dict[str, object] = {}
    for phase in phases:
        by_group: dict[str, dict[str, list[float]]] = {}
        by_group_events: dict[str, dict[str, list[float]]] = {}
        sequence_count = 0
        for record in pool.itertuples(index=False):
            name = str(record.series)
            length = int(record.T)
            starts = starts_of(length)
            legal, _ = legal_positions(length, starts)
            legal_set = set(legal.tolist())
            masked = np.asarray([t for t in legal if t % COLUMN == phase], dtype=np.int64)
            targets = np.asarray(
                [
                    t
                    for t in masked
                    if t - CELL in legal_set and t + CELL in legal_set
                ],
                dtype=np.int64,
            )
            visible = np.asarray(
                [t for t in legal if t % COLUMN != phase], dtype=np.int64
            )
            if not len(targets):
                continue
            label_path = labels_dir / f"{name}.npy"
            if not label_path.is_file():
                raise FileNotFoundError(f"missing saved label file: {label_path}")
            labels = np.load(label_path, allow_pickle=False)
            if labels.shape != (length,):
                raise ValueError(f"{name}: label length mismatch")
            with np.load(scores_dir / f"{name}.npz", allow_pickle=False) as saved:
                r3 = np.asarray(saved["R3"], dtype=np.float64)
            visible_y = 4.0 * (r3[visible] - r3[visible - 1])
            y_visible_map = dict(zip(visible.tolist(), visible_y.tolist()))
            target_values = np.asarray(
                [
                    (y_visible_map[int(t - CELL)] + y_visible_map[int(t + CELL)])
                    / 2.0
                    for t in targets
                ],
                dtype=np.float64,
            )
            simple_positions = np.concatenate((visible, targets))
            simple_values = np.concatenate((visible_y, target_values))
            order = np.argsort(simple_positions)
            simple_positions = simple_positions[order]
            simple_values = simple_values[order]
            x_phase = fit_inverse(visible, visible_y, length, TRUE_WIDTH)
            x_linear = fit_inverse(
                simple_positions, simple_values, length, TRUE_WIDTH
            )
            support = design_matrix(
                visible, len(x_phase), TRUE_WIDTH
            ).getnnz(axis=0) > 0
            valid = np.repeat(support, CELL)[:length]
            item = {
                "series": name,
                "group": str(record.group_id),
                "length": length,
                "valid": valid,
                "phase_w16": np.repeat(x_phase, CELL)[:length],
                "linear": np.repeat(x_linear, CELL)[:length],
            }
            group = str(record.group_id)
            by_group.setdefault(group, {m: [] for m in ("linear", "phase_w16")})
            by_group_events.setdefault(
                group, {m: [] for m in ("linear", "phase_w16")}
            )
            for method in ("linear", "phase_w16"):
                metrics = _event_metrics(item[method], labels, item["valid"])
                if metrics["ap"] is not None:
                    by_group[group][method].append(float(metrics["ap"]))
                if metrics["event_recall"] is not None:
                    by_group_events[group][method].append(
                        float(metrics["event_recall"])
                    )
                if metrics["matched_event_start_abs_error"] is not None:
                    by_group_events[group].setdefault(method + "_onset", [])
                    by_group_events[group][method + "_onset"].append(
                        float(metrics["matched_event_start_abs_error"])
                    )
            sequence_count += 1
        group_ap = {
            method: [
                float(np.mean(values[method]))
                for values in by_group.values()
                if values[method]
            ]
            for method in ("linear", "phase_w16")
        }
        group_recall = {
            method: [
                float(np.mean(values[method]))
                for values in by_group_events.values()
                if values[method]
            ]
            for method in ("linear", "phase_w16")
        }
        group_onset = {
            method: [
                float(np.mean(values.get(method + "_onset", [])))
                for values in by_group_events.values()
                if values.get(method + "_onset")
            ]
            for method in ("linear", "phase_w16")
        }
        out[str(phase)] = {
            "series": sequence_count,
            "source_groups_ap": {
                method: len(vals) for method, vals in group_ap.items()
            },
            "group_equal_ap": {
                method: float(np.mean(vals)) if vals else None
                for method, vals in group_ap.items()
            },
            "group_equal_event_recall": {
                method: float(np.mean(vals)) if vals else None
                for method, vals in group_recall.items()
            },
            "group_equal_matched_event_start_abs_error": {
                method: float(np.mean(vals)) if vals else None
                for method, vals in group_onset.items()
            },
            "alert_budget": "ceil(0.01 * common reconstructable points) per series",
        }
    return out


def run_analysis(scores_dir: Path, pool_csv: Path, labels_dir: Path | None) -> dict:
    pool = pd.read_csv(pool_csv)
    required = {"series", "T", "group_id"}
    if not required.issubset(pool.columns):
        raise ValueError(f"pool missing columns: {sorted(required - set(pool.columns))}")
    if pool["series"].duplicated().any():
        raise ValueError("duplicate series in pool")
    if len(pool) != 511 or pool["group_id"].nunique() != 381:
        raise ValueError(
            "the preregistered P5 pool must be exactly 511 series / 381 source groups"
        )

    rows: list[dict] = []
    geometry: dict[str, object] = {}
    total_legal = 0
    for record in pool.itertuples(index=False):
        name = str(record.series)
        length = int(record.T)
        path = scores_dir / f"{name}.npz"
        if not path.is_file():
            raise FileNotFoundError(f"missing saved score: {path}")
        with np.load(path, allow_pickle=False) as saved:
            if "R3" not in saved.files:
                raise ValueError(f"{name}: saved score lacks R3")
            r3 = np.asarray(saved["R3"], dtype=np.float64)
        if r3.shape != (length,) or not np.isfinite(r3).all():
            raise ValueError(f"{name}: invalid R3 shape/values {r3.shape}, T={length}")
        starts = starts_of(length)
        if hasattr(record, "n_windows") and len(starts) != int(record.n_windows):
            raise ValueError(
                f"{name}: reconstructed start count {len(starts)} != pool "
                f"n_windows {record.n_windows}"
            )
        legal, exclusions = legal_positions(length, starts)
        total_legal += len(legal)
        geometry[name] = {
            "T": length,
            "n_starts": int(len(starts)),
            "tail_start_appended": bool(starts[-1] != ((length - WINDOW) // STRIDE) * STRIDE),
            "n_legal_transitions": int(len(legal)),
            "candidate_status_counts": exclusions,
        }
        for phase in PHASES:
            preds, target, truth, x16 = _sequence_predictions(r3, legal, phase)
            if len(target) == 0:
                continue
            errors = {m: np.abs(preds[m] - truth) for m in METHODS}
            rows.append(
                {
                    "series": name,
                    "group": str(record.group_id),
                    "phase": phase,
                    "n_targets": int(len(target)),
                    **{m: float(errors[m].mean()) for m in METHODS},
                }
            )

    phase_summaries = {}
    rng = np.random.default_rng(SEED)
    for phase in PHASES:
        phase_summaries[str(phase)] = _group_bootstrap(rows, phase, rng)
    all_ok = True
    gate_reasons = []
    for phase in PHASES:
        summary = phase_summaries[str(phase)]
        if summary.get("status") != "ok":
            all_ok = False
            gate_reasons.append(f"phase_{phase}:{summary.get('status')}")
            continue
        delta = summary["paired_delta_mae_model_minus_baseline"]
        for baseline in ("zero", "linear"):
            if delta[baseline]["ci95"][1] >= 0:
                all_ok = False
                gate_reasons.append(f"phase_{phase}:not_better_than_{baseline}")

    result: dict[str, object] = {
        "status": "PASS_PREDICTION_GATE" if all_ok else "STOP_NO_ROBUST_GAIN",
        "question": "score-only predictability of masked R3 column differences",
        "inputs": {
            "scores_dir": str(scores_dir),
            "pool_csv": str(pool_csv),
            "series": int(len(pool)),
            "source_groups": int(pool["group_id"].nunique()),
            "r3_transform": "loaded as saved; no normalization or rescaling in this program",
            "r3_difference": "4 * (R3[t] - R3[t-1])",
            "new_encode": 0,
            "training": False,
            "labels_used_for_prediction": False,
        },
        "frozen_parameters": {
            "window": WINDOW,
            "stride": STRIDE,
            "column_width": COLUMN,
            "latent_cell": CELL,
            "phases": list(PHASES),
            "true_width": TRUE_WIDTH,
            "wrong_width": WRONG_WIDTH,
            "smoothness": SMOOTHNESS,
            "ridge": RIDGE,
            "bootstrap_replicates": BOOTSTRAPS,
            "bootstrap_seed": SEED,
        },
        "toy_check": toy_check(),
        "legal_transitions_all_series": int(total_legal),
        "geometry_by_series": geometry,
        "phase_summary": phase_summaries,
        "per_sequence_phase_mae": rows,
        "gate_reasons": gate_reasons,
    }
    if all_ok:
        if labels_dir is None:
            result["event_followup_status"] = "GATED_ON_BUT_LABEL_PATH_NOT_PROVIDED"
        else:
            result["event_followup"] = _event_followup(
                scores_dir, pool, labels_dir, PHASES
            )
            result["event_followup_status"] = "COMPUTED_EXPLORATORY"
    else:
        result["event_followup_status"] = "SKIPPED_BY_PREREGISTERED_STOP_RULE"
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--toy-only", action="store_true")
    parser.add_argument("--scores-dir", type=Path)
    parser.add_argument("--pool-csv", type=Path)
    parser.add_argument("--labels-dir", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.toy_only:
        print(json.dumps({"toy_check": toy_check()}, indent=2))
        return
    if args.scores_dir is None or args.pool_csv is None or args.out is None:
        parser.error("--scores-dir, --pool-csv, and --out are required")
    result = run_analysis(args.scores_dir, args.pool_csv, args.labels_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(
        json.dumps(
            {
                "status": result["status"],
                "series": result["inputs"]["series"],
                "source_groups": result["inputs"]["source_groups"],
                "legal_transitions_all_series": result["legal_transitions_all_series"],
                "event_followup_status": result["event_followup_status"],
                "out": str(args.out),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()

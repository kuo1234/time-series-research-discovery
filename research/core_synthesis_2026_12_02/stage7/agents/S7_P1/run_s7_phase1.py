#!/usr/bin/env python3
"""End-to-end Stage 7 Phase 1 runner.

This runner is intentionally gated by an explicit --execute-selection flag.
The Stage 7 B0 endpoint parity check must pass before it can score candidates.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import time
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

import s7_p1 as s7


VISUAL_REFERENCES = (None, *s7.R_CANDIDATES)
VISUAL_CONFIGS = tuple(
    (reference, use_t7)
    for reference in VISUAL_REFERENCES
    for use_t7 in (False, True)
)
SENSITIVITY_SPEC = {
    "R1a_gap": (480, 960),
    "R1b_block_width": (480, 960, 1920),
    "R2_exclusion_fraction": (0.05, 0.20),
    "T7_pool_k": (1, 5),
    "H_fusion_weight": (0.3, 0.7),
}


def _sid_key(series_id: str) -> str:
    return hashlib.sha256(str(series_id).encode("utf-8")).hexdigest()[:24]


def _score_digest(score: np.ndarray) -> str:
    values = np.ascontiguousarray(np.asarray(score, dtype=np.float32))
    return hashlib.sha256(values.view(np.uint8)).hexdigest()


def _score_tag(reference: str | None, use_t7: bool) -> str:
    return f"{reference or 'B0'}__T7{int(bool(use_t7))}"


def _score_path(cache_dir: Path, sid: str, tag: str) -> Path:
    return cache_dir / _sid_key(sid) / f"{tag}.npy"


def _save_score(cache_dir: Path, sid: str, tag: str, score: np.ndarray) -> Path:
    path = _score_path(cache_dir, sid, tag)
    path.parent.mkdir(parents=True, exist_ok=True)
    values = np.asarray(score, dtype=np.float32)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npy")
    mapped = np.lib.format.open_memmap(
        tmp, mode="w+", dtype=np.float32, shape=values.shape
    )
    mapped[:] = values
    mapped.flush()
    del mapped
    os.replace(tmp, path)
    return path


def _load_score(cache_dir: Path, sid: str, tag: str) -> np.ndarray:
    path = _score_path(cache_dir, sid, tag)
    if not path.is_file():
        raise FileNotFoundError(f"{sid}: missing preflight score {tag}")
    return np.load(path, mmap_mode="r", allow_pickle=False)


def _load_expert(path: Path) -> np.ndarray:
    return np.load(path, mmap_mode="r", allow_pickle=False)


def _metric_arm_name(reference: str | None, use_t7: bool) -> str:
    return f"visual:{_score_tag(reference, use_t7)}"


def _load_period_acf(lab_path: Path, cache_dir: Path):
    """Import the preregistered period estimator without using its token cache."""
    os.environ["S4LAB_CACHE"] = str(cache_dir / "lab_import_cache")
    spec = importlib.util.spec_from_file_location("s7_readonly_lab", lab_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import lab source at {lab_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.period_acf


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _check_parity(path: Path, records: list[dict], token_cache: Path, expected_inputs: dict) -> dict:
    result = json.loads(path.read_text())
    if result.get("status") != "passed":
        raise RuntimeError("S7 B0 endpoint parity has not passed")
    expected_ids = {str(row["id"]) for row in records}
    if int(result.get("n_compared_ids", -1)) != len(expected_ids):
        raise RuntimeError(
            "S7 B0 parity cohort size mismatch: "
            f"expected {len(expected_ids)}, got {result.get('n_compared_ids')}"
        )
    if int(result.get("n_over_tolerance", -1)) != 0:
        raise RuntimeError("S7 B0 parity contains over-tolerance IDs")
    if int(result.get("n_pending_ids", -1)) != 0:
        raise RuntimeError("S7 B0 parity has pending IDs")
    if float(result.get("tolerance", float("inf"))) > 1e-6:
        raise RuntimeError("S7 B0 parity tolerance exceeds 1e-6")
    max_diff = float(result.get("max_absolute_difference", float("inf")))
    if not np.isfinite(max_diff) or max_diff > 1e-6:
        raise RuntimeError("S7 B0 parity max difference exceeds 1e-6")
    rows = result.get("per_series_B0_only")
    if not isinstance(rows, list):
        raise RuntimeError("S7 B0 parity lacks per-series results")
    by_id = {str(row.get("id")): row for row in rows}
    if len(by_id) != len(rows) or set(by_id) != expected_ids:
        raise RuntimeError("S7 B0 parity per-series IDs do not match the cohort")
    if result.get("input_sha256") != expected_inputs:
        raise RuntimeError("S7 B0 parity input SHA-256 fingerprint is stale")
    for sid, row in by_id.items():
        if row.get("status") != "ok":
            raise RuntimeError(f"{sid}: parity row is not marked successful")
        both_undefined = bool(row.get("both_undefined"))
        if not both_undefined:
            try:
                row_diff = float(row["absolute_difference"])
            except (KeyError, TypeError, ValueError) as exc:
                raise RuntimeError(f"{sid}: invalid per-series parity difference") from exc
            if not np.isfinite(row_diff) or row_diff > 1e-6:
                raise RuntimeError(f"{sid}: per-series parity exceeds 1e-6")
        meta_path = s7.stage7_token_path(token_cache, sid).with_name("meta.json")
        if not meta_path.is_file():
            raise FileNotFoundError(f"{sid}: missing current Stage 7 token metadata")
        meta = json.loads(meta_path.read_text())
        if (
            row.get("token_sha256") != meta.get("token_sha256")
            or row.get("image_sha256") != meta.get("image_sha256")
        ):
            raise RuntimeError(f"{sid}: parity row is stale relative to token cache")
        status = str(row.get("metric_status", ""))
        if both_undefined:
            if status != "undefined_no_positive_events":
                raise RuntimeError(
                    f"{sid}: undefined parity row is not an official zero-event status"
                )
        elif status != "ok":
            raise RuntimeError(f"{sid}: non-ok official metric status in parity")
    return result


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def _existing_eva_baselines(
    official_table: Path, eva_ids: set[str],
) -> dict[str, dict[str, dict[str, float]]]:
    """Reuse S4_BENCH's official per-series rows for the §5 legacy baselines."""
    frame = pd.read_csv(official_table, dtype={"id": str})
    if not {"id", "method", "VUS-PR"}.issubset(frame.columns):
        raise ValueError("S4 per-series table lacks id/method/VUS-PR")
    aliases = {
        "B0_PCW_x30": ("PCW_x30", "B0_PCW_x30"),
        "RAW_x30": ("RAW_x30", "AP_x30_ovl_PONLY"),
        "PCW_k3": ("PCW_k3", "AP_k3_ovl_PCW_PONLY"),
        "MatrixProfile": ("MatrixProfile",),
        "Sub_PCA": ("Sub_PCA",),
        "discord_multiscale": ("discord_multiscale",),
        "NUM_knn1_m4": ("NUM_knn1_m4",),
    }
    output: dict[str, dict[str, dict[str, float]]] = {}
    for method, names in aliases.items():
        selected = frame[
            frame["method"].astype(str).isin(names)
            & frame["id"].astype(str).isin(eva_ids)
        ]
        by_id = {
            str(row["id"]): {"VUS-PR": float(row["VUS-PR"])}
            for _, row in selected.iterrows()
        }
        if by_id:
            output[method] = by_id
    return output


def _full_eva_reference(
    manifest: Path, groups: Path,
) -> tuple[set[str], dict[str, str]]:
    """Return all official Eva-350 IDs and their source groups, including exclusions."""
    dev = pd.read_csv(manifest, dtype={"id": str})
    eva = dev[
        dev["dataset"].eq("TSB-AD-U") & dev["eva_member"].astype(bool)
    ].copy()
    eva["source_file"] = eva["source_file"].map(
        lambda value: Path(str(value)).name
    )
    group_frame = pd.read_csv(
        groups, usecols=["series_id", "dataset", "group_id"]
    )
    group_frame["series_id"] = group_frame["series_id"].map(
        lambda value: Path(str(value)).name
    )
    lookup = {
        (str(row.dataset), str(row.series_id)): str(row.group_id)
        for row in group_frame.itertuples(index=False)
    }
    group_by_id = {
        str(row.id): lookup.get((str(row.dataset), str(row.source_file)), "")
        for row in eva.itertuples(index=False)
    }
    if (
        len(eva) != 350
        or len(group_by_id) != 350
        or any(not group for group in group_by_id.values())
    ):
        raise ValueError("expected 350 Eva IDs with complete source-group mappings")
    return set(group_by_id), group_by_id


def run(args) -> dict:
    raise PermissionError(
        "S7-A3 locks candidate metrics, selection, and evaluation until R10; "
        "only check_s7_b0_parity.py may compute official metrics"
    )

    import torch
    from encode_s7_tokens import (
        assert_runtime_gate,
        default_s4_artifact_manifest_path,
        parity_input_sha256,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("Stage 7 candidate scoring requires CUDA")
    runtime_gate = assert_runtime_gate()
    torch.cuda.set_per_process_memory_fraction(0.08)
    torch.backends.cuda.matmul.allow_tf32 = False
    sys.path.insert(0, str(args.metrics_dir))
    import s4_metrics

    records, lineage_excluded = s7.build_cohort_metadata(
        args.manifest, args.groups, args.lineage
    )
    parity_inputs = parity_input_sha256(
        manifest=args.manifest,
        s4_artifact_manifest=args.s4_artifact_manifest,
        groups=args.groups,
        lineage=args.lineage,
        official_table=args.official_per_series,
        harness_dir=args.harness_dir,
        metrics_dir=args.metrics_dir,
    )
    _check_parity(
        args.parity_json, records, args.token_cache, parity_inputs
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.score_cache.mkdir(parents=True, exist_ok=True)
    args.scratch_dir.mkdir(parents=True, exist_ok=True)
    metric_manifest_frame = pd.read_csv(args.manifest, dtype={"id": str}).set_index("id")
    manifest_by_id = {
        sid: metric_manifest_frame.loc[sid].to_dict()
        for sid in metric_manifest_frame.index.astype(str)
    }
    official_metric = s7.official_metric_fn(
        args.data_dir, manifest_by_id, harness_dir=args.metrics_dir,
        metric_scope="selection",
        method_name="S7_phase1",
    )
    period_acf_fn = _load_period_acf(args.lab_path, args.output_dir)
    hydra_available = bool(args.hydra_repo)
    if hydra_available and not args.hydra_repo.is_dir():
        raise FileNotFoundError(f"HYDRA source directory not found: {args.hydra_repo}")

    metric_results: dict[tuple[str, str], dict] = {}
    metric_maps: dict[str, dict[str, dict]] = defaultdict(dict)
    expert_paths: dict[tuple[str, str], Path] = {}
    expert_gate: dict[tuple[str, str], dict] = {}
    raw_window_scores: dict[str, np.ndarray] = {}
    score_status: dict[str, list[dict]] = defaultdict(list)

    def evaluate_metric(sid: str, score: np.ndarray, *, arm: str) -> dict:
        key = (str(sid), _score_digest(score))
        if key not in metric_results:
            try:
                metric_results[key] = official_metric(
                    str(sid), score, arm=arm
                )
            except Exception as exc:
                metric_results[key] = {
                    "metric_status": "official_exception",
                    "official_error": repr(exc),
                    "VUS-PR": float("nan"),
                }
        return metric_results[key]

    def record_metric(arm: str, sid: str, score: np.ndarray) -> dict:
        if arm != "visual:B0__T70":
            raise PermissionError(
                f"official metrics are locked to B0 parity, not {arm!r}"
            )
        result = evaluate_metric(sid, score, arm="B0")
        metric_maps[arm][sid] = result
        return result

    def record_failure(arm: str, sid: str, exc: Exception) -> None:
        metric_maps[arm][sid] = {
            "metric_status": "score_error",
            "official_error": f"{type(exc).__name__}: {exc}",
            "VUS-PR": float("nan"),
        }
        score_status[sid].append({"arm": arm, "error": repr(exc)})

    expert_names = ["H1"] + (["H2"] if hydra_available else [])
    for row in records:
        sid = str(row["id"])
        try:
            tokens, starts, token_meta = s7.load_stage7_token(
                args.token_cache, sid
            )
            if (
                token_meta.get("s4_bench_image_sha256")
                and token_meta["image_sha256"]
                != token_meta["s4_bench_image_sha256"]
            ):
                raise ValueError("S4_BENCH image SHA-256 mismatch")
            source = s4_metrics.load_record(args.data_dir, sid)
            if token_meta.get("raw_series_sha256") != str(source["sha256"].item()):
                raise ValueError("raw series SHA-256 differs from token metadata")
            x = np.asarray(source["x"], dtype=np.float64)
            ref_ids = s7.reference_ids(len(starts))
            per_id_scratch = args.scratch_dir / _sid_key(sid)
            per_id_scratch.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(
                prefix="features-", dir=per_id_scratch
            ) as feature_dir:
                scales = s7.prepare_t7_scales(
                    tokens,
                    scratch_dir=Path(feature_dir) / "pcw",
                    harness_dir=args.harness_dir,
                    device="cuda",
                )
                raw_grid = s7.score_patch_grid(
                    s7.normalize_features(tokens),
                    starts,
                    ref_ids,
                    scheme="B0",
                    device="cuda",
                )
                raw_window_scores[sid] = raw_grid.mean(axis=1)
                reference_schemes = tuple(
                    reference or "B0" for reference in VISUAL_REFERENCES
                )
                points_by_scale: dict[int, dict[str, np.ndarray]] = {}
                for scale_key in (1, 3):
                    try:
                        grids_by_scheme = s7.score_patch_grid_variants(
                            scales[scale_key],
                            starts,
                            ref_ids,
                            schemes=reference_schemes,
                            raw_x30_window_scores=raw_window_scores[sid],
                            query_batch=4,
                            ref_batch=32,
                            device="cuda",
                        )
                        points_by_scale[scale_key] = {
                            scheme: s7.patch_grids_to_official_points(
                                grids_by_scheme[scheme],
                                starts,
                                len(x),
                                args.harness_dir,
                                device="cuda",
                            )
                            for scheme in reference_schemes
                        }
                    except Exception as exc:
                        for reference in VISUAL_REFERENCES:
                            for use_t7 in (
                                (False, True) if scale_key == 1 else (True,)
                            ):
                                record_failure(
                                    _metric_arm_name(reference, use_t7),
                                    sid,
                                    exc,
                                )

                for reference in VISUAL_REFERENCES:
                    scheme = reference or "B0"
                    for use_t7 in (False, True):
                        tag = _score_tag(reference, use_t7)
                        arm = _metric_arm_name(reference, use_t7)
                        if 1 not in points_by_scale:
                            if sid not in metric_maps[arm]:
                                record_failure(
                                    arm, sid, RuntimeError("PCW k=1 variant unavailable")
                                )
                            continue
                        if use_t7 and 3 not in points_by_scale:
                            if sid not in metric_maps[arm]:
                                record_failure(
                                    arm, sid, RuntimeError("PCW k=3 variant unavailable")
                                )
                            continue
                        points = (
                            s7.harmonic_mean_scores(
                                points_by_scale[1][scheme],
                                points_by_scale[3][scheme],
                            )
                            if use_t7
                            else points_by_scale[1][scheme]
                        )
                        _save_score(args.score_cache, sid, tag, points)
                        record_metric(arm, sid, points)

                visual_scores = {
                    (reference, use_t7): _load_score(
                        args.score_cache, sid, _score_tag(reference, use_t7)
                    )
                    for reference, use_t7 in VISUAL_CONFIGS
                    if _score_path(
                        args.score_cache, sid, _score_tag(reference, use_t7)
                    ).is_file()
                }

                for expert_name in expert_names:
                    expert_arm = f"expert:{expert_name}"
                    try:
                        if expert_name == "H1":
                            expert, info = s7.h1_matrix_profile_score(
                                x, period_acf_fn
                            )
                        else:
                            expert, info = s7.official_hydra_score(
                                x, args.hydra_repo
                            )
                        expert_gate[(sid, expert_name)] = info
                        if expert is None:
                            expert_paths[(sid, expert_name)] = None
                            if expert_name == "H1":
                                baseline_result = metric_maps[
                                    _metric_arm_name(None, False)
                                ][sid]
                                metric_maps[expert_arm][sid] = {
                                    "VUS-PR": baseline_result["VUS-PR"],
                                    "AUC-PR": baseline_result.get("AUC-PR", np.nan),
                                    "metric_status": "ok",
                                    "gate_closed": True,
                                }
                            continue
                        expert_path = _score_path(
                            args.score_cache, sid, f"expert_{expert_name}"
                        )
                        _save_score(
                            args.score_cache, sid, f"expert_{expert_name}", expert
                        )
                        expert_paths[(sid, expert_name)] = expert_path
                        record_metric(expert_arm, sid, expert)
                    except Exception as exc:
                        expert_paths[(sid, expert_name)] = None
                        record_failure(expert_arm, sid, exc)

                for reference, use_t7 in VISUAL_CONFIGS:
                    visual = visual_scores.get((reference, use_t7))
                    if visual is None:
                        continue
                    for expert_name in expert_names:
                        expert_path = expert_paths.get((sid, expert_name))
                        if expert_path is None:
                            if expert_name == "H1" and (sid, expert_name) in expert_gate:
                                # A closed H1 gate is exactly the current score.
                                metric_maps[
                                    f"fused:{_score_tag(reference, use_t7)}:{expert_name}"
                                ][sid] = metric_maps[
                                    _metric_arm_name(reference, use_t7)
                                ][sid]
                            continue
                        try:
                            expert = _load_expert(expert_path)
                            fused = s7.fuse_gated_expert_score(visual, expert)
                            record_metric(
                                f"fused:{_score_tag(reference, use_t7)}:{expert_name}",
                                sid,
                                fused,
                            )
                        except Exception as exc:
                            record_failure(
                                f"fused:{_score_tag(reference, use_t7)}:{expert_name}",
                                sid,
                                exc,
                            )
        except Exception as exc:
            for reference, use_t7 in VISUAL_CONFIGS:
                record_failure(_metric_arm_name(reference, use_t7), sid, exc)
            for expert_name in expert_names:
                record_failure(f"expert:{expert_name}", sid, exc)
            score_status[sid].append({
                "arm": "preflight", "error": traceback.format_exc(),
            })

    retained_records, excluded = s7.fail_closed_common_cohort(
        records, metric_maps
    )
    if not retained_records:
        raise RuntimeError("fail-closed cohort is empty; stop")
    excluded_ids = {row["id"] for row in excluded}
    if len(records) - len(retained_records) != len(excluded_ids):
        raise AssertionError("fail-closed exclusion accounting mismatch")

    def score_fn(sid: str, reference: str | None, use_t7: bool) -> np.ndarray:
        return _load_score(args.score_cache, sid, _score_tag(reference, use_t7))

    def expert_score_fn(sid: str, name: str) -> np.ndarray | None:
        if name == "H2" and not hydra_available:
            return None
        path = expert_paths.get((sid, name))
        return None if path is None else _load_expert(path)

    def metric_fn(sid: str, score: np.ndarray) -> Mapping[str, object]:
        key = (str(sid), _score_digest(score))
        if key not in metric_results:
            raise RuntimeError(
                f"{sid}: requested score was not present in fail-closed preflight"
            )
        return metric_results[key]

    nested = s7.nested_outer_evaluate(
        retained_records,
        score_fn,
        metric_fn,  # type: ignore[arg-type]
        expert_score_fn,
        hydra_available=hydra_available,
    )
    summary = s7.summarize_oof(nested["oof"])
    final_choice = s7.select_final_combination(
        retained_records,
        score_fn,
        metric_fn,  # type: ignore[arg-type]
        expert_score_fn,
        hydra_available=hydra_available,
    )
    final_reference = final_choice["current_ref"]
    final_t7 = bool(final_choice["use_t7"])
    final_h = final_choice["selected"]["H"]
    final_name = json.dumps(final_choice["selected"], sort_keys=True)
    all_eva_ids, groups_by_id = _full_eva_reference(
        args.manifest, args.groups
    )
    rows_by_method = _existing_eva_baselines(
        args.official_per_series, all_eva_ids
    )
    retained_eva_ids = {
        str(row["id"]) for row in retained_records
        if str(row["dataset"]) == "TSB-AD-U"
    }
    if hydra_available:
        rows_by_method["HYDRA"] = {
            sid: metric_results[
                (sid, _score_digest(_load_expert(expert_paths[(sid, "H2")])))
            ]
            for sid in retained_eva_ids
            if expert_paths.get((sid, "H2")) is not None
        }
    final_rows = {}
    for sid in retained_eva_ids:
        final_score = score_fn(sid, final_reference, final_t7)
        if final_h is not None:
            h_score = expert_score_fn(sid, final_h)
            if h_score is not None:
                final_score = s7.fuse_gated_expert_score(final_score, h_score)
        final_rows[sid] = metric_fn(sid, final_score)
    rows_by_method[f"Final_{final_name}"] = final_rows
    eva_table = s7.build_official_eva_table(
        rows_by_method,
        {},
        eva_ids=sorted(all_eva_ids),
        group_by_id=groups_by_id,
        final_combo_name=final_name,
        hydra_available=hydra_available,
    )

    # Descriptive halo and fixed-budget summaries use only held-out OOF scores.
    descriptive_oof_by_id = {}
    fold_choices = {
        int(row["fold"]): row["selected"]
        for row in nested["fold_audit"]
    }
    for oof_row in nested["oof"]:
        sid = str(oof_row["id"])
        choice = fold_choices[int(oof_row["fold"])]
        ref_name = choice["R"]
        use_t7 = choice["T"] == "T7"
        score = score_fn(sid, ref_name, use_t7)
        h_name = choice["H"]
        if h_name is not None:
            h_score = expert_score_fn(sid, h_name)
            if h_score is not None:
                score = s7.fuse_gated_expert_score(score, h_score)
        record = s4_metrics.load_record(args.data_dir, sid)
        label = np.asarray(record["label"], dtype=np.uint8)
        descriptive_oof_by_id[sid] = {
            "halo": s7.halo_distance_profile(score, label),
            "candidate_budget": s7.fixed_candidate_budget_recall(
                score, label
            ),
        }

    output = {
        "scope": "nested estimate on exposed DEV; not a sealed-set claim",
        "hydra_available": hydra_available,
        "n_dev_core_ids": 600,
        "n_lineage_excluded_ids": len(lineage_excluded),
        "n_eligible_before_fail_closed": len(records),
        "n_fail_closed_excluded": len(excluded),
        "fail_closed_exclusion_fraction": (
            len(excluded) / len(records) if records else 0.0
        ),
        "fail_closed_excluded_ids": excluded,
        "failed_score_diagnostics": dict(score_status),
        "primary_oof_summary": summary,
        "final_full_pool_selection": {
            key: value for key, value in final_choice.items()
            if key not in {"train_scores", "train_vus"}
        },
        "outer_component_selection_counts": nested[
            "component_selection_counts"
        ],
        "sensitivity_spec_only": SENSITIVITY_SPEC,
        "bootstrap": {
            "outer_seed": s7.BOOTSTRAP_OUTER_SEED,
            "outer_replicates": s7.BOOTSTRAP_OUTER,
            "inner_seed": s7.BOOTSTRAP_INNER_SEED,
            "inner_replicates": s7.BOOTSTRAP_INNER,
            "final_selection_fold": s7.FINAL_SELECTION_FOLD,
        },
        "runtime_seconds": float(time.perf_counter() - args.started_at),
        "runtime_gate": runtime_gate,
    }
    (args.output_dir / "S7_P1_RUN.json").write_text(
        json.dumps(output, indent=2, sort_keys=True, allow_nan=True) + "\n"
    )
    _write_csv(args.output_dir / "oof.csv", nested["oof"])
    _write_csv(
        args.output_dir / "single_component_oof.csv",
        nested["single_component_oof"],
    )
    _write_csv(args.output_dir / "official_eva_table.csv", eva_table)
    (args.output_dir / "fold_audit.json").write_text(
        json.dumps(nested["fold_audit"], indent=2, sort_keys=True, allow_nan=True)
        + "\n"
    )
    (args.output_dir / "halo_budget_oof.json").write_text(
        json.dumps(descriptive_oof_by_id, indent=2, sort_keys=True, allow_nan=True)
        + "\n"
    )
    return output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--groups", type=Path, required=True)
    parser.add_argument("--lineage", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--token-cache", type=Path, required=True)
    parser.add_argument("--s4-vit-dir", type=Path, required=True)
    parser.add_argument("--s4-artifact-manifest", type=Path)
    parser.add_argument("--official-per-series", type=Path, required=True)
    parser.add_argument("--harness-dir", type=Path, required=True)
    parser.add_argument("--metrics-dir", type=Path, required=True)
    parser.add_argument("--lab-path", type=Path, required=True)
    parser.add_argument("--hydra-repo", type=Path)
    parser.add_argument("--parity-json", type=Path, required=True)
    parser.add_argument("--score-cache", type=Path, required=True)
    parser.add_argument("--scratch-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--execute-selection",
        action="store_true",
        help="explicit authorization to run candidate preflight/selection/evaluation",
    )
    args = parser.parse_args()
    if not args.execute_selection:
        parser.error(
            "runner is inert unless --execute-selection is explicitly supplied"
        )
    for name in (
        "manifest", "groups", "lineage", "data_dir", "s4_vit_dir",
        "official_per_series", "harness_dir", "lab_path", "parity_json",
        "metrics_dir",
    ):
        setattr(args, name, getattr(args, name).expanduser().resolve(strict=True))
    if args.s4_artifact_manifest is None:
        args.s4_artifact_manifest = default_s4_artifact_manifest_path(
            args.s4_vit_dir
        )
    args.s4_artifact_manifest = args.s4_artifact_manifest.expanduser().resolve(
        strict=True
    )
    for name in (
        "token_cache", "score_cache", "scratch_dir", "output_dir",
    ):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    if args.hydra_repo is not None:
        args.hydra_repo = args.hydra_repo.expanduser().resolve(strict=True)
    args.started_at = time.perf_counter()
    output = run(args)
    print(json.dumps({
        key: value for key, value in output.items()
        if key not in {"fail_closed_excluded_ids", "failed_score_diagnostics"}
    }, sort_keys=True, allow_nan=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

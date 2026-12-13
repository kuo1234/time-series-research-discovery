#!/usr/bin/env python3
"""A1-2 label-free checks and final external score freezing.

This program only consumes registered numeric signals, token caches, grids,
zero-shot scores, frozen development OOF outputs, and the final EGR checkpoint.
It contains no external annotation or label access.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import s5_p4 as p4
import s5_p4_a1_dev as dev
import s5_p4_a1_fixed as fixed

ROOT = Path.home() / "core2612/S5_P4"
A1_ROOT = ROOT / "A1"
A1_RESULTS = A1_ROOT / "results"
A1_POINTS = A1_ROOT / "points"
A1_CHECKPOINTS = A1_ROOT / "checkpoints"
INCART_MANIFEST = ROOT / "external/INCART/label_free_manifest.csv"
MCM_MANIFEST = ROOT / "external/MCM/label_free_manifest.csv"
TOKEN_CACHE = ROOT / "external/token_cache"
LEDGER = Path.home() / "core2612/S4_LEDGER/stage4_ledger.jsonl"
METHODS = ("R4", "EGR-v2", "PCW_x30", "PCW_k3", "RAW_k3", "RAW_x30", "FIXED", "FUSE")
FINAL_EGR = A1_CHECKPOINTS / "EGRv2_all523_seed20261208.pt"
FINAL_EGR_SUMMARY = A1_RESULTS / "EGRv2_all523_training.json"
FINAL_ROUTER = A1_CHECKPOINTS / "R4_final_router.json"
FIXED_MANIFEST = A1_RESULTS / "fixed_scores_manifest.csv"
FIXED_SUMMARY = A1_RESULTS / "fixed_scores_summary.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def atomic_npy(path: Path, value: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npy")
    np.save(tmp, np.asarray(value, dtype=np.float32), allow_pickle=False)
    os.replace(tmp, path)


def require_gpu_and_inputs() -> None:
    if os.environ.get("S4LAB_DEVICE") != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("A1 final external score freezing requires the shared CUDA slot")
    torch.cuda.set_per_process_memory_fraction(0.08)
    if not FINAL_EGR.is_file() or not FINAL_EGR_SUMMARY.is_file():
        raise RuntimeError("Final all-523 EGR-v2 fit must precede external scoring")
    summary = json.loads(FINAL_EGR_SUMMARY.read_text())
    if (
        summary.get("status") != "PASS_FINAL_EGRV2_FIT"
        or sha256_file(FINAL_EGR) != summary.get("checkpoint_sha256")
    ):
        raise RuntimeError("Final EGR-v2 checkpoint/summary integrity check failed")
    dev_summary = A1_RESULTS / "a1_dev_summary.json"
    diagnostics = A1_RESULTS / "label_free_expert_diagnostics.json"
    if not dev_summary.is_file() or not diagnostics.is_file():
        raise RuntimeError("A1 DEV analyses and label-free expert diagnostics must complete first")
    if json.loads(dev_summary.read_text()).get("status") != "PASS_A1_1_DESCRIPTIVE_DEV":
        raise RuntimeError("A1 DEV analyses are not complete")
    if json.loads(diagnostics.read_text()).get("status") != "PASS_LABEL_FREE_EXPERT_DIAGNOSTICS":
        raise RuntimeError("A1-2 label-free diagnostics are not complete")
    if not INCART_MANIFEST.is_file() or not MCM_MANIFEST.is_file():
        raise RuntimeError("External label-free manifests are unavailable")
    if not FIXED_MANIFEST.is_file() or not FIXED_SUMMARY.is_file():
        raise RuntimeError("Label-free Stage-4 FIXED manifest/summary is unavailable")
    fixed_summary = json.loads(FIXED_SUMMARY.read_text())
    if (
        fixed_summary.get("status") != "PASS_LABEL_FREE_FIXED"
        or fixed_summary.get("n_records") != 130
        or fixed_summary.get("all_finite") is not True
        or fixed_summary.get("manifest_sha256") != sha256_file(FIXED_MANIFEST)
        or fixed_summary.get("external_labels_read") is not False
        or fixed_summary.get("external_metrics_computed") is not False
    ):
        raise RuntimeError("Stage-4 FIXED score summary/manifest integrity check failed")
    if fixed_summary.get("resumed_after_interrupted_attempt"):
        fixed.validate_failed_attempt_correction(fixed_summary)
    elif fixed.validate_failed_attempt_correction() is not None:
        raise RuntimeError("Unexpected prior-attempt correction exists for an uninterrupted FIXED run")


def fit_final_router() -> dict:
    if FINAL_ROUTER.exists():
        raise RuntimeError("Final R4 router already exists; refusing a second fit")
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    feature_path = p4.RESULTS / "R4_OOF_FEATURES.csv"
    features = pd.read_csv(feature_path)
    names = list(p4.p3.FEATURE_NAMES)
    if (
        len(features) != 523
        or features.series.astype(str).nunique() != 523
        or features.group.astype(str).nunique() != 391
        or not features.router_target_EGR_better.isin([0, 1]).all()
    ):
        raise RuntimeError("Final R4 must use the complete frozen merged OOF feature table")
    matrix = features[names].to_numpy(dtype=np.float64)
    target = features.router_target_EGR_better.to_numpy(dtype=np.int64)
    groups = features.group.astype(str).to_numpy()
    if matrix.shape != (523, 21) or not np.isfinite(matrix).all() or len(np.unique(target)) != 2:
        raise RuntimeError("Final R4 development OOF features/targets are invalid")
    group_counts = pd.Series(groups).value_counts().to_dict()
    weights = np.asarray([1.0 / group_counts[group] for group in groups], dtype=np.float64)
    scaler = StandardScaler().fit(matrix)
    classifier = LogisticRegression(C=1.0, penalty="l2", class_weight="balanced")
    classifier.fit(scaler.transform(matrix), target, sample_weight=weights)
    state = {
        "status": "PASS_FINAL_R4_FIT",
        "scope": "final R4 fitted once on the complete frozen merged-OOF router feature table",
        "feature_names": names,
        "feature_count": 21,
        "fit_series": int(len(features)),
        "fit_groups": int(features.group.nunique()),
        "target_counts": {
            "PCW_k3_selected": int((target == 0).sum()),
            "EGRv2_selected": int((target == 1).sum()),
        },
        "standardizer_mean": scaler.mean_.tolist(),
        "standardizer_scale": scaler.scale_.tolist(),
        "coefficient": classifier.coef_[0].tolist(),
        "intercept": float(classifier.intercept_[0]),
        "classes": classifier.classes_.astype(int).tolist(),
        "C": 1.0,
        "penalty": "l2",
        "class_weight": "balanced",
        "sample_weight": "1 / number of merged OOF series in global source group",
        "threshold": 0.5,
        "fit_feature_table_path": str(feature_path),
        "fit_feature_table_sha256": sha256_file(feature_path),
        "p4_code_sha256": sha256_file(Path(p4.__file__)),
        "a1_dev_code_sha256": sha256_file(Path(dev.__file__)),
        "external_labels_read": False,
        "external_metrics_computed": False,
    }
    write_json(FINAL_ROUTER, state)
    state["router_path"] = str(FINAL_ROUTER)
    state["router_sha256"] = sha256_file(FINAL_ROUTER)
    write_json(A1_RESULTS / "R4_final_router_summary.json", state)
    return state


def load_router():
    state = json.loads(FINAL_ROUTER.read_text())
    if state.get("status") != "PASS_FINAL_R4_FIT" or len(state.get("feature_names", [])) != 21:
        raise RuntimeError("Final R4 router contract is invalid")
    return state


def predict_router(state: dict, features: np.ndarray) -> tuple[str, float]:
    from scipy.special import expit

    x = np.asarray(features, dtype=np.float64)
    if x.shape != (21,) or not np.isfinite(x).all():
        raise RuntimeError("External R4 feature vector must be finite [21]")
    mean = np.asarray(state["standardizer_mean"], dtype=np.float64)
    scale = np.asarray(state["standardizer_scale"], dtype=np.float64)
    coefficient = np.asarray(state["coefficient"], dtype=np.float64)
    if mean.shape != (21,) or scale.shape != (21,) or coefficient.shape != (21,):
        raise RuntimeError("Final R4 coefficients have invalid geometry")
    probability = float(expit(np.dot((x - mean) / scale, coefficient) + float(state["intercept"])))
    return ("EGR-v2" if probability >= 0.5 else "PCW_k3"), probability


def load_external_maps() -> tuple[dict[str, dict], dict[str, dict], dict[tuple[str, str], dict]]:
    incart = pd.read_csv(INCART_MANIFEST)
    mcm = pd.read_csv(MCM_MANIFEST)
    incart_fixed = incart.set_index(incart.record_id.astype(str), drop=False)
    mcm_fixed = mcm[mcm.status.astype(str).eq("prepared")].copy()
    mcm_fixed["series_id"] = mcm_fixed.series_id.astype(str)
    fixed_manifest = pd.read_csv(FIXED_MANIFEST)
    if (
        len(incart) != 75
        or incart.record_id.astype(str).nunique() != 75
        or len(mcm) != 60
        or len(mcm_fixed) != 55
        or len(fixed_manifest) != 130
    ):
        raise RuntimeError("A1 external score scope must be INCART 75 + MCM 55")
    fixed_map = {}
    for row in fixed_manifest.to_dict("records"):
        key = (str(row["dataset"]), str(row["record_id"]))
        if key in fixed_map:
            raise RuntimeError("Duplicate Stage-4 FIXED score manifest key")
        fixed_map[key] = row
    if len(fixed_map) != 130:
        raise RuntimeError("Stage-4 FIXED manifest is not an exact 130-record inventory")
    return (
        {str(row["record_id"]): row for row in incart.to_dict("records")},
        {str(row["series_id"]): row for row in mcm_fixed.to_dict("records")},
        fixed_map,
    )


def get_token_cache_path(images: np.ndarray, layers=(12,)) -> Path:
    cache_key = p4.lab._sha(images)[:24] + "_" + "-".join(map(str, layers))
    return TOKEN_CACHE / f"tok_{cache_key}.npz"


def feature_tensors(
    row: dict,
    manifest: dict,
    dataset: str,
    mcm_parser,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    raw, input_path = fixed.load_signal(row, mcm_parser)
    normalized = p4.lab.own(raw)
    images, starts = p4.lab.render(normalized, W=p4.W, S=p4.STRIDE, px=240)
    if len(starts) != int(manifest["n_windows"]):
        raise RuntimeError(f"{row['record_id']}: cached external window count mismatch")
    token_path = get_token_cache_path(images)
    if not token_path.is_file():
        raise RuntimeError(f"{row['record_id']}: cache-only external token path is missing")
    if sha256_file(token_path) != str(manifest["token_cache_sha256"]):
        raise RuntimeError(f"{row['record_id']}: external token cache SHA-256 mismatch")
    p4.lab.CACHE = TOKEN_CACHE
    tokens = p4.lab.tokens(
        images, layers=(12,), tag="S5_P4_A1_FINAL_EXTERNAL_CACHE_ONLY"
    )[12]
    if tokens.shape != (len(starts), 225, 896) or not np.isfinite(tokens).all():
        raise RuntimeError(f"{row['record_id']}: invalid cached external layer-12 token tensor")
    means = (
        np.asarray(tokens, dtype=np.float32)
        .reshape(len(starts), 15, 15, 896)
        .mean(axis=1)
        .astype(np.float16)
    )
    grid_path = Path(str(manifest["grid_path"]))
    if not grid_path.is_file() or sha256_file(grid_path) != str(manifest["grid_sha256"]):
        raise RuntimeError(f"{row['record_id']}: external E21 grid SHA-256 mismatch")
    with np.load(grid_path, allow_pickle=False) as grids:
        if dataset == "INCART":
            query_indices = np.arange(len(starts), dtype=np.int64)
            query_starts = starts.astype(np.int64)
        else:
            if "valid_query_indices" not in grids.files or "valid_starts" not in grids.files:
                raise RuntimeError(f"{row['record_id']}: MCM valid-query grid metadata missing")
            query_indices = np.asarray(grids["valid_query_indices"], dtype=np.int64)
            query_starts = np.asarray(grids["valid_starts"], dtype=np.int64)
        if not len(query_indices) or len(query_indices) != len(query_starts):
            raise RuntimeError(f"{row['record_id']}: no valid query windows for external EGR")
        if np.any(query_indices < 0) or np.any(query_indices >= len(starts)):
            raise RuntimeError(f"{row['record_id']}: invalid external valid-query index")
        if not np.array_equal(starts[query_indices], query_starts):
            raise RuntimeError(f"{row['record_id']}: external valid-query starts mismatch")
        grid_arrays = {}
        grid_maxima = []
        novelty_channels = []
        for arm in p4.ARMS:
            if arm not in grids.files:
                raise RuntimeError(f"{row['record_id']}/{arm}: external grid is missing")
            grid = np.asarray(grids[arm])
            if grid.dtype != np.float16 or grid.size != len(query_indices) * 225:
                raise RuntimeError(f"{row['record_id']}/{arm}: invalid external float16 grid shape")
            grid = grid.reshape(len(query_indices), 15, 15)
            grid_arrays[arm] = grid
            maxima = grid.astype(np.float32).max(axis=1)
            grid_maxima.append(maxima)
            novelty_channels.extend((grid.astype(np.float32).mean(axis=1), maxima))
        if dataset == "INCART":
            context = p4.p2.grid_context_stats(grid_maxima)
        else:
            # MCM E22 omits c=0 queries. Context and expert evidence therefore
            # use only the registered valid-query grids; missing point coverage
            # is median-filled during stitching below.
            context = p4.p2.grid_context_stats(grid_maxima)
        from scipy.stats import rankdata

        ranked = []
        for channel in novelty_channels:
            values = np.asarray(channel, dtype=np.float32)
            flat = values.reshape(-1)
            if flat.size <= 1:
                normalized_rank = np.zeros_like(values, dtype=np.float16)
            else:
                ranks = rankdata(flat, method="average")
                normalized_rank = ((ranks - 1.0) / (flat.size - 1.0)).reshape(values.shape).astype(np.float16)
            ranked.append(normalized_rank)
        novelty = np.stack(ranked, axis=-1).astype(np.float16)
        expert_logits = []
        for arm in p4.ARMS:
            baseline_path = Path(str(manifest["zero_shot_score_path"]))
            if not baseline_path.is_file() or sha256_file(baseline_path) != str(
                manifest["zero_shot_score_sha256"]
            ):
                raise RuntimeError(f"{row['record_id']}: external zero-shot score checksum mismatch")
            with np.load(baseline_path, allow_pickle=False) as scores:
                if arm not in scores.files:
                    raise RuntimeError(f"{row['record_id']}/{arm}: zero-shot score is missing")
                score = np.asarray(scores[arm], dtype=np.float32)
            if score.shape != (int(row["length"]),) or not np.isfinite(score).all():
                raise RuntimeError(f"{row['record_id']}/{arm}: malformed external readout")
            expert_logits.append(p4.faithful_expert(score, str(row["record_id"]), arm))
        point_experts = np.stack(expert_logits, axis=-1).astype(np.float32)
        details = {
            "input_path": str(input_path),
            "input_sha256": str(row["source_sha256"]),
            "token_cache_path": str(token_path),
            "token_cache_sha256": sha256_file(token_path),
            "grid_path": str(grid_path),
            "grid_sha256": sha256_file(grid_path),
            "query_indices": query_indices,
            "query_starts": query_starts,
            "context": context,
        }
    return means, novelty, point_experts, starts, query_indices, query_starts, details


def hidden_sequence_mean(model: p4.EGRv2, means: np.ndarray) -> np.ndarray:
    total = torch.zeros(128, dtype=torch.float64, device="cuda")
    count = 0
    model.eval()
    with torch.no_grad():
        for start in range(0, len(means), 256):
            x = torch.from_numpy(np.asarray(means[start : start + 256], dtype=np.float32)).cuda()
            hidden = model.encode_features(x)
            total += hidden.double().sum(dim=(0, 1))
            count += int(hidden.shape[0] * hidden.shape[1])
    return (total / max(count, 1)).float().cpu().numpy()


def score_external_egr(
    model: p4.EGRv2,
    row: dict,
    means: np.ndarray,
    novelty: np.ndarray,
    experts: np.ndarray,
    starts: np.ndarray,
    query_indices: np.ndarray,
    query_starts: np.ndarray,
    context: np.ndarray,
) -> np.ndarray:
    length = int(row["length"])
    if len(experts) != length or means.shape[0] != len(starts):
        raise RuntimeError(f"{row['record_id']}: EGR external input lengths differ")
    sequence_mean = hidden_sequence_mean(model, means)
    total = np.zeros(length, dtype=np.float64)
    counts = np.zeros(length, dtype=np.int32)
    model.eval()
    with torch.no_grad():
        for begin in range(0, len(query_indices), 64):
            end = min(len(query_indices), begin + 64)
            indices = query_indices[begin:end]
            xb = torch.from_numpy(np.asarray(means[indices], dtype=np.float32)).cuda()
            nb = torch.from_numpy(np.asarray(novelty[begin:end], dtype=np.float32)).cuda()
            window_experts = np.stack([
                experts[int(start) : int(start) + p4.W]
                for start in query_starts[begin:end]
            ])
            if window_experts.shape != (end - begin, p4.W, 4):
                raise RuntimeError(f"{row['record_id']}: malformed external point experts")
            eb = torch.from_numpy(window_experts).cuda()
            batch = end - begin
            sb = torch.from_numpy(np.repeat(context[None, :], batch, axis=0)).cuda()
            hb = torch.from_numpy(np.repeat(sequence_mean[None, :], batch, axis=0)).cuda()
            window_scores = torch.sigmoid(model(xb, nb, eb, sb, hb)).float().cpu().numpy()
            for start, score in zip(query_starts[begin:end], window_scores):
                start = int(start)
                stop = min(length, start + p4.W)
                total[start:stop] += score[: stop - start].astype(np.float64)
                counts[start:stop] += 1
    covered = counts > 0
    if not covered.any():
        raise RuntimeError(f"{row['record_id']}: EGR has no covered external points")
    total[covered] /= counts[covered]
    fill = float(np.median(total[covered]))
    total[~covered] = fill
    output = total.astype(np.float32)
    if output.shape != (length,) or not np.isfinite(output).all():
        raise RuntimeError(f"{row['record_id']}: invalid external EGR-v2 score")
    return output


def load_final_model() -> p4.EGRv2:
    checkpoint = torch.load(FINAL_EGR, map_location="cuda", weights_only=False)
    model = p4.EGRv2().cuda()
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    return model


def run() -> dict:
    require_gpu_and_inputs()
    marker = A1_RESULTS / "external_score_freeze_started.json"
    summary_path = A1_RESULTS / "external_score_freeze_summary.json"
    output_dir = A1_ROOT / "frozen_scores"
    if marker.exists() or summary_path.exists() or output_dir.exists():
        raise RuntimeError("A1 external score freeze already started; refusing a second pass")
    A1_RESULTS.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not FINAL_ROUTER.exists():
        router_summary = fit_final_router()
    else:
        raise RuntimeError("Final R4 router unexpectedly exists without a completed freeze")
    router = load_router()
    incart, mcm, fixed_map = load_external_maps()
    rows = fixed.load_external_rows()
    if len(rows) != 130:
        raise RuntimeError("A1 external score inventory must be exactly 130 sequences")
    ledger_before = sha256_file(LEDGER) if LEDGER.is_file() else None
    write_json(marker, {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scope": "75 INCART + 55 MCM prepared; eight preregistered score methods; label-free only",
        "incart_manifest_sha256": sha256_file(INCART_MANIFEST),
        "mcm_manifest_sha256": sha256_file(MCM_MANIFEST),
        "fixed_manifest_sha256": sha256_file(FIXED_MANIFEST),
        "final_egr_checkpoint_sha256": sha256_file(FINAL_EGR),
        "final_router_sha256": sha256_file(FINAL_ROUTER),
        "labels_read": False,
        "external_metrics_computed": False,
        "encoder_forwards_authorized": False,
    })
    mcm_parser = fixed.load_mcm_parser()
    p4.lab.CACHE = TOKEN_CACHE
    model = load_final_model()
    score_rows, choice_rows = [], []
    for i, row in enumerate(rows, 1):
        dataset, record_id = str(row["dataset"]), str(row["record_id"])
        manifest = incart[record_id] if dataset == "INCART" else mcm[record_id]
        fixed_meta = fixed_map[(dataset, record_id)]
        score_path = Path(str(fixed_meta["score_path"]))
        if (
            not score_path.is_file()
            or sha256_file(score_path) != str(fixed_meta["score_sha256"])
        ):
            raise RuntimeError(f"{record_id}: frozen Stage-4 FIXED score checksum mismatch")
        fixed_score = np.asarray(np.load(score_path, mmap_mode="r"), dtype=np.float32)
        if fixed_score.shape != (int(row["length"]),) or not np.isfinite(fixed_score).all():
            raise RuntimeError(f"{record_id}: malformed Stage-4 FIXED score")
        means, novelty, experts, starts, q_idx, q_starts, detail = feature_tensors(
            row, manifest, dataset, mcm_parser
        )
        if novelty.shape != (len(q_idx), p4.N_COLS, 8):
            raise RuntimeError(f"{record_id}: external EGR novelty tensor shape mismatch")
        egr = score_external_egr(
            model, row, means, novelty, experts, starts, q_idx, q_starts, detail["context"]
        )
        baseline_path = Path(str(manifest["zero_shot_score_path"]))
        with np.load(baseline_path, allow_pickle=False) as baseline_npz:
            baseline = {
                arm: np.asarray(baseline_npz[arm], dtype=np.float32)
                for arm in p4.ARMS
            }
        pcwk3 = baseline["PCW_k3"]
        fuse_score = p4.p3.fixed_rank_fusion(egr, pcwk3).astype(np.float32)
        feature_vector = p4.p3.router_features(
            int(row["length"]), int(manifest["n_windows"]), detail["context"], egr, pcwk3
        )
        choice, probability = predict_router(router, feature_vector)
        routed = egr if choice == "EGR-v2" else pcwk3
        scores = {
            "R4": np.asarray(routed, dtype=np.float32),
            "EGR-v2": egr,
            "PCW_x30": baseline["PCW_x30"],
            "PCW_k3": pcwk3,
            "RAW_k3": baseline["RAW_k3"],
            "RAW_x30": baseline["RAW_x30"],
            "FIXED": fixed_score,
            "FUSE": fuse_score,
        }
        if set(scores) != set(METHODS):
            raise RuntimeError(f"{record_id}: method set is not the registered eight-method universe")
        cohort = str(row.get("cohort", ""))
        patient_id = str(row.get("patient_id", ""))
        domain = str(row.get("domain", ""))
        for method in METHODS:
            score = np.asarray(scores[method], dtype=np.float32)
            if score.shape != (int(row["length"]),) or not np.isfinite(score).all():
                raise RuntimeError(f"{record_id}/{method}: malformed external score")
            path = output_dir / dataset / fixed.safe_stem(record_id) / f"{method}.npy"
            if path.exists():
                raise RuntimeError(f"{record_id}/{method}: refusing to overwrite frozen score")
            atomic_npy(path, score)
            score_rows.append({
                "dataset": dataset,
                "record_id": record_id,
                "method": method,
                "path": str(path),
                "sha256": sha256_file(path),
                "length": int(len(score)),
                "finite": bool(np.isfinite(score).all()),
                "patient_id": patient_id if dataset == "INCART" else "",
                "cohort": cohort if dataset == "INCART" else "",
                "domain": domain if dataset == "MCM" else "",
                "r4_choice": choice,
                "r4_probability_egrv2": float(probability),
            })
        choice_rows.append({
            "dataset": dataset,
            "record_id": record_id,
            "patient_id": patient_id if dataset == "INCART" else "",
            "cohort": cohort if dataset == "INCART" else "",
            "domain": domain if dataset == "MCM" else "",
            "length": int(row["length"]),
            "n_candidate_windows": int(manifest["n_windows"]),
            "n_valid_query_windows": int(len(q_idx)),
            "r4_choice": choice,
            "r4_probability_egrv2": float(probability),
            "fuse_definition": "average of within-sequence percentile ranks of EGR-v2 and PCW_k3",
            **{
                f"{name}_sha256": detail[f"{name}_sha256"]
                for name in ("input", "token_cache", "grid")
            },
        })
        if i % 10 == 0 or i == len(rows):
            print(f"A1 final external score freeze {i}/{len(rows)}", flush=True)
        del means, novelty, experts, egr, baseline, scores
        gc.collect()
        torch.cuda.empty_cache()
    if LEDGER.is_file() and sha256_file(LEDGER) != ledger_before:
        raise RuntimeError("Cache-only final EGR scoring unexpectedly changed the shared encoder ledger")
    manifest_path = A1_RESULTS / "external_frozen_score_manifest.csv"
    choice_path = A1_RESULTS / "external_r4_choices.csv"
    pd.DataFrame(score_rows).to_csv(manifest_path, index=False)
    pd.DataFrame(choice_rows).to_csv(choice_path, index=False)
    expected_n = 130 * len(METHODS)
    frame = pd.DataFrame(score_rows)
    keys = ["dataset", "record_id", "method"]
    expected_keys = {
        (dataset, record_id, method)
        for dataset, inventory in (("INCART", incart), ("MCM", mcm))
        for record_id in inventory
        for method in METHODS
    }
    observed_keys = set(
        zip(frame.dataset.astype(str), frame.record_id.astype(str), frame.method.astype(str))
    )
    if (
        len(frame) != expected_n
        or frame.duplicated(keys).any()
        or observed_keys != expected_keys
        or len(choice_rows) != 130
    ):
        raise RuntimeError("Final score manifest is not the exact 130×8 universe")
    summary = {
        "status": "PASS_LABEL_FREE_EXTERNAL_SCORE_FREEZE",
        "scope": "INCART all 75 records and MCM all 55 prepared sequences",
        "methods": list(METHODS),
        "n_incart": 75,
        "n_mcm": 55,
        "n_records": 130,
        "n_score_files": int(len(frame)),
        "all_finite": bool(frame.finite.all()),
        "final_egr_checkpoint_path": str(FINAL_EGR),
        "final_egr_checkpoint_sha256": sha256_file(FINAL_EGR),
        "final_egr_training_summary_sha256": sha256_file(FINAL_EGR_SUMMARY),
        "final_router_path": str(FINAL_ROUTER),
        "final_router_sha256": sha256_file(FINAL_ROUTER),
        "final_router_training_summary": router_summary,
        "score_manifest_path": str(manifest_path),
        "score_manifest_sha256": sha256_file(manifest_path),
        "r4_choices_path": str(choice_path),
        "r4_choices_sha256": sha256_file(choice_path),
        "fixed_scores_manifest_sha256": sha256_file(FIXED_MANIFEST),
        "fixed_scores_summary_sha256": sha256_file(FIXED_SUMMARY),
        "score_file_sha256": {
            f"{row['dataset']}/{row['record_id']}/{row['method']}": row["sha256"]
            for row in score_rows
        },
        "labels_read": False,
        "external_metrics_computed": False,
        "new_encoder_forwards": 0,
        "encoder_ledger_sha256_unchanged": True,
        "code_sha256": sha256_file(Path(__file__)),
    }
    write_json(summary_path, summary)
    print(json.dumps({
        "status": summary["status"],
        "n_records": summary["n_records"],
        "n_score_files": summary["n_score_files"],
        "methods": summary["methods"],
        "labels_read": False,
        "new_encoder_forwards": 0,
    }, indent=2), flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return summary


if __name__ == "__main__":
    run()

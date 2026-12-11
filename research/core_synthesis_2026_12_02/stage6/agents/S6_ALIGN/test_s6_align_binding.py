from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from align_binding import (
    build_w2r_reuse_binding,
    fit_receipt_count,
    verify_w2r_reuse_binding,
)
from align_contract import W2R_PRIMARY_ARMS, W2R_REQUIRED_FIT_ARMS


SEEDS = (20261208, 20261209, 20261210)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_store(root: Path, receipt_path: Path) -> None:
    root.mkdir(parents=True)
    (root / "folds").mkdir()
    index = {
        "token_dtype": "float16",
        "token_file": "pcw_tokens.float16",
        "sequence_count": 5,
    }
    (root / "index.json").write_text(json.dumps(index), encoding="utf-8")
    relatives = [
        "index.json",
        "pcw_tokens.float16",
        "e_features.float32",
        "window_starts.int32",
        "valid_windows.uint8",
        "selection_reference_index.int16",
        "selection_argmax_patch_index.uint8",
        "selection_distance.float32",
        *(f"folds/fold_{fold}.json" for fold in range(1, 6)),
    ]
    for relative in relatives:
        path = root / relative
        if relative != "index.json":
            path.write_bytes(relative.encode("ascii"))
    rows = []
    for relative in relatives:
        path = root / relative
        digest = _sha(path)
        rows.append(
            {
                "relative_path": relative,
                "source_sha256": digest,
                "staged_sha256": digest,
                "bytes": path.stat().st_size,
                "staged_mtime_ns": path.stat().st_mtime_ns,
            }
        )
    receipt_path.write_text(
        json.dumps(
            {
                "status": "PASS_S6_ALIGN_SOURCE_COPY_SHA256",
                "verification_mode": "approved_source_in_place_read_only",
                "source": "kuo:~/HDD/S6_W2R_RUN_20261210",
                "source_read_only": True,
                "staged_root": str(root.resolve()),
                "file_count": len(rows),
                "files": rows,
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )


def _write_w2r_artifacts(root: Path) -> dict[int, list[str]]:
    heldout = {}
    (root / "models").mkdir(parents=True)
    (root / "oof").mkdir()
    (root.parent / "train_supervisor.json").write_text(
        json.dumps({"status": "PASS_ALL_FIVE_FOLD_SHARDS"}),
        encoding="utf-8",
    )
    for fold in range(1, 6):
        sequence = f"series_fold_{fold}"
        heldout[fold] = [sequence]
        (root / f"fold_{fold}").mkdir()
        (root / f"fold_{fold}" / "fold_receipt.json").write_text(
            json.dumps({"fold": fold}), encoding="utf-8"
        )
        for source_arm in ("B", "C"):
            for seed in SEEDS:
                checkpoint = (
                    root / "models" / f"fold_{fold}" / source_arm / f"seed_{seed}.pt"
                )
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                checkpoint.write_bytes(f"{fold}/{source_arm}/{seed}".encode())
                checkpoint.with_suffix(".receipt.json").write_text(
                    json.dumps(
                        {"fold": fold, "arm": source_arm, "seed": seed}
                    ),
                    encoding="utf-8",
                )
                prediction = (
                    root
                    / "oof"
                    / f"fold_{fold}"
                    / source_arm
                    / f"seed_{seed}"
                    / f"{hashlib.sha256(sequence.encode()).hexdigest()[:24]}.npz"
                )
                prediction.parent.mkdir(parents=True, exist_ok=True)
                prediction.write_bytes(f"oof/{fold}/{source_arm}/{seed}".encode())
    return heldout


def _binding(tmp_path: Path):
    store = tmp_path / "feature_store"
    copy_receipt = tmp_path / "source_receipt.json"
    _write_store(store, copy_receipt)
    training = tmp_path / "training"
    heldout = _write_w2r_artifacts(training)
    pool = tmp_path / "pool.csv"
    pool.write_text("series,fold\n" + "".join(
        f"{names[0]},{fold}\n" for fold, names in heldout.items()
    ), encoding="utf-8")
    lab = tmp_path / "metric" / "lab.py"
    vendor = tmp_path / "metric_vendor"
    align_eval = tmp_path / "align_code"
    lab.parent.mkdir()
    vendor.mkdir()
    align_eval.mkdir()
    lab.write_text("def vus_pr(scores, labels, sw=100): return 0.0\n", encoding="utf-8")
    (vendor / "metric_impl.py").write_text("METRIC_VERSION = 1\n", encoding="utf-8")
    for index, name in enumerate(
        (
            "run_align_analysis.py",
            "align_analysis_utils.py",
            "align_contract.py",
            "align_binding.py",
        )
    ):
        (align_eval / name).write_text(f"ANALYSIS_VERSION = {index}\n")
    scaler_hash = hashlib.sha256(b"fold-local scaler").hexdigest()
    result = build_w2r_reuse_binding(
        training_root=training,
        feature_store=store,
        copy_receipt_path=copy_receipt,
        pool_manifest=pool,
        metric_lab_path=lab,
        metric_vendor_path=vendor,
        align_evaluator_root=align_eval,
        folds=range(1, 6),
        seeds=SEEDS,
        reused_arm_map={"B": "B", "C-full": "C"},
        heldout_by_fold=heldout,
        standardizer_state_sha256_by_fold={
            fold: scaler_hash for fold in range(1, 6)
        },
    )
    return result, training


def test_a2_fit_receipt_grid_is_15_per_arm_and_30_total():
    count_per_arm = fit_receipt_count(range(1, 6), SEEDS)
    assert count_per_arm == 15
    assert count_per_arm * 2 == 30
    primary_by_arm = {
        arm: fit_receipt_count(range(1, 6), SEEDS)
        for arm in W2R_PRIMARY_ARMS
    }
    assert primary_by_arm == {"C": 15, "C-shuffle": 15}
    assert sum(primary_by_arm.values()) == 30
    assert {
        arm: fit_receipt_count(range(1, 6), SEEDS)
        for arm in W2R_REQUIRED_FIT_ARMS
    } == {"B": 15, "C": 15, "C-shuffle": 15}


def test_w2r_reuse_binding_covers_models_oof_scalers_store_and_evaluator(tmp_path):
    binding, _training = _binding(tmp_path)
    assert binding["fit_counts"] == {"B": 15, "C-full": 15}
    assert binding["oof_prediction_counts"] == {"B": 15, "C-full": 15}
    assert binding["store"]["token_dtype"] == "float16"
    assert "selection_reference_index.int16" in binding["store"][
        "selection_and_mask_files"
    ]
    assert binding["evaluator"]["function"] == "lab.vus_pr"
    assert len(binding["standardizer_state_sha256_by_fold"]) == 5
    assert len(binding["evaluator"]["align_evaluator_sources"]) == 4
    assert (
        verify_w2r_reuse_binding(binding)["binding_sha256"]
        == binding["binding_sha256"]
    )


@pytest.mark.parametrize(
    "artifact_kind",
    ["checkpoint", "oof", "store", "evaluator", "align_evaluator"],
)
def test_w2r_reuse_binding_fails_closed_after_any_bound_rerun(
    tmp_path, artifact_kind
):
    binding, training = _binding(tmp_path)
    if artifact_kind == "checkpoint":
        path = Path(next(
            row["path"] for row in binding["artifacts"]
            if row["role"] == "w2r_checkpoint"
        ))
    elif artifact_kind == "oof":
        path = Path(next(
            row["path"] for row in binding["artifacts"]
            if row["role"] == "w2r_oof"
        ))
    elif artifact_kind == "store":
        relative = next(iter(binding["store"]["files"]))
        path = Path(binding["store"]["root"]) / relative
    elif artifact_kind == "align_evaluator":
        path = Path(
            binding["evaluator"]["align_evaluator_sources"][0]["path"]
        )
    else:
        path = Path(binding["evaluator"]["lab_path"])
    path.write_bytes(path.read_bytes() + b"rerun")
    with pytest.raises(ValueError, match="changed"):
        verify_w2r_reuse_binding(binding)

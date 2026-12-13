from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from align_w2r_receipts import (
    assert_sha256,
    fit_recipe_settings,
    validate_deferred_ordering,
    validate_fit_receipt_identity,
)


def _fit_receipt(*, arm: str = "C", fold: int = 2, seed: int = 20261209) -> dict:
    return {
        "status": "PASS_TRAINED",
        "arm": arm,
        "fold": fold,
        "seed": seed,
        "epochs": 10,
        "batch_size": 256,
        "optimizer": "AdamW",
        "learning_rate": 1e-3,
        "weight_decay": 0.01,
        "parameter_count": 603521,
        "cuda_memory_fraction": 0.05,
        "pos_weight": 37.0,
        "train_group_count": 300,
        "train_sequence_count": 400,
        "effective_batch_size": 256,
        "microbatch_size": 16,
        "gradient_accumulation_microbatches": 16,
        "token_storage_dtype": "float16",
    }


def test_fit_receipt_arm_fold_seed_identity_matches_actual_schema():
    validate_fit_receipt_identity(
        _fit_receipt(),
        expected_arm="C",
        expected_fold=2,
        expected_seed=20261209,
        role="fixture",
    )


def test_fit_receipt_wrong_arm_fails_closed():
    with pytest.raises(ValueError, match="identity/status mismatch"):
        validate_fit_receipt_identity(
            _fit_receipt(arm="C-shuffle"),
            expected_arm="C",
            expected_fold=2,
            expected_seed=20261209,
            role="fixture",
        )


def test_recipe_settings_hash_uses_actual_receipt_fields():
    result = fit_recipe_settings(
        _fit_receipt(),
        arm="C",
        expected_fold=2,
        expected_seed=20261209,
        expected_recipe={
            "epochs": 10,
            "batch_size": 256,
            "optimizer": "AdamW",
            "learning_rate": 1e-3,
            "weight_decay": 0.01,
            "effective_batch_size": 256,
            "microbatch_size": 16,
            "gradient_accumulation_microbatches": 16,
            "token_storage_dtype": "float16",
        },
        expected_parameter_count=603521,
    )
    assert len(result["settings_sha256"]) == 64
    assert result["execution_settings"]["cuda_memory_fraction"] == 0.05


def test_b_receipt_uses_its_actual_base_schema_and_dynamic_resource_fraction():
    receipt = _fit_receipt(arm="B")
    receipt["cuda_memory_fraction"] = 0.25
    for field in (
        "effective_batch_size",
        "microbatch_size",
        "gradient_accumulation_microbatches",
        "token_storage_dtype",
    ):
        del receipt[field]
    result = fit_recipe_settings(
        receipt,
        arm="B",
        expected_fold=2,
        expected_seed=20261209,
        expected_recipe={
            "epochs": 10,
            "batch_size": 256,
            "optimizer": "AdamW",
            "learning_rate": 1e-3,
            "weight_decay": 0.01,
        },
        expected_parameter_count=603521,
    )
    assert "token_storage_dtype" not in result["settings"]
    assert result["execution_settings"]["cuda_memory_fraction"] == 0.25


def test_recipe_missing_required_setting_fails_closed():
    receipt = _fit_receipt()
    del receipt["microbatch_size"]
    with pytest.raises(ValueError, match="lacks frozen recipe fields"):
        fit_recipe_settings(
            receipt,
            arm="C",
            expected_fold=2,
            expected_seed=20261209,
            expected_recipe={},
            expected_parameter_count=603521,
        )


def test_checkpoint_or_oof_sha_mismatch_fails_closed(tmp_path: Path):
    artifact = tmp_path / "artifact.bin"
    artifact.write_bytes(b"original")
    expected = hashlib.sha256(b"other artifact").hexdigest()
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        assert_sha256(artifact, expected, role="checkpoint/OOF")


def test_deferred_phase_absence_is_recorded_not_inferred_as_started(tmp_path: Path):
    training = tmp_path / "training"
    training.mkdir()
    result = validate_deferred_ordering(
        training_root=training,
        deferred_arms=("C-xshuffle", "C-scalar"),
        primary_receipt_mtime_ns={"/primary/fit.receipt.json": 123},
    )
    assert result["status"] == "DEFERRED_PHASE_NOT_STARTED"
    assert result["deferred_receipt_count"] == 0


def test_deferred_phase_must_start_after_every_primary_receipt(tmp_path: Path):
    training = tmp_path / "training"
    training.mkdir()
    run_root = tmp_path
    supervisor = run_root / "train_supervisor_deferred.json"
    supervisor.write_text(json.dumps({"started_unix": 1.0}), encoding="utf-8")
    with pytest.raises(ValueError, match="not earlier than deferred-arm start"):
        validate_deferred_ordering(
            training_root=training,
            deferred_arms=("C-xshuffle", "C-scalar"),
            primary_receipt_mtime_ns={"/primary/fit.receipt.json": 2_000_000_000},
        )

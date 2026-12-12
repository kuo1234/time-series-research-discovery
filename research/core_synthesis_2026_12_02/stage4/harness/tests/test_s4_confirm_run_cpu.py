"""CPU-only contract tests for the label-free confirmation input loader."""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import s4_confirm_run as confirm  # noqa: E402
import s4_baselines as baselines  # noqa: E402
import s4_confirm_cpu_worker as cpu_worker  # noqa: E402


def test_incart_numeric_schema_and_metadata() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        x = np.linspace(-1.0, 1.0, 300, dtype=np.float64)
        path = root / "I01.npz"
        np.savez(
            path,
            x=x,
            record_id=np.asarray("I01"),
            patient_id=np.asarray(7, dtype=np.int16),
            fs=np.asarray(257.0),
            train_end=np.asarray(60, dtype=np.int64),
        )
        row = confirm.load_incart_file(path, root)
        assert row.series_id == "CONFIRM::INCART::I01"
        assert row.group_id == "INCART_PATIENT::7"
        assert row.input_npz_sha256 == row.input_file_sha256
        assert row.length == 300
        assert row.train_end == 60
        assert row.n_views == 2


def test_mcm_timestamp_value_export_is_verified_and_label_free() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        values = root / "values" / "mcm" / "sample.tsv"
        values.parent.mkdir(parents=True)
        values.write_text(
            "Timestamp\tValue\n2020-01-01T00:00:00Z\t1.0\n"
            "2020-01-01T01:00:00Z\t2.0\n",
            encoding="utf-8",
        )
        expected = hashlib.sha256(values.read_bytes()).hexdigest()
        x, resolved, actual = confirm.read_mcm_values(
            values, root, expected_length=2, expected_sha256=expected,
        )
        np.testing.assert_array_equal(x, np.asarray([1.0, 2.0]))
        assert resolved == values.resolve()
        assert actual == expected


def test_baseline_loader_reads_only_numeric_values_and_raw_hash() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        series_id = "DEV::label-free-baseline-loader"
        path = root / (hashlib.sha256(series_id.encode()).hexdigest()[:24] + ".npz")
        np.savez(
            path,
            x=np.arange(240, dtype=np.float64),
            sha256=np.asarray("raw-sha"),
            label=np.asarray([{"forbidden": True}], dtype=object),
            meta_json=np.asarray(json.dumps({"event_start": 10})),
        )
        rec, metadata = baselines.load_series_file(root, SimpleNamespace(id=series_id))
        assert set(rec) == {"x", "sha256"}
        assert rec["sha256"].item() == "raw-sha"
        assert metadata == {}


def test_sealed_path_is_rejected_without_reading_it() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        sealed = root / "sealed"
        sealed.mkdir()
        payload = sealed / "opaque.bin"
        payload.write_bytes(b"must not be read")
        try:
            confirm._safe_path(payload, root)
        except ValueError as exc:
            assert "sealed" in str(exc)
        else:
            raise AssertionError("sealed input path was accepted")


def test_mcm_column_contract_rejects_label_columns() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        bad = root / "values" / "mcm" / "bad.tsv"
        bad.parent.mkdir(parents=True)
        bad.write_text("Timestamp\tValue\tLabel\nnow\t1\t0\n", encoding="utf-8")
        expected = hashlib.sha256(bad.read_bytes()).hexdigest()
        try:
            confirm.read_mcm_values(
                bad, root, expected_length=1, expected_sha256=expected,
            )
        except ValueError as exc:
            assert "exactly Timestamp and Value" in str(exc)
        else:
            raise AssertionError("unexpected MCM column was accepted")


def test_gpu_process_counter_ignores_vllm_and_mps() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        proc_root = Path(tmp)
        s4_commands = {
            1710414: b"/venv/bin/python3 /home/user/core2612/S4_BLINDV/code/run.py",
            2293338: b"/venv/bin/python3 /home/user/core2612/S4_BENCH/code/s4_vit4ts.py",
        }
        for pid, command in s4_commands.items():
            proc_dir = proc_root / str(pid)
            proc_dir.mkdir()
            (proc_dir / "cmdline").write_bytes(command.replace(b" ", b"\0"))
        apps = (
            "1558950, VLLM::EngineCore\n"
            "1558521, nvidia-cuda-mps-server\n"
            "1710414, /venv/bin/python3\n"
            "2293338, /venv/bin/python3\n"
        )
        assert confirm.count_s4_gpu_processes(apps, proc_root) == 2


def test_pre_freeze_execution_requires_owner_override() -> None:
    original = sys.argv
    try:
        sys.argv = [
            "s4_confirm_run.py", "--execute", "--owner-authorized-execute",
            "--sources", "incart", "--series-ids", "CONFIRM::INCART::I01",
            "--arms", "prereg",
        ]
        args = confirm.parse_args()
        assert args.execute
        assert args.owner_authorized_execute
        assert args.series_ids == ["CONFIRM::INCART::I01"]
        assert args.arms == "prereg"
        assert args.query_batch == 48
        assert args.ref_batch == 512
    finally:
        sys.argv = original


def test_prereg_plus_rarity_is_an_opt_in_arm_profile() -> None:
    original = sys.argv
    try:
        sys.argv = [
            "s4_confirm_run.py", "--dry-run", "--arms", "prereg_plus_rarity",
        ]
        args = confirm.parse_args()
        assert args.arms == "prereg_plus_rarity"
        assert set(confirm.RARITY_ARM_READOUTS) == {
            "AP_x05_ovl", "AP_x10_ovl", "AP_x30_ovl",
            "AP_x05_ovl_PCW", "AP_x10_ovl_PCW", "AP_x30_ovl_PCW",
        }
        assert all(
            reads == ["LMP", "PONLY"]
            for reads in confirm.RARITY_ARM_READOUTS.values()
        )
    finally:
        sys.argv = original


def test_main_model_forward_cap_authorization_is_provenanced() -> None:
    authorization = confirm.vit.S4_BENCH_FORWARD_CAP_AUTHORIZATION
    assert confirm.vit.S4_BENCH_CUMULATIVE_FORWARD_CAP == 1_200_000
    assert authorization["cap"] == 1_200_000
    assert authorization["authorized_date"] == "2026-12-06"
    assert authorization["authorized_by"] == "main model"
    assert "Owner set no encode cap" in authorization["reason"]


def test_cpu_worker_preserves_and_skips_valid_existing_output() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        series_id = "CONFIRM::INCART::I01"
        raw_sha = "a" * 64
        target = cpu_worker._score_path(root, series_id)
        target.parent.mkdir(parents=True, exist_ok=True)
        methods = (
            confirm.PREREG_CPU_METHODS + confirm.PREREG_AUXILIARY_METHODS
        )
        np.savez_compressed(
            target,
            **{
                f"score_{method}": np.arange(4, dtype=np.float32)
                for method in methods
            },
            meta_json=np.asarray(json.dumps({
                "id": series_id,
                "raw_sha256": raw_sha,
                "failed": {},
            })),
        )
        before = target.read_bytes()
        item = SimpleNamespace(
            series_id=series_id, raw_sha256=raw_sha, length=4, train_end=1,
        )
        with patch.object(
            cpu_worker.baselines, "run_one_array",
            side_effect=AssertionError("must not recompute an existing baseline"),
        ):
            result = cpu_worker.run_one(item, root)
        assert result is not None
        assert result["status"] == "skipped_existing"
        assert target.read_bytes() == before
        assert cpu_worker.os.environ["CUDA_VISIBLE_DEVICES"] == ""


def test_prereg_cpu_baselines_run_only_selected_methods() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        x = np.linspace(-1.0, 1.0, 20)
        row = SimpleNamespace(
            id="CONFIRM::INCART::I01",
            dataset="Confirm-INCART",
            family="INCART",
            T=len(x),
            train_end=12,
            group_id="INCART_PATIENT::7",
        )
        baselines.args_code_sha256 = "test-code-sha"
        baselines.args_package_versions = {}
        with (
            patch.object(baselines, "_period", return_value=4),
            patch.object(
                baselines, "_run_tsb",
                side_effect=lambda values, name, hp: (np.zeros(len(values)), {}),
            ),
            patch.object(
                baselines, "discord_multiscale",
                side_effect=lambda values, period: (np.zeros(len(values)), {}),
            ),
            patch.object(
                baselines, "ab_join_train_prefix",
                side_effect=lambda values, train_end, period: (
                    np.zeros(len(values)), {},
                ),
            ),
            patch.object(
                baselines, "num_knn1_m4", return_value=np.zeros(len(x)),
            ),
        ):
            result = baselines.run_one_array(
                row, x, "raw-sha", root / "baselines",
                ["MatrixProfile", "Sub_PCA", "POLY", "IForest"],
                auxiliary_methods=[
                    "discord_multiscale", "train_AB_join",
                    "NUM_knn1_m4", "DIFF",
                ],
            )
        with np.load(result["path"], allow_pickle=False) as archive:
            score_keys = {key for key in archive.files if key.startswith("score_")}
            meta = json.loads(str(archive["meta_json"].item()))
        assert score_keys == {
            "score_MatrixProfile", "score_Sub_PCA", "score_POLY", "score_IForest",
            "score_discord_multiscale", "score_train_AB_join",
            "score_NUM_knn1_m4", "score_DIFF",
        }
        assert "lvl" not in meta["methods"]
        assert "KShapeAD" not in meta["methods"]
        assert "Sub_KNN" not in meta["methods"]


if __name__ == "__main__":
    test_incart_numeric_schema_and_metadata()
    test_mcm_timestamp_value_export_is_verified_and_label_free()
    test_sealed_path_is_rejected_without_reading_it()
    test_mcm_column_contract_rejects_label_columns()
    test_gpu_process_counter_ignores_vllm_and_mps()
    test_pre_freeze_execution_requires_owner_override()
    test_prereg_plus_rarity_is_an_opt_in_arm_profile()
    test_main_model_forward_cap_authorization_is_provenanced()
    test_cpu_worker_preserves_and_skips_valid_existing_output()
    test_prereg_cpu_baselines_run_only_selected_methods()
    print("confirmation label-free CPU regressions: PASS")

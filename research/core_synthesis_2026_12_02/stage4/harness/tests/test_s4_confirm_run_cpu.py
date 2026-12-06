"""CPU-only contract tests for the label-free confirmation input loader."""
from __future__ import annotations

import hashlib
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import s4_confirm_run as confirm  # noqa: E402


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


if __name__ == "__main__":
    test_incart_numeric_schema_and_metadata()
    test_mcm_timestamp_value_export_is_verified_and_label_free()
    test_sealed_path_is_rejected_without_reading_it()
    test_mcm_column_contract_rejects_label_columns()
    test_gpu_process_counter_ignores_vllm_and_mps()
    print("confirmation label-free CPU regressions: PASS")

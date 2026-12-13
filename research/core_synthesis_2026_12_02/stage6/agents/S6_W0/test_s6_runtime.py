from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from s6_runtime import available_memory_gib, kuo_gpu_slot_guard


def completed_free(available_gib: int) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(
        ["free", "-g"],
        0,
        stdout=f"Mem: 64 10 10 0 34 {available_gib}\n",
        stderr="",
    )


class S6RuntimeSyntheticTests(unittest.TestCase):
    def test_free_available_parser_and_minimum_guard(self):
        runner = lambda *args, **kwargs: completed_free(24)
        self.assertEqual(available_memory_gib(runner=runner), 24)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with kuo_gpu_slot_guard(
                agent="test",
                purpose="synthetic guard check",
                lock_root=root,
                runner=lambda *args, **kwargs: completed_free(24),
            ) as lock:
                self.assertTrue((lock / "owner").is_file())
                self.assertEqual(lock.name, "gpu_slot0.lock")
            self.assertEqual(list(root.iterdir()), [])

    def test_memory_failure_releases_slot_and_exhausted_slots_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(RuntimeError, ">=20 GiB"):
                with kuo_gpu_slot_guard(
                    agent="test",
                    purpose="synthetic low-memory case",
                    lock_root=root,
                    runner=lambda *args, **kwargs: completed_free(19),
                ):
                    self.fail("low-memory guard must not enter")
            self.assertEqual(list(root.iterdir()), [])

            for slot in range(6):
                (root / f"gpu_slot{slot}.lock").mkdir()
            with self.assertRaisesRegex(RuntimeError, "no approved kuo GPU slot"):
                with kuo_gpu_slot_guard(
                    agent="test",
                    purpose="synthetic all-slots-busy case",
                    lock_root=root,
                ):
                    self.fail("occupied slots must not enter")


if __name__ == "__main__":
    unittest.main()

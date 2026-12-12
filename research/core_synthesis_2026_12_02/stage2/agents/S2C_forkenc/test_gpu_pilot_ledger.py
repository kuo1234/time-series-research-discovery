import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gpu_pilot  # noqa: E402
from ledger_protocol import Stage2LedgerCoordinator, ledger_total  # noqa: E402


class GpuPilotLedgerTests(unittest.TestCase):
    def test_render_gate_closes_before_runtime_checks_when_replay_failed(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            (out / "raw_render_parity_summary.json").write_text(
                json.dumps({"all_pass": False})
            )
            with (
                patch.object(gpu_pilot, "OUT", out),
                patch.object(gpu_pilot, "runtime_manifest") as runtime_manifest,
            ):
                with self.assertRaisesRegex(RuntimeError, "GPU gate closed"):
                    gpu_pilot.validate_render_gate()
            runtime_manifest.assert_not_called()

    def test_render_gate_closes_on_s2c_source_drift(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            (out / "raw_render_parity_summary.json").write_text(
                json.dumps(
                    {
                        "all_pass": True,
                        "numpy": gpu_pilot.APPROVED_GPU_RUNTIME["numpy"],
                        "s2c_source_sha256": {"gpu_pilot.py": "stale-source"},
                    }
                )
            )
            runtime = {
                **gpu_pilot.APPROVED_GPU_RUNTIME,
                "python": "3.12.3",
                "weights_sha256": "mock-weights",
            }
            with (
                patch.object(gpu_pilot, "OUT", out),
                patch.object(gpu_pilot, "runtime_manifest", return_value=runtime),
                patch.object(
                    gpu_pilot,
                    "source_manifest",
                    return_value={"gpu_pilot.py": "current-source"},
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "source SHA differs"):
                    gpu_pilot.validate_render_gate()

    def test_tokens_exception_keeps_durable_reservation(self):
        with tempfile.TemporaryDirectory() as temp:
            ledger_dir = Path(temp)
            coordinator = Stage2LedgerCoordinator(
                ledger_dir,
                total_cap=10,
                agent_cap=10,
                remote_reader=lambda: {},
                remote_writer=None,
                allow_legacy_coordinator_for_tests=True,
            )
            images = np.zeros((1, 240, 240), dtype=np.uint8)
            encoder = Mock()
            encoder.tokens.side_effect = RuntimeError("mock tokens failure")

            with patch.object(gpu_pilot.torch.cuda, "synchronize"):
                with self.assertRaisesRegex(RuntimeError, "mock tokens failure"):
                    gpu_pilot.encode_logged(
                        encoder,
                        images,
                        "mock-encode-failure",
                        "source-sha",
                        coordinator=coordinator,
                        original_images=images,
                        expected_original_sha256=gpu_pilot.array_sha(images),
                        source_indices=[0],
                        runtime_sha256="runtime-sha",
                    )

            encoder.tokens.assert_called_once()
            rows = [
                json.loads(line)
                for line in (ledger_dir / "S2C_forkenc.jsonl").read_text().splitlines()
            ]
            self.assertEqual(
                [row["status"] for row in rows],
                ["reserved", "failed"],
            )
            self.assertEqual(
                ledger_total(ledger_dir, remote_ledgers={}),
                1,
            )


if __name__ == "__main__":
    unittest.main()

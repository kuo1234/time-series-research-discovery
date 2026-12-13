import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from ledger_protocol import (
    EncodeCapError,
    Stage2LedgerCoordinator,
    ledger_total,
)


def row(agent: str, n_forward: int, purpose: str) -> dict:
    return {
        "agent": agent,
        "utc": "2026-12-03T00:00:00+00:00",
        "purpose": purpose,
        "n_forward": n_forward,
        "n_new_input_images": n_forward,
        "gpu_seconds": 0.1,
        "code_sha256": "code",
        "inputs_sha256": "inputs",
    }


class LedgerProtocolTests(unittest.TestCase):
    def test_ledger_total_sums_stage2_and_deduplicates_mirrors(self):
        with tempfile.TemporaryDirectory() as temp:
            ledger_dir = Path(temp)
            s2c = row("S2C_forkenc", 5, "legacy")
            s2e = row("S2E_state", 7, "other-agent")
            (ledger_dir / "S2C_forkenc.jsonl").write_text(
                json.dumps(s2c) + "\n"
            )
            (ledger_dir / "S2E_state.jsonl").write_text(
                json.dumps(s2e) + "\n"
            )
            remote = {
                "S2C_forkenc": [s2c],  # mirrored copy counts once
                "S2E_state": [s2e],
                "S2B_routing": [row("S2B_routing", 3, "remote-only")],
            }
            self.assertEqual(
                ledger_total(ledger_dir, remote_ledgers=remote), 15
            )

    def test_failed_forward_is_reserved_before_call_and_counts_once(self):
        with tempfile.TemporaryDirectory() as temp:
            ledger_dir = Path(temp)
            existing = row("S2C_forkenc", 5, "legacy")
            remote = {
                "S2C_forkenc": [existing],
                "S2B_routing": [row("S2B_routing", 3, "remote-only")],
            }
            (ledger_dir / "S2C_forkenc.jsonl").write_text(
                json.dumps(existing) + "\n"
            )
            coordinator = Stage2LedgerCoordinator(
                ledger_dir,
                total_cap=20,
                agent_cap=20,
                remote_reader=lambda: remote,
                remote_writer=None,
                allow_legacy_coordinator_for_tests=True,
            )
            forward = Mock(side_effect=RuntimeError("simulated forward failure"))
            with self.assertRaisesRegex(RuntimeError, "simulated forward failure"):
                coordinator.dispatch_batch(
                    forward,
                    n_forward=2,
                    n_new_input_images=2,
                    purpose="mock-failure",
                    code_sha256="code-sha",
                    inputs_sha256="inputs-sha",
                    batch_id="failed-attempt",
                )

            forward.assert_called_once()
            ledger_rows = [
                json.loads(line)
                for line in (ledger_dir / "S2C_forkenc.jsonl").read_text().splitlines()
            ]
            self.assertEqual(
                [entry["status"] for entry in ledger_rows if entry.get("batch_id")],
                ["reserved", "failed"],
            )
            self.assertEqual(
                ledger_total(ledger_dir, remote_ledgers=remote), 10
            )

            # A retry is a new dispatch and must reserve a fresh batch ID.
            successful = Mock(return_value="tokens")
            value, _seconds, batch_id = coordinator.dispatch_batch(
                successful,
                n_forward=2,
                n_new_input_images=0,
                purpose="retry",
                code_sha256="code-sha",
                inputs_sha256="inputs-sha",
                batch_id="retry-attempt",
            )
            self.assertEqual((value, batch_id), ("tokens", "retry-attempt"))
            self.assertEqual(
                ledger_total(ledger_dir, remote_ledgers=remote), 12
            )

    def test_cap_is_reserved_before_forward_dispatch(self):
        with tempfile.TemporaryDirectory() as temp:
            ledger_dir = Path(temp)
            coordinator = Stage2LedgerCoordinator(
                ledger_dir,
                total_cap=1,
                agent_cap=1,
                remote_reader=lambda: {},
                remote_writer=None,
                allow_legacy_coordinator_for_tests=True,
            )
            forward = Mock()
            with self.assertRaises(EncodeCapError):
                coordinator.dispatch_batch(
                    forward,
                    n_forward=2,
                    n_new_input_images=2,
                    purpose="over-cap",
                    code_sha256="code",
                    inputs_sha256="inputs",
                )
            forward.assert_not_called()
            self.assertEqual(ledger_total(ledger_dir, remote_ledgers={}), 0)

    def test_legacy_local_coordinator_is_disabled_by_default(self):
        with tempfile.TemporaryDirectory() as temp:
            coordinator = Stage2LedgerCoordinator(
                temp,
                remote_reader=lambda: {},
                remote_writer=None,
            )
            with self.assertRaisesRegex(RuntimeError, "CanonicalLedgerClient"):
                coordinator.reserve_batch(
                    n_forward=1,
                    n_new_input_images=1,
                    purpose="must-not-use-local-lock",
                    code_sha256="code",
                    inputs_sha256="inputs",
                )


if __name__ == "__main__":
    unittest.main()

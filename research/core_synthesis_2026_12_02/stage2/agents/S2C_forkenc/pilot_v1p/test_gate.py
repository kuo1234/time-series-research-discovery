from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

from gate import GateError, preregistration_is_draft, require
from runner import (
    canonical_sha,
    run_reserved_batch,
    verify_sham_trigger,
    verify_smoke_receipt,
)
from worker import _result_manifest_json


class ExplicitGateTests(unittest.TestCase):
    def test_worker_result_manifest_serializes_numpy_and_keeps_token_hash_only(self):
        import numpy as np

        result = {
            "token_outputs": [{
                "token_sha256": "a" * 64,
                "tokens": np.asarray([[1.0, 2.0]], dtype=np.float32),
            }],
            "n_forward": np.int64(54),
            "runtime_seconds": np.float32(0.25),
        }
        encoded = _result_manifest_json(result)
        decoded = json.loads(encoded)
        self.assertNotIn("tokens", decoded["token_outputs"][0])
        self.assertEqual(decoded["token_outputs"][0]["token_sha256"], "a" * 64)
        self.assertEqual(decoded["n_forward"], 54)
        self.assertEqual(decoded["runtime_seconds"], 0.25)

    def test_prereg_draft_detection_ignores_historical_draft_filename(self):
        self.assertFalse(preregistration_is_draft(
            "# Frozen preregistration\nHistory: PREREG_V1P_DRAFT.md\n"
        ))
        self.assertTrue(preregistration_is_draft(
            "# PREREG_V1P_DRAFT\nFrozen later.\n"
        ))
        self.assertTrue(preregistration_is_draft(
            "# Preregistration\nstatus: DRAFT\n"
        ))

    def test_require_raises_explicit_exception(self):
        with self.assertRaises(GateError):
            require(False, "closed")

    def test_optimized_python_does_not_skip_negative_gate(self):
        runner = Path(__file__).with_name("runner.py")
        result = subprocess.run(
            [
                sys.executable,
                "-O",
                str(runner),
                "--mode",
                "cpu-preflight",
                "--stub-gpu",
                "--self-test-fail-closed",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("intentional fail-closed negative test", result.stderr)

    def test_run_stub_passes_only_after_reserve_and_revalidation(self):
        runner = Path(__file__).with_name("runner.py")
        result = subprocess.run(
            [sys.executable, str(runner), "--mode", "cpu-preflight", "--self-test-run-stub"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('"passed": true', result.stdout)
        self.assertIn('"reserve"', result.stdout)
        self.assertIn('"validate"', result.stdout)
        self.assertIn('"dispatch"', result.stdout)
        self.assertIn('"finish"', result.stdout)

    def test_offline_cpu_preflight_rejects_missing_bundle(self):
        runner = Path(__file__).with_name("runner.py")
        missing_bundle = Path(__file__).with_name("missing-bundle-for-test.json")
        result = subprocess.run(
            [
                sys.executable, str(runner), "--mode", "cpu-preflight",
                "--stub-gpu", "--self-test-offline-ledger",
                "--bundle", str(missing_bundle),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("freeze bundle is missing", result.stderr)

    def test_post_reservation_validation_failure_is_terminally_counted(self):
        events = []

        class FakeLedger:
            def reserve(self, **_kwargs):
                events.append("reserve")
                return {"row": {"batch_id": "reserved-fail"}}

            def finish(self, **kwargs):
                events.append(("finish", kwargs["status"], kwargs["gpu_device_hours_actual"]))

        def reject():
            events.append("validate")
            raise GateError("pixel hash mismatch")

        with self.assertRaisesRegex(GateError, "pixel hash mismatch"):
            run_reserved_batch(
                FakeLedger(),
                {"batch_id": "reserved-fail", "n_forward": 3,
                 "gpu_device_hours_reserved": 0.1},
                validate_after_reserve=reject,
                dispatch=lambda _verification: self.fail("dispatch must not run"),
            )
        self.assertEqual(events, [
            "reserve", "validate", ("finish", "failed", 0.0)
        ])

    def test_smoke_receipt_requires_hashed_result_and_canonical_success(self):
        import hashlib
        import json
        import tempfile

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            artifacts = root / "artifacts"
            result_root = root / "S2_PILOT"
            artifacts.mkdir()
            result_root.mkdir()
            smoke = {
                "planned_exact_forwards": 54,
                "steps": [{"name": str(i)} for i in range(4)],
            }
            (artifacts / "m_smoke_manifest.json").write_text(json.dumps(smoke))
            result_manifest = result_root / "smoke" / "result.json"
            result_manifest.parent.mkdir()
            checks = {
                "no_intervention_p1_parity": True,
                "full_allow_noop_parity": True,
                "KB_ALL_finite_and_O_changed": True,
                "ID3_finite_and_O_changed": True,
            }
            result_manifest.write_text(json.dumps({
                "status": "ok",
                "phase": "smoke",
                "arm": "SMOKE",
                "bundle_sha256": "a" * 64,
                "n_forward": 54,
                "checks": checks,
            }) + "\n")
            result_sha = hashlib.sha256(result_manifest.read_bytes()).hexdigest()
            receipt = {
                "status": "passed",
                "bundle_sha256": "a" * 64,
                "smoke_manifest_sha256": hashlib.sha256(
                    (artifacts / "m_smoke_manifest.json").read_bytes()
                ).hexdigest(),
                "n_forward": 54,
                "ledger_batch_id": "smoke-1",
                "checks": checks,
                "result_manifest": str(result_manifest),
                "result_sha256": result_sha,
            }
            receipt_path = root / "smoke_receipt.json"
            receipt_path.write_text(json.dumps(receipt))
            events = [
                {
                    "event": "reservation", "batch_id": "smoke-1",
                    "phase": "smoke", "n_forward": 54,
                    "bundle_sha256": "a" * 64,
                },
                {
                    "event": "result", "batch_id": "smoke-1",
                    "status": "ok", "result_sha256": result_sha,
                    "bundle_sha256": "a" * 64,
                    "n_forward_completed": 54,
                },
            ]
            result = verify_smoke_receipt(
                receipt_path, artifacts, "a" * 64, result_root, events
            )
            self.assertEqual(result["status"], "passed")
            events[-1]["status"] = "failed"
            with self.assertRaisesRegex(GateError, "canonical smoke result"):
                verify_smoke_receipt(
                    receipt_path, artifacts, "a" * 64, result_root, events
                )

    def test_sham_requires_root_approved_trigger_and_two_main_results(self):
        import tempfile

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            result_root = root / "S2_PILOT"
            result_root.mkdir()
            from dry_run_e2e import _make_signed_trigger

            bundle_sha, prereg_sha = "b" * 64, "c" * 64
            trigger_path, events = _make_signed_trigger(
                result_root, bundle_sha, prereg_sha
            )
            from gate import file_sha

            trigger = json.loads(trigger_path.read_text())
            events = [
                *events,
            ]
            self.assertEqual(
                verify_sham_trigger(
                    trigger_path,
                    "D_SHAM_KB",
                    bundle_sha,
                    prereg_sha,
                    result_root,
                    events,
                )["approved_by"],
                "root",
            )
            trigger["pending_sham_arms"] = ["D_SHAM_KB"]
            trigger.pop("approval_sha256")
            trigger["approval_sha256"] = canonical_sha(trigger)
            trigger_path.write_text(json.dumps(trigger))
            trigger_path.with_suffix(".sha256").write_text(
                f"{file_sha(trigger_path)}  {trigger_path.name}\n"
            )
            with self.assertRaisesRegex(GateError, "every and only"):
                verify_sham_trigger(
                    trigger_path,
                    "D_SHAM_KB",
                    bundle_sha,
                    prereg_sha,
                    result_root,
                    events,
                )
            trigger["pending_sham_arms"] = ["D_SHAM_INTERP", "D_SHAM_KB"]
            trigger.pop("approved_by")
            trigger.pop("approval_sha256")
            trigger["approval_sha256"] = canonical_sha(trigger)
            trigger_path.write_text(json.dumps(trigger))
            trigger_path.with_suffix(".sha256").write_text(
                f"{file_sha(trigger_path)}  {trigger_path.name}\n"
            )
            with self.assertRaisesRegex(GateError, "lacks root approval"):
                verify_sham_trigger(
                    trigger_path,
                    "D_SHAM_KB",
                    bundle_sha,
                    prereg_sha,
                    result_root,
                    events,
                )


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import sys
import multiprocessing
import json
import tempfile
import threading
import unittest
from pathlib import Path

sys.path.insert(
    0,
    str(
        Path(__file__).resolve().parents[2]
        / "ledger"
    ),
)

from canonical_ledger import (  # noqa: E402
    CanonicalLedgerStore,
    EncodeCapError,
    POLICY,
)


def _small_policy() -> dict:
    return {
        "format_version": 1,
        "forward_caps": {
            "all_stage2": 10,
            "exploration": 10,
            "confirm": 0,
            "pilot_phase": {
                "smoke": 0,
                "M": 10,
                "D_main": 0,
                "D_sham": 0,
                "other_exploration": 0,
            },
        },
        "gpu_device_hours_cap": 1.0,
    }


def _reserve_from_process(directory: str, label: str, barrier, result_queue) -> None:
    coordinator = CanonicalLedgerStore(directory, policy=_small_policy())
    barrier.wait()
    try:
        coordinator.reserve(
            agent=f"agent-{label}",
            scope="exploration",
            phase="M",
            n_forward=6,
            n_new_input_images=6,
            purpose="multiprocess-cap-test",
            code_sha256="code",
            inputs_sha256="inputs",
            gpu_job_id=f"mock-{label}",
            gpu_device_hours_reserved=0.1,
            batch_id=f"process-batch-{label}",
        )
        outcome = "reserved"
    except EncodeCapError:
        outcome = "rejected"
    result_queue.put(outcome)


class CanonicalLedgerTests(unittest.TestCase):
    def test_historical_import_and_abandoned_reservation_are_charged(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = CanonicalLedgerStore(tmp, policy=POLICY)
            store.import_history(
                {
                    "batch_id": "legacy-182-test",
                    "scope": "exploration",
                    "n_forward": 182,
                    "gpu_device_hours": 1.323 / 3600,
                    "source_sha256": "legacy-sha",
                    "source_rows": 6,
                    "source_agents": ["S2C_forkenc"],
                }
            )
            store.reserve(
                agent="S2C_forkenc",
                scope="exploration",
                phase="M",
                n_forward=4,
                n_new_input_images=2,
                purpose="unit-test-abandoned",
                code_sha256="code",
                inputs_sha256="inputs",
                gpu_job_id="mock-job",
                gpu_device_hours_reserved=0.05,
                batch_id="abandoned",
            )
            snapshot = store.snapshot()["summary"]
            self.assertEqual(snapshot["total_forwards"], 186)
            self.assertEqual(snapshot["exploration_forwards"], 186)
            self.assertEqual(snapshot["phase_forwards"]["M"], 4)
            self.assertEqual(len(snapshot["unfinished_jobs"]), 1)
            self.assertEqual(
                snapshot["gpu_device_hours_used_or_reserved"],
                1.323 / 3600 + 0.05,
            )

    def test_code_policy_matches_canonical_json(self):
        policy_path = Path(__file__).resolve().parents[2] / "ledger" / "canonical_policy.json"
        self.assertEqual(json.loads(policy_path.read_text()), POLICY)

    def _pilot_store_with_successful_smoke(self, directory: str):
        store = CanonicalLedgerStore(directory, policy=POLICY)
        store.import_history({
            "batch_id": "pilot-history-182",
            "scope": "exploration",
            "n_forward": 182,
            "source_sha256": "history-sha",
        })
        bundle_sha = "b" * 64
        reservation = store.reserve(
            agent="S2C_forkenc_pilot_v1p",
            scope="exploration",
            phase="smoke",
            n_forward=54,
            n_new_input_images=54,
            purpose="dry-run smoke",
            code_sha256="c" * 64,
            inputs_sha256="d" * 64,
            gpu_job_id="cpu-dry-run",
            gpu_device_hours_reserved=0.05,
            batch_id="pilot-smoke",
            metadata={"arm": "SMOKE", "bundle_sha256": bundle_sha},
        )
        store.finish(
            batch_id=reservation["row"]["batch_id"],
            status="ok",
            gpu_device_hours_actual=0.01,
            result_metadata={
                "bundle_sha256": bundle_sha,
                "result_sha256": "e" * 64,
                "n_forward_completed": 54,
            },
        )
        return store, bundle_sha

    def test_d_sham_arm_cap_is_atomic_across_reservations(self):
        with tempfile.TemporaryDirectory() as tmp:
            store, bundle_sha = self._pilot_store_with_successful_smoke(tmp)

            def reserve(batch_id: str, count: int):
                return store.reserve(
                    agent="S2C_forkenc_pilot_v1p",
                    scope="exploration",
                    phase="D_sham",
                    n_forward=count,
                    n_new_input_images=count,
                    purpose="D sham arm cap test",
                    code_sha256="c" * 64,
                    inputs_sha256="d" * 64,
                    gpu_job_id="cpu-dry-run",
                    gpu_device_hours_reserved=0.05,
                    batch_id=batch_id,
                    metadata={
                        "arm": "D_SHAM_KB",
                        "bundle_sha256": bundle_sha,
                    },
                )

            reserve("sham-first", 676)
            with self.assertRaisesRegex(EncodeCapError, "cumulative forwards"):
                reserve("sham-over-cap", 25)
            self.assertEqual(
                store.snapshot()["summary"]["phase_arm_forwards"]["D_sham|D_SHAM_KB"],
                676,
            )

    def test_d_sham_arm_retry_limit_counts_failed_reservations(self):
        with tempfile.TemporaryDirectory() as tmp:
            store, bundle_sha = self._pilot_store_with_successful_smoke(tmp)
            for batch_id in ("sham-attempt-1", "sham-attempt-2"):
                reservation = store.reserve(
                    agent="S2C_forkenc_pilot_v1p",
                    scope="exploration",
                    phase="D_sham",
                    n_forward=300,
                    n_new_input_images=300,
                    purpose="D sham retry cap test",
                    code_sha256="c" * 64,
                    inputs_sha256="d" * 64,
                    gpu_job_id="cpu-dry-run",
                    gpu_device_hours_reserved=0.05,
                    batch_id=batch_id,
                    metadata={
                        "arm": "D_SHAM_INTERP",
                        "bundle_sha256": bundle_sha,
                    },
                )
                store.finish(
                    batch_id=batch_id,
                    status="failed",
                    gpu_device_hours_actual=0.01,
                )
            with self.assertRaisesRegex(EncodeCapError, "retry limit"):
                store.reserve(
                    agent="S2C_forkenc_pilot_v1p",
                    scope="exploration",
                    phase="D_sham",
                    n_forward=1,
                    n_new_input_images=1,
                    purpose="D sham retry cap test",
                    code_sha256="c" * 64,
                    inputs_sha256="d" * 64,
                    gpu_job_id="cpu-dry-run",
                    gpu_device_hours_reserved=0.05,
                    batch_id="sham-attempt-3",
                    metadata={
                        "arm": "D_SHAM_INTERP",
                        "bundle_sha256": bundle_sha,
                    },
                )

    def test_two_coordinators_concurrently_cannot_overreserve(self):
        with tempfile.TemporaryDirectory() as tmp:
            barrier = threading.Barrier(2)
            results: list[str] = []
            result_lock = threading.Lock()

            def attempt(label: str) -> None:
                coordinator = CanonicalLedgerStore(tmp, policy=_small_policy())
                barrier.wait()
                try:
                    coordinator.reserve(
                        agent=f"agent-{label}",
                        scope="exploration",
                        phase="M",
                        n_forward=6,
                        n_new_input_images=6,
                        purpose="concurrent-cap-test",
                        code_sha256="code",
                        inputs_sha256="inputs",
                        gpu_job_id=f"mock-{label}",
                        gpu_device_hours_reserved=0.1,
                        batch_id=f"batch-{label}",
                    )
                    outcome = "reserved"
                except EncodeCapError:
                    outcome = "rejected"
                with result_lock:
                    results.append(outcome)

            first = threading.Thread(target=attempt, args=("a",))
            second = threading.Thread(target=attempt, args=("b",))
            first.start()
            second.start()
            first.join(timeout=10)
            second.join(timeout=10)
            self.assertFalse(first.is_alive())
            self.assertFalse(second.is_alive())
            self.assertCountEqual(results, ["reserved", "rejected"])
            summary = CanonicalLedgerStore(
                tmp, policy=_small_policy()
            ).snapshot()["summary"]
            self.assertEqual(summary["total_forwards"], 6)
            self.assertEqual(summary["phase_forwards"]["M"], 6)

    def test_two_process_coordinators_share_the_same_atomic_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            context = multiprocessing.get_context("spawn")
            barrier = context.Barrier(2)
            result_queue = context.Queue()
            workers = [
                context.Process(
                    target=_reserve_from_process,
                    args=(tmp, label, barrier, result_queue),
                )
                for label in ("a", "b")
            ]
            for worker in workers:
                worker.start()
            for worker in workers:
                worker.join(timeout=20)
            self.assertTrue(all(not worker.is_alive() for worker in workers))
            self.assertEqual([worker.exitcode for worker in workers], [0, 0])
            outcomes = [result_queue.get(timeout=5) for _ in workers]
            self.assertCountEqual(outcomes, ["reserved", "rejected"])
            summary = CanonicalLedgerStore(
                tmp, policy=_small_policy()
            ).snapshot()["summary"]
            self.assertEqual(summary["total_forwards"], 6)
            self.assertEqual(summary["phase_forwards"]["M"], 6)

    def test_phase_caps_are_not_borrowable(self):
        with tempfile.TemporaryDirectory() as tmp:
            policy = _small_policy()
            policy["forward_caps"]["pilot_phase"]["M"] = 5
            store = CanonicalLedgerStore(tmp, policy=policy)
            kwargs = dict(
                agent="S2C_forkenc",
                scope="exploration",
                phase="M",
                n_forward=6,
                n_new_input_images=6,
                purpose="phase-cap-test",
                code_sha256="code",
                inputs_sha256="inputs",
                gpu_job_id="mock-phase",
                gpu_device_hours_reserved=0.1,
            )
            with self.assertRaises(EncodeCapError):
                store.reserve(**kwargs)
            self.assertEqual(store.snapshot()["summary"]["total_forwards"], 0)

    def test_confirmation_baseline_is_protected_without_allocation(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = CanonicalLedgerStore(tmp, policy=POLICY)
            store.import_history(
                {
                    "batch_id": "history",
                    "scope": "exploration",
                    "n_forward": 182,
                    "source_sha256": "sha",
                }
            )
            kwargs = dict(
                agent="S2H_confirm",
                scope="confirmation",
                phase="confirm",
                n_forward=2521,
                n_new_input_images=2521,
                purpose="confirm-baseline-cap-test",
                code_sha256="code",
                inputs_sha256="inputs",
                gpu_job_id="mock-confirm",
                gpu_device_hours_reserved=0.1,
            )
            with self.assertRaises(EncodeCapError):
                store.reserve(**kwargs)
            self.assertEqual(store.snapshot()["summary"]["confirmation_forwards"], 0)

    def test_root_allocation_is_atomic_and_bounded_by_remaining_total(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = CanonicalLedgerStore(tmp, policy=POLICY)
            store.import_history(
                {
                    "batch_id": "history",
                    "scope": "exploration",
                    "n_forward": 182,
                    "source_sha256": "sha",
                }
            )
            prereg_sha = "a" * 64
            with self.assertRaises(EncodeCapError):
                store.allocate_confirmation(
                    cap=9520,
                    approved_by="root",
                    prereg_sha256=prereg_sha,
                    pilot_closed=True,
                )
            allocated_cap = 9520 - 182
            allocation = store.allocate_confirmation(
                cap=allocated_cap,
                approved_by="root",
                prereg_sha256=prereg_sha,
                pilot_closed=True,
                allocation_id="root-confirm-allocation",
            )
            self.assertEqual(
                allocation["snapshot"]["confirmation_allocated_cap"],
                allocated_cap,
            )
            store.reserve(
                agent="S2H_confirm",
                scope="confirmation",
                phase="confirm",
                n_forward=2521,
                n_new_input_images=2521,
                purpose="confirm-extra-after-allocation",
                code_sha256="code",
                inputs_sha256="inputs",
                gpu_job_id="mock-confirm-allocated",
                gpu_device_hours_reserved=0.1,
            )
            summary = store.snapshot()["summary"]
            self.assertEqual(summary["confirmation_forwards"], 2521)
            self.assertEqual(summary["phase_caps"]["confirm"]["cap"], allocated_cap)
            self.assertEqual(summary["n_allocations"], 1)

    def test_allocation_requires_root_and_closed_pilot(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = CanonicalLedgerStore(tmp, policy=POLICY)
            with self.assertRaises(Exception):
                store.allocate_confirmation(
                    cap=2521,
                    approved_by="someone-else",
                    prereg_sha256="a" * 64,
                    pilot_closed=True,
                )
            with self.assertRaises(Exception):
                store.allocate_confirmation(
                    cap=2521,
                    approved_by="root",
                    prereg_sha256="a" * 64,
                    pilot_closed=False,
                )

    def test_exploration_is_closed_after_confirmation_allocation(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = CanonicalLedgerStore(tmp, policy=POLICY)
            store.import_history(
                {
                    "batch_id": "history",
                    "scope": "exploration",
                    "n_forward": 182,
                    "source_sha256": "sha",
                }
            )
            store.allocate_confirmation(
                cap=9520 - 182,
                approved_by="root",
                prereg_sha256="b" * 64,
                pilot_closed=True,
            )
            with self.assertRaisesRegex(Exception, "exploration reservations are closed"):
                store.reserve(
                    agent="S2C_forkenc",
                    scope="exploration",
                    phase="M",
                    n_forward=1,
                    n_new_input_images=1,
                    purpose="post-pilot-exploration-must-stop",
                    code_sha256="code",
                    inputs_sha256="inputs",
                    gpu_job_id="mock-after-allocation",
                    gpu_device_hours_reserved=0.1,
                )


if __name__ == "__main__":
    unittest.main()

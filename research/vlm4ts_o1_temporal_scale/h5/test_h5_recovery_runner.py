"""Negative run-control tests for the guarded H5 runner.

All grants, repositories, claims, inputs and outputs in this module are
temporary test fixtures. No private source root or live owner grant is used.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import signal
import subprocess
import tempfile
import unittest
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from unittest import mock

import numpy as np

import h5_recovery_runner as runner
import h5_recovery_policy as h5_policy
from test_h5_policy import _coarse as synthetic_coarse, _scorer_for as original_synthetic_scorer_for


def synthetic_scorer_for(*args, **kwargs):
    base, calls = original_synthetic_scorer_for(*args, **kwargs)

    def with_diagnostic_support(view):
        result = base(view)
        return result | {"diagnostic_mask": result["mask"].copy()}

    return with_diagnostic_support, calls


HERE = pathlib.Path(__file__).resolve().parent
BRANCH = "research/vlm4ts-o1-temporal-scale"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git(root: pathlib.Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


class SourceSealTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = pathlib.Path(self.tmp.name)
        self.project = self.root / "project"
        self.project.mkdir()

        for relative in runner.REQUIRED_SEAL_FILES:
            path = self.project / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(f"test-only sealed source: {relative}\n".encode())
        extra = self.project / "tracked-extra.txt"
        extra.write_text("committed test-only file\n", encoding="utf-8")

        self.protocol_path = self.project / runner.PROTOCOL_RELATIVE_PATH
        self.seal_path = self.project / runner.SEAL_RELATIVE_PATH
        self.files = {
            relative: sha256((self.project / relative).read_bytes())
            for relative in runner.REQUIRED_SEAL_FILES
        }
        self.cache_pins = {series: "d" * 64 for series in runner.SERIES}
        self.seal_path.write_text(
            json.dumps({
                "schema_version": runner.SEAL_SCHEMA,
                "files": self.files,
                "expected_cache_sha256": self.cache_pins,
            }, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        git(self.project, "init", "--initial-branch", BRANCH)
        git(self.project, "config", "user.name", "H5 unit test")
        git(self.project, "config", "user.email", "h5-unit-test@example.invalid")
        git(self.project, "add", "--all")
        git(self.project, "commit", "-m", "test-only sealed source")
        self.head = git(self.project, "rev-parse", "HEAD")

        self.auth = {
            "schema_version": runner.AUTH_SCHEMA,
            "authorized": True,
            "authorization_id": "unit-mock-grant",
            "owner_authorization_text": "unit-test-only owner evidence placeholder",
            "protocol_sha256": sha256(self.protocol_path.read_bytes()),
            "seal_sha256": sha256(self.seal_path.read_bytes()),
            "expected_git_head_sha": self.head,
            "remotely_pushed_commit_sha": self.head,
            "remote_branch": BRANCH,
            "series_ids": list(runner.SERIES),
            "watchdog": {"term_seconds": 900, "kill_after_seconds": 10},
        }
        self.auth_path = self.root / "owner-grant.json"
        self.write_auth()

    def write_auth(self):
        self.auth_path.write_text(json.dumps(self.auth), encoding="utf-8")

    @contextmanager
    def source_environment(self, *, remote_head: str | None = None):
        with ExitStack() as stack:
            for name, value in (
                ("PROJECT_ROOT", self.project),
                ("PROTOCOL_PATH", self.protocol_path),
                ("SEAL_PATH", self.seal_path),
                ("H4_SEAL_PATH", self.project / runner.H4_SEAL_RELATIVE_PATH),
                ("H4_HARNESS_PATH", self.project / runner.H4_HARNESS_RELATIVE_PATH),
            ):
                stack.enter_context(mock.patch.object(runner, name, value))
            stack.enter_context(mock.patch.object(
                runner, "_verify_h4_pin", return_value={"expected_cache_sha256": self.cache_pins},
            ))
            pushed = self.head if remote_head is None else remote_head
            stack.enter_context(mock.patch.object(runner, "_run_remote_head", return_value=pushed))
            yield

    def test_old_h5_grant_is_rejected_before_claim_or_scoring(self):
        self.auth["schema_version"] = "o1-h5-run-authorization-v1"
        self.write_auth()
        with self.source_environment(), self.assertRaises(runner.AuthorizationError):
            runner.verify_committed_seal(self.auth_path)
        self.assertEqual(runner.RUN_CLAIM_PATH.name, "h5_cpu_numerics_recovery_once.claim")
        self.assertNotEqual(runner.AUTH_SCHEMA, "o1-h5-run-authorization-v1")

    def test_valid_grant_requires_owner_watchdog_and_full_source_hashes(self):
        with self.source_environment():
            auth, head, protocol_sha, seal_sha = runner.verify_committed_seal(self.auth_path)
        self.assertEqual(auth["authorization_id"], "unit-mock-grant")
        self.assertEqual(head, self.head)
        self.assertEqual(protocol_sha, self.auth["protocol_sha256"])
        self.assertEqual(seal_sha, self.auth["seal_sha256"])

    def test_real_h4_pin_matches_committed_bytes_without_editing_h4(self):
        pinned = runner._verify_h4_pin()
        self.assertEqual(pinned["schema_version"], runner.H4_SEAL_SCHEMA)
        self.assertEqual(set(pinned["files"]), runner.H4_REQUIRED_PIN_FILES)
        before = {
            key: os.environ.get(key)
            for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
        }
        loaded = runner._import_pinned_h4_harness()
        after = {
            key: os.environ.get(key)
            for key in before
        }
        self.assertEqual(after, before)
        self.assertEqual(tuple(loaded.SERIES), runner.SERIES)

    def test_grant_without_owner_evidence_is_rejected(self):
        self.auth["owner_authorization_text"] = "  "
        with self.assertRaisesRegex(runner.AuthorizationError, "owner authorization"):
            runner.validate_authorization(
                self.auth, self.auth["protocol_sha256"], self.auth["seal_sha256"], self.head,
            )

    def test_grant_without_exact_external_watchdog_is_rejected(self):
        self.auth["watchdog"] = {"term_seconds": 900, "kill_after_seconds": 9}
        with self.assertRaisesRegex(runner.AuthorizationError, "watchdog"):
            runner.validate_authorization(
                self.auth, self.auth["protocol_sha256"], self.auth["seal_sha256"], self.head,
            )

    def test_working_source_hash_mismatch_is_rejected(self):
        relative = runner.METHOD_RELATIVE_PATH
        (self.project / relative).write_text("tampered test source\n", encoding="utf-8")
        git(self.project, "add", relative)
        git(self.project, "commit", "-m", "commit mismatched source test fixture")
        self.head = git(self.project, "rev-parse", "HEAD")
        self.auth["expected_git_head_sha"] = self.head
        self.auth["remotely_pushed_commit_sha"] = self.head
        self.write_auth()
        with self.source_environment():
            with self.assertRaisesRegex(runner.AuthorizationError, "working bytes differ"):
                runner.verify_committed_seal(self.auth_path)

    def test_remote_head_mismatch_is_rejected(self):
        with self.source_environment(remote_head="f" * 40):
            with self.assertRaisesRegex(runner.AuthorizationError, "remote branch head"):
                runner.verify_committed_seal(self.auth_path)

    def test_dirty_tracked_worktree_is_rejected(self):
        (self.project / "tracked-extra.txt").write_text("dirty tracked test file\n", encoding="utf-8")
        with self.source_environment():
            with self.assertRaisesRegex(runner.AuthorizationError, "tracked worktree must be clean"):
                runner.verify_committed_seal(self.auth_path)


def good_counts(**overrides):
    values = {
        "verify_actions": 1,
        "anchor_j_count": 1,
        "pair_verified_components": 1,
        "fine_added_intervals": 1,
    }
    values.update(overrides)
    return values


def synthetic_parity_record(view: int, passed: bool = True) -> dict[str, object]:
    checks = {}
    for name in runner.REQUIRED_PARITY_CHECKS:
        check = {
            "shape_exact": True,
            "dtype_exact": True,
            "finite_exact": True,
            "max_abs": 0.0,
            "pass": passed,
        }
        if name == "pixel_to_time_projection":
            check["mask_exact"] = True
        checks[name] = check
    return {
        "view": int(view),
        "pass": passed,
        "checks": checks,
        "source": {
            "p0_harness_sha256": runner.P0_SOURCE_SHA256,
            "map_function": "score_windows",
            "vector_function": "window_vectors",
            "projection_function": "local_stitch_align",
            "branch_diagnostics_are_official": False,
        },
    }


class MetadataPersistenceTests(unittest.TestCase):
    def test_scalar_hashes_and_scientific_metadata_survive_key_names(self):
        metadata = {
            "raw_query_min": -1.25,
            "fine_added_intervals": 2,
            "coarse_tau_primary": 0.5,
            "acquired_mask_sha256": "a" * 64,
            "labels_read": 5,
        }
        self.assertEqual(runner._safe_record(metadata), metadata)

    def test_score_arrays_are_rejected_instead_of_silently_dropped(self):
        with self.assertRaisesRegex(runner.RunBlocked, "numeric arrays"):
            runner._safe_record({"raw_score": np.arange(4, dtype=np.float64)})

    def test_integer_lists_are_limited_to_fixed_index_and_shape_fields(self):
        self.assertEqual(runner._safe_record({"paid_views": [1, 3, 8]})["paid_views"], [1, 3, 8])
        self.assertEqual(runner._safe_record({"fixed_views": [1, 3, 8]})["fixed_views"], [1, 3, 8])
        with self.assertRaisesRegex(runner.RunBlocked, "fixed indices and shapes"):
            runner._safe_record({"counts": [1, 3, 8]})

    def test_compact_prelabel_result_keeps_additional_scalar_and_hash_fields(self):
        summary = {
            **good_counts(),
            "raw_query_min": -1.0,
            "raw_query_median": 0.25,
            "raw_query_max": 2.0,
            "acquired_mask_sha256": "b" * 64,
        }
        result = {
            "prelabel_status": "PASS",
            "prelabel_summary": summary,
            "policies": {"G3m": {"status": "COMPLETE"}},
        }
        compact = runner._compact_prelabel_result(result)
        for key in ("raw_query_min", "raw_query_median", "raw_query_max", "acquired_mask_sha256"):
            self.assertEqual(compact["prelabel_summary"][key], summary[key])


class RuntimeThreadTests(unittest.TestCase):
    def test_checks_h4_thread_settings_without_second_interop_setter_call(self):
        class TorchLike:
            def set_num_threads(self, _count):
                raise AssertionError("runner must not reconfigure a loaded runtime")

            def set_num_interop_threads(self, _count):
                raise AssertionError("interop threads are configured by the H4 loader exactly once")

            @staticmethod
            def get_num_threads():
                return 4

            @staticmethod
            def get_num_interop_threads():
                return 4

            cuda = SimpleNamespace(is_available=lambda: False)

        runner._configure_runtime_threads((TorchLike(), object(), object(), pathlib.Path("/test-only")))

    def test_blocks_if_loaded_runtime_is_not_four_thread_cpu_only(self):
        class TorchLike:
            @staticmethod
            def get_num_threads():
                return 4

            @staticmethod
            def get_num_interop_threads():
                return 3

            cuda = SimpleNamespace(is_available=lambda: False)

        with self.assertRaisesRegex(runner.RunBlocked, "four CPU threads"):
            runner._configure_runtime_threads((TorchLike(), object(), object(), pathlib.Path("/test-only")))


class ParityEvidenceTests(unittest.TestCase):
    def test_requires_full_p0_source_checks_and_exact_charged_call_sequence(self):
        class Scorer:
            def __init__(self):
                self.parity_records = [synthetic_parity_record(view) for view in range(8)]

        evidence = runner._check_scorer_parity(
            Scorer(), "A3Benchmark-TS2", list(range(8)), list(range(8)),
        )
        self.assertEqual(evidence["checked_view_count"], 8)

        incomplete = Scorer()
        incomplete.parity_records[0]["checks"].pop("fused_after_resize")
        with self.assertRaisesRegex(runner.RunBlocked, "checks are incomplete"):
            runner._check_scorer_parity(
                incomplete, "A3Benchmark-TS2", list(range(8)), list(range(8)),
            )

        numerically_failed = Scorer()
        numerically_failed.parity_records[0]["checks"]["official_window_vector"]["max_abs"] = 1.1e-6
        with self.assertRaisesRegex(runner.RunBlocked, "exceeds tolerance"):
            runner._check_scorer_parity(
                numerically_failed, "A3Benchmark-TS2", list(range(8)), list(range(8)),
            )

        mismatched_charge = Scorer()
        with self.assertRaisesRegex(runner.RunBlocked, "exactly follow the paid-view ledger"):
            runner._check_scorer_parity(
                mismatched_charge, "A3Benchmark-TS2", list(range(8)), [*range(7), 9],
            )


class RunnerBarrierTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = pathlib.Path(self.tmp.name)
        self.project = self.root / "project"
        self.source = self.root / "fixed-input-root"
        self.project.mkdir()
        self.source.mkdir()
        self.output_parent = self.root / "outputs"
        self.output_parent.mkdir()
        self.claim = self.source / "h5_cpu_numerics_recovery_once.claim"
        self.output = self.output_parent / "run-1"
        self.auth = {
            "authorization_id": "unit-mock-grant",
            "owner_authorization_text": "unit-test-only placeholder",
        }

    def _modules(self, *, stage_failure: str | None = None, statuses=None, counts=None):
        partials = {}
        labels_called = []
        eval_called = []
        statuses = statuses or {}
        counts = counts or {}

        class Scoring:
            def load_preflight(self, deadline, seal, on_record=None):
                if stage_failure == "term":
                    runner._term_signal_handler(signal.SIGTERM, None)
                records = {}
                for series in runner.SERIES:
                    record = {"geometry_status": "PASS", "series_id": series, "T": 1680}
                    records[series] = record
                    if on_record:
                        on_record(series, record)
                    if stage_failure == "geometry" and series == runner.SERIES[0]:
                        raise runner.RunBlocked("injected geometry failure")
                return records

            def load_runtime(self):
                return (object(), object(), object(), object())

            def validate_caches(self, records, runtime, deadline, on_record=None):
                for series in runner.SERIES:
                    record = {"cache_status": "PASS"}
                    if on_record:
                        on_record(series, record)
                    if stage_failure == "cache" and series == runner.SERIES[0]:
                        raise runner.RunBlocked("injected cache validation failure")
                return {series: {"cache_status": "PASS"} for series in runner.SERIES}

            def make_scorer(self, record, runtime, deadline):
                if stage_failure == "parity" and record["series_id"] == runner.SERIES[0]:
                    raise runner.RunBlocked("injected source score parity failure")
                calls = 0
                def scorer(view):
                    nonlocal calls
                    calls += 1
                    parity_pass = not (stage_failure == "score9" and calls == 9)
                    scorer.parity_records.append(synthetic_parity_record(int(view), parity_pass))
                    if not parity_pass:
                        raise runner.RunBlocked("injected ninth-view parity failure")
                    return {"test_only_score": float(view)}
                scorer.parity_records = []
                return scorer

        class Policy:
            def run_series(self, record, scorer, deadline, on_progress=None):
                series = record["series_id"]
                for view in range(runner.INITIAL_ANCHOR_VIEWS):
                    if on_progress:
                        on_progress({
                            "series_id": series,
                            "policy": "B",
                            "event": "paid_view_charged",
                            "view": view,
                            "paid_views": list(range(view + 1)),
                            "actions": [],
                            "view_roles": {str(item): "new_anchor" for item in range(view + 1)},
                        })
                    scorer(view)
                if stage_failure == "score9" and on_progress:
                    on_progress({
                        "series_id": series,
                        "policy": "B",
                        "event": "paid_view_charged",
                        "view": runner.INITIAL_ANCHOR_VIEWS,
                        "paid_views": list(range(runner.INITIAL_ANCHOR_VIEWS + 1)),
                        "actions": [{"type": "new", "view": runner.INITIAL_ANCHOR_VIEWS}],
                        "view_roles": {
                            str(item): "new_anchor"
                            for item in range(runner.INITIAL_ANCHOR_VIEWS + 1)
                        },
                    })
                    scorer(runner.INITIAL_ANCHOR_VIEWS)
                status = statuses.get(series, "COMPLETE")
                summary = good_counts(**counts.get(series, {}))
                if summary["verify_actions"] == 0:
                    status = "H5_NO_ACTION_FOR_SERIES"
                if status == "H5_NO_ACTION_FOR_SERIES":
                    summary["verify_actions"] = 0
                summary["prelabel_status"] = status
                arms = {}
                for name in runner.REQUIRED_ARM_NAMES:
                    arms[name] = {
                        "raw": np.zeros(1680, dtype=np.float64),
                        "post": np.zeros(1680, dtype=np.float64),
                        "fine": np.full(1680, np.nan, dtype=np.float64),
                        "observed_mask": np.zeros(1680, dtype=bool),
                        "alerts": {
                            key: np.zeros(1680, dtype=bool)
                            for key in runner.REQUIRED_ALERT_KEYS
                        },
                    }
                policies = {
                    name: {"name": name, "status": "COMPLETE"}
                    for name in runner.REQUIRED_ARM_NAMES
                }
                if status == "NOT_COMPARABLE":
                    policies["G3m"]["status"] = "NOT_COMPARABLE"
                result = {
                    "T": 1680,
                    "arms": arms,
                    "coverage_masks": {
                        name: np.zeros(1680, dtype=bool)
                        for name in runner.REQUIRED_COVERAGE_MASKS
                    },
                    "prelabel_status": status,
                    "prelabel_summary": summary,
                    "policies": policies,
                    "metadata": {"series_id": series, "test_only": True},
                }
                partials[series] = result
                return result

        class Evaluation:
            def evaluate_all(self, scored, labels, evaluation, output):
                eval_called.append((tuple(scored), tuple(labels)))
                return {"decision": "UNIT_MOCK_EVALUATED", "series_count": len(scored)}

        def load_labels(raw_root, *, expected_lengths, on_label_access=None):
            labels_called.append("called")
            self.assertEqual(set(expected_lengths), set(runner.SERIES))
            for series in runner.SERIES:
                if on_label_access:
                    on_label_access(series)
            return {series: object() for series in runner.SERIES}

        return SimpleNamespace(
            scoring=Scoring(), policy=Policy(), evaluation=Evaluation(),
            labels=load_labels, partials=partials, labels_called=labels_called,
            eval_called=eval_called,
        )

    def _actual_policy_modules(self, *, fail_on_scorer_call: int | None = None):
        """Compose the real label-free policy engine with synthetic-only inputs."""
        coarse = synthetic_coarse()
        labels_called = []
        scorer_calls: dict[str, int] = {}

        class TorchLike:
            @staticmethod
            def get_num_threads():
                return 4

            @staticmethod
            def get_num_interop_threads():
                return 4

            cuda = SimpleNamespace(is_available=lambda: False)

        class Scoring:
            def load_preflight(self, deadline, seal, on_record=None):
                records = {}
                for series in runner.SERIES:
                    geometry = h5_policy.build_geometry(coarse, 237, series, 1680)
                    record = {
                        "series": series,
                        "series_id": series,
                        "T": 1680,
                        "nA": 25,
                        "nB": 237,
                        "coarse": coarse.copy(),
                        "geometry": geometry,
                        "memory": {"positions": geometry["memory_exclusion"]["memory_positions"]},
                    }
                    records[series] = record
                    if on_record:
                        on_record(series, {
                            "series_id": series,
                            "source_status": "UNIT_SYNTHETIC",
                            "geometry_status": "PASS",
                            "T": 1680,
                        })
                return records

            @staticmethod
            def load_runtime():
                return (TorchLike(), object(), object(), pathlib.Path("/unit-test-only"))

            def validate_caches(self, records, runtime, deadline, on_record=None):
                checked = {}
                for series in runner.SERIES:
                    checked[series] = {"cache_status": "UNIT_SYNTHETIC", "sha256": "a" * 64}
                    if on_record:
                        on_record(series, checked[series])
                return checked

            def make_scorer(self, record, runtime, deadline):
                base, calls = synthetic_scorer_for(record["geometry"], record["coarse"])
                series = record["series"]
                scorer_calls[series] = 0

                def scorer(view):
                    scorer_calls[series] += 1
                    call_number = scorer_calls[series]
                    if call_number == fail_on_scorer_call:
                        scorer.parity_records.append({
                            **synthetic_parity_record(int(view), False),
                            "test_only_failure": True,
                        })
                        raise runner.RunBlocked("injected synthetic source parity failure")
                    result = base(view)
                    scorer.parity_records.append(synthetic_parity_record(int(view)))
                    return result

                scorer.parity_records = []
                return scorer

        class Evaluation:
            def evaluate_all(self, *args, **kwargs):
                raise AssertionError("synthetic no-action integration must stop before evaluation")

        def load_labels(*args, **kwargs):
            labels_called.append("called")
            raise AssertionError("synthetic no-action integration must not read labels")

        return SimpleNamespace(
            scoring=Scoring(),
            policy=h5_policy,
            evaluation=Evaluation(),
            labels=load_labels,
            labels_called=labels_called,
            scorer_calls=scorer_calls,
        )

    @contextmanager
    def _run_environment(self, modules, *, output=None, auth_error=None):
        output = self.output if output is None else output
        with ExitStack() as stack:
            stack.enter_context(mock.patch.object(runner, "PROJECT_ROOT", self.project))
            stack.enter_context(mock.patch.object(runner, "SOURCE_ROOT", self.source))
            stack.enter_context(mock.patch.object(runner, "RUN_CLAIM_PATH", self.claim))
            stack.enter_context(mock.patch.object(runner, "_read_live_seal", return_value={
                "schema_version": runner.SEAL_SCHEMA,
                "expected_cache_sha256": {series: "d" * 64 for series in runner.SERIES},
            }))
            if auth_error is None:
                stack.enter_context(mock.patch.object(
                    runner, "verify_committed_seal",
                    return_value=(self.auth, "a" * 40, "b" * 64, "c" * 64),
                ))
            else:
                stack.enter_context(mock.patch.object(runner, "verify_committed_seal", side_effect=auth_error))
            stack.enter_context(mock.patch.object(runner, "_load_h5_modules", return_value=modules))
            stack.enter_context(mock.patch.object(
                runner, "_import_pinned_h4_harness",
                return_value=SimpleNamespace(_load_five_labels=modules.labels),
            ))
            stack.enter_context(mock.patch.object(runner, "_peak_memory_bytes", return_value=0))
            stack.enter_context(mock.patch.object(runner, "WALL_CAP_SECONDS", 900))
            yield output

    def test_no_auth_cli_never_touches_output_claim_or_pipeline(self):
        modules = self._modules()
        with mock.patch.object(runner, "run_authorized") as run:
            self.assertNotEqual(runner.main([]), 0)
            self.assertNotEqual(runner.main(["run", "--out", str(self.output)]), 0)
        run.assert_not_called()
        self.assertFalse(self.output.exists())
        self.assertFalse(self.claim.exists())
        self.assertEqual(modules.labels_called, [])

    def test_authorization_denial_precedes_output_claim_and_private_pipeline(self):
        modules = self._modules()
        with self._run_environment(modules, auth_error=runner.AuthorizationError("mock denial")):
            with self.assertRaisesRegex(runner.AuthorizationError, "mock denial"):
                runner.run_authorized(self.root / "grant.json", self.output)
        self.assertFalse(self.output.exists())
        self.assertFalse(self.claim.exists())
        self.assertEqual(modules.labels_called, [])

    def test_output_reuse_and_private_output_paths_are_rejected_before_claim(self):
        modules = self._modules()
        reused = self.output_parent / "existing"
        reused.mkdir()
        with self._run_environment(modules):
            with self.assertRaisesRegex(runner.RunBlocked, "never reused"):
                runner.run_authorized(self.root / "grant.json", reused)
            for private_path in (self.project / "private-output", self.source / "private-output"):
                with self.assertRaisesRegex(runner.RunBlocked, "outside"):
                    runner.run_authorized(self.root / "grant.json", private_path)
        self.assertFalse(self.claim.exists())
        self.assertEqual(modules.labels_called, [])

    def test_geometry_cache_and_score_parity_failures_stop_before_labels_and_keep_claim(self):
        for stage in ("geometry", "cache", "parity"):
            with self.subTest(stage=stage):
                self.setUp()
                modules = self._modules(stage_failure=stage)
                with self._run_environment(modules):
                    code = runner.run_authorized(self.root / "grant.json", self.output)
                self.assertEqual(code, runner.TECH_BLOCKED_EXIT)
                self.assertTrue(self.claim.is_file())
                self.assertEqual(modules.labels_called, [])
                failure = json.loads((self.output / "partial_failure.json").read_text())
                self.assertEqual(failure["status"], "H5_TECH_BLOCKED")
                self.assertEqual(failure["labels_read"], 0)
                self.assertEqual(failure["new_encodes"], 0)
                self.assertFalse(failure["retry_allowed"])
                self.assertTrue(failure["traceback"])
                self.assertGreaterEqual(failure["elapsed_seconds"], 0)
                self.assertEqual(failure["peak_memory_bytes"], 0)
                self.assertIn(failure["stage"], {
                    "all_five_source_geometry_preflight",
                    "cpu_runtime_and_cache_validation",
                    "all_five_no_label_scoring_policy_preflight",
                })
                saved_claim = self.claim.read_bytes()
                retry_output = self.output_parent / "run-2"
                with self._run_environment(modules):
                    with self.assertRaisesRegex(runner.RunBlocked, "claim already exists"):
                        runner.run_authorized(self.root / "grant.json", retry_output)
                self.assertFalse(retry_output.exists())
                self.assertEqual(self.claim.read_bytes(), saved_claim)
                self.assertEqual(modules.labels_called, [])

    def test_not_comparable_stops_labels_as_identification_blocked(self):
        modules = self._modules(statuses={runner.SERIES[2]: "NOT_COMPARABLE"})
        with self._run_environment(modules):
            code = runner.run_authorized(self.root / "grant.json", self.output)
        self.assertEqual(code, runner.DOMAIN_STOP_EXIT)
        manifest = json.loads((self.output / "run_manifest.json").read_text())
        self.assertEqual(manifest["status"], "H5_IDENTIFICATION_BLOCKED")
        self.assertEqual(manifest["labels_read"], 0)
        self.assertEqual(modules.labels_called, [])
        self.assertTrue(self.claim.is_file())

    def test_missing_one_fixed_control_blocks_labels(self):
        modules = self._modules()
        original_run = modules.policy.run_series

        def missing_control(record, scorer, deadline, on_progress=None):
            result = original_run(record, scorer, deadline, on_progress=on_progress)
            result["arms"].pop("SOFT_NMS")
            return result

        modules.policy.run_series = missing_control
        with self._run_environment(modules):
            code = runner.run_authorized(self.root / "grant.json", self.output)
        self.assertEqual(code, runner.TECH_BLOCKED_EXIT)
        self.assertEqual(modules.labels_called, [])
        failure = json.loads((self.output / "partial_failure.json").read_text())
        self.assertIn("exact fixed 23-arm roster", failure["error"])
        self.assertEqual(failure["labels_read"], 0)

    def test_ninth_paid_view_and_failed_parity_are_persisted_before_tech_stop(self):
        modules = self._modules(stage_failure="score9")
        with self._run_environment(modules):
            code = runner.run_authorized(self.root / "grant.json", self.output)
        self.assertEqual(code, runner.TECH_BLOCKED_EXIT)
        self.assertEqual(modules.labels_called, [])
        self.assertTrue(self.claim.is_file())
        failure = json.loads((self.output / "partial_failure.json").read_text())
        series_progress = failure["policy_progress"][runner.SERIES[0]]
        charged = [event for event in series_progress if event["event"] == "paid_view_charged"]
        self.assertEqual(len(charged), runner.INITIAL_ANCHOR_VIEWS + 1)
        self.assertEqual(len(charged[-1]["paid_views"]), runner.INITIAL_ANCHOR_VIEWS + 1)
        self.assertFalse(failure["score_parity_records"][runner.SERIES[0]][-1]["pass"])
        self.assertEqual(failure["labels_read"], 0)

    def test_outer_term_handler_writes_terminal_partial_after_claim(self):
        modules = self._modules(stage_failure="term")
        with self._run_environment(modules):
            with mock.patch.object(signal, "signal", wraps=signal.signal) as set_signal:
                code = runner.run_authorized(self.root / "grant.json", self.output)
                self.assertTrue(any(
                    call.args[0] == signal.SIGTERM and call.args[1] is runner._term_signal_handler
                    for call in set_signal.call_args_list
                ))
        self.assertEqual(code, runner.TECH_BLOCKED_EXIT)
        self.assertTrue(self.claim.is_file())
        self.assertEqual(modules.labels_called, [])
        failure = json.loads((self.output / "partial_failure.json").read_text())
        self.assertIn("outer TERM watchdog", failure["error"])
        self.assertEqual(failure["labels_read"], 0)
        self.assertFalse(failure["retry_allowed"])

    def test_zero_verify_or_anchor_j_stops_labels_as_no_action(self):
        for per_series in (
            {series: {"verify_actions": 0, "anchor_j_count": 1, "pair_verified_components": 0, "fine_added_intervals": 0}
             for series in runner.SERIES},
            {series: {"verify_actions": 1, "anchor_j_count": 0, "pair_verified_components": 0, "fine_added_intervals": 0}
             for series in runner.SERIES},
        ):
            with self.subTest(counters=per_series[runner.SERIES[0]]):
                self.setUp()
                modules = self._modules(counts=per_series)
                with self._run_environment(modules):
                    code = runner.run_authorized(self.root / "grant.json", self.output)
                self.assertEqual(code, runner.DOMAIN_STOP_EXIT)
                manifest = json.loads((self.output / "run_manifest.json").read_text())
                self.assertEqual(manifest["status"], "H5_NO_ACTION")
                self.assertEqual(manifest["labels_read"], 0)
                self.assertEqual(modules.labels_called, [])

    def test_no_pair_verified_component_or_no_fine_increment_stops_before_labels(self):
        cases = (
            {series: {"verify_actions": 1, "anchor_j_count": 1, "pair_verified_components": 0, "fine_added_intervals": 1}
             for series in runner.SERIES},
            {series: {"verify_actions": 1, "anchor_j_count": 1, "pair_verified_components": 1, "fine_added_intervals": 0}
             for series in runner.SERIES},
        )
        for per_series in cases:
            with self.subTest(counters=per_series[runner.SERIES[0]]):
                self.setUp()
                modules = self._modules(counts=per_series)
                with self._run_environment(modules):
                    code = runner.run_authorized(self.root / "grant.json", self.output)
                self.assertEqual(code, runner.DOMAIN_STOP_EXIT)
                manifest = json.loads((self.output / "run_manifest.json").read_text())
                self.assertEqual(manifest["status"], "H5_NO_INCREMENT")
                self.assertEqual(manifest["labels_read"], 0)
                self.assertEqual(modules.labels_called, [])

    def test_only_exact_five_labels_open_after_persisted_no_label_gate(self):
        modules = self._modules()

        def labels_loader(raw_root, *, expected_lengths, on_label_access=None):
            saved = json.loads((self.output / "no_label_preflight.json").read_text())
            self.assertEqual(saved["labels_read"], 0)
            self.assertEqual(set(saved["series"]), set(runner.SERIES))
            modules.labels_called.append("called")
            for series in runner.SERIES:
                on_label_access(series)
            return {series: object() for series in runner.SERIES}

        modules.labels = labels_loader
        with self._run_environment(modules):
            code = runner.run_authorized(self.root / "grant.json", self.output)
        self.assertEqual(code, 0)
        self.assertEqual(modules.labels_called, ["called"])
        self.assertEqual(modules.eval_called, [(tuple(runner.SERIES), tuple(runner.SERIES))])
        manifest = json.loads((self.output / "run_manifest.json").read_text())
        self.assertEqual(manifest["labels_read"], len(runner.SERIES))
        self.assertEqual(manifest["label_series_accessed"], list(runner.SERIES))
        self.assertEqual(manifest["new_encodes"], 0)
        self.assertEqual(manifest["status"], "H5_EXPLORATORY_CPU_RUN_COMPLETE")
        no_label = json.loads((self.output / "no_label_preflight.json").read_text())
        self.assertEqual(len(no_label["score_parity"][runner.SERIES[0]]["records"]), runner.INITIAL_ANCHOR_VIEWS)
        self.assertEqual(no_label["labels_read"], 0)
        self.assertTrue(self.claim.is_file())

    def test_real_policy_engine_integrates_all_five_synthetic_series_before_no_action_stop(self):
        modules = self._actual_policy_modules()
        with self._run_environment(modules):
            code = runner.run_authorized(self.root / "grant.json", self.output)

        self.assertEqual(code, runner.DOMAIN_STOP_EXIT)
        self.assertEqual(modules.labels_called, [])
        self.assertTrue(self.claim.is_file())
        terminal = json.loads((self.output / "terminal_stop.json").read_text())
        self.assertEqual(terminal["labels_read"], 0)
        self.assertEqual(terminal["new_encodes"], 0)
        self.assertEqual(terminal["retry_allowed"], False)
        self.assertEqual(set(terminal["prelabel_records"]), set(runner.SERIES))
        for series in runner.SERIES:
            with self.subTest(series=series):
                prelabel = terminal["prelabel_records"][series]
                self.assertEqual(prelabel["control_validation"]["arm_count"], 23)
                self.assertGreaterEqual(prelabel["score_parity"]["checked_view_count"], 8)
                self.assertEqual(prelabel["prelabel_summary"]["verify_actions"], 0)

        totals = terminal["terminal_summary"]["totals"]
        if totals["verify_actions"] == 0 or totals["anchor_j_count"] == 0:
            expected_stop = "H5_NO_ACTION"
        elif totals["pair_verified_components"] == 0 or totals["fine_added_intervals"] == 0:
            expected_stop = "H5_NO_INCREMENT"
        else:
            self.fail("the fixed synthetic fixture was expected to stop before the label barrier")
        self.assertEqual(terminal["status"], expected_stop)
        self.assertEqual(terminal["terminal_summary"]["labels_read"], 0)

    def test_real_policy_engine_persists_ninth_paid_view_before_synthetic_parity_failure(self):
        modules = self._actual_policy_modules(fail_on_scorer_call=9)
        with self._run_environment(modules):
            code = runner.run_authorized(self.root / "grant.json", self.output)

        self.assertEqual(code, runner.TECH_BLOCKED_EXIT)
        self.assertEqual(modules.labels_called, [])
        self.assertTrue(self.claim.is_file())
        failure = json.loads((self.output / "partial_failure.json").read_text())
        events = failure["policy_progress"][runner.SERIES[0]]
        paid = [event for event in events if event["event"] == "paid_view_charged"]
        self.assertEqual(len(paid), 9)
        self.assertEqual(paid[-1]["policy"], "B")
        self.assertEqual(len(paid[-1]["paid_views"]), 9)
        parity = failure["score_parity_records"][runner.SERIES[0]]
        self.assertFalse(parity[-1]["pass"])
        self.assertEqual(failure["labels_read"], 0)
        self.assertFalse(failure["retry_allowed"])

    def test_one_zero_verify_series_is_retained_when_batch_has_other_actions(self):
        series = runner.SERIES[0]
        modules = self._modules(
            statuses={series: "H5_NO_ACTION_FOR_SERIES"},
            counts={series: {
                "verify_actions": 0,
                "anchor_j_count": 1,
                "pair_verified_components": 0,
                "fine_added_intervals": 0,
            }},
        )
        with self._run_environment(modules):
            code = runner.run_authorized(self.root / "grant.json", self.output)
        self.assertEqual(code, runner.SUCCESS_EXIT)
        manifest = json.loads((self.output / "run_manifest.json").read_text())
        self.assertEqual(manifest["labels_read"], len(runner.SERIES))
        no_label = json.loads((self.output / "no_label_preflight.json").read_text())
        self.assertEqual(no_label["series"][series]["prelabel_status"], "H5_NO_ACTION_FOR_SERIES")
        self.assertEqual(no_label["series"][series]["prelabel_summary"]["verify_actions"], 0)
        self.assertEqual(no_label["totals"]["verify_actions"], len(runner.SERIES) - 1)


if __name__ == "__main__":
    unittest.main()

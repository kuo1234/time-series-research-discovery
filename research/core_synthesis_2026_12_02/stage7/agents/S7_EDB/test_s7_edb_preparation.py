from __future__ import annotations

import hashlib
import csv
from datetime import datetime, timedelta, timezone
import json
import os
import shutil
import subprocess
import sys
import tempfile
import inspect
import urllib.error
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import build_s7_edb_roster as roster_builder
import edb_annotation_core as core
import edb_s7_label_converter as converter
import run_s7_edb_audit as audit
import s7_edb_custody_evaluator as evaluator
import s7_edb_custody_permission_check as permission_check
import s7_edb_signal_exporter as exporter
import s7_edb_unseal_orchestrator as orchestrator


def _token(index: int) -> str:
    return "EDB-HMAC-SHA256:" + f"{index:064x}"


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _save_npy(path: Path, values: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        np.save(stream, values, allow_pickle=False)
    return _sha(path)


def _parser_provenance() -> dict[str, str]:
    return {
        "parser": "edb_annotation_core.parse_record",
        "codebook_sha256": "a" * 64,
        "annotation_core_sha256": "b" * 64,
        "converter_sha256": "c" * 64,
    }


def _label_disposition(token: str, disposition: str = "INCLUDE", reason: str | None = None):
    categories = [] if reason is None else [reason]
    return {
        "record_token": token,
        "disposition": disposition,
        "reason_category": reason,
        "reason_categories": categories,
        "parser_provenance": _parser_provenance(),
    }


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")


def _orchestrator_prerequisites(root: Path) -> dict[str, Path | dict]:
    repository = root / "repo"
    repository.mkdir(parents=True)
    dependency_paths = {}
    dependency_roles = {}
    source_paths = {
        "streaming_scorer": None,
        "renderer": None,
        "b0_reference": None,
        "converter": Path(converter.__file__),
        "codebook": Path(converter.__file__).with_name("edb_s7_codebook_v1.json"),
        "annotation_core": Path(core.__file__),
        "custody_evaluator": Path(evaluator.__file__),
        "s4_metrics": (
            Path(__file__).resolve().parents[3] / "stage4" / "harness" / "s4_metrics.py"
        ),
        "signal_exporter": Path(exporter.__file__),
        "custody_permission_test": Path(permission_check.__file__),
    }
    for role, source in source_paths.items():
        target = repository / "deps" / f"{role}.artifact"
        target.parent.mkdir(parents=True, exist_ok=True)
        if source is None:
            target.write_text(f"synthetic {role}\n", encoding="utf-8")
        else:
            shutil.copyfile(source, target)
        digest = _sha(target)
        dependency_paths[target.relative_to(repository).as_posix()] = digest
        dependency_roles[role] = digest
    dependency_hashes = dependency_paths
    permission_receipt = {
        "schema_version": "S7_EDB_CUSTODY_BOUNDARY_V1",
        "status": "SAME_IDENTITY_LIMITATION",
        "annotation_directory_read_denied_to_model": False,
        "performed_at_utc": "2026-12-10T00:00:00Z",
        "permission_test_command_sha256": "4" * 64,
        "permission_test_tool_sha256": dependency_roles["custody_permission_test"],
        "annotation_directory_acl_sha256": "5" * 64,
        "same_account_or_agent": True,
        "same_identity_disclosed": True,
        "same_identity_compensating_controls_verified": True,
        "directory_open_succeeded": True,
        "directory_list_succeeded": True,
        "directory_open_errno": None,
        "directory_list_errno": None,
        "annotation_directory_path_sha256": "6" * 64,
    }
    permission_receipt_path = repository / "deps" / "custody-permission-receipt.json"
    _write_json(permission_receipt_path, permission_receipt)
    permission_receipt_rel = permission_receipt_path.relative_to(repository).as_posix()
    permission_receipt_sha256 = _sha(permission_receipt_path)
    dependency_hashes[permission_receipt_rel] = permission_receipt_sha256
    scorer_sha = dependency_roles["streaming_scorer"]
    final_commit = "a" * 40
    phase1_result = {
        "schema": "s7-a4-phase1-result-v1",
        "outer": {"summary": {"decision": "POSITIVE_SMALL"}},
        "final": {"combination": "COMB", "selected": {"combination": "COMB"}},
    }
    phase1_result_path = repository / "phase1-result.json"
    _write_json(phase1_result_path, phase1_result)
    phase1_result_sha256 = _sha(phase1_result_path)
    mdd_receipt = {
        "schema_version": "S7_EDB_MDD_V1",
        "effective_edb_groups": 62,
        "dev_artifact_sha256": phase1_result_sha256,
    }
    mdd_receipt_path = repository / "mdd-receipt.json"
    _write_json(mdd_receipt_path, mdd_receipt)
    eligibility = {
        "schema_version": orchestrator.ELIGIBILITY_SCHEMA,
        "first_complete_dev_run": {
            "complete": True,
            "run_ordinal": 1,
            "all_expected_folds_complete": True,
            "classification": "POSITIVE_SMALL",
            "run_id": "synthetic-first-complete-run",
            "runner_sha256": "d" * 64,
        },
        "final_combination": {
            "is_b0": False,
            "arm_name": "COMB",
            "combination": "COMB",
            "commit_sha": final_commit,
            "leave_one_out_arms": [],
        },
    }
    final_freeze = {
        "schema_version": orchestrator.FINAL_FREEZE_SCHEMA,
        "status": "FROZEN",
        "final_combination": {
            "is_b0": False,
            "arm_name": "COMB",
            "combination": "COMB",
            "commit_sha": final_commit,
        },
        "dependencies": [{"path": "scorer.py", "sha256": scorer_sha}],
        "dependency_roles": dependency_roles,
        "scorer": {
            "b0_compatibility_status": "VERIFIED",
            "renderer_frozen": True,
            "streaming_scorer_sha256": scorer_sha,
            "renderer_sha256": dependency_roles["renderer"],
            "b0_reference_sha256": dependency_roles["b0_reference"],
        },
        "custody_boundary": {
            "schema_version": "S7_EDB_CUSTODY_BOUNDARY_V1",
            "status": "VERIFIED",
            "annotation_directory_read_denied_to_model": False,
            "permission_test_sha256": dependency_roles["custody_permission_test"],
            "permission_receipt_path": permission_receipt_rel,
            "permission_receipt_sha256": permission_receipt_sha256,
            "same_account_or_agent": True,
            "same_identity_disclosed": True,
            "same_identity_compensating_controls_verified": True,
        },
    }
    final_freeze["dependencies"] = [
        {"path": path, "sha256": digest}
        for path, digest in dependency_hashes.items()
    ]
    authorization = {
        "schema_version": "EDB_OWNER_AUTHORIZATION_V2_STAGE7",
        "authorization_status": "CONFIRMED",
        "owner_confirmed_at_utc": "2026-12-10",
        "research_purpose": "Academic research: Stage 7 final-combination transfer test (PREREG_S7_EDB.md)",
        "release_scope": "AGGREGATE_METRICS_AND_GROUP_LEVEL_DIFFERENCES",
        "no_redistribution": True,
        "stage7_reallocation": {
            "status": "VALID",
            "reallocated_before_any_stage6_w2_result": True,
        },
        "p5_development_gate": "STOP_NOT_APPLICABLE_TO_STAGE7",
    }
    auth_path = repository / "authorization.json"
    _write_json(auth_path, authorization)
    sanitized = json.loads(
        Path(orchestrator.__file__)
        .with_name("s7_edb_sanitized_receipt_chain_v1.json")
        .read_text(encoding="utf-8")
    )
    paths = {}
    for name, value in (
        ("eligibility.json", eligibility),
        ("final-freeze.json", final_freeze),
        ("sanitized.json", sanitized),
    ):
        path = repository / name
        _write_json(path, value)
        paths[name] = path
    readiness = {
        "schema_version": orchestrator.READINESS_SCHEMA,
        "status": "READY_TO_SCORE",
        "reviewer_model": "Claude Sonnet",
        "decision": "READY_TO_SCORE",
        "reviewed_sha256": {
            "orchestrator": _sha(Path(orchestrator.__file__)),
            "evaluator": _sha(Path(evaluator.__file__)),
            "converter": _sha(Path(converter.__file__)),
            "authorization": _sha(auth_path),
            "signal_exporter": dependency_roles["signal_exporter"],
            "streaming_scorer": dependency_roles["streaming_scorer"],
            "renderer": dependency_roles["renderer"],
            "b0_reference": dependency_roles["b0_reference"],
            "codebook": dependency_roles["codebook"],
            "annotation_core": dependency_roles["annotation_core"],
            "s4_metrics": dependency_roles["s4_metrics"],
            "custody_permission_test": dependency_roles["custody_permission_test"],
        },
    }
    readiness_path = repository / "readiness.json"
    _write_json(readiness_path, readiness)
    paths["readiness.json"] = readiness_path
    paths["authorization.json"] = auth_path
    paths["phase1-result.json"] = phase1_result_path
    paths["mdd-receipt.json"] = mdd_receipt_path
    paths["repository"] = repository
    paths["dependency_hashes"] = dependency_hashes
    paths["dependency_roles"] = dependency_roles
    paths["final_commit"] = final_commit
    paths["authorization"] = authorization
    return paths


class RosterPreparationTests(unittest.TestCase):
    def test_roster_is_metadata_only_and_selection_stays_unknown(self):
        rows = []
        for index in range(89):
            rows.append(
                {
                    "record_token": _token(index + 1),
                    "subject_group_token": _token(index % 78 + 1000),
                    "metadata_qualified": True,
                    "signal_index": 0,
                    "sampling_hz": 250.0,
                    "record_length_samples": 1_800_000,
                    "selection_lineage_status": "UNKNOWN",
                    "historical_development_exposure": (
                        "EXPOSED" if index == 12 else "UNKNOWN"
                    ),
                }
            )
        payload = {
            "schema_version": "S7_EDB_CUSTODIAN_ROSTER_EXPORT_V1",
            "source_sha256": {"metadata_roster": "a" * 64},
            "metadata_qualified_records": 89,
            "metadata_qualified_groups": 78,
            "records": rows,
            "selection_pool_lineage_assessment": {
                "selection_pool_edb_derived_content": "UNKNOWN",
                "known_qtdb_derived_members_retained": 0,
                "unresolved_ltstdbs_members_retained": 6,
                "unresolved_tsb_ltdb_members_retained": 1,
            },
        }
        roster_bytes, receipt = roster_builder.build_roster_artifacts(
            payload,
            input_filename="custodian_export.json",
            prereg_sha256="b" * 64,
            p5_exclusion_sha256="c" * 64,
            groups_manifest_sha256="d" * 64,
            dev_manifest_sha256="1" * 64,
            exposure_graph_sha256="e" * 64,
            exposure_status_sha256="f" * 64,
        )
        self.assertEqual(receipt["metadata_qualified_records"], 89)
        self.assertEqual(receipt["selection_lineage_status"], "UNKNOWN")
        self.assertEqual(
            receipt["selection_pool_lineage_assessment"][
                "selection_pool_edb_derived_content"
            ],
            "UNKNOWN",
        )
        self.assertEqual(
            receipt["historical_development_exposure_counts"],
            {"EXPOSED": 1, "UNKNOWN": 88},
        )
        self.assertNotIn(b"reason", roster_bytes.lower())
        self.assertNotIn(b"label", roster_bytes.lower())
        self.assertNotIn(b"e010", roster_bytes.lower())
        self.assertEqual(
            roster_bytes.splitlines()[0].decode().split(","),
            list(roster_builder.MODEL_FIELDS),
        )

    def test_roster_rejects_label_contract_fields(self):
        row = {
            "record_token": _token(1),
            "subject_group_token": _token(1000),
            "metadata_qualified": True,
            "signal_index": 0,
            "sampling_hz": 250.0,
            "record_length_samples": 1_800_000,
            "selection_lineage_status": "UNKNOWN",
            "historical_development_exposure": "UNKNOWN",
            "reason": "label-derived",
        }
        payload = {
            "schema_version": "S7_EDB_CUSTODIAN_ROSTER_EXPORT_V1",
            "source_sha256": {"metadata_roster": "a" * 64},
            "metadata_qualified_records": 89,
            "metadata_qualified_groups": 78,
            "records": [row] * 89,
            "selection_pool_lineage_assessment": {
                "selection_pool_edb_derived_content": "UNKNOWN",
                "known_qtdb_derived_members_retained": 0,
                "unresolved_ltstdbs_members_retained": 6,
                "unresolved_tsb_ltdb_members_retained": 1,
            },
        }
        with self.assertRaisesRegex(ValueError, "unexpected"):
            roster_builder._validate_custodian_payload(payload)


class ExporterPreparationTests(unittest.TestCase):
    def test_exact_segment_geometry_and_exporter_has_no_annotation_reader(self):
        values = np.zeros(1_800_000, dtype=np.float32)
        segments = exporter.segment_signal(values)
        self.assertEqual(len(segments), 45)
        self.assertTrue(all(segment.shape == (40_000,) for segment in segments))
        source = Path(exporter.__file__).read_text(encoding="utf-8")
        self.assertNotIn("rdann(", source)
        self.assertNotIn("wfdb.rdann", source)

    def test_exporter_requests_only_channel_zero_and_writes_nothing_in_test(self):
        fake_record = SimpleNamespace(
            fs=250.0,
            sig_len=1_800_000,
            n_sig=1,
            p_signal=np.zeros((1_800_000, 1), dtype=np.float64),
            units=["mV"],
        )

        class FakeWFDB:
            calls = []

            @classmethod
            def rdrecord(cls, *args, **kwargs):
                cls.calls.append((args, kwargs))
                return fake_record

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            record_base = root / "synthetic"
            header = root / "synthetic.hea"
            header.write_text(
                "synthetic 1 250 1800000\nsynthetic.dat 16 200/mV 16 0 0 0 0 I\n",
                encoding="ascii",
            )
            (root / "synthetic.dat").write_bytes(b"synthetic-only")
            output = root / "not-created"
            with (
                patch.object(exporter, "_write_npy", return_value=160_128),
                patch.object(exporter, "sha256_file", return_value="a" * 64),
            ):
                rows = exporter.export_one_record(
                    record_base=record_base,
                    record_token=_token(1),
                    output_dir=output,
                    wfdb_module=FakeWFDB,
                )
            self.assertEqual(len(rows), 45)
            self.assertEqual(FakeWFDB.calls[0][1]["channels"], [0])
            self.assertEqual(rows[0]["physical_unit"], "mV")
            self.assertFalse(output.exists())

    def test_export_receipt_requires_complete_grid_and_hashes_every_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "signal-export"
            output.mkdir()
            receipt_path = root / "export-receipt.json"
            rows = []
            for record_index in range(89):
                token = _token(record_index + 1)
                for segment_index in range(45):
                    relative = (
                        f"{token.split(':', 1)[1]}/segment-{segment_index:02d}.npy"
                    )
                    path = output / relative
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(b"synthetic")
                    file_sha = _sha(path)
                    rows.append(
                        {
                            "record_token": token,
                            "segment_index": segment_index,
                            "path": relative,
                            "sha256": file_sha,
                            "bytes": path.stat().st_size,
                            "sample_count": 40_000,
                            "signal_index": 0,
                            "sampling_hz": 250.0,
                        }
                    )
            receipt = exporter.write_export_receipt(
                receipt_path=receipt_path,
                output_dir=output,
                tool_sha256="a" * 64,
                export_rows=rows,
                source_metadata_sha256={"roster": "b" * 64},
                runtime_open_evidence={
                    "capture_status": "RUNTIME_OPEN_AUDIT_COMPLETE",
                    "mechanism": "python.audit.open",
                    "annotation_open_attempt_count": 0,
                    "opened_source_files": [
                        {
                            "record_token": _token(record_index + 1),
                            "extension": extension,
                            "sha256": "c" * 64,
                            "bytes": 1024,
                        }
                        for record_index in range(89)
                        for extension in (".hea", ".dat")
                    ],
                    "opened_source_file_count": 178,
                },
            )
            self.assertEqual(receipt["record_count"], 89)
            self.assertEqual(receipt["segment_file_count"], 4_005)
            self.assertEqual(len(receipt["export_directory_files"]), 4_005)
            self.assertEqual(
                receipt["export_directory_files"][0]["sha256"],
                _sha(output / receipt["export_directory_files"][0]["path"]),
            )
            self.assertFalse(receipt_path.is_relative_to(output))
            self.assertEqual(
                receipt["runtime_open_evidence"]["annotation_open_attempt_count"], 0
            )

    def test_runtime_open_guard_denies_atr_without_recording_path(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            capture = {
                "records_root": root.resolve(),
                "opened_paths": set(),
                "annotation_open_attempts": 0,
            }
            with patch.object(exporter, "_ACTIVE_OPEN_CAPTURE", capture):
                with self.assertRaisesRegex(PermissionError, "annotation"):
                    exporter._runtime_open_hook(
                        "open", (str(root / "e0001.atr"), "rb", os.O_RDONLY)
                    )
            self.assertEqual(capture["annotation_open_attempts"], 1)
            self.assertEqual(capture["opened_paths"], set())

    def test_runtime_open_audit_captures_header_data_and_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records_root = root / "records"
            records_root.mkdir()
            header = records_root / "e0001.hea"
            data = records_root / "e0001.dat"
            header.write_bytes(b"e0001 1 250 1800000\ne0001.dat 16 200(0)/mV 16 0 0 0 0\n")
            data.write_bytes(b"synthetic signal payload")
            token = _token(1)
            capture = exporter._begin_runtime_open_audit(records_root)
            try:
                header.read_bytes()
                data.read_bytes()
                evidence = exporter._runtime_open_evidence(
                    capture,
                    token_by_path={header.resolve(): token, data.resolve(): token},
                    expected_headers={header.resolve()},
                )
            finally:
                exporter._end_runtime_open_audit()
            self.assertEqual(evidence["opened_source_file_count"], 2)
            self.assertEqual(
                {row["extension"] for row in evidence["opened_source_files"]},
                {".hea", ".dat"},
            )
            self.assertEqual(
                {row["sha256"] for row in evidence["opened_source_files"]},
                {_sha(header), _sha(data)},
            )

    def test_signal_preflight_requires_runtime_data_file_evidence(self):
        token = _token(17)
        receipt = {
            "schema_version": evaluator.SIGNAL_RECEIPT_SCHEMA,
            "status": "COMPLETE",
            "signal_index": 0,
            "sampling_hz": 250,
            "record_length_samples": 1_800_000,
            "segment_length_samples": 40_000,
            "segments_per_record": 45,
            "record_count": 1,
            "segment_file_count": 45,
            "runtime_open_evidence": {
                "capture_status": "RUNTIME_OPEN_AUDIT_COMPLETE",
                "mechanism": "python.audit.open",
                "annotation_open_attempt_count": 0,
                "opened_source_files": [
                    {
                        "record_token": token,
                        "extension": ".hea",
                        "sha256": "a" * 64,
                        "bytes": 128,
                    }
                ],
                "opened_source_file_count": 1,
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(
                orchestrator.PrelabelGateError, "header and data file"
            ):
                orchestrator._validate_signal_receipt(
                    receipt,
                    signal_root=Path(directory),
                    record_tokens=[token],
                    expected_records=1,
                )

    def test_custody_permission_probe_discloses_same_identity_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            annotations = root / "annotations"
            annotations.mkdir()
            (annotations / "synthetic-record.atr").write_bytes(b"synthetic")
            receipt_path = root / "permission.json"
            receipt = permission_check.run_check(annotations, receipt_path)
            self.assertEqual(
                receipt["status"],
                "SAME_IDENTITY_LIMITATION"
                if receipt["same_account_or_agent"]
                else "ACCESS_NOT_DENIED",
            )
            self.assertTrue(receipt["same_identity_disclosed"])
            self.assertFalse(receipt["same_identity_compensating_controls_verified"])
            rendered = receipt_path.read_text(encoding="utf-8")
            self.assertNotIn("synthetic-record", rendered)
            self.assertNotIn(".atr", rendered)


def _synthetic_audit_annotations(index: int):
    if index < 62:
        return [
            core.Annotation(30, "s", 0, "(ST0+"),
            core.Annotation(50, "s", 0, "ST0-)"),
        ]
    if index < 78:
        return []
    if index < 84:
        annotations = [
            core.Annotation(2, '"', 0, "(ST0+"),
            core.Annotation(2, "s", 0, "(ST0-"),
            core.Annotation(6, "s", 0, "ST0-)"),
        ]
        if index < 82:
            annotations.append(core.Annotation(10, "T", 0, "(T0+"))
        return annotations
    if index < 86:
        return [
            core.Annotation(2, "s", 0, "(ST0+"),
            core.Annotation(7, "s", 0, "AST0+250"),
            core.Annotation(6, "s", 0, "ST0+)"),
        ]
    if index < 88:
        return [core.Annotation(3, "s", 0, "(ST0+")]
    return [core.Annotation(3, "T", 0, "(T0+")]


class UnsealOrchestratorTests(unittest.TestCase):
    def test_github_push_verifier_checks_external_proof_bytes_ancestry_and_http(self):
        class Response:
            def __init__(self, payload):
                self.payload = payload

            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

            def read(self):
                return self.payload

        with tempfile.TemporaryDirectory() as directory:
            repository = Path(directory) / "repo"
            repository.mkdir()
            subprocess.run(
                ["git", "init", "-b", "main", str(repository)],
                check=True,
                capture_output=True,
            )
            subprocess.run(
                ["git", "-C", str(repository), "config", "user.email", "test@example.invalid"],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(repository), "config", "user.name", "Synthetic Test"],
                check=True,
            )
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(repository),
                    "remote",
                    "add",
                    "origin",
                    "https://github.com/example-owner/repo.with.dots.git",
                ],
                check=True,
            )
            score_path = repository / "receipts" / "score.v1.json"
            score_path.parent.mkdir()
            score_bytes = b'{"schema_version":"synthetic"}\n'
            score_path.write_bytes(score_bytes)
            extra_bytes = b'{"schema":"phase1"}\n'
            (repository / "phase1.json").write_bytes(extra_bytes)
            subprocess.run(["git", "-C", str(repository), "add", "."], check=True)
            subprocess.run(
                ["git", "-C", str(repository), "commit", "-m", "synthetic receipt"],
                check=True,
                capture_output=True,
            )
            commit = subprocess.run(
                ["git", "-C", str(repository), "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
            commit_time = datetime.fromisoformat(
                subprocess.run(
                    ["git", "-C", str(repository), "show", "-s", "--format=%cI", "HEAD"],
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout.strip()
            )
            attestation = {
                "schema_version": orchestrator.PUSH_ATTESTATION_SCHEMA,
                "score_receipt_path": "receipts/score.v1.json",
                "score_receipt_sha256": hashlib.sha256(score_bytes).hexdigest(),
                "github_commit_sha": commit,
                "attested_at_utc": (
                    commit_time.astimezone(timezone.utc) + timedelta(minutes=1)
                ).isoformat().replace("+00:00", "Z"),
            }
            mode = {
                "bytes_mismatch": False,
                "not_ancestor": False,
                "http_failure": False,
            }

            def opener(request, timeout):
                url = request.full_url
                if mode["http_failure"]:
                    raise urllib.error.URLError("synthetic HTTP failure")
                if url.endswith(f"/commits/{commit}"):
                    payload = {
                        "sha": commit,
                        "commit": {
                            "committer": {
                                "date": commit_time.isoformat().replace("+00:00", "Z")
                            }
                        },
                    }
                    return Response(json.dumps(payload).encode())
                if url.endswith("/repos/example-owner/repo.with.dots"):
                    return Response(b'{"default_branch":"main"}')
                if "/compare/" in url:
                    status = "diverged" if mode["not_ancestor"] else "identical"
                    return Response(json.dumps({"status": status}).encode())
                if "/contents/receipts/score.v1.json?" in url:
                    return Response(b"different" if mode["bytes_mismatch"] else score_bytes)
                if "/contents/phase1.json?" in url:
                    return Response(extra_bytes)
                raise AssertionError(f"unexpected GitHub URL: {url}")

            verified = orchestrator.verify_github_pushed_receipt(
                repository=repository,
                score_receipt_path=score_path,
                push_attestation=attestation,
                local_bytes=score_bytes,
                additional_files={"phase1.json": extra_bytes},
                opener=opener,
            )
            self.assertEqual(verified["commit_sha"], commit)
            self.assertIn("phase1.json", verified["verified_files_sha256"])
            mode["bytes_mismatch"] = True
            with self.assertRaisesRegex(
                orchestrator.PrelabelGateError, "differs from GitHub-pushed"
            ):
                orchestrator.verify_github_pushed_receipt(
                    repository=repository,
                    score_receipt_path=score_path,
                    push_attestation=attestation,
                    local_bytes=score_bytes,
                    opener=opener,
                )
            mode["bytes_mismatch"] = False
            mode["not_ancestor"] = True
            with self.assertRaisesRegex(orchestrator.PrelabelGateError, "not reachable"):
                orchestrator.verify_github_pushed_receipt(
                    repository=repository,
                    score_receipt_path=score_path,
                    push_attestation=attestation,
                    local_bytes=score_bytes,
                    opener=opener,
                )
            mode["not_ancestor"] = False
            mode["http_failure"] = True
            with self.assertRaisesRegex(
                orchestrator.PrelabelGateError, "verification failed"
            ):
                orchestrator.verify_github_pushed_receipt(
                    repository=repository,
                    score_receipt_path=score_path,
                    push_attestation=attestation,
                    local_bytes=score_bytes,
                    opener=opener,
                )

    def test_real_committed_sanitized_chain_and_roster_binding_pass(self):
        module_dir = Path(orchestrator.__file__).parent
        chain_path = module_dir / "s7_edb_sanitized_receipt_chain_v1.json"
        roster_path = module_dir / "s7_edb_model_metadata_roster_v1.csv"
        roster_receipt_path = module_dir / "s7_edb_model_metadata_roster_receipt_v1.json"
        chain_bytes = chain_path.read_bytes()
        chain = json.loads(chain_bytes)
        groups = orchestrator._read_roster(roster_path, require_production=True)
        roster_receipt = json.loads(roster_receipt_path.read_text(encoding="utf-8"))
        self.assertEqual(
            orchestrator._group_pair_digest(groups),
            chain["roster_binding"]["sorted_record_group_pair_digest_sha256"],
        )
        orchestrator._validate_sanitized_chain(
            chain,
            chain_bytes=chain_bytes,
            model_roster_sha256=_sha(roster_path),
            model_roster_receipt_sha256=_sha(roster_receipt_path),
            group_pair_digest_sha256=orchestrator._group_pair_digest(groups),
        )
        self.assertEqual(
            chain["audit_tools"]["custody_wrapper_sha256"],
            "e905ecef6856f45cc25c89e2fb5b51b482db319dd7a7f7b5518c1bb467b4e2f6",
        )
        self.assertNotIn("wrapper_sha256", chain["successful_audit"])

    def test_audit_tripwire_matches_11_exclusions_62_groups_and_categories(self):
        summary = json.loads(
            Path(orchestrator.__file__)
            .with_name("s7_edb_audit_summary_v1.json")
            .read_text(encoding="utf-8")
        )
        categories = [
            ("AMBIGUOUS_NOTE_EPISODE", ["AMBIGUOUS_NOTE_EPISODE", "UNPAIRED_T_START"])
            for _ in range(4)
        ] + [
            ("AMBIGUOUS_NOTE_EPISODE", ["AMBIGUOUS_NOTE_EPISODE"])
            for _ in range(2)
        ] + [
            ("EXTREMUM_OUTSIDE_EPISODE", ["EXTREMUM_OUTSIDE_EPISODE"])
            for _ in range(2)
        ] + [
            ("UNPAIRED_ST_START", ["UNPAIRED_ST_START"]),
            ("UNPAIRED_ST_START", ["UNPAIRED_ST_START"]),
            ("UNPAIRED_T_START", ["UNPAIRED_T_START"]),
        ]
        receipt = {
            "contract_excluded_records": 11,
            "effective_subject_groups_with_signal0_intervals": 62,
            "record_dispositions": [
                {
                    "disposition": "CONTRACT_EXCLUDED",
                    "reason_category": primary,
                    "reason_categories": category_list,
                }
                for primary, category_list in categories
            ],
        }
        result = orchestrator._validate_audit_tripwire(
            receipt, audit_summary=summary
        )
        self.assertEqual(result["contract_excluded_records"], 11)
        self.assertEqual(
            result["ambiguous_exclusion_category_record_counts"],
            summary["ambiguous_exclusion_category_record_counts"],
        )
        broken = dict(receipt)
        broken["effective_subject_groups_with_signal0_intervals"] = 61
        with self.assertRaisesRegex(
            orchestrator.PostlabelIntegrityError, "effective-group"
        ):
            orchestrator._validate_audit_tripwire(broken, audit_summary=summary)

    def test_generated_label_file_inventory_is_exact_and_hash_bound(self):
        with tempfile.TemporaryDirectory() as directory:
            label_root = Path(directory) / "labels"
            token = _token(399)
            digest = _save_npy(
                label_root / "record" / "segment-00.npy",
                np.asarray([0, 1, 0, 1], dtype=np.uint8),
            )
            receipt = {
                "record_dispositions": [
                    {"record_token": token, "disposition": "INCLUDE"}
                ],
                "label_files": [
                    {
                        "record_token": token,
                        "segment_index": 0,
                        "path": "record/segment-00.npy",
                        "sha256": digest,
                        "sample_count": 4,
                    }
                ],
            }
            self.assertEqual(
                orchestrator._verify_label_files(
                    receipt,
                    label_root=label_root,
                    segment_count=1,
                    segment_length=4,
                ),
                {"record/segment-00.npy": digest},
            )
            (label_root / "unlisted.bin").write_bytes(b"not in receipt")
            with self.assertRaisesRegex(
                orchestrator.PostlabelIntegrityError, "inventory"
            ):
                orchestrator._verify_label_files(
                    receipt,
                    label_root=label_root,
                    segment_count=1,
                    segment_length=4,
                )

    def _write_preflight_bundle(
        self,
        root: Path,
        *,
        final_nan_segments=(),
        final_failed_segments=(),
        record_count=1,
        segment_count=45,
        segment_length=40_000,
    ):
        prereqs = _orchestrator_prerequisites(root)
        repository = prereqs["repository"]
        tokens = [_token(401 + index) for index in range(record_count)]
        groups = {
            token: _token(1401 + min(index, 77))
            for index, token in enumerate(tokens)
        }
        roster_path = repository / "roster.csv"
        fields = [
            "record_token",
            "subject_group_token",
            "metadata_qualified",
            "signal_index",
            "sampling_hz",
            "record_length_samples",
            "segment_length_samples",
            "segment_count",
            "selection_lineage_status",
            "historical_development_exposure",
        ]
        with roster_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            for token, group in groups.items():
                writer.writerow(
                    {
                        "record_token": token,
                        "subject_group_token": group,
                        "metadata_qualified": "True",
                        "signal_index": 0,
                        "sampling_hz": 250,
                        "record_length_samples": segment_length * segment_count,
                        "segment_length_samples": segment_length,
                        "segment_count": segment_count,
                        "selection_lineage_status": "UNKNOWN",
                        "historical_development_exposure": "UNKNOWN",
                    }
                )
        roster_receipt_path = repository / "roster-receipt.json"
        _write_json(
            roster_receipt_path,
            {
                "schema_version": "S7_EDB_ROSTER_RECEIPT_V1",
                "model_roster_sha256": _sha(roster_path),
                "metadata_qualified_records": record_count,
                "metadata_qualified_subject_groups": len(set(groups.values())),
            },
        )
        sanitized_path = prereqs["sanitized.json"]
        sanitized = json.loads(sanitized_path.read_text(encoding="utf-8"))
        sanitized["roster_binding"].update(
            {
                "model_metadata_roster_sha256": _sha(roster_path),
                "model_roster_receipt_sha256": _sha(roster_receipt_path),
                "sorted_record_group_pair_digest_sha256": (
                    orchestrator._group_pair_digest(groups)
                ),
            }
        )
        _write_json(sanitized_path, sanitized)
        signal_root, score_root = root / "signals", root / "scores"
        signal_entries, score_entries = [], []
        for token in tokens:
            for segment in range(segment_count):
                stem = f"{token.split(':', 1)[1]}/segment-{segment:02d}.npy"
                signal = np.linspace(-1, 1, segment_length, dtype=np.float32)
                signal_sha = _save_npy(signal_root / stem, signal)
                signal_entries.append(
                    {
                        "record_token": token,
                        "segment_index": segment,
                        "path": stem,
                        "sha256": signal_sha,
                        "bytes": (signal_root / stem).stat().st_size,
                        "sample_count": segment_length,
                        "signal_index": 0,
                        "sampling_hz": 250.0,
                        "physical_unit": "mV",
                    }
                )
                score_files = {}
                for arm in ("B0", "COMB"):
                    if arm == "COMB" and segment in final_failed_segments:
                        continue
                    values = np.linspace(0, 1, segment_length, dtype=np.float32)
                    if arm == "COMB" and segment in final_nan_segments:
                        values[0] = np.nan
                    rel = f"{arm}/{stem}"
                    score_sha = _save_npy(score_root / rel, values)
                    score_files[arm] = {"path": rel, "sha256": score_sha}
                score_entry = {
                    "record_token": token,
                    "segment_index": segment,
                    "window_length": min(10, segment_length),
                    "source_segment_sha256": signal_sha,
                    "scores": score_files,
                }
                if segment in final_failed_segments:
                    score_entry["failed_arms"] = ["COMB"]
                score_entries.append(score_entry)
        signal_receipt = {
            "schema_version": evaluator.SIGNAL_RECEIPT_SCHEMA,
            "status": "COMPLETE",
            "signal_index": 0,
            "sampling_hz": 250,
            "record_length_samples": segment_count * segment_length,
            "segment_length_samples": segment_length,
            "segments_per_record": segment_count,
            "record_count": record_count,
            "segment_file_count": record_count * segment_count,
            "tool_sha256": prereqs["dependency_roles"]["signal_exporter"],
            "source_metadata_sha256": {
                "model_roster_sha256": _sha(roster_path),
                "model_roster_receipt_sha256": _sha(roster_receipt_path),
            },
            "runtime_open_evidence": {
                "capture_status": "RUNTIME_OPEN_AUDIT_COMPLETE",
                "mechanism": "python.audit.open",
                "annotation_open_attempt_count": 0,
                "opened_source_files": [
                    {
                        "record_token": token,
                        "extension": ".hea",
                        "sha256": "e" * 64,
                        "bytes": 128,
                    }
                    for token in tokens
                ]
                + [
                    {
                        "record_token": token,
                        "extension": ".dat",
                        "sha256": "f" * 64,
                        "bytes": 4096,
                    }
                    for token in tokens
                ],
                "opened_source_file_count": record_count * 2,
            },
            "export_directory_files": signal_entries,
        }
        signal_receipt_path = repository / "signal-receipt.json"
        _write_json(signal_receipt_path, signal_receipt)

        final_freeze_path = prereqs["final-freeze.json"]
        score_receipt = {
            "schema_version": evaluator.SCORE_RECEIPT_SCHEMA,
            "status": "FROZEN",
            "signal_index": 0,
            "allowed_arms": ["B0", "COMB"],
            "primary_contrast": {"reference_arm": "B0", "contrast_arm": "COMB"},
            "frozen_combination_commit_sha": prereqs["final_commit"],
            "final_freeze_receipt_sha256": _sha(final_freeze_path),
            "dependency_hashes": prereqs["dependency_hashes"],
            "signal_receipt_sha256": _sha(signal_receipt_path),
            "model_roster_sha256": _sha(roster_path),
            "model_roster_receipt_sha256": _sha(roster_receipt_path),
            "dev_result_artifact_path": "phase1-result.json",
            "eligibility_receipt_sha256": _sha(prereqs["eligibility.json"]),
            "dev_result_artifact_sha256": _sha(prereqs["phase1-result.json"]),
            "readiness_receipt_sha256": _sha(prereqs["readiness.json"]),
            "authorization_sha256": _sha(prereqs["authorization.json"]),
            "sanitized_chain_sha256": _sha(prereqs["sanitized.json"]),
            "mdd_receipt_sha256": _sha(prereqs["mdd-receipt.json"]),
            "segments": score_entries,
        }
        score_receipt_path = repository / "score-receipt.json"
        _write_json(score_receipt_path, score_receipt)
        score_push_attestation_path = repository / "score-push-attestation.json"
        _write_json(
            score_push_attestation_path,
            {
                "schema_version": orchestrator.PUSH_ATTESTATION_SCHEMA,
                "score_receipt_path": "score-receipt.json",
                "score_receipt_sha256": _sha(score_receipt_path),
                "github_commit_sha": "b" * 40,
                "attested_at_utc": "2026-12-11T00:00:00Z",
            },
        )
        prereqs.update(
            {
                "token": token,
                "group": groups[token],
                "tokens": tokens,
                "groups": groups,
                "test_segment_count": segment_count,
                "test_segment_length": segment_length,
                "roster_path": roster_path,
                "roster_receipt_path": roster_receipt_path,
                "signal_root": signal_root,
                "score_root": score_root,
                "signal_receipt_path": signal_receipt_path,
                "score_receipt_path": score_receipt_path,
                "score_push_attestation_path": score_push_attestation_path,
                "custody_root": root / "custody",
                "label_root": root / "custody" / "stage7_s7_unsealed" / "labels",
                "label_receipt_output_path": (
                    root / "custody" / "stage7_s7_unsealed" / "s7_edb_label_receipt_v2.json"
                ),
                "ledger_path": (
                    root / "custody" / "private" / "s7_edb_unseal_ledger.jsonl"
                ),
                "output_path": root / "summary.json",
                "score_receipt": score_receipt,
            }
        )
        return prereqs

    def _run_kwargs(self, prereqs, loader, github_verifier):
        return {
            "eligibility_path": prereqs["eligibility.json"],
            "final_freeze_path": prereqs["final-freeze.json"],
            "authorization_path": prereqs["authorization.json"],
            "readiness_path": prereqs["readiness.json"],
            "sanitized_chain_path": prereqs["sanitized.json"],
            "phase1_result_path": prereqs["phase1-result.json"],
            "mdd_receipt_path": prereqs["mdd-receipt.json"],
            "score_push_attestation_path": prereqs["score_push_attestation_path"],
            "score_receipt_path": prereqs["score_receipt_path"],
            "signal_receipt_path": prereqs["signal_receipt_path"],
            "roster_path": prereqs["roster_path"],
            "roster_receipt_path": prereqs["roster_receipt_path"],
            "score_root": prereqs["score_root"],
            "signal_root": prereqs["signal_root"],
            "label_root": prereqs["label_root"],
            "label_receipt_output_path": prereqs["label_receipt_output_path"],
            "ledger_path": prereqs["ledger_path"],
            "output_path": prereqs["output_path"],
            "group_table_path": prereqs["repository"] / "groups.csv",
            "harness_dir": (
                Path(__file__).resolve().parents[3] / "stage4" / "harness"
            ),
            "repository": prereqs["repository"],
            "custody_root": prereqs["custody_root"],
            "annotation_loader": loader,
            "github_verifier": github_verifier,
            "expected_records": len(prereqs["tokens"]),
            "expected_groups": len(set(prereqs["groups"].values())),
            "segment_count": prereqs["test_segment_count"],
            "segment_length": prereqs["test_segment_length"],
        }

    def test_fixed_production_api_has_no_injection_parameters(self):
        parameters = inspect.signature(orchestrator.run_unseal).parameters
        self.assertNotIn("annotation_loader", parameters)
        self.assertNotIn("github_verifier", parameters)
        self.assertNotIn("evaluate_one", parameters)
        self.assertNotIn("expected_records", parameters)
        self.assertNotIn("custody_root", parameters)
        self.assertNotIn("repository", parameters)

    def test_two_final_nan_segments_fail_score_gate_before_label_loader(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prereqs = self._write_preflight_bundle(root, final_nan_segments={0, 1})
            label_calls = []
            github_calls = []

            def loader(groups):
                label_calls.append(groups)
                return []

            def github_verifier(**kwargs):
                github_calls.append(kwargs)
                return {"commit_sha": "b" * 40, "receipt_sha256": "1" * 64}

            with self.assertRaisesRegex(
                orchestrator.PrelabelGateError, "non-finite"
            ):
                orchestrator._run_unseal_for_tests(
                    **self._run_kwargs(prereqs, loader, github_verifier)
                )
            self.assertEqual(len(github_calls), 1)
            self.assertEqual(label_calls, [])
            self.assertFalse(prereqs["ledger_path"].exists())
            self.assertFalse(prereqs["label_root"].exists())
            self.assertFalse(prereqs["label_receipt_output_path"].exists())

    def test_incomplete_sanitized_chain_stops_before_github_or_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prereqs = self._write_preflight_bundle(root)
            incomplete_chain = json.loads(
                prereqs["sanitized.json"].read_text(encoding="utf-8")
            )
            incomplete_chain["status"] = "INCOMPLETE"
            _write_json(prereqs["sanitized.json"], incomplete_chain)
            label_calls, github_calls = [], []
            with self.assertRaisesRegex(
                orchestrator.PrelabelGateError, "sanitized custody receipt chain"
            ):
                orchestrator._run_unseal_for_tests(
                    **self._run_kwargs(
                        prereqs,
                        lambda groups: label_calls.append(groups) or [],
                        lambda **kwargs: github_calls.append(kwargs) or {},
                    )
                )
            self.assertEqual(label_calls, [])
            self.assertEqual(github_calls, [])
            self.assertFalse(prereqs["ledger_path"].exists())

    def test_prelabel_failure_is_logged_and_allows_same_bundle_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            prereqs = self._write_preflight_bundle(Path(directory))

            def fail_before_open(groups, *, on_annotation_access):
                raise RuntimeError("synthetic key/configuration preflight failure")

            fake_github = lambda **kwargs: {
                "commit_sha": "b" * 40,
                "receipt_sha256": "1" * 64,
            }
            for _ in range(2):
                with self.assertRaisesRegex(RuntimeError, "preflight failure"):
                    orchestrator._run_unseal_for_tests(
                        **self._run_kwargs(prereqs, fail_before_open, fake_github)
                    )
            events = [
                json.loads(line)
                for line in prereqs["ledger_path"].read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(
                [event["event"] for event in events],
                [
                    "UNSEAL_ATTEMPT_RESERVED",
                    "UNSEAL_ATTEMPT_FAILED",
                    "RETRY_AFTER_PRELABEL_FAILURE",
                    "UNSEAL_ATTEMPT_FAILED",
                ],
            )
            self.assertTrue(
                all(
                    event["label_access_started"] is False
                    for event in events
                    if event["event"] == "UNSEAL_ATTEMPT_FAILED"
                )
            )
            self.assertFalse(prereqs["label_receipt_output_path"].exists())

    def test_postlabel_failure_consumes_unseal_and_requires_recompute_route(self):
        with tempfile.TemporaryDirectory() as directory:
            prereqs = self._write_preflight_bundle(Path(directory))
            calls = []

            def fail_after_open(groups, *, on_annotation_access):
                on_annotation_access()
                calls.append("annotation-access-started")
                raise RuntimeError("synthetic post-label failure")

            fake_github = lambda **kwargs: {
                "commit_sha": "b" * 40,
                "receipt_sha256": "1" * 64,
            }
            with self.assertRaisesRegex(RuntimeError, "post-label failure"):
                orchestrator._run_unseal_for_tests(
                    **self._run_kwargs(prereqs, fail_after_open, fake_github)
                )
            events = [
                json.loads(line)
                for line in prereqs["ledger_path"].read_text(encoding="utf-8").splitlines()
            ]
            failure = next(event for event in events if event["event"] == "UNSEAL_ATTEMPT_FAILED")
            self.assertTrue(failure["label_access_started"])
            self.assertEqual(calls, ["annotation-access-started"])
            with self.assertRaisesRegex(
                orchestrator.PrelabelGateError, "label access already started"
            ):
                orchestrator._run_unseal_for_tests(
                    **self._run_kwargs(
                        prereqs,
                        lambda groups, **kwargs: [],
                        fake_github,
                    )
                )
            self.assertEqual(calls, ["annotation-access-started"])

    def test_score_computation_failures_over_two_percent_fail_before_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prereqs = self._write_preflight_bundle(
                root, final_failed_segments={7, 8}
            )
            label_calls = []
            with self.assertRaisesRegex(
                orchestrator.PrelabelGateError, "exceeds 2%"
            ):
                orchestrator._run_unseal_for_tests(
                    **self._run_kwargs(
                        prereqs,
                        lambda groups: label_calls.append(groups) or [],
                        lambda **kwargs: {
                            "commit_sha": "b" * 40,
                            "receipt_sha256": "1" * 64,
                        },
                    )
                )
            self.assertEqual(label_calls, [])
            self.assertFalse(prereqs["ledger_path"].exists())

    def test_synthetic_orchestrator_success_reserves_once_and_emits_aggregate_outputs(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(
            evaluator, "SEGMENT_LENGTH", 40
        ):
            root = Path(directory)
            prereqs = self._write_preflight_bundle(
                root,
                record_count=89,
                segment_count=45,
                segment_length=40,
            )
            calls = []

            def annotation_loader(groups, *, on_annotation_access):
                calls.append("labels-opened")
                on_annotation_access()
                return [
                    converter.LabelRecordInput(
                        token,
                        groups[token],
                        _synthetic_audit_annotations(index),
                        1_800,
                    )
                    for index, token in enumerate(groups)
                ]

            def synthetic_metric(row, label, raw_signal, scores):
                return [
                    {
                        "method": arm,
                        "metric": "VUS-PR",
                        "value": 0.4 if arm == "B0" else 0.6,
                        "scope": "whole_series",
                    }
                    for arm in scores
                ] + [
                    {
                        "method": arm,
                        "metric": "AUC-PR",
                        "value": 0.3 if arm == "B0" else 0.5,
                        "scope": "whole_series",
                    }
                    for arm in scores
                ]

            fake_github = lambda **kwargs: {
                "commit_sha": "b" * 40,
                "receipt_sha256": "1" * 64,
            }
            result = orchestrator._run_unseal_for_tests(
                **self._run_kwargs(prereqs, annotation_loader, fake_github),
                evaluate_one=synthetic_metric,
            )
            self.assertEqual(calls, ["labels-opened"])
            self.assertEqual(result["orchestrator_status"], "UNSEALED_ONCE")
            self.assertEqual(result["evaluation_status"], "TRANSFER_SUPPORTED")
            self.assertEqual(result["effective_subject_groups"], 62)
            self.assertEqual(result["included_records"], 78)
            self.assertEqual(result["contract_excluded_records"], 11)
            self.assertEqual(result["primary_contrast"]["common_successful_definable_segments"], 124)
            self.assertEqual(result["boundary_split_event_count"], 62)
            self.assertEqual(len(result["group_level_primary_differences"]), 62)
            self.assertIsNotNone(
                result["descriptive_metrics_by_arm"]["B0"]["mean_average_precision"]
            )
            self.assertTrue(prereqs["output_path"].is_file())
            group_table = prereqs["repository"] / "groups.csv"
            self.assertTrue(group_table.is_file())
            with group_table.open(newline="", encoding="utf-8") as stream:
                table_rows = list(csv.DictReader(stream))
            self.assertEqual(len(table_rows), 62)
            self.assertEqual(group_table.stat().st_mode & 0o777, 0o600)
            self.assertTrue(
                {
                    "mean_difference",
                    "effective_n",
                    "included_records",
                    "definable_segments",
                    "positive_rate",
                }.issubset(table_rows[0])
            )
            self.assertEqual({row["effective_n"] for row in table_rows}, {"62"})
            recompute_dir = (
                prereqs["custody_root"]
                / "stage7_s7_unsealed"
                / "recomputations"
            )
            recompute_output = recompute_dir / "summary-recompute-001.json"
            recompute_table = recompute_dir / "groups-recompute-001.csv"
            recomputed = orchestrator._recompute_from_persisted_labels_impl(
                eligibility_path=prereqs["eligibility.json"],
                final_freeze_path=prereqs["final-freeze.json"],
                authorization_path=prereqs["authorization.json"],
                readiness_path=prereqs["readiness.json"],
                sanitized_chain_path=prereqs["sanitized.json"],
                phase1_result_path=prereqs["phase1-result.json"],
                mdd_receipt_path=prereqs["mdd-receipt.json"],
                score_push_attestation_path=prereqs["score_push_attestation_path"],
                score_receipt_path=prereqs["score_receipt_path"],
                signal_receipt_path=prereqs["signal_receipt_path"],
                roster_path=prereqs["roster_path"],
                roster_receipt_path=prereqs["roster_receipt_path"],
                score_root=prereqs["score_root"],
                signal_root=prereqs["signal_root"],
                output_path=recompute_output,
                group_table_path=recompute_table,
                repository=prereqs["repository"],
                harness_dir=Path(__file__).resolve().parents[3] / "stage4" / "harness",
                custody_root=prereqs["custody_root"],
                github_verifier=fake_github,
                evaluate_one=synthetic_metric,
                expected_records=89,
                expected_groups=78,
                segment_count=45,
                segment_length=40,
            )
            self.assertEqual(
                recomputed["orchestrator_status"],
                "RECOMPUTED_FROM_PERSISTED_LABELS",
            )
            self.assertEqual(recomputed["previous_summary_sha256"], _sha(prereqs["output_path"]))
            self.assertEqual(recomputed["effective_subject_groups"], 62)
            self.assertTrue(recompute_table.is_file())
            ledger_events = [
                json.loads(line)
                for line in prereqs["ledger_path"].read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(
                [event["event"] for event in ledger_events],
                [
                    "UNSEAL_ATTEMPT_RESERVED",
                    "LABEL_ACCESS_STARTED",
                    "UNSEAL_COMPLETED",
                    "RECOMPUTE_STARTED",
                    "RECOMPUTE_COMPLETED",
                ],
            )
            self.assertEqual(
                prereqs["label_receipt_output_path"].stat().st_mode & 0o777,
                0o600,
            )
            self.assertEqual(prereqs["label_root"].parent.stat().st_mode & 0o777, 0o700)

    def test_mdd_uses_sample_sd_and_reports_preregistered_sigma_grid(self):
        result = orchestrator.calculate_mdd(
            dev_group_differences=[-0.1, 0.0, 0.1],
            effective_edb_groups=49,
        )
        self.assertAlmostEqual(result["sigma_dev"], 0.1)
        self.assertAlmostEqual(result["mdd_from_sigma_dev"], 2.8 * 0.1 / 7)
        self.assertEqual(set(result["sensitivity_grid"]), {"0.05", "0.10", "0.15", "0.20"})
        self.assertIn("may not transfer", result["limitation"])


class SyntheticCustodyEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.codebook = core.load_codebook(
            Path(converter.__file__).with_name("edb_s7_codebook_v1.json")
        )

    def test_complete_evaluation_json_is_stable_across_python_hash_seeds(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            signal_root, score_root, label_root = (
                root / "signals",
                root / "scores",
                root / "labels",
            )
            tokens = [_token(index + 3000) for index in range(30)]
            groups = {token: _token(index + 5000) for index, token in enumerate(tokens)}
            signal_entries, label_entries, score_entries = [], [], []
            dispositions = []
            for index, token in reversed(list(enumerate(tokens))):
                stem = f"{token.split(':', 1)[1]}/segment-00.npy"
                signal = np.linspace(-1, 1, 40_000, dtype=np.float32)
                label = np.zeros(40_000, dtype=np.uint8)
                label[100 + index : 200 + index] = 1
                signal_sha = _save_npy(signal_root / stem, signal)
                label_sha = _save_npy(label_root / stem, label)
                signal_entries.append(
                    {
                        "record_token": token,
                        "segment_index": 0,
                        "path": stem,
                        "sha256": signal_sha,
                    }
                )
                label_entries.append(
                    {
                        "record_token": token,
                        "segment_index": 0,
                        "path": stem,
                        "sha256": label_sha,
                    }
                )
                score_files = {}
                for arm, values in (
                    ("B0", np.linspace(0, 1, 40_000, dtype=np.float32)),
                    ("COMB", np.linspace(1, 0, 40_000, dtype=np.float32)),
                ):
                    relative = f"{arm}/{stem}"
                    score_sha = _save_npy(
                        score_root / relative,
                        values + np.float32(index / 1000),
                    )
                    score_files[arm] = {"path": relative, "sha256": score_sha}
                score_entries.append(
                    {
                        "record_token": token,
                        "segment_index": 0,
                        "window_length": 100,
                        "source_segment_sha256": signal_sha,
                        "scores": score_files,
                    }
                )
                dispositions.append(_label_disposition(token))
            bundle_path = root / "bundle.json"
            _write_json(
                bundle_path,
                {
                    "groups": [
                        {"token": token, "group": groups[token]}
                        for token in reversed(tokens)
                    ],
                    "score_receipt": {
                        "schema_version": evaluator.SCORE_RECEIPT_SCHEMA,
                        "status": "FROZEN",
                        "signal_index": 0,
                        "allowed_arms": ["B0", "COMB"],
                        "primary_contrast": {
                            "reference_arm": "B0",
                            "contrast_arm": "COMB",
                        },
                        "segments": score_entries,
                    },
                    "signal_receipt": {
                        "schema_version": evaluator.SIGNAL_RECEIPT_SCHEMA,
                        "export_directory_files": signal_entries,
                    },
                    "label_receipt": {
                        "schema_version": evaluator.LABEL_RECEIPT_SCHEMA,
                        "status": "COMPLETE",
                        "record_dispositions": dispositions,
                        "metadata_qualified_records": 30,
                        "included_records": 30,
                        "contract_excluded_records": 0,
                        "label_files": label_entries,
                    },
                    "score_root": str(score_root),
                    "signal_root": str(signal_root),
                    "label_root": str(label_root),
                },
            )
            program = r'''
import hashlib, json, sys
from pathlib import Path
import s7_edb_custody_evaluator as evaluator
bundle = json.loads(Path(sys.argv[1]).read_text())
groups = {row["token"]: row["group"] for row in bundle["groups"]}
def metric(row, label, signal, scores):
    return [
        {"method": arm, "metric": "VUS-PR", "value": 0.4 if arm == "B0" else 0.6,
         "scope": "whole_series"}
        for arm in scores
    ]
result = evaluator._evaluate_score_receipt(
    score_receipt=bundle["score_receipt"],
    signal_receipt=bundle["signal_receipt"],
    label_receipt=bundle["label_receipt"],
    roster_groups=groups,
    score_root=Path(bundle["score_root"]),
    signal_root=Path(bundle["signal_root"]),
    label_root=Path(bundle["label_root"]),
    harness_dir=Path("unused"),
    evaluate_one=metric,
    expected_segment_count=1,
)
payload = json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
print(hashlib.sha256(payload).hexdigest())
'''
            digests = []
            for hash_seed in ("1", "8675309"):
                environment = dict(os.environ)
                environment["PYTHONHASHSEED"] = hash_seed
                completed = subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        "-c",
                        program,
                        str(bundle_path),
                    ],
                    cwd=Path(__file__).parent,
                    env=environment,
                    check=True,
                    capture_output=True,
                    text=True,
                )
                digests.append(completed.stdout.strip())
            self.assertEqual(digests[0], digests[1])

    def test_converter_to_segments_to_aggregate_and_shared_parser(self):
        annotations = [
            core.Annotation(100, "s", 0, "(ST0+"),
            core.Annotation(200, "s", 0, "ST0-)"),
            core.Annotation(39_990, "T", 0, "(T0+"),
            core.Annotation(40_010, "T", 0, "T0+)"),
            core.Annotation(80_000, "s", 0, "(ST0+"),
            core.Annotation(81_000, "T", 0, "(T0+"),
            core.Annotation(82_000, "T", 0, "T0+)"),
            core.Annotation(90_000, "s", 0, "ST0-)"),
            core.Annotation(120_000, "s", 0, "(ST0+"),
            core.Annotation(160_000, "s", 0, "ST0-)"),
        ]
        parsed, masks = converter.convert_record(
            annotations, record_length=1_800_000, codebook=self.codebook
        )
        expected = np.zeros(1_800_000, dtype=np.uint8)
        for start, end in (
            (100, 200),
            (39_990, 40_010),
            (80_000, 90_000),
            (120_000, 160_000),
        ):
            expected[start:end] = 1
        converted = np.frombuffer(masks[0], dtype=np.uint8)
        np.testing.assert_array_equal(converted, expected)
        segmented = converter.segment_mask(masks[0])
        self.assertEqual(len(segmented), 45)
        self.assertTrue(all(len(segment) == 40_000 for segment in segmented))
        self.assertTrue(any(np.all(segment) for segment in segmented))
        self.assertTrue(any(not np.any(segment) for segment in segmented))

        # The audit entry and converter import the same frozen parser module.
        self.assertEqual(audit.audit_record.__module__, core.__name__)
        self.assertEqual(converter.parse_record.__module__, core.__name__)
        self.assertGreater(len(parsed.intervals), 0)

        with self.assertRaises(core.EDBRecordError):
            converter.convert_record(
                [core.Annotation(300, "s", 0, "ST0+)")],
                record_length=1_800_000,
                codebook=self.codebook,
            )

        token = _token(7)
        groups = {token: _token(1007)}
        raw_signal = np.sin(
            np.arange(1_800_000, dtype=np.float32) * np.float32(0.003)
        )
        arm0 = np.linspace(0, 1, 40_000, dtype=np.float32)
        arm1 = np.linspace(1, 0, 40_000, dtype=np.float32)
        calls = []

        def synthetic_evaluate_one(row, label, raw_x, scores):
            calls.append((len(label), row["train_end"], tuple(sorted(scores))))
            rows = []
            for arm in scores:
                if not np.any(label):
                    rows.extend(
                        [
                            {
                                "method": arm,
                                "metric": "official_vus_pr_status",
                                "value": "undefined_no_positive_events",
                                "scope": "whole_series",
                            },
                            {
                                "method": arm,
                                "metric": "VUS-PR",
                                "value": float("nan"),
                                "scope": "whole_series",
                            },
                        ]
                    )
                else:
                    rows.append(
                        {
                            "method": arm,
                            "metric": "VUS-PR",
                            "value": 0.6 if arm == "B0" else 0.65,
                            "scope": "whole_series",
                        }
                    )
            return rows

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            signal_root = root / "signal"
            label_root = root / "labels"
            score_root = root / "scores"
            signal_manifest = []
            label_manifest = []
            score_segments = []
            for index, (signal_piece, label_piece) in enumerate(
                zip(
                    np.split(raw_signal, 45),
                    segmented,
                    strict=True,
                )
            ):
                stem = f"{token.split(':', 1)[1]}/segment-{index:02d}.npy"
                signal_path = signal_root / stem
                label_path = label_root / stem
                signal_sha = _save_npy(signal_path, signal_piece)
                label_sha = _save_npy(
                    label_path, np.frombuffer(label_piece, dtype=np.uint8)
                )
                signal_manifest.append(
                    {
                        "record_token": token,
                        "segment_index": index,
                        "path": stem,
                        "sha256": signal_sha,
                    }
                )
                label_manifest.append(
                    {
                        "record_token": token,
                        "segment_index": index,
                        "path": stem,
                        "sha256": label_sha,
                    }
                )
                score_map = {}
                for arm, values in (("B0", arm0), ("COMB", arm1)):
                    score_path = score_root / arm / stem
                    score_sha = _save_npy(score_path, values)
                    score_map[arm] = {"path": f"{arm}/{stem}", "sha256": score_sha}
                score_segments.append(
                    {
                        "record_token": token,
                        "segment_index": index,
                        "window_length": 100,
                        "source_segment_sha256": signal_sha,
                        "scores": score_map,
                    }
                )
            result = evaluator._evaluate_score_receipt(
                score_receipt={
                    "schema_version": evaluator.SCORE_RECEIPT_SCHEMA,
                    "status": "FROZEN",
                    "signal_index": 0,
                    "allowed_arms": ["B0", "COMB"],
                    "primary_contrast": {
                        "reference_arm": "B0",
                        "contrast_arm": "COMB",
                    },
                    "segments": score_segments,
                },
                signal_receipt={
                    "schema_version": evaluator.SIGNAL_RECEIPT_SCHEMA,
                    "export_directory_files": signal_manifest,
                },
                label_receipt={
                    "schema_version": evaluator.LABEL_RECEIPT_SCHEMA,
                    "status": "COMPLETE",
                    "record_dispositions": [_label_disposition(token)],
                    "metadata_qualified_records": 1,
                    "included_records": 1,
                    "contract_excluded_records": 0,
                    "label_files": label_manifest,
                },
                roster_groups=groups,
                score_root=score_root,
                signal_root=signal_root,
                label_root=label_root,
                harness_dir=Path("unused"),
                evaluate_one=synthetic_evaluate_one,
            )
        self.assertEqual(len(calls), 3 * 3)
        self.assertTrue(all(length == 40_000 and cut == 0 for length, cut, _ in calls))
        self.assertEqual(result["metadata_qualified_records"], 1)
        self.assertEqual(result["score_segment_count"], 45)
        self.assertEqual(result["definable_segment_count"], 3)
        self.assertEqual(result["single_class_segment_count"], 42)
        self.assertEqual(result["all_normal_segment_count"], 41)
        self.assertEqual(result["all_abnormal_segment_count"], 1)
        self.assertEqual(
            result["computation_failure_counts_by_arm"]["B0"][
                "undefined_no_positive_events"
            ],
            0,
        )
        self.assertEqual(result["effective_subject_groups"], 1)
        self.assertEqual(result["evaluation_status"], "INSUFFICIENT_UNITS")
        self.assertEqual(
            set(result["fixed_window_sensitivity"]),
            {"100", "250"},
        )
        self.assertEqual(result["evaluate_one_calls_including_test_only_metrics"], 9)
        self.assertNotIn("record_token", json.dumps(result))

    def test_receipt_arm_allowlist_and_failure_states_fail_closed(self):
        token = _token(9)
        groups = {token: _token(1009)}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            label = np.zeros(40_000, dtype=np.uint8)
            label[100:200] = 1
            signal = np.sin(np.arange(40_000, dtype=np.float32) * 0.01)
            signal_path = root / "signal.npy"
            label_path = root / "label.npy"
            signal_sha = _save_npy(signal_path, signal)
            label_sha = _save_npy(label_path, label)
            score_files = {}
            for arm in ("B0", "COMB"):
                score_path = root / f"{arm}.npy"
                score_sha = _save_npy(
                    score_path, np.linspace(0, 1, 40_000, dtype=np.float32)
                )
                score_files[arm] = {"path": score_path.name, "sha256": score_sha}

            def status_fixture(row, label, raw_x, scores):
                rows = []
                for arm in scores:
                    if arm == "B0":
                        rows.append(
                            {
                                "method": arm,
                                "metric": "official_error",
                                "value": "fixture",
                                "scope": "whole_series",
                            }
                        )
                    else:
                        # A non-empty row list without a whole-series VUS-PR
                        # row must be counted as a missing metric row.
                        rows.append(
                            {
                                "method": arm,
                                "metric": "AUC-PR",
                                "value": 0.5,
                                "scope": "whole_series",
                            }
                        )
                return rows

            score_receipt = {
                "schema_version": evaluator.SCORE_RECEIPT_SCHEMA,
                "status": "FROZEN",
                "signal_index": 0,
                "allowed_arms": ["B0", "COMB"],
                "primary_contrast": {
                    "reference_arm": "B0",
                    "contrast_arm": "COMB",
                },
                "segments": [
                    {
                        "record_token": token,
                        "segment_index": 0,
                        "window_length": 100,
                        "source_segment_sha256": signal_sha,
                        "scores": score_files,
                    }
                ],
            }
            common = dict(
                score_receipt=score_receipt,
                signal_receipt={
                    "schema_version": evaluator.SIGNAL_RECEIPT_SCHEMA,
                    "export_directory_files": [
                        {
                            "record_token": token,
                            "segment_index": 0,
                            "path": signal_path.name,
                            "sha256": signal_sha,
                        }
                    ],
                },
                label_receipt={
                    "schema_version": evaluator.LABEL_RECEIPT_SCHEMA,
                    "status": "COMPLETE",
                    "record_dispositions": [_label_disposition(token)],
                    "metadata_qualified_records": 1,
                    "included_records": 1,
                    "contract_excluded_records": 0,
                    "label_files": [
                        {
                            "record_token": token,
                            "segment_index": 0,
                            "path": label_path.name,
                            "sha256": label_sha,
                        }
                    ],
                },
                roster_groups=groups,
                score_root=root,
                signal_root=root,
                label_root=root,
                harness_dir=Path("unused"),
            )
            result = evaluator._evaluate_score_receipt(
                **common, evaluate_one=status_fixture, expected_segment_count=1
            )
            self.assertEqual(result["evaluation_status"], "TRANSFER_BLOCKED_COMPUTE")
            self.assertEqual(
                result["computation_failure_counts_by_arm"]["B0"]["official_error"],
                1,
            )
            self.assertEqual(
                result["computation_failure_counts_by_arm"]["COMB"][
                    "missing_VUS-PR_row"
                ],
                1,
            )

            score_receipt["segments"][0]["scores"]["UNLISTED"] = {
                "path": "COMB.npy",
                "sha256": score_files["COMB"]["sha256"],
            }
            with self.assertRaisesRegex(ValueError, "unlisted or missing arm"):
                evaluator._evaluate_score_receipt(
                    **common,
                    evaluate_one=status_fixture,
                    expected_segment_count=1,
                )

    def test_converter_exclusions_flow_through_evaluator_without_zero_fill(self):
        records = [
            converter.LabelRecordInput(
                _token(201),
                _token(1201),
                [
                    core.Annotation(30, "s", 0, "(ST0+"),
                    core.Annotation(50, "s", 0, "ST0-)"),
                ],
                80,
            ),
            converter.LabelRecordInput(
                _token(202),
                _token(1202),
                [
                    core.Annotation(2, '"', 0, "(ST0+"),
                    core.Annotation(2, "s", 0, "(ST0-"),
                    core.Annotation(6, "s", 0, "ST0-)"),
                ],
                80,
            ),
            converter.LabelRecordInput(
                _token(203),
                _token(1203),
                [core.Annotation(3, "s", 0, "(ST0+")],
                80,
            ),
            converter.LabelRecordInput(_token(204), _token(1204), [], 80),
            converter.LabelRecordInput(
                _token(205),
                _token(1205),
                [
                    core.Annotation(0, "s", 0, "(ST0+"),
                    core.Annotation(40, "s", 0, "ST0-)"),
                ],
                80,
            ),
        ]
        groups = {row.record_token: row.subject_group_token for row in records}
        with tempfile.TemporaryDirectory() as directory, patch.object(
            evaluator, "SEGMENT_LENGTH", 40
        ):
            root = Path(directory)
            label_root = root / "labels"
            label_receipt = converter.build_label_bundle(
                records,
                label_root=label_root,
                codebook_path=Path(converter.__file__).with_name(
                    "edb_s7_codebook_v1.json"
                ),
                segment_length=40,
                enforce_global_gate=False,
            )
            dispositions = {
                row["record_token"]: row for row in label_receipt["record_dispositions"]
            }
            self.assertEqual(dispositions[_token(201)]["disposition"], "INCLUDE")
            self.assertEqual(
                dispositions[_token(202)]["reason_category"],
                "AMBIGUOUS_NOTE_EPISODE",
            )
            self.assertEqual(
                dispositions[_token(203)]["reason_category"],
                "UNPAIRED_ST_START",
            )
            self.assertEqual(dispositions[_token(204)]["disposition"], "INCLUDE")
            self.assertEqual(dispositions[_token(205)]["disposition"], "INCLUDE")
            excluded = {_token(202), _token(203)}
            self.assertFalse(
                any(row["record_token"] in excluded for row in label_receipt["label_files"])
            )
            self.assertEqual(len(label_receipt["label_files"]), 6)

            signal_root, score_root = root / "signals", root / "scores"
            signal_entries, score_entries = [], []
            for token in groups:
                for segment in range(2):
                    stem = f"{token.split(':', 1)[1]}/segment-{segment:02d}.npy"
                    signal = np.linspace(-1, 1, 40, dtype=np.float32)
                    signal_sha = _save_npy(signal_root / stem, signal)
                    signal_entries.append(
                        {
                            "record_token": token,
                            "segment_index": segment,
                            "path": stem,
                            "sha256": signal_sha,
                        }
                    )
                    score_files = {}
                    for arm, values in (
                        ("B0", np.linspace(0, 1, 40, dtype=np.float32)),
                        ("COMB", np.linspace(1, 0, 40, dtype=np.float32)),
                    ):
                        score_path = score_root / arm / stem
                        score_sha = _save_npy(score_path, values)
                        score_files[arm] = {
                            "path": f"{arm}/{stem}",
                            "sha256": score_sha,
                        }
                    score_entries.append(
                        {
                            "record_token": token,
                            "segment_index": segment,
                            "window_length": 10,
                            "source_segment_sha256": signal_sha,
                            "scores": score_files,
                        }
                    )

            def synthetic_metric(row, label, raw_signal, scores):
                return [
                    {
                        "method": arm,
                        "metric": "VUS-PR",
                        "scope": "whole_series",
                        "value": 0.4 if arm == "B0" else 0.6,
                    }
                    for arm in scores
                ]

            result = evaluator._evaluate_score_receipt(
                score_receipt={
                    "schema_version": evaluator.SCORE_RECEIPT_SCHEMA,
                    "status": "FROZEN",
                    "signal_index": 0,
                    "allowed_arms": ["B0", "COMB"],
                    "primary_contrast": {
                        "reference_arm": "B0",
                        "contrast_arm": "COMB",
                    },
                    "segments": score_entries,
                },
                signal_receipt={
                    "schema_version": evaluator.SIGNAL_RECEIPT_SCHEMA,
                    "export_directory_files": signal_entries,
                },
                label_receipt=label_receipt,
                roster_groups=groups,
                score_root=score_root,
                signal_root=signal_root,
                label_root=label_root,
                harness_dir=Path("unused"),
                evaluate_one=synthetic_metric,
                expected_segment_count=2,
            )
        self.assertEqual(result["contract_excluded_records"], 2)
        self.assertEqual(
            result["contract_exclusion_counts_by_reason"],
            {"AMBIGUOUS_NOTE_EPISODE": 1, "UNPAIRED_ST_START": 1},
        )
        self.assertEqual(result["included_records"], 3)
        self.assertEqual(result["definable_segment_count"], 2)
        self.assertEqual(result["all_normal_segment_count"], 3)
        self.assertEqual(result["all_abnormal_segment_count"], 1)
        self.assertEqual(result["single_class_segment_count"], 4)
        self.assertEqual(result["boundary_split_event_count"], 1)
        self.assertEqual(
            result["primary_contrast"]["common_successful_definable_segments"], 2
        )
        self.assertNotIn(_token(202), json.dumps(result))
        self.assertNotIn(_token(203), json.dumps(result))

    def test_primary_five_percent_gate_uses_b0_final_union_not_leave_one_out(self):
        token = _token(301)
        group = _token(1301)
        with tempfile.TemporaryDirectory() as directory, patch.object(
            evaluator, "SEGMENT_LENGTH", 40
        ):
            root = Path(directory)
            signal_root, label_root, score_root = (
                root / "signals",
                root / "labels",
                root / "scores",
            )
            signal_entries, label_entries, score_entries = [], [], []
            for segment in range(45):
                stem = f"{token.split(':', 1)[1]}/segment-{segment:02d}.npy"
                signal_sha = _save_npy(
                    signal_root / stem, np.linspace(0, 1, 40, dtype=np.float32)
                )
                label_sha = _save_npy(
                    label_root / stem,
                    np.r_[np.uint8(1), np.zeros(39, dtype=np.uint8)],
                )
                signal_entries.append(
                    {
                        "record_token": token,
                        "segment_index": segment,
                        "path": stem,
                        "sha256": signal_sha,
                    }
                )
                label_entries.append(
                    {
                        "record_token": token,
                        "segment_index": segment,
                        "path": stem,
                        "sha256": label_sha,
                    }
                )
                scores = {}
                for arm in ("B0", "COMB", "LOO"):
                    score_path = score_root / arm / stem
                    score_sha = _save_npy(
                        score_path, np.linspace(0, 1, 40, dtype=np.float32)
                    )
                    scores[arm] = {
                        "path": f"{arm}/{stem}",
                        "sha256": score_sha,
                    }
                score_entries.append(
                    {
                        "record_token": token,
                        "segment_index": segment,
                        "window_length": 10,
                        "source_segment_sha256": signal_sha,
                        "scores": scores,
                    }
                )

            def disjoint_failure_metric(row, label, raw_signal, scores):
                segment = int(row["id"].rsplit("-", 1)[1])
                failed = set()
                if segment in {0, 1}:
                    failed.add("B0")
                if segment in {2, 3}:
                    failed.add("COMB")
                if 4 <= segment < 14:
                    failed.add("LOO")
                rows = []
                for arm in scores:
                    if arm in failed:
                        rows.append(
                            {
                                "method": arm,
                                "metric": "official_error",
                                "value": "synthetic failure",
                                "scope": "whole_series",
                            }
                        )
                    else:
                        rows.append(
                            {
                                "method": arm,
                                "metric": "VUS-PR",
                                "value": 0.5 if arm == "B0" else 0.6,
                                "scope": "whole_series",
                            }
                        )
                return rows

            result = evaluator._evaluate_score_receipt(
                score_receipt={
                    "schema_version": evaluator.SCORE_RECEIPT_SCHEMA,
                    "status": "FROZEN",
                    "signal_index": 0,
                    "allowed_arms": ["B0", "COMB", "LOO"],
                    "primary_contrast": {
                        "reference_arm": "B0",
                        "contrast_arm": "COMB",
                    },
                    "segments": score_entries,
                },
                signal_receipt={
                    "schema_version": evaluator.SIGNAL_RECEIPT_SCHEMA,
                    "export_directory_files": signal_entries,
                },
                label_receipt={
                    "schema_version": evaluator.LABEL_RECEIPT_SCHEMA,
                    "status": "COMPLETE",
                    "record_dispositions": [_label_disposition(token)],
                    "metadata_qualified_records": 1,
                    "included_records": 1,
                    "contract_excluded_records": 0,
                    "label_files": label_entries,
                },
                roster_groups={token: group},
                score_root=score_root,
                signal_root=signal_root,
                label_root=label_root,
                harness_dir=Path("unused"),
                evaluate_one=disjoint_failure_metric,
                expected_segment_count=45,
            )
        self.assertEqual(result["computation_failure_fraction_by_arm"]["B0"], 2 / 45)
        self.assertEqual(result["computation_failure_fraction_by_arm"]["COMB"], 2 / 45)
        self.assertEqual(result["primary_failed_segment_union_count"], 4)
        self.assertAlmostEqual(result["primary_failed_segment_union_fraction"], 4 / 45)
        self.assertEqual(result["evaluation_status"], "TRANSFER_BLOCKED_COMPUTE")
        self.assertEqual(
            result["primary_contrast"]["common_successful_definable_segments"], 41
        )
        self.assertEqual(
            result["leave_one_out_vs_B0"]["LOO"][
                "common_successful_definable_segments"
            ],
            33,
        )
        self.assertEqual(result["effective_subject_groups"], 1)

    def test_default_path_calls_shared_stage4_evaluate_one_with_receipt_window(self):
        captured = []

        def fake_get_metrics(signal, label, *, slidingWindow, pred):
            captured.append(slidingWindow)
            return {
                "VUS-PR": 0.31,
                "VUS-ROC": 0.41,
                "AUC-PR": 0.51,
                "AUC-ROC": 0.61,
                "Standard-F1": 0.71,
                "PA-F1": 0.81,
                "Event-based-F1": 0.91,
                "R-based-F1": 0.21,
                "Affiliation-F": 0.11,
            }

        class FakeBasicMetricor:
            def metric_PR(self, label, signal):
                return 0.5

        def fake_generate_curve(label, signal, window, mode, rate):
            return [0.0] * 7 + [0.42]

        tsb = types.ModuleType("TSB_AD")
        tsb.__path__ = []
        evaluation_package = types.ModuleType("TSB_AD.evaluation")
        evaluation_package.__path__ = []
        metrics_module = types.ModuleType("TSB_AD.evaluation.metrics")
        metrics_module.get_metrics = fake_get_metrics
        basic_module = types.ModuleType("TSB_AD.evaluation.basic_metrics")
        basic_module.basic_metricor = FakeBasicMetricor
        basic_module.generate_curve = fake_generate_curve
        utils_package = types.ModuleType("TSB_AD.utils")
        utils_package.__path__ = []
        sliding_module = types.ModuleType("TSB_AD.utils.slidingWindows")
        sliding_module.find_length_rank = lambda *args, **kwargs: 999
        utils_package.slidingWindows = sliding_module

        injected = {
            "TSB_AD": tsb,
            "TSB_AD.evaluation": evaluation_package,
            "TSB_AD.evaluation.metrics": metrics_module,
            "TSB_AD.evaluation.basic_metrics": basic_module,
            "TSB_AD.utils": utils_package,
            "TSB_AD.utils.slidingWindows": sliding_module,
        }
        harness_dir = (
            Path(__file__).resolve().parents[3] / "stage4" / "harness"
        )
        with patch.dict(sys.modules, injected):
            rows = evaluator._invoke_evaluate_one(
                harness_dir=harness_dir,
                row={
                    "id": "synthetic-only",
                    "dataset": "European-ST-T",
                    "family": "EDB",
                    "train_end": 0,
                },
                label=np.r_[np.zeros(20_000, dtype=np.uint8), np.ones(20_000, dtype=np.uint8)],
                raw_signal=np.sin(np.arange(40_000, dtype=np.float64) * 0.01),
                scores={"B0": np.linspace(0, 1, 40_000, dtype=np.float32)},
                window_length=137,
                evaluate_one=None,
            )
        self.assertIn(137, captured)
        whole_series_vus = [
            row for row in rows
            if row["method"] == "B0"
            and row["metric"] == "VUS-PR"
            and row["scope"] == "whole_series"
        ]
        self.assertEqual(len(whole_series_vus), 1)
        self.assertEqual(whole_series_vus[0]["value"], 0.31)
        self.assertEqual(sliding_module.find_length_rank(), 999)


if __name__ == "__main__":
    unittest.main()

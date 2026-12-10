from __future__ import annotations

import hashlib
import csv
import json
import shutil
import sys
import tempfile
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
        "custody_permission_test": None,
    }
    for role, source in source_paths.items():
        target = repository / "deps" / f"{role}.artifact"
        target.parent.mkdir(parents=True, exist_ok=True)
        if source is None:
            if role == "custody_permission_test":
                _write_json(
                    target,
                    {
                        "schema_version": "S7_EDB_CUSTODY_BOUNDARY_V1",
                        "status": "VERIFIED",
                        "annotation_directory_read_denied_to_model": True,
                        "performed_at_utc": "2026-12-10T00:00:00Z",
                        "permission_test_command_sha256": "4" * 64,
                        "annotation_directory_acl_sha256": "5" * 64,
                        "same_account_or_agent": True,
                        "same_identity_disclosed": True,
                        "same_identity_compensating_controls_verified": True,
                    },
                )
            else:
                target.write_text(f"synthetic {role}\n", encoding="utf-8")
        else:
            shutil.copyfile(source, target)
        digest = _sha(target)
        dependency_paths[target.relative_to(repository).as_posix()] = digest
        dependency_roles[role] = digest
    dependency_hashes = dependency_paths
    scorer_sha = dependency_roles["streaming_scorer"]
    final_commit = "a" * 40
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
            "annotation_directory_read_denied_to_model": True,
            "permission_test_sha256": dependency_roles["custody_permission_test"],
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
    sanitized = {
        "schema_version": orchestrator.SANITIZED_CHAIN_SCHEMA,
        "status": "COMPLETE",
        "historical_prechecks": [
            {
                "attempt": 1,
                "result": "FAILED_BEFORE_FROZEN_AUDIT_ENTRY",
                "reason": "WRAPPER_FIELD_NAME_MISMATCH",
                "classification_result_produced": False,
            },
            {
                "attempt": 2,
                "result": "FAILED_BEFORE_FROZEN_AUDIT_ENTRY",
                "reason": "RECEIPT_CHAIN_MISMATCH",
                "classification_result_produced": False,
                "atr_access_status": "UNABLE_TO_DETERMINE",
            },
        ],
        "header_derivation": {
            "old_ingress_header_schema_manifest_sha256": "1" * 64,
            "new_rebuilt_header_schema_sha256": "2" * 64,
            "producer_sha256": "3" * 64,
            "configuration_sha256": "4" * 64,
        },
        "input_inventory": {
            "records_inventory_sha256": "5" * 64,
            "annotation_hash_manifest_sha256": "6" * 64,
        },
        "roster_binding": {
            "model_metadata_roster_sha256": "7" * 64,
            "model_roster_receipt_sha256": "8" * 64,
            "sorted_record_group_pair_digest_sha256": "9" * 64,
        },
        "audit_tools": {
            "frozen_audit_runner_sha256": "a" * 64,
            "frozen_codebook_sha256": "b" * 64,
            "frozen_annotation_core_sha256": "c" * 64,
            "frozen_converter_sha256": "d" * 64,
            "custody_wrapper_sha256": "e" * 64,
        },
        "successful_audit": {
            "completed_at_utc": "2026-12-10T01:02:03Z",
            "wrapper_sha256": "e" * 64,
            "unique_ledger_entry_sha256": "f" * 64,
            "audit_summary_sha256": "1" * 64,
            "rule_audit_rerun": False,
        },
    }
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
            )
            self.assertEqual(receipt["record_count"], 89)
            self.assertEqual(receipt["segment_file_count"], 4_005)
            self.assertEqual(len(receipt["export_directory_files"]), 4_005)
            self.assertEqual(
                receipt["export_directory_files"][0]["sha256"],
                _sha(output / receipt["export_directory_files"][0]["path"]),
            )
            self.assertFalse(receipt_path.is_relative_to(output))


class UnsealOrchestratorTests(unittest.TestCase):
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
            token: _token(1401 + index) for index, token in enumerate(tokens)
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
                "metadata_qualified_subject_groups": record_count,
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
            "github_commit_sha": "b" * 40,
            "github_path": "score-receipt.json",
            "segments": score_entries,
        }
        score_receipt_path = repository / "score-receipt.json"
        _write_json(score_receipt_path, score_receipt)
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
                orchestrator.run_unseal(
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
            public_chain = (
                Path(__file__).with_name("s7_edb_sanitized_receipt_chain_v1.json")
                .read_text(encoding="utf-8")
            )
            prereqs["sanitized.json"].write_text(public_chain, encoding="utf-8")
            label_calls, github_calls = [], []
            with self.assertRaisesRegex(
                orchestrator.PrelabelGateError, "sanitized custody receipt chain"
            ):
                orchestrator.run_unseal(
                    **self._run_kwargs(
                        prereqs,
                        lambda groups: label_calls.append(groups) or [],
                        lambda **kwargs: github_calls.append(kwargs) or {},
                    )
                )
            self.assertEqual(label_calls, [])
            self.assertEqual(github_calls, [])
            self.assertFalse(prereqs["ledger_path"].exists())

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
                orchestrator.run_unseal(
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
                record_count=30,
                segment_count=45,
                segment_length=40,
            )
            calls = []

            def annotation_loader(groups):
                calls.append("labels-opened")
                return [
                    converter.LabelRecordInput(
                        token,
                        groups[token],
                        [
                            core.Annotation(30, "s", 0, "(ST0+"),
                            core.Annotation(50, "s", 0, "ST0-)"),
                        ],
                        1_800,
                    )
                    for token in groups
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
            result = orchestrator.run_unseal(
                **self._run_kwargs(prereqs, annotation_loader, fake_github),
                evaluate_one=synthetic_metric,
            )
            self.assertEqual(calls, ["labels-opened"])
            self.assertEqual(result["orchestrator_status"], "UNSEALED_ONCE")
            self.assertEqual(result["evaluation_status"], "EXPLORATORY_TRANSFER_SUPPORTED")
            self.assertEqual(result["effective_subject_groups"], 30)
            self.assertEqual(result["included_records"], 30)
            self.assertEqual(result["contract_excluded_records"], 0)
            self.assertEqual(result["primary_contrast"]["common_successful_definable_segments"], 60)
            self.assertEqual(result["boundary_split_event_count"], 30)
            self.assertEqual(len(result["group_level_primary_differences"]), 30)
            self.assertIsNotNone(
                result["descriptive_metrics_by_arm"]["B0"]["mean_average_precision"]
            )
            self.assertTrue(prereqs["output_path"].is_file())
            group_table = prereqs["repository"] / "groups.csv"
            self.assertTrue(group_table.is_file())
            with group_table.open(newline="", encoding="utf-8") as stream:
                table_rows = list(csv.DictReader(stream))
            self.assertEqual(len(table_rows), 30)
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
            self.assertEqual({row["effective_n"] for row in table_rows}, {"30"})
            ledger_events = [
                json.loads(line)
                for line in prereqs["ledger_path"].read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(
                [event["event"] for event in ledger_events],
                ["UNSEAL_ATTEMPT_RESERVED", "UNSEAL_COMPLETED"],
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
            result = evaluator.evaluate_score_receipt(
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
            result = evaluator.evaluate_score_receipt(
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
                evaluator.evaluate_score_receipt(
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

            result = evaluator.evaluate_score_receipt(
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

            result = evaluator.evaluate_score_receipt(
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

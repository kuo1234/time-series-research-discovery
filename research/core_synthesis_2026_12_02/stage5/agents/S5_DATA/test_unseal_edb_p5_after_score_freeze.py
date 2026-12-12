#!/usr/bin/env python3
"""Synthetic-only tests for EDB P5 receipt gates and fail-closed conversion."""
from __future__ import annotations

import csv
import hashlib
import json
import tempfile
import unittest
from unittest import mock
from pathlib import Path

import numpy as np

import unseal_edb_p5_after_score_freeze as custodian
from wfdb_st_episode_labels import load_codebook_object, signature_for


SCRIPT_DIR = Path(__file__).resolve().parent
SYNTHETIC_RECORD = "synthetic-record-0001"
SYNTHETIC_GROUP = "synthetic-subject-0001"
SYNTHETIC_SEGMENT_LENGTH = 4
SYNTHETIC_SEGMENT_COUNT = 2


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class GitHubReceiptVerificationTests(unittest.TestCase):
    def test_fetches_receipt_at_exact_commit_and_verifies_bytes(self) -> None:
        content = b'{"schema_version":"synthetic"}\n'

        class Response:
            def __init__(self, body: bytes):
                self.body = body

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self):
                return self.body

        expected_sha = hashlib.sha256(content).hexdigest()
        with mock.patch.object(
            custodian.urllib.request,
            "urlopen",
            side_effect=[
                Response(json.dumps({"sha": "d91d0e4" + "0" * 33}).encode()),
                Response(content),
            ],
        ) as urlopen:
            actual_sha = custodian.verify_github_receipt(
                repository="owner/repo",
                path="receipts/score-freeze.json",
                commit="d91d0e4",
                expected_sha256=expected_sha,
            )

        commit_request = urlopen.call_args_list[0].args[0]
        receipt_request = urlopen.call_args_list[1].args[0]
        self.assertEqual(
            commit_request.full_url,
            "https://api.github.com/repos/owner/repo/commits/d91d0e4",
        )
        self.assertEqual(
            receipt_request.full_url,
            "https://api.github.com/repos/owner/repo/contents/"
            "receipts/score-freeze.json?ref=" + "d91d0e4" + "0" * 33,
        )
        self.assertEqual(
            receipt_request.headers["Accept"],
            "application/vnd.github.raw+json",
        )
        self.assertEqual(actual_sha, expected_sha)

    def test_rejects_tampered_or_missing_github_receipt(self) -> None:
        content = b'{"schema_version":"synthetic"}\n'

        class Response:
            def __init__(self, body: bytes):
                self.body = body

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self):
                return self.body

        with mock.patch.object(
            custodian.urllib.request,
            "urlopen",
            side_effect=[
                Response(json.dumps({"sha": "d91d0e4" + "0" * 33}).encode()),
                Response(content + b" "),
            ],
        ):
            with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                custodian.verify_github_receipt(
                    repository="owner/repo",
                    path="receipts/score-freeze.json",
                    commit="d91d0e4",
                    expected_sha256=hashlib.sha256(content).hexdigest(),
                )

        missing_file = custodian.urllib.error.HTTPError(
            "https://api.github.com/",
            404,
            "Not Found",
            {},
            None,
        )
        try:
            with mock.patch.object(
                custodian.urllib.request,
                "urlopen",
                side_effect=[
                    Response(json.dumps({"sha": "d91d0e4" + "0" * 33}).encode()),
                    missing_file,
                ],
            ):
                with self.assertRaisesRegex(RuntimeError, "could not be verified"):
                    custodian.verify_github_receipt(
                        repository="owner/repo",
                        path="receipts/missing.json",
                        commit="d91d0e4",
                        expected_sha256=hashlib.sha256(content).hexdigest(),
                    )
        finally:
            missing_file.close()


class StrictSyntheticConverterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.codebook = load_codebook_object({
            "schema_version": "WFDB_ST_T_SIGNATURE_CODEBOOK_V1",
            "status": "FROZEN",
            "target_rules": [
                self._rule('"', "ST EPISODE START", "ST", "start"),
                self._rule('"', "ST EPISODE END", "ST", "end"),
            ],
            "reviewed_non_target": [],
        })

    @staticmethod
    def _rule(symbol, aux, family, action):
        signature, _ = signature_for(custodian.Annotation(0, symbol, 0, aux))
        return {
            "symbol": signature.symbol,
            "aux_style": signature.aux_style,
            "channel": signature.channel,
            "family": family,
            "action": action,
            "allow_redacted_words": False,
        }

    def test_paired_synthetic_st_and_t_markers_convert(self) -> None:
        labels, recognized = custodian.strict_convert_record(
            [
                custodian.Annotation(1, '"', 0, "ST EPISODE START"),
                custodian.Annotation(4, '"', 0, "ST EPISODE END"),
            ],
            record_length=8,
            codebook=self.codebook,
        )
        np.testing.assert_array_equal(
            labels, np.array([0, 1, 1, 1, 0, 0, 0, 0], dtype=np.uint8)
        )
        self.assertTrue(recognized)

    def test_unpaired_start_fails_closed_instead_of_tail_closing(self) -> None:
        with self.assertRaises(custodian.RecordReject) as raised:
            custodian.strict_convert_record(
                [custodian.Annotation(2, '"', 0, "ST EPISODE START")],
                record_length=8,
                codebook=self.codebook,
            )
        self.assertEqual(raised.exception.category, "UNPAIRED_EPISODE_START")
        self.assertTrue(raised.exception.recognized_target_marker)

    def test_unpaired_end_fails_closed(self) -> None:
        with self.assertRaises(custodian.RecordReject) as raised:
            custodian.strict_convert_record(
                [custodian.Annotation(2, '"', 0, "ST EPISODE END")],
                record_length=8,
                codebook=self.codebook,
            )
        self.assertEqual(raised.exception.category, "UNPAIRED_EPISODE_END")

    def test_unlisted_target_signature_fails_as_label_contract_blocked(self) -> None:
        with self.assertRaises(custodian.RecordReject) as raised:
            custodian.strict_convert_record(
                [custodian.Annotation(2, "s", 1)],
                record_length=8,
                codebook=self.codebook,
            )
        self.assertEqual(raised.exception.category, "LABEL_CONTRACT_BLOCKED")
        self.assertFalse(raised.exception.recognized_target_marker)

    def test_channel_mismatch_is_not_silently_ignored(self) -> None:
        with self.assertRaises(custodian.RecordReject) as raised:
            custodian.strict_convert_record(
                [
                    custodian.Annotation(0, '"', 1, "ST EPISODE START"),
                    custodian.Annotation(2, '"', 0, "ST EPISODE START"),
                ],
                record_length=8,
                codebook=self.codebook,
            )
        self.assertEqual(raised.exception.category, "LABEL_CONTRACT_BLOCKED")


class SyntheticReceiptAndUnsealTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="edb-p5-synthetic-unseal-")
        self.base = Path(self.temp.name)
        self.root = self.base / "custody"
        self.score_root = self.base / "score_freeze"
        self.roster_path = self.root / "metadata/edb_p5_roster_v1.csv"
        self.codebook_path = self.root / "metadata/edb_st_t_codebook_v1.json"
        self.receipt_path = self.score_root / "edb_p5_freeze_receipt_v1.json"
        self.score_root.mkdir(parents=True)
        (self.root / "metadata").mkdir(parents=True)
        (self.root / "inputs").mkdir(parents=True)
        (self.root / "private").mkdir(parents=True)
        (self.root / "records").mkdir(parents=True)
        self.key = b"synthetic-custodian-key-" + b"x" * 16
        (self.root / "private/e1a_hmac.key").write_bytes(self.key)
        self._make_synthetic_custody_metadata()
        self._make_codebook_and_validation()
        self._make_synthetic_roster()
        self._make_synthetic_sealed_files()
        self._make_receipt()

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _make_synthetic_custody_metadata(self) -> None:
        (self.root / "metadata/RECORDS").write_text(
            SYNTHETIC_RECORD + "\n",
            encoding="ascii",
        )
        with (self.root / "inputs/edb_subject_graph_v1.csv").open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=("record_id", "subject_group_id", "reviewer_exposure"),
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerow({
                "record_id": SYNTHETIC_RECORD,
                "subject_group_id": SYNTHETIC_GROUP,
                "reviewer_exposure": "NO_SPECIFIC_UNIT_IDENTIFIED",
            })
        lead_hmac = custodian.hmac_hex(
            self.key,
            b"edb-lead-class\x00",
            "synthetic-lead",
        )
        schema = [{
            "record_id": SYNTHETIC_RECORD,
            "fs_hz": 250.0,
            "sig_len": 8,
            "signal0_schema_hmac": "0" * 64,
            "lead_class_hmac": lead_hmac,
        }]
        (self.root / "metadata/header_schema_v1.json").write_text(
            json.dumps(schema),
            encoding="utf-8",
        )
        authorization = {
            "schema_version": "EDB_OWNER_AUTHORIZATION_V1",
            "authorization_status": "CONFIRMED",
            "source": "synthetic-only",
            "authorization_version": "synthetic",
            "research_purpose": "synthetic unit test",
            "release_scope": "AGGREGATE_METRICS_AND_GROUP_LEVEL_DIFFERENCES",
            "owner_name": "synthetic test fixture",
            "owner_confirmed_at_utc": "2026-01-01",
            "owner_attestation": "synthetic test only",
            "citation": "synthetic",
            "no_redistribution": True,
            "p5_development_gate": "PASS",
        }
        (self.root / "metadata/owner_authorization_v1.json").write_text(
            json.dumps(authorization),
            encoding="utf-8",
        )

    def _make_codebook_and_validation(self) -> None:
        start, _ = signature_for(
            custodian.Annotation(0, '"', 0, "ST EPISODE START")
        )
        end, _ = signature_for(
            custodian.Annotation(0, '"', 0, "ST EPISODE END")
        )
        self.codebook = {
            "schema_version": "WFDB_ST_T_SIGNATURE_CODEBOOK_V1",
            "status": "FROZEN",
            "target_rules": [
                {
                    "symbol": start.symbol,
                    "aux_style": start.aux_style,
                    "channel": start.channel,
                    "family": "ST",
                    "action": "start",
                    "allow_redacted_words": False,
                },
                {
                    "symbol": end.symbol,
                    "aux_style": end.aux_style,
                    "channel": end.channel,
                    "family": "ST",
                    "action": "end",
                    "allow_redacted_words": False,
                },
            ],
            "reviewed_non_target": [],
        }
        self.codebook_path.write_text(
            json.dumps(self.codebook, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        self.vocabulary_scan_path = (
            self.root / "metadata/edb_st_t_vocabulary_scan_v1.json"
        )
        scan = {
            "schema_version": "EDB_ST_T_VOCABULARY_SCAN_V1",
            "scope": "DISTINCT_SIGNATURES_ONLY_NO_COUNTS_IDS_OR_POSITIONS",
            "contract_status": "COVERAGE_COMPLETE",
            "signatures": [
                {
                    "symbol": start.symbol,
                    "aux_style": start.aux_style,
                    "channel": start.channel,
                    "whitelist_status": "COVERED_TARGET",
                },
                {
                    "symbol": end.symbol,
                    "aux_style": end.aux_style,
                    "channel": end.channel,
                    "whitelist_status": "COVERED_TARGET",
                },
            ],
        }
        self.vocabulary_scan_path.write_text(
            json.dumps(scan, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        record_hmac = "EDB-HMAC-SHA256:" + custodian.hmac_hex(
            self.key, b"edb-record\x00", SYNTHETIC_RECORD
        )
        e1b_validation = {
            "schema_version": "EDB_E1B_SIGNAL_VALIDATION_V1",
            "label_contract_status": "COVERAGE_COMPLETE",
            "records": [{
                "record_hmac": record_hmac,
                "signal0_format_decoded": True,
                "physical_units_decoded": True,
                "sampling_rate_hz": 250.0,
                "signal_length_samples": 8,
                "episode_channel_matches_signal0": True,
            }],
            "header_schema_sha256": sha256_file(
                self.root / "metadata/header_schema_v1.json"
            ),
            "codebook_sha256": sha256_file(self.codebook_path),
            "vocabulary_scan_sha256": sha256_file(self.vocabulary_scan_path),
        }
        (self.root / "metadata/e1b_signal_validation_v1.json").write_text(
            json.dumps(e1b_validation, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    def _make_synthetic_roster(self) -> None:
        expected, _ = custodian.read_custody_index(
            self.root,
            self.key,
            enforce_formal_counts=False,
            expected_length=8,
        )
        with self.roster_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=list(custodian.ROSTER_FIELDS),
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(expected)
        self.roster_sha = sha256_file(self.roster_path)
        self.roster_rows = expected

    def _make_synthetic_sealed_files(self) -> None:
        header = (
            f"{SYNTHETIC_RECORD} 1 250 8\n"
            f"{SYNTHETIC_RECORD}.dat 16 200/mV 11 0 0 0 0 synthetic-lead\n"
        )
        (self.root / "records" / f"{SYNTHETIC_RECORD}.hea").write_text(
            header,
            encoding="ascii",
        )
        annotation_path = self.root / "records" / f"{SYNTHETIC_RECORD}.atr"
        annotation_path.write_bytes(b"synthetic annotation fixture; never WFDB")
        annotation_rows = [{
            "record_id": SYNTHETIC_RECORD,
            "bytes": annotation_path.stat().st_size,
            "sha256": sha256_file(annotation_path),
        }]
        (self.root / "metadata/annotation_hashes.sha256.json").write_text(
            json.dumps(annotation_rows, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        self.synthetic_annotations = [
            custodian.Annotation(1, '"', 0, "ST EPISODE START"),
            custodian.Annotation(4, '"', 0, "ST EPISODE END"),
        ]

    def _make_receipt(self) -> None:
        score_path = self.score_root / "opaque_synthetic_scores.npz"
        arrays = {
            f"{method}_segment_{segment_index}": np.linspace(
                0.0, 1.0, SYNTHETIC_SEGMENT_LENGTH, dtype=np.float32
            )
            for method in custodian.P5_METHODS
            for segment_index in range(SYNTHETIC_SEGMENT_COUNT)
        }
        np.savez_compressed(score_path, **arrays)
        score_sha = sha256_file(score_path)
        roster_row = self.roster_rows[0]
        score_rows = []
        for segment_index in range(SYNTHETIC_SEGMENT_COUNT):
            start_sample = segment_index * SYNTHETIC_SEGMENT_LENGTH
            for method in custodian.P5_METHODS:
                score_rows.append({
                    "record_hmac": roster_row["record_hmac"],
                    "subject_group_hmac": roster_row["subject_group_hmac"],
                    "lead_class_hmac": roster_row["lead_class_hmac"],
                    "segment_index": segment_index,
                    "start_sample": start_sample,
                    "end_sample": start_sample + SYNTHETIC_SEGMENT_LENGTH,
                    "method": method,
                    "path": score_path.name,
                    "array_key": f"{method}_segment_{segment_index}",
                    "sha256": score_sha,
                    "length": SYNTHETIC_SEGMENT_LENGTH,
                    "finite": True,
                })
        self.receipt = {
            "schema_version": custodian.RECEIPT_SCHEMA_VERSION,
            "dataset": "EDB",
            "record_length": 8,
            "segment_length": SYNTHETIC_SEGMENT_LENGTH,
            "segment_count": SYNTHETIC_SEGMENT_COUNT,
            "roster_sha256": self.roster_sha,
            "annotation_codebook_sha256": sha256_file(self.codebook_path),
            "converter_sha256": sha256_file(
                SCRIPT_DIR / "wfdb_st_episode_labels.py"
            ),
            "unseal_tool_sha256": sha256_file(
                SCRIPT_DIR / "unseal_edb_p5_after_score_freeze.py"
            ),
            "methods": list(custodian.P5_METHODS),
            "score_files": score_rows,
        }
        self._write_receipt()

    def _write_receipt(self) -> str:
        self.receipt_path.write_text(
            json.dumps(self.receipt, sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        return sha256_file(self.receipt_path)

    def _annotation_reader(self, _path: Path, _record_id: str):
        return list(self.synthetic_annotations)

    def _run(self, **overrides):
        args = {
            "root": self.root,
            "roster_path": self.roster_path,
            "expected_roster_sha256": self.roster_sha,
            "score_root": self.score_root,
            "receipt_path": self.receipt_path,
            "expected_receipt_sha256": sha256_file(self.receipt_path),
            "receipt_github_commit": "bcad240",
            "codebook_path": self.codebook_path,
            "expected_codebook_sha256": sha256_file(self.codebook_path),
            "confirm_score_freeze": True,
            "annotation_reader": self._annotation_reader,
            "github_receipt_verifier": lambda _commit, sha256: sha256,
            "expected_length": 8,
            "segment_length": SYNTHETIC_SEGMENT_LENGTH,
            "segment_count": SYNTHETIC_SEGMENT_COUNT,
            "min_independent_groups": 1,
            "enforce_formal_roster_counts": False,
        }
        args.update(overrides)
        return custodian.run_unseal(**args)

    def test_full_synthetic_receipt_and_annotation_pass(self) -> None:
        result = self._run()
        self.assertEqual(result["status"], "UNSEALED")
        self.assertEqual(result["eligible_input_records"], 1)
        self.assertEqual(result["released_records"], 1)
        self.assertEqual(result["released_subject_groups"], 1)
        self.assertEqual(result["released_segments"], SYNTHETIC_SEGMENT_COUNT)
        self.assertEqual(
            result["external_claim_classification"],
            custodian.EXTERNAL_CLAIM_CLASSIFICATION,
        )
        output_dir = self.root / custodian.OUTPUT_DIRNAME
        self.assertTrue((output_dir / "ledger.jsonl").is_file())
        ledger = json.loads(
            (output_dir / "ledger.jsonl").read_text(encoding="utf-8")
        )
        self.assertEqual(
            ledger["record_label_diagnostics"][0]["recognized_target_marker"],
            True,
        )
        label_files = list((output_dir / "labels").glob("*.npz"))
        self.assertEqual(len(label_files), SYNTHETIC_SEGMENT_COUNT)
        label_files.sort()
        with np.load(label_files[0], allow_pickle=False) as saved:
            np.testing.assert_array_equal(
                saved["label"],
                np.array([0, 1, 1, 1], dtype=np.uint8),
            )
            self.assertEqual(int(saved["segment_index"].item()), 0)
            self.assertEqual(int(saved["start_sample"].item()), 0)
            self.assertEqual(int(saved["end_sample"].item()), 4)
        with np.load(label_files[1], allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["label"], np.zeros(4, dtype=np.uint8))
            self.assertEqual(int(saved["segment_index"].item()), 1)
            self.assertEqual(int(saved["start_sample"].item()), 4)
            self.assertEqual(int(saved["end_sample"].item()), 8)

    def test_tampered_receipt_fails_before_annotation_read(self) -> None:
        expected_sha = sha256_file(self.receipt_path)
        self.receipt_path.write_bytes(self.receipt_path.read_bytes() + b" ")
        called = []

        def reader(_path: Path, _record_id: str):
            called.append(True)
            return list(self.synthetic_annotations)

        with self.assertRaises(RuntimeError):
            self._run(
                expected_receipt_sha256=expected_sha,
                annotation_reader=reader,
            )
        self.assertEqual(called, [])
        self.assertFalse((self.root / custodian.OUTPUT_DIRNAME).exists())

    def test_missing_score_file_fails(self) -> None:
        (self.score_root / "opaque_synthetic_scores.npz").unlink()
        with self.assertRaises(RuntimeError):
            self._run()
        self.assertFalse((self.root / custodian.OUTPUT_DIRNAME).exists())

    def test_roster_sha_mismatch_fails_before_annotation_read(self) -> None:
        called = []

        def reader(_path: Path, _record_id: str):
            called.append(True)
            return list(self.synthetic_annotations)

        with self.assertRaises(RuntimeError):
            self._run(
                expected_roster_sha256="0" * 64,
                annotation_reader=reader,
            )
        self.assertEqual(called, [])
        self.assertFalse((self.root / custodian.OUTPUT_DIRNAME).exists())

    def test_qtdb_lineage_without_record_level_exposure_join_is_unknown(self) -> None:
        graph_path = self.root / "inputs/edb_subject_graph_v1.csv"
        with graph_path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
            fields = list(rows[0])
        fields.append("qtdb_relation")
        rows[0]["qtdb_relation"] = "CONFIRMED_EDB_RECORD_DERIVED_INTO_QTDB"
        with graph_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

        expected, _ = custodian.read_custody_index(
            self.root,
            self.key,
            enforce_formal_counts=False,
            expected_length=8,
        )
        self.assertEqual(expected[0]["eligible"], "TRUE")
        self.assertEqual(expected[0]["current_training_lineage"], "UNKNOWN")
        self.assertEqual(
            expected[0]["historical_development_exposure"], "UNKNOWN"
        )
        self.assertIn(
            "EXACT_USED_UCR_ROOT_AND_METHOD_USE_JOIN_UNRESOLVED",
            expected[0]["historical_exposure_evidence"],
        )

    def test_reviewer_preview_exposure_is_excluded_as_exposed(self) -> None:
        graph_path = self.root / "inputs/edb_subject_graph_v1.csv"
        with graph_path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
            fields = list(rows[0])
        rows[0]["reviewer_exposure"] = "YES_REVIEWER_PREVIEW"
        with graph_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

        expected, _ = custodian.read_custody_index(
            self.root,
            self.key,
            enforce_formal_counts=False,
            expected_length=8,
        )
        self.assertEqual(expected[0]["eligible"], "FALSE")
        self.assertEqual(expected[0]["current_training_lineage"], "UNKNOWN")
        self.assertEqual(
            expected[0]["historical_development_exposure"], "EXPOSED"
        )

    def test_github_receipt_sha_mismatch_fails_before_annotation_read(self) -> None:
        called = []

        def reader(_path: Path, _record_id: str):
            called.append(True)
            return list(self.synthetic_annotations)

        with self.assertRaises(RuntimeError):
            self._run(
                github_receipt_verifier=lambda _commit, _sha: "0" * 64,
                annotation_reader=reader,
            )
        self.assertEqual(called, [])
        self.assertFalse((self.root / custodian.OUTPUT_DIRNAME).exists())

    def test_record_segment_method_row_omission_fails_exact_universe(self) -> None:
        self.receipt["score_files"].pop()
        self._write_receipt()
        with self.assertRaises(RuntimeError):
            self._run()


if __name__ == "__main__":
    unittest.main()

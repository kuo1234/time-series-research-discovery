#!/usr/bin/env python3
"""Synthetic-only tests for the INCART S5 custodian gates and converter."""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

import unseal_incart_s5_after_score_freeze as custodian


REPO_STAGE5 = Path(__file__).resolve().parents[2]
LOCAL_SOURCE_COHORT = REPO_STAGE5 / "incart_s5_cohorts_v1.csv"
SOURCE_COHORT = (
    LOCAL_SOURCE_COHORT
    if LOCAL_SOURCE_COHORT.is_file()
    else Path.home() / "core2612/S5_P4/inputs/incart_s5_cohorts_v1.csv"
)
LOCAL_SOURCE_ROSTER = REPO_STAGE5 / "incart_s5_unseal_roster_v1.csv"
SOURCE_ROSTER = (
    LOCAL_SOURCE_ROSTER
    if LOCAL_SOURCE_ROSTER.is_file()
    else Path.home() / "core2612/S5_DATA/incart_s5_unseal_roster_v1.csv"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class FrozenConverterTests(unittest.TestCase):
    def test_midpoint_boundaries_are_left_in_right_out(self) -> None:
        labels = custodian.annotation_to_mask(
            [10, 20, 30],
            ["N", "V", "N"],
            record_length=40,
        )
        self.assertEqual(int(labels[14]), 0)
        self.assertTrue(np.all(labels[15:25] == 1))
        self.assertEqual(int(labels[25]), 0)

    def test_positive_final_beat_is_clipped_at_record_and_crop_tail(self) -> None:
        labels = custodian.annotation_to_mask(
            [10, 20],
            ["N", "V"],
            record_length=80_000,
        )
        self.assertEqual(int(labels[14]), 0)
        self.assertTrue(np.all(labels[15:custodian.CROP_END] == 1))
        self.assertEqual(len(labels), custodian.CROP_END)

    def test_known_non_aami_annotation_is_ignored(self) -> None:
        labels = custodian.annotation_to_mask(
            [10, 20, 30],
            ["N", "!", "V"],
            record_length=40,
        )
        self.assertEqual(int(labels[19]), 0)
        self.assertTrue(np.all(labels[20:40] == 1))

    def test_unknown_annotation_symbol_fails_closed(self) -> None:
        with self.assertRaises(RuntimeError):
            custodian.annotation_to_mask(
                [10, 20],
                ["N", "Z"],
                record_length=40,
            )


class FrozenRosterTests(unittest.TestCase):
    def test_official_roster_is_exact_s_plus_p(self) -> None:
        rows, digest = custodian.derive_or_validate_roster(
            SOURCE_COHORT,
            SOURCE_ROSTER,
        )
        self.assertEqual(len(rows), 50)
        self.assertEqual(sum(row["cohort"] == "INCART-S" for row in rows), 34)
        self.assertEqual(sum(row["cohort"] == "INCART-P" for row in rows), 16)
        self.assertEqual(digest, custodian.EXPECTED_ROSTER_SHA256)

    def test_arbitrary_roster_subset_fails(self) -> None:
        with tempfile.TemporaryDirectory(prefix="s5-roster-subset-") as tmp:
            bad_roster = Path(tmp) / "roster.csv"
            bad_roster.write_text(
                "record_id,cohort\nI01,INCART-S\n",
                encoding="utf-8",
            )
            with self.assertRaises(RuntimeError):
                custodian.derive_or_validate_roster(SOURCE_COHORT, bad_roster)

    def test_two_column_roster_patient_id_comes_from_cohort_map(self) -> None:
        roster_rows, _ = custodian.derive_or_validate_roster(
            SOURCE_COHORT,
            SOURCE_ROSTER,
        )
        first = roster_rows[0]
        self.assertEqual(set(first), {"record_id", "cohort"})
        with self.assertRaises(KeyError):
            _ = first["patient_id"]

        patient_ids = custodian.cohort_patient_id_map(SOURCE_COHORT)
        cohort_rows = custodian.read_cohort_source(SOURCE_COHORT)
        source_by_record = {row["record_id"]: row for row in cohort_rows}
        self.assertEqual(
            patient_ids[first["record_id"]],
            source_by_record[first["record_id"]]["patient_id"],
        )
        for row in roster_rows:
            self.assertIn(row["record_id"], patient_ids)


class SyntheticReceiptTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="s5-fake-receipt-")
        self.base = Path(self.temp.name)
        self.cohort_path = self.base / "metadata/incart_s5_cohorts_v1.csv"
        self.roster_path = self.base / "metadata/incart_s5_unseal_roster_v1.csv"
        self.mcm_path = self.base / "metadata/mcm_label_free_manifest.csv"
        self.receipt_path = self.base / "freeze_receipt.json"
        self.score_root = self.base / "scores"
        self.score_root.mkdir()
        self.cohort_path.parent.mkdir(parents=True)
        shutil.copyfile(SOURCE_COHORT, self.cohort_path)
        shutil.copyfile(SOURCE_ROSTER, self.roster_path)
        self._make_mcm_manifest()
        self.receipt = self._make_receipt()
        self._write_receipt()

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _make_mcm_manifest(self) -> None:
        fields = ["series_id", "domain", "point_count", "status"]
        with self.mcm_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            for index in range(60):
                writer.writerow({
                    "series_id": f"MCM::synthetic::{index:02d}",
                    "domain": f"domain-{index % 9}",
                    "point_count": 240 if index < 55 else 200,
                    "status": "prepared" if index < 55 else "ineligible_short",
                })

    def _make_receipt(self) -> dict:
        artifacts_dir = self.base / "artifacts"
        artifacts_dir.mkdir()
        artifact_files: dict[str, Path] = {
            "incart_cohorts_csv": self.cohort_path,
            "unseal_roster_csv": self.roster_path,
            "mcm_label_free_manifest_csv": self.mcm_path,
        }
        for name in custodian.REQUIRED_ARTIFACTS - set(artifact_files):
            path = artifacts_dir / f"{name}.bin"
            path.write_bytes(f"synthetic artifact {name}\n".encode())
            artifact_files[name] = path
        artifacts = {
            name: {
                "path": path.relative_to(self.base).as_posix(),
                "sha256": sha256_file(path),
            }
            for name, path in artifact_files.items()
        }

        with self.cohort_path.open(newline="", encoding="utf-8") as stream:
            cohort_rows = list(csv.DictReader(stream))
        score_rows = []
        incart_rows = [row for row in cohort_rows]
        for row in incart_rows:
            record_id = row["record_id"]
            path = self.score_root / f"INCART-{record_id}.npz"
            arrays = {
                method: np.zeros(custodian.S5_EVAL_END, dtype=np.float32)
                for method in custodian.P4_METHODS
            }
            np.savez_compressed(path, **arrays)
            digest = sha256_file(path)
            for method in custodian.P4_METHODS:
                score_rows.append({
                    "dataset": "INCART",
                    "record_id": record_id,
                    "method": method,
                    "path": path.relative_to(self.base).as_posix(),
                    "array_key": method,
                    "sha256": digest,
                    "length": custodian.S5_EVAL_END,
                    "finite": True,
                    "patient_id": row["patient_id"],
                    "cohort": row["cohort"],
                })

        with self.mcm_path.open(newline="", encoding="utf-8") as stream:
            mcm_rows = [
                row for row in csv.DictReader(stream)
                if row["status"] == "prepared"
            ]
        for row in mcm_rows:
            record_id = row["series_id"]
            path = self.score_root / f"MCM-{len(score_rows):04d}.npz"
            arrays = {
                method: np.zeros(int(row["point_count"]), dtype=np.float32)
                for method in custodian.P4_METHODS
            }
            np.savez_compressed(path, **arrays)
            digest = sha256_file(path)
            for method in custodian.P4_METHODS:
                score_rows.append({
                    "dataset": "MCM",
                    "record_id": record_id,
                    "method": method,
                    "path": path.relative_to(self.base).as_posix(),
                    "array_key": method,
                    "sha256": digest,
                    "length": int(row["point_count"]),
                    "finite": True,
                    "domain": row["domain"],
                })

        return {
            "schema_version": custodian.RECEIPT_SCHEMA_VERSION,
            "cohort_sha256": custodian.EXPECTED_COHORT_SHA256,
            "roster_sha256": custodian.EXPECTED_ROSTER_SHA256,
            "score_files": score_rows,
            "artifact_sha256": artifacts,
        }

    def _write_receipt(self) -> str:
        self.receipt_path.write_text(
            json.dumps(self.receipt, sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        return sha256_file(self.receipt_path)

    def _verify(self, receipt_sha256: str | None = None) -> dict:
        return custodian.validate_score_receipt(
            receipt_path=self.receipt_path,
            expected_receipt_sha256=receipt_sha256 or sha256_file(self.receipt_path),
            base_root=self.base,
            cohort_csv=self.cohort_path,
            roster_path=self.roster_path,
            mcm_manifest_path=self.mcm_path,
        )

    def test_complete_fake_receipt_passes(self) -> None:
        result = self._verify()
        self.assertEqual(result["score_rows"], 1040)
        self.assertEqual(result["incart_records"], 75)
        self.assertEqual(result["mcm_records"], 55)
        self.assertEqual(result["status"], "PASS_RECEIPT")

    def test_modified_score_file_fails(self) -> None:
        row = self.receipt["score_files"][0]
        path = self.base / row["path"]
        path.write_bytes(path.read_bytes() + b"tampered")
        with self.assertRaises(RuntimeError):
            self._verify()

    def test_deleted_record_method_row_fails_even_with_rehashed_receipt(self) -> None:
        self.receipt["score_files"].pop()
        digest = self._write_receipt()
        with self.assertRaises(RuntimeError):
            self._verify(digest)

    def test_empty_score_file_fails(self) -> None:
        row = self.receipt["score_files"][0]
        empty_path = self.score_root / "empty.npy"
        empty_path.write_bytes(b"")
        row["path"] = empty_path.relative_to(self.base).as_posix()
        row["array_key"] = None
        row["sha256"] = sha256_file(empty_path)
        digest = self._write_receipt()
        with self.assertRaises(RuntimeError):
            self._verify(digest)

    def test_empty_receipt_fails(self) -> None:
        self.receipt_path.write_bytes(b"")
        with self.assertRaises(RuntimeError):
            self._verify(sha256_file(self.receipt_path))

    def test_receipt_roster_sha_mismatch_fails(self) -> None:
        self.receipt["roster_sha256"] = "0" * 64
        digest = self._write_receipt()
        with self.assertRaises(RuntimeError):
            self._verify(digest)

    def test_missing_score_field_fails(self) -> None:
        del self.receipt["score_files"][0]["length"]
        digest = self._write_receipt()
        with self.assertRaises(RuntimeError):
            self._verify(digest)

    def test_unexpected_receipt_field_fails_fixed_schema(self) -> None:
        self.receipt["operator_note"] = "not part of the frozen schema"
        digest = self._write_receipt()
        with self.assertRaises(RuntimeError):
            self._verify(digest)

    def test_incart_patient_mismatch_fails(self) -> None:
        row = next(
            score_row
            for score_row in self.receipt["score_files"]
            if score_row["dataset"] == "INCART"
        )
        row["patient_id"] = "9999"
        digest = self._write_receipt()
        with self.assertRaises(RuntimeError):
            self._verify(digest)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import hashlib
import json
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
                    "label_files": label_manifest,
                },
                roster_groups=groups,
                score_root=score_root,
                signal_root=signal_root,
                label_root=label_root,
                harness_dir=Path("unused"),
                evaluate_one=synthetic_evaluate_one,
            )
        self.assertEqual(len(calls), 45 * 3)
        self.assertTrue(all(length == 40_000 and cut == 0 for length, cut, _ in calls))
        self.assertEqual(result["metadata_qualified_records"], 1)
        self.assertEqual(result["evaluated_segment_count"], 45)
        self.assertGreater(result["single_class_segment_count"], 0)
        self.assertEqual(
            result["computation_failure_counts_by_arm"]["B0"][
                "undefined_no_positive_events"
            ],
            41,
        )
        self.assertEqual(result["effective_subject_groups"], 1)
        self.assertEqual(result["evaluation_status"], "INSUFFICIENT_UNITS")
        self.assertEqual(
            set(result["fixed_window_sensitivity"]),
            {"100", "250"},
        )
        self.assertEqual(result["evaluate_one_calls_including_test_only_metrics"], 135)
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

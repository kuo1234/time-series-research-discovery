from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import p5_decision


class P5DecisionTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.results = Path(self.tempdir.name)
        self.original_results = p5_decision.P5_RESULTS
        p5_decision.P5_RESULTS = self.results

    def tearDown(self):
        p5_decision.P5_RESULTS = self.original_results
        self.tempdir.cleanup()

    def _write(self, name: str, value: dict) -> None:
        (self.results / name).write_text(json.dumps(value))

    def _write_reports(self, *, rr_pass: bool, old_pass: bool) -> None:
        lineage = p5_decision.LINEAGE_SHA256
        self._write(
            "d_a_evaluation.json",
            {
                "status": "PASS_DA_DEVELOPMENT_EVALUATION",
                "lineage_manifest_sha256": lineage,
                "s1_expert_input_fix": True,
                "metadata_pool_audit": {
                    "lineage_exclusion": {"manifest_sha256": lineage}
                },
                "G1": {
                    "EGR-RR": {"passed": rr_pass},
                    "EGR-old": {"passed": old_pass},
                },
                "RR_selection_DA": {"all_pass": rr_pass},
            },
        )
        self._write(
            "d_b_evaluation.json",
            {
                "status": "PASS_DB_DEVELOPMENT_EVALUATION",
                "lineage_manifest_sha256": lineage,
                "s1_expert_input_fix": True,
                "G2_pass": {"EGR-RR": rr_pass, "EGR-old": old_pass},
                "RR_selection_INCART": {"passed": rr_pass},
                "EDB_accessed": False,
            },
        )

    def test_decision_uses_only_da_db_and_records_e1h_probe_policy(self):
        self._write_reports(rr_pass=True, old_pass=True)

        report = p5_decision.make_decision()

        self.assertEqual(report["decision"], "SELECT_EGR_RR")
        self.assertEqual(
            set(report["artifact_receipts"]),
            {"d_a_evaluation", "d_b_evaluation"},
        )
        self.assertEqual(report["probe_policy"]["MP4b"], "not run per E1-H")
        self.assertFalse((self.results / "p_ref_a_evaluation.json").exists())
        self.assertFalse((self.results / "p_real_evaluation.json").exists())

    def test_old_candidate_fallback_uses_frozen_gates(self):
        self._write_reports(rr_pass=False, old_pass=True)

        report = p5_decision.make_decision()

        self.assertEqual(report["decision"], "SELECT_EGR_OLD")
        self.assertEqual(report["selected_candidate"], "EGR-old")

    def test_decision_rejects_pre_s1fix_evaluation(self):
        self._write_reports(rr_pass=False, old_pass=True)
        path = self.results / "d_b_evaluation.json"
        report = json.loads(path.read_text())
        report.pop("s1_expert_input_fix")
        path.write_text(json.dumps(report))

        with self.assertRaisesRegex(RuntimeError, "lineage audit"):
            p5_decision.make_decision()


if __name__ == "__main__":
    unittest.main()

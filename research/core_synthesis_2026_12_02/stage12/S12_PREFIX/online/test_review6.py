"""Review 6 §4.2 regression tests (CPU only, no labels).

Evidence: failed file, truncated file, empty arms, blind negative control, stale
file after a code change, successful (re)start/resume. Contracts: duplicate
reference ids, token-digest mismatch, global-NMS look-ahead counterexample.
K=1,500 cross: design status and 94/77 donor feasibility audit.
"""

import copy
import csv
import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np

from approval import (
    FR_VERSION,
    EvidenceError,
    approval_record,
    validate_future_replacement,
    verify_approval,
    write_approval,
)
from logic import nms_decision_times, nms_top_budget, source_balanced_counts, window_layout
from online_contracts import group_capacities, source_ledger
from run_online import check_evidence, open_manifest

HERE = Path(__file__).resolve().parent
W = "w" * 64
SOURCES = {"run_online.py": "a" * 64, "logic.py": "b" * 64}
EMITTED = {"test": True, "test_alert_class": True, "test_reason": True, "test_refs": True}


def good_report():
    def item(target, as_of):
        return {
            "id": target, "as_of": as_of, "emitted_windows": 4, "later_windows": 7,
            "T": 100, "train_end": 5, "x_sha256": "a" * 64, "changed_x_sha256": "b" * 64,
            "causal_arms_pass": True, "noncausal_control_changed_emitted": True,
            "arm_status": {
                "F1_ALL": {"status": "scored", "reason": None},
                "fff_OFFLINE": {"status": "scored", "reason": None},
                "F1_Cself_Rself_K16": {"status": "unavailable", "reason": "C_self: short"},
            },
            "arms": {
                "F1_ALL": {"causal": True, "calibration_identical": True,
                           "emitted_identical": dict(EMITTED), "later_windows_changed": True},
                "fff_OFFLINE": {"causal": False, "calibration_identical": False,
                                "emitted_identical": {**EMITTED, "test": False},
                                "later_windows_changed": True},
            },
        }
    return {
        "version": FR_VERSION, "source_sha256": dict(SOURCES), "weights_sha256": W,
        "labels_read": False, "pass": True,
        "targets": [item("a", 10), item("a", 20), item("b", 10), item("b", 30)],
    }


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        # Keep the small synthetic fixture independent of the real E1 contract.
        for key, mapping in [
            ("TARGET_TIMES", {i: {t: dict(T=100, train_end=5, x_sha256="a"*64,
                                          emitted_windows=4, later_windows=7)
                                  for t in times}
                              for i, times in {"a": (10, 20), "b": (10, 30)}.items()}),
            ("DESIGN", {i: {"F1_ALL": "scored", "fff_OFFLINE": "scored",
                            "F1_Cself_Rself_K16": "unavailable"} for i in "ab"}),
        ]:
            mock = patch("approval." + key, mapping, create=True)
            mock.start()
            self.addCleanup(mock.stop)

    def check(self, report, **kw):
        return validate_future_replacement(report, weights_sha=W, sources=SOURCES, **kw)

    def test_good_report_passes(self):
        summary = self.check(good_report())
        self.assertEqual(summary["a"]["causal_arms"], ["F1_ALL"])

    def test_failed_file_is_rejected(self):
        report = good_report()
        report["pass"] = False
        with self.assertRaisesRegex(EvidenceError, "pass=true"):
            self.check(report)
        report = good_report()
        report["targets"][1]["arms"]["F1_ALL"]["emitted_identical"]["test"] = False
        with self.assertRaisesRegex(EvidenceError, "already emitted"):
            self.check(report)  # a stale pass=true flag cannot hide a failing arm

    def test_truncated_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "fr.json"
            path.write_text(json.dumps(good_report())[:200])
            approval = Path(temp) / "approval.json"
            with self.assertRaises(EvidenceError):
                verify_approval(approval, path, weights_sha=W, sources=SOURCES)
            with self.assertRaises(EvidenceError):
                from approval import load_json
                load_json(path)

    def test_empty_causal_arms_cannot_pass(self):
        report = good_report()
        for item in report["targets"]:
            del item["arms"]["F1_ALL"]
            item["arm_status"]["F1_ALL"] = {"status": "unavailable", "reason": "x"}
        with self.assertRaisesRegex(EvidenceError, "no scored causal arm"):
            self.check(report)

    def test_skipped_scored_arm_is_rejected(self):
        report = good_report()
        report["targets"][0]["arm_status"]["F1_Cself_Rself_K16"] = {"status": "scored"}
        with self.assertRaisesRegex(EvidenceError, "differ from scored"):
            self.check(report)

    def test_unavailable_arm_needs_reason(self):
        report = good_report()
        report["targets"][0]["arm_status"]["F1_Cself_Rself_K16"]["reason"] = ""
        with self.assertRaisesRegex(EvidenceError, "no reason"):
            self.check(report)

    def test_blind_negative_control_is_rejected(self):
        report = good_report()
        report["targets"][2]["arms"]["fff_OFFLINE"]["emitted_identical"] = dict(EMITTED)
        report["targets"][2]["arms"]["fff_OFFLINE"]["calibration_identical"] = True
        with self.assertRaisesRegex(EvidenceError, "negative control did not react"):
            self.check(report)

    def test_ineffective_replacement_is_rejected(self):
        report = good_report()
        report["targets"][0]["changed_x_sha256"] = report["targets"][0]["x_sha256"]
        with self.assertRaisesRegex(EvidenceError, "did not change the input"):
            self.check(report)
        report = good_report()
        report["targets"][0]["arms"]["F1_ALL"]["later_windows_changed"] = False
        with self.assertRaisesRegex(EvidenceError, "no effect"):
            self.check(report)

    def test_need_two_targets_two_times(self):
        report = good_report()
        report["targets"] = report["targets"][:3]
        with self.assertRaises(EvidenceError):
            self.check(report)
        report = good_report()
        report["targets"][1]["as_of"] = 10
        with self.assertRaisesRegex(EvidenceError, "two distinct"):
            self.check(report)

    def test_stale_file_after_code_change_is_rejected(self):
        with self.assertRaisesRegex(EvidenceError, "different code"):
            validate_future_replacement(
                good_report(), weights_sha=W, sources={**SOURCES, "logic.py": "c" * 64}
            )
        report = good_report()
        report["version"] = "review5"
        with self.assertRaisesRegex(EvidenceError, "version"):
            self.check(report)

    def test_approval_start_and_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            fr, approval = temp / "fr.json", temp / "approval.json"
            fr.write_text(json.dumps(good_report()))
            summary = self.check(good_report())
            sha = write_approval(approval, approval_record(fr, summary, SOURCES, W))
            self.assertFalse((temp / "approval.json.tmp").exists())
            # start and resume both re-validate and give the same SHA
            self.assertEqual(verify_approval(approval, fr, weights_sha=W, sources=SOURCES), sha)
            self.assertEqual(verify_approval(approval, fr, weights_sha=W, sources=SOURCES), sha)
            import approval as approval_module
            saved = approval_module.current_sources
            approval_module.current_sources = lambda: dict(SOURCES)
            try:
                first = check_evidence((fr, approval), W)
                signature = {"x": 1, "future_replacement_approval": first}
                out = temp / "out"
                out.mkdir()
                open_manifest(out, signature)
                resumed = check_evidence((fr, approval), W)
                open_manifest(out, {"x": 1, "future_replacement_approval": resumed})
                # evidence edited after approval -> refused on resume
                bad = good_report()
                bad["targets"][0]["arms"]["F1_ALL"]["emitted_identical"]["test"] = False
                fr.write_text(json.dumps(bad))
                with self.assertRaises(EvidenceError):
                    check_evidence((fr, approval), W)
                with self.assertRaises(RuntimeError):
                    check_evidence(None, W)
            finally:
                approval_module.current_sources = saved


class ContractTests(unittest.TestCase):
    def segments(self):
        return [("fit", np.arange(16) * 240 + 5000, "d", np.ones((16, 2))),
                ("cross", np.arange(16) * 240 + 5000, "d", np.ones((16, 2)) * 2),
                ("target", np.arange(20) * 60, "t", np.zeros((20, 2)))]

    def test_duplicate_reference_ids_are_rejected(self):
        segs = self.segments()
        starts = np.concatenate([s[1] for s in segs])
        source_ledger(segs, starts, {"cross": np.arange(16, 32)}, 32, 52)
        with self.assertRaisesRegex(AssertionError, "complete, duplicate-free"):
            source_ledger(segs, starts, {"cross": np.full(16, 16)}, 32, 52)
        with self.assertRaisesRegex(AssertionError, "complete, duplicate-free"):
            source_ledger(segs, starts, {"cross": np.r_[16, 16, np.arange(18, 32)]}, 32, 52)

    def test_token_digest_mismatch_is_rejected(self):
        segs = self.segments()
        starts = np.concatenate([s[1] for s in segs])
        joint = np.concatenate([s[3] for s in segs])
        ledger = source_ledger(segs, starts, {}, 32, 52, joint_tokens=joint)
        self.assertEqual(len({s["token_sha256"] for s in ledger["segments"]}), 3)
        swapped = joint.copy()
        swapped[16:32] = 1.0  # cross slice now holds fit data
        with self.assertRaisesRegex(AssertionError, "token data differ"):
            source_ledger(segs, starts, {}, 32, 52, joint_tokens=swapped)

    def test_global_nms_is_not_final_after_one_lookahead(self):
        starts = np.arange(201) * 60
        scores = np.zeros(201)
        scores[0], scores[1] = 1.0, 2.0
        before = nms_top_budget(starts, scores, fraction=3 / 201, distance=120)
        np.testing.assert_array_equal(before, [1, 3, 5])
        changed = scores.copy()
        changed[2] = 3.0
        after = nms_top_budget(starts, changed, fraction=3 / 201, distance=120)
        np.testing.assert_array_equal(after, [2, 0, 4])
        # index 0 flips although nms_decision_times(0) = 299 saw identical data
        self.assertEqual(int(nms_decision_times([0])[0]), 299)
        self.assertIn("global greedy NMS", " ".join(nms_decision_times.__doc__.split()))
        self.assertIn("retrospective", nms_decision_times.__doc__)


class K1500Tests(unittest.TestCase):
    def test_cross_k1500_feasibility_audit_94_and_77(self):
        with (HERE / "cohort.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        capacities = group_capacities(rows)
        actual = fixed = 0
        for row in rows:
            prefix = len(window_layout(int(row["T"]), int(row["train_end"]))[1])
            k = min(1500, prefix)
            if k >= 3 and source_balanced_counts(
                sorted(capacities), capacities, k, target_group=row["group"]
            ) is not None:
                actual += 1
            if source_balanced_counts(
                sorted(capacities), capacities, 1500, target_group=row["group"]
            ) is not None:
                fixed += 1
        self.assertEqual((actual, fixed), (94, 77))


if __name__ == "__main__":
    unittest.main()

"""Exercise the real frozen design, including pre-approval corruptions."""
import json
import tempfile
import unittest
from pathlib import Path

import approval as ap

DATA = Path(__file__).parent / "review5/data"


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.fr = DATA / "review6_future_replacement.json"
        self.record = ap.load_json(DATA / "review6_approval.json")
        self.kw = dict(weights_sha=self.record["weights_sha256"],
                       sources=self.record["source_sha256"])
        self.report = ap.load_json(self.fr)
        self.long = [r for r in self.report["targets"] if "::001_" in r["id"]]
        self.assertEqual(len(self.long), 2)

    def test_historical_binding(self):
        ap.verify_approval(DATA / "review6_approval.json", self.fr, **self.kw)

    def rejected(self):
        with self.assertRaises(ap.EvidenceError):
            ap.validate_future_replacement(self.report, **self.kw)
        with tempfile.TemporaryDirectory() as tmp:
            fr, approval = Path(tmp)/self.fr.name, Path(tmp)/"approval.json"
            fr.write_text(json.dumps(self.report))
            # Match the altered SHA so verify must examine the evidence itself.
            self.record["future_replacement_sha256"] = ap.file_sha(fr)
            ap.write_approval(approval, self.record)
            with self.assertRaises(ap.EvidenceError):
                ap.verify_approval(approval, fr, **self.kw)

    def test_both_times_missing(self):
        for item in self.long:
            del item["arm_status"]["F1_ALL"], item["arms"]["F1_ALL"]
        self.rejected()

    def test_false_exemption(self):
        arm = self.long[0]["arms"]["F1_ALL"]
        arm["causal"] = arm["emitted_identical"]["test"] = False
        self.rejected()

    def test_time_shift(self):
        self.long[0]["as_of"] += 60
        self.rejected()

    def test_status_swap(self):
        self.long[0]["arm_status"]["F1_Ccross_Rcross_K1500"]["status"] = "unavailable"
        self.rejected()

    def test_target_swap(self):
        for item in self.long:
            item["id"] = "unknown"
        self.rejected()

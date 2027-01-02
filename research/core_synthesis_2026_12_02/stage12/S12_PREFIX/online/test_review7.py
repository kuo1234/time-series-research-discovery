"""Exercise the real frozen design, including pre-approval corruptions."""
import csv
import json
import subprocess
import sys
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

    def rejected(self, reason):
        with self.assertRaisesRegex(ap.EvidenceError, reason):
            ap.validate_future_replacement(self.report, **self.kw)
        with tempfile.TemporaryDirectory() as tmp:
            fr, approval = Path(tmp)/self.fr.name, Path(tmp)/"approval.json"
            fr.write_text(json.dumps(self.report))
            # Match the altered SHA so verify must examine the evidence itself.
            self.record["future_replacement_sha256"] = ap.file_sha(fr)
            ap.write_approval(approval, self.record)
            with self.assertRaisesRegex(ap.EvidenceError, reason):
                ap.verify_approval(approval, fr, **self.kw)

    def test_both_times_missing(self):
        for item in self.long:
            del item["arm_status"]["F1_ALL"], item["arms"]["F1_ALL"]
        self.rejected("status differs from frozen design")

    def test_false_exemption(self):
        arm = self.long[0]["arms"]["F1_ALL"]
        arm["causal"] = arm["emitted_identical"]["test"] = False
        self.rejected("F1_ALL has wrong causal role")

    def test_causal_only(self):
        self.long[0]["arms"]["F1_ALL"]["causal"] = False
        self.rejected("F1_ALL has wrong causal role")

    def test_time_shift(self):
        self.long[0]["as_of"] += 60
        self.rejected("two distinct prescribed as-of times")

    def test_status_swap(self):
        self.long[0]["arm_status"]["F1_Ccross_Rcross_K1500"]["status"] = "unavailable"
        self.rejected("status differs from frozen design")

    def test_target_swap(self):
        for item in self.long:
            item["id"] = "unknown"
        self.rejected("unexpected target set")

    def test_design_matches_config(self):
        grid = ap.load_json(ap.HERE / "config.json")["factorial"]
        names = {"F1_ALL", "ppp_ALL", "fff_OFFLINE"}
        for c in grid["C"]:
            for r in grid["R"]:
                for k in grid["K"]:
                    if isinstance(k, str):
                        k = int(k.split("_")[2])
                    names.add(f"{grid['N'].split()[0]}_C{c.split('-')[0]}_R{r.split('-')[0]}_K{k}")
        for design in ap.DESIGN.values():
            self.assertEqual(set(design), names)

    def test_input_binding(self):
        with (ap.HERE / "../../reviews/pr123_review6_aliases.csv").open() as f:
            hashes = {r["id"]: r["input_sha256"] for r in csv.DictReader(f)}
        for item in self.report["targets"]:
            self.assertEqual(item["x_sha256"], hashes[item["id"]])
        for item in self.long:
            item["x_sha256"] = "deadbeef"
        self.rejected("x_sha256 differs")

    def test_integer_fields(self):
        for item in self.report["targets"]:
            for key, wrong in (("T", 1), ("train_end", 0), ("emitted_windows", 7),
                               ("later_windows", 1)):
                old = item[key]
                for value in (wrong, "7", True, "abc", float(old)):
                    with self.subTest(time=item["as_of"], field=key, value=value):
                        item[key] = value
                        self.rejected(key + " differs")
                item[key] = old

    def test_duplicate_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fr.json"
            path.write_text('{"targets":[{"T":1,"T":1421}]}')
            with self.assertRaisesRegex(ap.EvidenceError, "duplicate key: T"):
                ap.load_json(path)

    def test_cli_invalid_integer(self):
        self.report["targets"][0]["emitted_windows"] = "abc"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fr.json"
            path.write_text(json.dumps(self.report))
            result = subprocess.run([sys.executable, "-B", ap.__file__, "check", "--fr",
                                     path, "--legacy-v3", Path(tmp)/"records"],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 3, result.stderr)
            self.assertIn("emitted_windows differs", result.stderr)

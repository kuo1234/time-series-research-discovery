"""Original-machine tests: no inference on any formal tri-v1 input."""
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile
from unittest.mock import patch
from types import SimpleNamespace
import gzip
import sys

import numpy as np
import pandas as pd

import cohorts as c
import scores


def identifier(text):
    return hashlib.sha256(text.encode()).hexdigest()[:24]


class Inputs(unittest.TestCase):
    def test_collision(self):
        import real_manifest
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.dict(c.SEEDS, SMOKE=c.old.SEEDS["SMOKE"]), self.assertRaises(ValueError):
                real_manifest.check(root)
            record = json.loads((root/"isolation.json").read_bytes())
            self.assertEqual(record["collisions"], [
                dict(field="seed", prior="ad/SMOKE", batch="tri/SMOKE")])
            self.assertEqual(json.loads((root/"R_NEW/status.json").read_bytes())["status"], "NOT_RUN")

    def test_legacy(self):
        for b in ("S1", "R_P11"):
            pd.testing.assert_frame_equal(c.manifest(b), c.old.manifest(b))
            expected = c.old.truth(b)
            actual = c.truth(b)
            self.assertEqual(actual.keys(), expected.keys())
            for key, prior in expected.items():
                row = actual[key]
                np.testing.assert_array_equal(row["y"], prior.pop("y"))
                self.assertEqual(len(row["events"]), prior.pop("events", len(row["events"])))
                self.assertEqual({k: row[k] for k in prior}, prior)
                self.assertEqual(row["widths"], [j-i for i, j in row["events"]])

    def test_structure(self):
        self.assertEqual(c.FORMAL, ("S4", "S5", "S6", "CLOSE", "Q2"))
        for seed, b in enumerate(("SMOKE", *c.FORMAL), 2026122200):
            d = c.manifest(b)
            self.assertTrue(d.seed.eq(seed).all())
            self.assertEqual(len(d), {"SMOKE": 9, "CLOSE": 672, "Q2": 544}.get(b, 576))
            self.assertEqual(list(d), "cohort seed source group key pair T windows input_sha256 status".split())
            pd.testing.assert_frame_equal(d, scores.read_manifest(io.StringIO(d.to_csv(index=False))))
            t = c.truth(b)
            self.assertEqual(list(t), list(d.key))
            values = {}
            for m, x in c.inputs(b):
                v = t[m["key"]]
                self.assertEqual(m["input_sha256"], hashlib.sha256(x.astype("<f8").tobytes()).hexdigest())
                self.assertEqual(v["pair"], m["pair"])
                self.assertEqual(v["T"], len(x))
                self.assertEqual(v["y"].dtype, bool)
                suffix = "/1" if v["side"] == "injected" else "/0"
                prefix = f"tri-v1/{b}/{seed}/"
                if b == "CLOSE":
                    name = prefix + "{family}/{p}/{r}".format(**v)
                    self.assertEqual(m["group"], identifier(name))
                    self.assertEqual(m["pair"], "")
                    g = v["gap"]
                    suffix = f"/gap/{g}" if g else "/normal"
                    if g:
                        events = v["events"]
                        self.assertEqual(tuple(v["widths"]), v["pattern"])
                        self.assertGreaterEqual(events[0][0], 240)
                        self.assertLessEqual(events[-1][1], 2640)
                        for (_, end), (start, _) in zip(events, events[1:]):
                            self.assertEqual(start-end, g)
                            self.assertFalse(v["y"][end:start].any())
                        base = values[m["group"]]
                        z = base.copy()
                        for j, (a, e) in enumerate(events):
                            amp = (2, -2, 4*(-1)**j, -4*(-1)**j)[v["r"]] * base.std()
                            self.assertEqual(amp, v["amplitudes"][j])
                            z[a:e] += amp
                        np.testing.assert_array_equal(z, x)
                    else:
                        values[m["group"]] = x
                elif b == "Q2":
                    block = prefix + "{width}/{h}/{s}/{r}".format(**v)
                    self.assertEqual(m["group"], identifier(block))
                    name = block + "/" + v["condition"]
                    self.assertFalse(v["width"] == 1 and v["condition"] == "cross")
                else:
                    name = prefix + "{family}/".format(**v) + f"{max(len(x),1440)}/{v['i']}"
                    if v["side"] == "tail":
                        suffix = "/tail"
                if b != "CLOSE" and suffix != "/tail":
                    self.assertEqual(m["pair"], identifier(name))
                    if suffix == "/1":
                        self.assertEqual(v["events"], [(v["start"], v["end"])])
                        self.assertEqual(v["widths"], [v["width"]])
                if v["side"] != "injected":
                    self.assertEqual(v["events"], [])
                self.assertEqual(v["y"].sum(), sum(v["widths"]))
                self.assertEqual(m["key"], identifier(name + suffix))
            if b == "CLOSE":
                self.assertEqual(d.group.nunique(), 112)
                self.assertTrue(d.group.value_counts().eq(6).all())
            elif b != "SMOKE":
                self.assertTrue(d.pair.value_counts().eq(2).all())
                if b == "Q2":
                    self.assertEqual(d.group.nunique(), 96)

    def test_nonfinite(self):
        import torch
        log = {}
        a = torch.tensor([1., float("nan"), float("inf"), -float("inf")])
        scores.count_grid(a, "D", log)
        scores.count_grid(a[:1], "within", log)
        self.assertEqual(log, {"D": 3})
        self.assertTrue(torch.isnan(a[1]))


def seal_stub(work, workers):
    import seal
    cal = work / "test.csv"
    cal.write_text("stub\n")
    detector = SimpleNamespace(ALARM_COLUMNS=("a",), MARKER_COLUMNS=("b",), DECISION_COLUMNS=("c",),
                               predict=lambda p, n, c: ([[p["A"][0]]], [[n]], [[1]]))
    calibration = SimpleNamespace(PATH=cal, load=lambda path: {}, digest=scores.digest)
    with patch.dict(sys.modules, detect=detector, calibrate=calibration), \
            patch.object(c, "truth", side_effect=AssertionError("unblinding")):
        seal.run(work, workers, cal)


class Seal(unittest.TestCase):
    def test_seal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            w = root/"SMOKE"
            w.mkdir()
            d = c.manifest("SMOKE")
            d.status = "ok"
            d.to_csv(w/"manifest.csv", index=False)
            cfg = dict(batch="SMOKE", plan_sha=scores.PLAN_SHA, impl_sha="0"*40, code=scores.code_hashes(),
                       protocol_sha256=scores.digest(c.PROTOCOL), seed=c.SEEDS["SMOKE"],
                       packages={}, manifest_sha256=scores.manifest_hash(d))
            (w/"predict_config.json").write_bytes(scores.dump(cfg))
            for m in d.to_dict("records"):
                scores.store(w, m, {k: np.full(m["T"], 1/3) for k in scores.NAMES})
            sidecar = w/"local"/(m["key"] + ".json")
            original = sidecar.read_bytes()
            bad = json.loads(original)
            bad["scores"]["D"] = "0"*64
            sidecar.write_bytes(scores.dump(bad))
            with self.assertRaises(ValueError):
                seal_stub(w, 1)
            sidecar.write_bytes(original)
            seal_stub(w, 1)
            with self.assertRaises(FileExistsError):
                seal_stub(w, 1)
            data = json.loads((w/"seal.json").read_bytes())
            self.assertEqual(len(data["receipts"]), 9)
            self.assertEqual(data["calibration_sha256"], scores.digest(w/"test.csv"))
            for name in ("alarms", "markers", "decisions"):
                path = w/"predictions"/(name + ".csv.gz")
                self.assertEqual(data["predictions"][path.name], scores.digest(path))
                self.assertEqual(path.read_bytes()[4:8], bytes(4))
                rows = gzip.decompress(path.read_bytes()).decode().splitlines()
                self.assertEqual([s.split(",")[1] for s in rows[1:]], d.key.tolist())
                if name == "alarms":
                    self.assertTrue(rows[1].endswith(format(1/3, ".17g")))
            self.check_delivery(root, w)

    def check_delivery(self, root, w):
        import export
        (w/"tables").mkdir()
        (root/"summary").mkdir()
        for stem in export.SUMMARY:
            (root/"summary"/(stem+".csv")).write_text("batch,status\nSMOKE,TEST\n")
        tables = {}
        for stem in ("per_series", "events", "by_source", "by_length", "widths", "pairs"):
            target = w/"tables"/(stem+".csv.gz")
            target.write_bytes(gzip.compress(b"batch,status\nSMOKE,TEST\n", mtime=0))
            tables[target.name] = dict(sha256=scores.digest(target))
        (w/"predict.log").write_text("test\n")
        (w/"checks.json").write_bytes(scores.dump(dict(
            batch="SMOKE", status="PASS", actual_sha256=scores.digest(w/"seal.json"), tables=tables)))
        points = "tri_v1_SMOKE_points"
        with patch.object(c, "FORMAL", ("SMOKE",)), patch.object(export, "PACKAGES", export.PACKAGES | {points}):
            export.run(root, batches=("SMOKE",), calibration=w/"test.csv")
        with zipfile.ZipFile(root/"delivery"/(points+".zip")) as z:
            self.assertEqual(len(z.namelist()), 10)
        with zipfile.ZipFile(root/"delivery/tri_v1_results.zip") as z:
            self.assertEqual(z.read("SMOKE/seal.json"), (w/"seal.json").read_bytes())
            self.assertEqual(json.loads(z.read("R_NEW/status.json"))["status"], "NOT_RUN")
            self.assertEqual(len([n for n in z.namelist() if n.startswith("summary/")]), 13)


class Export(unittest.TestCase):
    def test_audit(self):
        import export
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"checks.json").write_text("{}")
            (root/"hidden.csv").write_text("must not ship")
            src = root/"overlap.csv"
            for text in ("key,n\nexample,1\n", "file_name,n\nexample,1\n",
                         "source,n\n" + "a"*24 + ",1\n", "input_sha256,n\nx,1\n"):
                src.write_text(text)
                with self.assertRaises(ValueError):
                    export.run(root, cpu=True)
            src.write_text("source,n\nDEV,4\n")
            export.run(root, cpu=True)
            archive = root/"delivery/ad_cpu_audit.zip"
            with zipfile.ZipFile(archive) as z:
                self.assertNotIn("hidden.csv", z.namelist())
                self.assertEqual(z.read("overlap.csv"), src.read_bytes())
                self.assertIn("capacity.csv", json.loads(z.read("config.json"))["missing"])
            with self.assertRaises(FileExistsError):
                export.run(root, cpu=True)
            archive.with_suffix(".zip.sha256").write_text("wrong")
            with self.assertRaises(ValueError):
                export.verify(archive)

    def test_privacy(self):
        import export
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)/"data.csv.gz"
            src.write_bytes(gzip.compress(("x\n/" + "home/" + "private-person").encode()))
            with self.assertRaises(ValueError):
                export.scan(src)
            with patch.dict("os.environ", AD_PRIVATE_WORDS="sample-no-share"):
                with self.assertRaises(ValueError):
                    export._private("sample-no-share")


if __name__ == "__main__":
    unittest.main()

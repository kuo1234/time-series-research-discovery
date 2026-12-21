"""Original-machine tests: only fixtures and smoke can enter the prediction path."""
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
            with patch.dict(c.SEEDS, SMOKE2=c.old.SEEDS["SMOKE"]), self.assertRaises(ValueError):
                real_manifest.check(root)
            record = json.loads((root/"isolation.json").read_bytes())
            self.assertEqual(record["collisions"], [
                dict(field="seed", prior="tri-v1/SMOKE", batch="tri-v2/SMOKE2")])
            self.assertEqual(json.loads((root/"R_NEW/status.json").read_bytes())["status"], "NOT_RUN")

    def test_legacy(self):
        for b in ("S4", "CLOSE", "R_P11"):
            pd.testing.assert_frame_equal(c.manifest(b), c.old.manifest(b))
            expected = c.old.truth(b)
            actual = c.truth(b)
            self.assertEqual(actual.keys(), expected.keys())
            for key, prior in expected.items():
                row = actual[key]
                np.testing.assert_array_equal(row["y"], prior.pop("y"))
                self.assertEqual({k: row[k] for k in row if k != "y"}, prior)
                self.assertEqual(row["widths"], [j-i for i, j in row["events"]])

    def test_structure(self):
        self.assertEqual(c.FORMAL, ("S7", "S8", "S9", "CLOSE2", "Q3"))
        for seed, b in enumerate(("SMOKE2", *c.FORMAL), 2026122300):
            d = c.manifest(b)
            self.assertTrue(d.seed.eq(seed).all())
            self.assertEqual(len(d), {"SMOKE2": 9, "CLOSE2": 672, "Q3": 544}.get(b, 576))
            self.assertEqual(list(d), "cohort seed source group key pair T windows input_sha256 status".split())
            pd.testing.assert_frame_equal(d, scores.read_manifest(io.StringIO(d.to_csv(index=False))))
            # Check the input recipe without constructing a formal label vector.
            cases = c._cases(b)
            values = {}
            for m, x in c.inputs(b):
                pair, key, _, v = next(cases)
                self.assertEqual(key, m["key"])
                self.assertEqual(m["input_sha256"], hashlib.sha256(x.astype("<f8").tobytes()).hexdigest())
                self.assertEqual(pair, m["pair"])
                self.assertEqual(v["T"], len(x))
                suffix = "/1" if v["side"] == "injected" else "/0"
                prefix = f"tri-v2/{b}/{seed}/"
                if b == "CLOSE2":
                    name = prefix + "{family}/{p}/{r}".format(**v)
                    self.assertEqual(m["group"], identifier(name))
                    self.assertEqual(m["pair"], "")
                    g = v["gap"]
                    suffix = f"/gap/{g}" if g else "/normal"
                    if g:
                        events = v["events"]
                        self.assertEqual(tuple(e-a for a,e in events), v["pattern"])
                        self.assertGreaterEqual(events[0][0], 240)
                        self.assertLessEqual(events[-1][1], 2640)
                        for (_, end), (start, _) in zip(events, events[1:]):
                            self.assertEqual(start-end, g)
                        base = values[m["group"]]
                        z = base.copy()
                        for j, (a, e) in enumerate(events):
                            amp = (2, -2, 4*(-1)**j, -4*(-1)**j)[v["r"]] * base.std()
                            self.assertEqual(amp, v["amplitudes"][j])
                            z[a:e] += amp
                        np.testing.assert_array_equal(z, x)
                    else:
                        values[m["group"]] = x
                elif b == "Q3":
                    block = prefix + "{width}/{h}/{s}/{r}".format(**v)
                    self.assertEqual(m["group"], identifier(block))
                    name = block + "/" + v["condition"]
                    self.assertFalse(v["width"] == 1 and v["condition"] == "cross")
                else:
                    name = prefix + "{family}/".format(**v) + f"{max(len(x),1440)}/{v['i']}"
                    if v["side"] == "tail":
                        suffix = "/tail"
                if b != "CLOSE2" and suffix != "/tail":
                    self.assertEqual(m["pair"], identifier(name))
                    if suffix == "/1":
                        self.assertEqual(v["end"]-v["start"], v["width"])
                        self.assertGreaterEqual(v["start"], 240)
                        self.assertLessEqual(v["end"], len(x)-240)
                        z = values[pair].copy()
                        z[v["start"]:v["end"]] += v["sign"]*v["strength"]*z.std()
                        np.testing.assert_array_equal(z, x)
                    else:
                        values[pair] = x
                self.assertEqual(m["key"], identifier(name + suffix))
            if b == "CLOSE2":
                self.assertEqual(d.group.nunique(), 112)
                self.assertTrue(d.group.value_counts().eq(6).all())
            elif b != "SMOKE2":
                self.assertTrue(d.pair.value_counts().eq(2).all())
                if b == "Q3":
                    self.assertEqual(d.group.nunique(), 96)

    def test_nonfinite(self):
        import torch
        log = {}
        a = torch.tensor([1., float("nan"), float("inf"), -float("inf")])
        scores.count_grid(a, "D", log)
        scores.count_grid(a[:1], "within", log)
        self.assertEqual(log, {"D": 3})
        self.assertTrue(torch.isnan(a[1]))


FILES = ("parents","proposals","candidates","decisions","cuts","alarms")
SETTINGS = [("X","F",0.1), ("Y","F",0.1)]


def stub(points, n, calibration):
    assert calibration is None
    return {k: [dict(method="X", direction="F", alpha=.1, value=points["A"][0])] for k in FILES}


class Seal(unittest.TestCase):
    def setUp(self):
        import real
        self.root = root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        cal = root/"calibration.csv"
        cal.write_text("stub\n")
        detector = SimpleNamespace(PRED_FILES=FILES, SETTINGS=SETTINGS, predict=stub,
                                   COLUMNS={k:"method direction alpha value".split() for k in FILES})
        self.enterContext(patch.dict(sys.modules, detect=detector, calibrate=SimpleNamespace(
            PATH=cal, load=lambda path: {}, digest=scores.digest)))
        def forbidden(*args,**kwargs):
            (root/"unblinded").touch()
            raise AssertionError("unblinding")
        for module in (c, c.old, c.old.old, real):
            self.enterContext(patch.object(module,"truth",side_effect=forbidden))
        self.batches = ("TEST_A","TEST_B")
        self.enterContext(patch.object(c,"FORMAL",self.batches))
        self.enterContext(patch.dict(c.SEEDS, TEST_A=1, TEST_B=2))
        self.enterContext(patch.dict(c.PLAN, seeds=dict(TEST_A=1,TEST_B=2),
                                    expected_series=dict(TEST_A=2, TEST_B=2)))
        import gate
        self.enterContext(patch.object(gate,"PLAN",c.PLAN))
        d = pd.DataFrame([dict(m,status="pending") for m,_ in c.inputs("SMOKE2")][:2])
        frames = {b: d.assign(cohort=b,seed=c.SEEDS[b]) for b in self.batches}
        self.enterContext(patch.object(c,"manifest",side_effect=lambda b:frames[b].copy()))
        (root/"R_NEW").mkdir()
        (root/"R_NEW/status.json").write_bytes(scores.dump(real.status()))
        (root/"isolation.json").write_bytes(scores.dump(dict(
            unique=dict(key=4, input_sha256=4, seed=2),collisions=[])))
        code = scores.code_hashes()
        self.common = dict(plan_sha=scores.PLAN_SHA, impl_sha="0"*40, code=code,
            protocol_sha256=scores.digest(c.PROTOCOL), calibration_sha256=scores.digest(cal))
        reg = dict(self.common, smoke=False, code_sha256=scores.sha(scores.dump(code)),
            R_NEW=real.status(), isolation_sha256=scores.digest(root/"isolation.json"),
            batches={b:dict(n=2,seed=c.SEEDS[b],manifest_sha256=scores.manifest_hash(f))
                     for b,f in frames.items()})
        (root/"registration.json").write_bytes(scores.dump(reg))
        for b in self.batches:
            w = root/b
            w.mkdir()
            d = c.manifest(b)
            d.status = "ok"
            d.to_csv(w/"manifest.csv", index=False)
            cfg = dict(self.common,batch=b,seed=c.SEEDS[b],weights=c.PLAN["signals"]["model_sha256"],
                       evaluator=c.PLAN["signals"]["evaluator_sha256"],
                       registration_sha256=scores.digest(root/"registration.json"),
                       packages={}, manifest_sha256=scores.manifest_hash(d))
            (w/"predict_config.json").write_bytes(scores.dump(cfg))
            with (w/"predict.log").open("wb") as f:
                stamp = "2026-12-20T00:00:00+00:00"
                f.write(scores.dump(dict(event="start", utc=stamp)))
                for m in d.to_dict("records"):
                    scores.store(w, m, {k: np.full(m["T"], 1/3) for k in scores.NAMES})
                    views = {k:dict(seconds=0,peak_bytes=0,reserved_bytes=0) for k in ("full","v3")}
                    f.write(scores.dump(dict(event="series",utc=stamp,status="ok",key=m["key"],views=views,
                        receipt_sha256=scores.digest(w/"local"/(m["key"]+".json")))))

    def test_seal(self):
        import seal
        for b in self.batches:
            w = self.root/b
            d = c.manifest(b)
            m = d.iloc[0]
            sidecar = w/"local"/(m["key"] + ".json")
            original = sidecar.read_bytes()
            bad = json.loads(original)
            bad["scores"]["D"] = "0"*64
            sidecar.write_bytes(scores.dump(bad))
            with self.assertRaises(ValueError):
                seal.run(w, 1)
            sidecar.write_bytes(original)
            seal.run(w, 1)
            with self.assertRaises(FileExistsError):
                seal.run(w, 1)
            data = json.loads((w/"seal.json").read_bytes())
            self.assertEqual(len(data["receipts"]), 2)
            self.assertEqual(data["segment_counts"], {k:[1,0] for k in d.key})
            self.assertEqual(data["calibration_sha256"], scores.digest(self.root/"calibration.csv"))
            for name in FILES:
                path = w/"predictions"/(name + ".csv.gz")
                self.assertEqual(data["predictions"][path.name], scores.digest(path))
                self.assertEqual(path.read_bytes()[4:8], bytes(4))
                rows = gzip.decompress(path.read_bytes()).decode().splitlines()
                self.assertEqual([s.split(",")[1] for s in rows[1:]], d.key.tolist())
                if name == "alarms":
                    self.assertTrue(rows[1].endswith(format(1/3, ".17g")))
    def publish(self):
        import seal
        for b in self.batches:
            seal.run(self.root/b)
        published = self.root/"published_seals.json"
        published.write_bytes(scores.dump(dict(url="test",seals={
            b:scores.digest(self.root/b/"seal.json") for b in self.batches})))
        return published

    def test_gate(self):
        import gate
        published = self.publish()
        last = self.root/self.batches[-1]
        all_pass = self.root/"verified/all_pass.json"
        raw = published.read_bytes()
        missing = json.loads(raw)
        del missing["seals"][self.batches[-1]]
        for content in (scores.dump(missing), b'{"seals":{},"seals":{}}'):
            published.write_bytes(content)
            with self.assertRaises(ValueError):
                gate.run(self.root,published,1)
            self.assertFalse(all_pass.exists())
        published.write_bytes(raw)
        moved = last.with_name("missing")
        last.rename(moved)
        try:
            with self.assertRaises(ValueError):
                gate.run(self.root,published,2)
            self.assertFalse(all_pass.exists())
            self.assertFalse((self.root/"reveal").exists())
        finally:
            moved.rename(last)
        for target in (last/"seal.json", last/"predictions/cuts.csv.gz",
                       next((last/"local").glob("*.npz")),next((last/"local").glob("*.json"))):
            raw = target.read_bytes()
            target.write_bytes(raw+b"!")
            with self.assertRaises(ValueError):
                gate.run(self.root,published,1)
            self.assertFalse(all_pass.exists())
            self.assertFalse((self.root/"reveal").exists())
            target.write_bytes(raw)
        with patch.object(sys.modules["detect"], "predict",
                          side_effect=lambda *a:dict(stub(*a), cuts=[])):
            with self.assertRaises(ValueError):
                gate.run(self.root,published,1)
            self.assertFalse(all_pass.exists())
        self.assertFalse((self.root/"unblinded").exists())
        # Re-advertising a seal with incorrect counts still fails replay.
        path = last/"seal.json"
        external = last/"seal.json.sha256"
        previous = [p.read_bytes() for p in (path,external,published)]
        data = json.loads(previous[0])
        data["segment_counts"][data["success"][0]][0] += 1
        path.write_bytes(scores.dump(data))
        changed = scores.digest(path)
        external.write_text(changed+"  seal.json\n")
        pub = json.loads(previous[2])
        pub["seals"][last.name] = changed
        published.write_bytes(scores.dump(pub))
        with self.assertRaises(ValueError):
            gate.run(self.root,published,2)
        self.assertFalse(all_pass.exists())
        for p,content in zip((path,external,published),previous):
            p.write_bytes(content)
        gate.run(self.root,published,2)
        self.assertFalse((self.root/"unblinded").exists())
        h = scores.digest(all_pass)
        result = gate.check(self.root,h)
        self.assertEqual(result["return_codes"],dict.fromkeys(self.batches,0))
        with self.assertRaises(ValueError):
            gate.check(self.root,"0"*64)
        self.check_delivery(self.root,h)
        target.write_bytes(raw+b"!")
        with self.assertRaises(ValueError):
            gate.check(self.root,h)

    def check_delivery(self, root, h):
        import export
        from datetime import datetime, timezone
        (root/"reveal").mkdir()
        (root/"summary").mkdir()
        (root/"checks.json").write_text("{}")
        (root/"commands.txt").write_text("test\n")
        for stem in export.SUMMARY:
            (root/"summary"/(stem+".csv")).write_text("batch,status\nTEST_A,TEST\n")
        for b in self.batches:
            w = root/b
            (w/"tables").mkdir()
            tables = {}
            for stem in export.tables(b):
                target = w/"tables"/(stem+".csv.gz")
                target.write_bytes(gzip.compress(f"batch,status\n{b},TEST\n".encode(), mtime=0))
                tables[target.name] = dict(sha256=scores.digest(target))
            (w/"checks.json").write_bytes(scores.dump(dict(
                batch=b, status="PASS", actual_sha256=scores.digest(w/"seal.json"), tables=tables)))
            now = datetime.now(timezone.utc).isoformat()
            (root/"reveal"/(b+".json")).write_bytes(scores.dump(dict(
                reveal_start_utc=now,reveal_end_utc=now,all_pass_sha256=h)))
        points = {f"tri_v2_{b}_points" for b in self.batches}
        with patch.object(export,"PACKAGES",export.PACKAGES|points):
            export.run(root, batches=self.batches, commands=root/"commands.txt")
        with zipfile.ZipFile(root/"delivery/tri_v2_TEST_A_points.zip") as z:
            self.assertEqual(len(z.namelist()), 3)
        with zipfile.ZipFile(root/"delivery/tri_v2_results.zip") as z:
            self.assertEqual(z.read(b+"/seal.json"), (w/"seal.json").read_bytes())
            self.assertEqual(json.loads(z.read("R_NEW/status.json"))["status"], "NOT_RUN")
            self.assertEqual(len([n for n in z.namelist() if n.startswith("summary/")]), 18)
            self.assertEqual(set(json.loads(z.read("reveal.json"))),set(self.batches))
        rec = root/"reveal"/(b+".json")
        rec.write_bytes(scores.dump(dict(json.loads(rec.read_bytes()),reveal_start_utc="2000-01-01T00:00:00+00:00")))
        with self.assertRaises(ValueError):
            export.run(root,batches=self.batches,commands=root/"commands.txt",out=root/"bad")


class Export(unittest.TestCase):
    def test_audit(self):
        import export
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"checks.json").write_text("{}")
            (root/"hidden.csv").write_text("must not ship")
            (root/"isolation.json").write_text("{}")
            (root/"tests.log").write_text("PASS\n")
            (root/"code").mkdir()
            (root/"code/commands.txt").write_text("test\n")
            dev = root/"dev/S4/tables"
            dev.mkdir(parents=True)
            (dev/"events.csv").write_text("batch,key\nS4,"+"a"*24+"\n")
            (root/"summary").mkdir()
            src = root/"summary/normal_overlap.csv"
            for text in ("key,n\nexample,1\n", "file_name,n\nexample,1\n","coordinate,n\n123,1\n",
                         "source,n\n" + "a"*24 + ",1\n", "input_sha256,n\nx,1\n"):
                src.write_text(text)
                with self.assertRaises(ValueError):
                    export.run(root, cpu=True)
            src.write_text("source,n\nDEV,4\n")
            (dev/"events.csv").write_text("batch,key\nR_P11,private\n")
            with self.assertRaises(ValueError):
                export.run(root,cpu=True)
            (dev/"events.csv").write_text("batch,key\nS4,"+"a"*24+"\n")
            export.run(root, cpu=True)
            archive = root/"delivery/tri_v2_cpu.zip"
            with zipfile.ZipFile(archive) as z:
                self.assertNotIn("hidden.csv", z.namelist())
                self.assertEqual(z.read("summary/normal_overlap.csv"), src.read_bytes())
                self.assertIn("summary/capacity.csv", json.loads(z.read("config.json"))["missing"])
                self.assertIn("dev/S4/tables/events.csv", z.namelist())
                self.assertEqual(json.loads(z.read("config.json"))["status"],"INCOMPLETE")
                self.assertTrue(any(p.endswith("ad_validation/driver/real.py")
                                    for p in json.loads(z.read("config.json"))["withheld_code"]))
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

"""Synthetic tests only. No opening14 or private files."""
import csv
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import alarm14 as a
from curves14 import predict, old, threshold, r


def fixture(n=720, *, with_maps=False):
    rng = np.random.default_rng(14)
    x = {k: rng.random(n) for k in old.MAPS + ["R6", "R7"]}
    for k in ("ink", "local", "fine"):
        x[k][[1, 3, 111, 456, n-1]] = 100
    for k in ("c", "c2", "deep"):
        x[k][100:200] += 10
    b = r.bi(x["d"], max(1, n//100))
    x["boxes"] = r.runs(b > threshold(b))
    z, meta = predict(x)
    y = np.zeros(n, bool)
    y[[1, 3, 30, 95, 500, n-1]] = True
    y[111:200] = y[450:455] = True
    result = y, z, meta, [int(x["boxes"][0, 0])]
    return (*result, x) if with_maps else result


class Geometry(unittest.TestCase):
    def test_sealed_gates_and_controls(self):
        from flow14 import Diagnostics
        from supplement14 import supplement
        import verify_alarm
        y, z, m, d0, maps = fixture(24500, with_maps=True)
        more, _ = supplement(maps, z, m, .995)
        z.update(more)
        trace = Diagnostics()
        rows = a.score_file(y, z, m, d0, trace, maps)
        self.assertEqual(set(rows), set(verify_alarm.keys(True)))
        for mode in a.MODES:
            for arm in a.VETOS:
                row = rows[mode, "veto", arm, "M2"]
                self.assertEqual(row["drop_supported"]+row["drop_unsupported"], len(m["veto"][mode][arm]))
                if arm == "P0_VETO":
                    self.assertEqual(row["drop_supported"], 0)
        for k, d in trace.flow.items():
            self.assertEqual(d["events"], sum(d[name] for name in
                             ("gate_rejected", "spacing_rejected", "quota_rejected", "issued")))
            if k[1] in ("parent_mask", "m2_mask", "original_mask"):
                self.assertEqual(d["gain_hit"]+d["lost_hit"], 0)
            self.assertEqual(d["issued"], d["rank_better"]+d["rank_worse"]+d["rank_tied"])
        if m["veto"]["Bi"]["P0_VETO"]:
            m["veto"]["Bi"]["P0_VETO"].pop()
        else:
            m["veto"]["Bi"]["P0_VETO"].append([1, 2])
        with self.assertRaisesRegex(ValueError, "support drift"):
            a.score_file(y, z, m, d0, trace, maps)

    def test_flow(self):
        from flow14 import Diagnostics
        y, z, meta, d0 = fixture()
        trace = Diagnostics()
        rows = a.score_file(y, z, meta, d0, trace)
        for key, d in trace.flow.items():
            mode, policy, arm, ref, group = key
            self.assertEqual(d["events"], d["unissued"]+d["issued"])
            for phase in ("before", "after"):
                self.assertEqual(d["issued"], sum(d[phase+"_"+k]
                                 for k in ("excluded", "competition", "success")))
            self.assertEqual(d["after_exact"], d["both_exact"]+d["gain_exact"])
            self.assertEqual(d["before_exact"], d["both_exact"]+d["lost_exact"])
            if group == "single" and policy in a.POLICIES:
                self.assertEqual(d["after_exact"], rows[mode, policy, arm, ref]["peak_single"])
        self.assertGreater(sum(d["issued"] for d in trace.flow.values()), 0)
        for key, block in trace.gaps.items():
            self.assertEqual(block[:, 0].sum(), rows[key]["events"])
        self.assertTrue(any(k[2:4] == ("P0_KEEP", "C_JOINT") for k in trace.flow))
        self.assertTrue(trace.margins)
        meta["short"]["ranked"]["strong"] = [0, 0]
        with self.assertRaises(ValueError):
            a.score_file(y, z, meta, d0, trace)

    def test_prototype(self):
        from score14 import alarms
        case = fixture()
        base = alarms(*case)
        rows = a.score_file(*case)
        for mode, variants in base.items():
            for key, expected in variants.items():
                arm, policy = key.split("/")
                if policy == "private_flow":
                    continue
                ref = "M2"
                if policy in ("parent_cut", "parent_mask"):
                    ref = "P1_CORE" if arm.startswith("J14") else "C_LONG"
                actual = rows[mode, policy.replace("alpha", "a"), arm, ref]
                for field, value in expected.items():
                    self.assertEqual(actual[field], value, (mode, key, field))

    def test_boundaries(self):
        y = np.zeros(200, bool)
        y[[0, 2, 8, 199]] = True
        y[20:100] = True
        mask = np.zeros_like(y)
        mask[0:3] = mask[12:30] = mask[40:99] = True
        t = a.Truth(y)
        q = a.measure(t, mask, mask)
        row = a.compare(t, a.measure(t, y, y), q)
        self.assertEqual(row["best_start_abs_long"], 20)
        self.assertEqual(row["common_start_abs_long"], 8)
        self.assertEqual(row["common_end_abs_long"], 1)
        self.assertEqual(row["drop_points_long"], 11)
        self.assertEqual(row["max_gap_long"], 10)
        self.assertEqual(row["repeat_peaks"], 0)
        self.assertEqual(row["dense_gap_alarms"], 1)
        self.assertEqual(row["project5_single"], 2)
        self.assertEqual(t.gaps.tolist(), [0, 0, 1, 2, 3])
        self.assertEqual(a.Truth(np.array([True])).gaps.tolist(), [4])

    def test_constant_clean_and_invalid(self):
        y, z, m, _ = fixture()
        y[:] = False
        for x in z.values():
            x.fill(0)
        m["boxes"] = []
        for mode in m["veto"].values():
            for v in mode.values():
                v.clear()
        rows = a.score_file(y, z, m, [])
        self.assertTrue(all(v["points"] == 0 and v["zero_den"] == 1 for v in rows.values()))
        with self.assertRaises(ValueError):
            a.score_file(y, z, m, [1])
        z["R7"][0] = np.nan
        with self.assertRaises(ValueError):
            a.score_file(y, z, m, [])

    def test_veto(self):
        # A shallow singleton box can be the only point touching a long event.
        b = np.zeros(200)
        b[[1, 10, 150]] = [1., 1., 10.]
        y = np.zeros(len(b), bool)
        y[10:80] = True
        t = a.Truth(y)
        m = b > threshold(b)
        ref = a.measure(t, b, m)
        row = a.compare(t, ref, a.measure(t, b, m & (np.arange(len(b)) != 10)))
        self.assertEqual(row["lost_long"], 1)
        self.assertEqual(row["lost_only_contact_long"], 1)
        self.assertEqual(row["lost_peak_long"], 1)
        y, z, meta, d0 = fixture()
        meta["veto"]["Bi"]["P0_VETO"] = [[40, 101]]
        with self.assertRaises(ValueError):
            a.score_file(y, z, meta, d0)


class Inference(unittest.TestCase):
    def test_shards(self):
        from types import SimpleNamespace
        y, z, meta, d0 = fixture()
        records = {str(i): dict(n=len(y), source="A", clean=False, pilot=False, outside=True)
                   for i in range(3)}
        book = {"rows": records}
        fake = SimpleNamespace(curves=lambda b,k: z, cases=lambda b: (
            (k, prior, y, meta, d0, {}) for k, prior in records.items()))
        with TemporaryDirectory(dir=Path(__file__).parent) as d:
            path = Path(d)
            a.shard(path, "pin", book, fake, 1, 2)
            with self.assertRaises(FileNotFoundError):
                a.combine(path, "pin", book, 2)
            a.shard(path, "pin", book, fake, 0, 2)
            with self.assertRaises(ValueError):
                a.combine(path, "another", book, 2)
            cases, matrix, fields, trace = a.combine(path, "pin", book, 2)
            self.assertEqual(len(cases), 3)
            np.testing.assert_array_equal(matrix[0], matrix[1])
            self.assertTrue(trace.flow)
            self.assertTrue(trace.margins)
            self.assertEqual(next(iter(trace.gaps.values()))[:, 0].sum(), 3*len(r.runs(y)))
            target = next(path.rglob("*.npy"))
            target.write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                a.combine(path, "pin", book, 2)

    def test_publish(self):
        import verify_alarm
        from unittest.mock import patch
        from flow14 import Diagnostics
        from stats14 import publish, pack
        trace = Diagnostics()
        cases, matrix = [], []
        for i in range(5):
            y, z, m, d0 = fixture()
            if i == 4:
                y[:] = False
                d0 = []
            cases.append(dict(source=f"PRIVATE{i%3}", outside=i < 2, pilot=i == 0, clean=i == 4))
            fields, data = pack(a.score_file(y, z, m, d0, trace))
            matrix.append(data)
        with TemporaryDirectory(dir=Path(__file__).parent) as d:
            dest = Path(d)
            publish(dest, cases, np.array(matrix), fields, trace, draws=20)
            def read(table):
                with gzip.open(dest/(table+".csv.gz"), "rt") as f:
                    data = list(csv.DictReader(f))
                self.assertNotIn("PRIVATE", str(data))
                return data
            rows = read("alarm")
            r = next(q for q in rows if q["panel"] == "U350" and q["policy"] == "points")
            self.assertEqual(int(r["same_points"]), 4)
            for e in read("events_paired"):
                self.assertEqual(int(e["old"])+int(e["net"]), int(e["hit"]))
            self.assertTrue(all(q["normal"] == q["points"] for q in read("clean")))
            self.assertTrue(all(q["status"] == "inactive" or int(q["dropped"]) > 0 for q in read("veto")))
            with patch.multiple(verify_alarm, PANELS=dict(U350=4, U279=2, OTHER71=2, OMIT30=3, CLEAN16=1),
                                SOURCES=3, DRAWS=20, HISTORY={}):
                self.assertTrue(verify_alarm.verify(dest))
                bad = read("events_paired")
                bad[0]["gain"] = 100
                with gzip.open(dest/"events_paired.csv.gz", "wt", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=bad[0].keys())
                    writer.writeheader()
                    writer.writerows(bad)
                with self.assertRaises(ValueError):
                    verify_alarm.verify(dest)

    def test_draws(self):
        from stats14 import Clusters
        src = ["b", "a", "b", "c"]
        c = Clusters(src)
        d = dict(edges=np.array([4, 2, 0, 1]), empty=np.array([0, 1, 7, 0]),
                 missed=np.array([0, 4, 0, 0]), boxes=np.array([4, 3, 7, 1]), n=np.ones(4))
        ref = dict(d, edges=np.zeros(4), empty=np.zeros(4), missed=np.ones(4))
        out = c.intervals(d, ref)
        draws = np.random.default_rng(14).integers(3, size=(10000, 3))
        rate = np.array([1., 7., 0.])[draws].sum(1)/np.array([3., 11., 1.])[draws].sum(1)
        f1 = np.array([4/9, 8/15, 1.])[draws].mean(1)
        for metric, expected in (("author_f1", f1), ("empty_rate", rate)):
            q = out[metric]
            np.testing.assert_allclose([q["lo"], q["hi"]], np.quantile(expected, [.025, .975]))
            self.assertEqual(q["valid_draws"], 10000)
        self.assertEqual(out["empty_rate"]["delta"], 8/15)
        self.assertAlmostEqual(out["author_f1"]["loo"][1], (4/9+1)/2)
        self.assertEqual(out["author_f1"]["file_positive"], 3)
        self.assertEqual(out["author_f1"]["worst_file_01"], 0.)
        d["boxes"] = np.array([2, 0, 0, 0])
        d["empty"] = np.array([1, 0, 0, 0])
        q = c.intervals(d, d)["empty_rate"]
        self.assertTrue(0 < q["valid_draws"] < 10000)
        self.assertEqual((q["lo"], q["hi"]), (0., 0.))


if __name__ == "__main__":
    unittest.main()

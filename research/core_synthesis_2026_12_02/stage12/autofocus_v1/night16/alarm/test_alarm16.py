"""Synthetic checks only. No scoring-side file access."""
import itertools
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import ndtri

sys.path.insert(0, str(Path(__file__).resolve().parent))
import alarm16 as a


def sample(size=1400):
    y = np.zeros(size, bool)
    y[:61] = y[100:160] = y[-90:] = True
    y[[303, 306, 310, 520]] = True
    rng = np.random.default_rng(1515)
    curves = {k: rng.normal(size=size) for k in a.ARMS}
    curves["M2"][:65] += 6
    curves["M2"][-100:] += 6
    curves["J14"][280:320] += 10
    curves["R16"][500:560] += 10
    curves["R_SAFE16"], weight = a.r.protect(curves["M2"], curves["R16"])
    return y, curves, weight


class Scoring(unittest.TestCase):
    def test_exact_adapter(self):
        y, z, weight = sample()
        rows = a.score(y, z, [0], weight)
        expected = a.evidence16.alarms(z, a.old.Truth(y, [0]), a.old, a.threshold)
        self.assertEqual(len(expected), 510)
        for key, row in expected.items():
            for field, value in row.items():
                self.assertEqual(rows[key][field], value, (key, field))
        for mode in a.MODES:
            self.assertEqual(rows[f"{mode}/0.1/R_SAFE16/M2"]["lost_long"], 0)
            self.assertTrue(rows[f"{mode}/0.1/R16/M2"]["lost_long"])
            self.assertEqual(rows[f"{mode}/fixed_boxes/R16/M2"]["lost_long"], 0)

    def test_bad_inputs(self):
        y, z, weight = sample()
        with self.assertRaises(ValueError):
            a.score(y, z, [], 1-weight)
        for bad in (z["R16"][1:], np.full(len(y), np.nan)):
            with self.assertRaises(ValueError):
                a.score(y, dict(z, R16=bad), [], weight)
        with self.assertRaises(ValueError):
            a.score(y, z, [], weight, original=np.empty((0, 2), int))

    def test_distinct_readouts(self):
        y, z, w = sample(30000)
        rows = a.score(y, z, [], w)
        self.assertFalse(np.array_equal(a.r.alarm(z["M2"], False), a.r.alarm(z["M2"], True)))
        for mode in a.MODES:
            base = rows[f"{mode}/0.1/M2/M2"]
            for arm in a.ARMS:
                match = rows[f"{mode}/boxes_points/{arm}/M2"]
                self.assertEqual((match["points"], match["boxes"]), (base["points"], base["boxes"]))

    def test_contact_does_not_guarantee_peak(self):
        y = np.zeros(180, bool)
        y[:61] = True
        m = np.zeros_like(y)
        m[56:69] = True
        t = a.old.Truth(y)
        before = t.measure(np.where(m, 1., 0.), m)
        after = t.measure(np.arange(len(y)), m)
        d = a.compare(t, before, after)
        self.assertFalse(a.r.lost_possible(m, m))
        self.assertEqual((d["lost_long"], d["lost_peak_long"]), (0, 1))

    def test_clean_and_ties(self):
        y = np.zeros(120, bool)
        rows = a.score(y, {k: np.zeros(len(y)) for k in a.ARMS}, [], 1)
        self.assertTrue(all(r["points"] == r["boxes"] == 0 for r in rows.values()))
        self.assertEqual(a.old.top(np.zeros(8), 2).tolist(), [1, 1]+[0]*6)
        x = np.r_[np.zeros(40), np.ones(30), np.zeros(50)]
        self.assertEqual(a.threshold(x), x.mean()+ndtri(.9)*x.std(ddof=0))

    def test_intersections_and_gaps(self):
        y = np.zeros(240, bool)
        y[:61] = y[80:160] = y[180] = y[200] = True
        t = a.old.Truth(y)
        mask = np.zeros_like(y)
        mask[2:4] = mask[39:40] = mask[42:190] = mask[219:] = True
        q = t.measure(np.ones(240), mask)
        row = a.compare(t, q, q)
        self.assertEqual((row["edges"], row["tp11"], row["empty"]), (5, 2, 1))
        self.assertEqual(row["max_gap_long"], 35)
        self.assertEqual(row["fragments_long"], 2)
        self.assertEqual(row["full_long"], 1)
        self.assertEqual(row["single_box_full_long"], 1)
        self.assertEqual(row["shift61_single"], 2)

    def test_one_to_one_against_exhaustive_pairs(self):
        rng = np.random.default_rng(15)
        for _ in range(100):
            y, m = rng.random((2, 12)) > .5
            t = a.old.Truth(y)
            q = t.measure(np.arange(len(m)), m)
            edges = [(i, j) for i, (l, h) in enumerate(a.r.runs(y))
                     for j, (s, e) in enumerate(a.r.runs(m)) if max(l, s) < min(h, e)]
            maximum = max(n for n in range(len(edges)+1)
                          for p in itertools.combinations(edges, n)
                          if all(len(set(ids)) == n for ids in zip(*p)))
            self.assertEqual(t.compare(q, q)["tp11"], maximum)

    def test_stage_recovery(self):
        t = a.old.Truth(np.ones(61, bool))
        hit, miss = np.array([True]), np.array([False])
        d = a.first_loss(t, [hit]*6, [miss, hit, hit, miss, miss, miss], hit)
        self.assertEqual((d["contact_raw"], d["contact_recovered_then_lost"],
                          d["peak_lost_kept_in_fixed_boxes"]), (1, 1, 1))


class Publish(unittest.TestCase):
    def test_private_contract_and_guard(self):
        import open_alarm as host
        with self.assertRaises(ValueError):
            host.run("0"*64, False)
        y, z, weight = sample()
        with TemporaryDirectory(dir=a.HERE) as temp:
            path = Path(temp)/"synthetic.json"
            host.save_case(path, "synthetic", a.score(y, z, [], weight))
            obj = json.loads(path.read_text())
            self.assertEqual((len(obj["data"]), len(obj["diagnostics"])), (510, 204))
            import rank16
            native = {k: {"metrics": {"VUS-PR": .5}} for k in a.ARMS}
            result = a.evidence16.oracle(native, obj["data"], {"new": rank16.EXTENDED})
            self.assertEqual(result["new/free"]["choice"], "J14")
            for mode, arm in itertools.product(a.MODES, a.ARMS):
                row = obj["data"][f"{mode}/0.1/{arm}/M2"]
                self.assertTrue({"lost_long", "lost_peak_long", "normal", "empty",
                                 "points", "point_f1", "boxes"} <= row.keys())
            with self.assertRaises(FileExistsError):
                host.save_case(path, "synthetic", {})

    def test_complete_release_and_tamper(self):
        import report16 as p
        import verify_alarm as v
        panels = dict(U350=4, U279=2, OTHER71=2, OMIT30=3, CLEAN16=1)
        y, z, weight = sample()
        data = p.Archive(5)
        for i in range(5):
            labels = y if i < 4 else np.zeros_like(y)
            rows = a.score(labels, z, [], weight)
            data.append(rows, dict(clean=i == 4, outside=i < 2, pilot=i == 0,
                                   source="private"+str(i % 3), duplicate_scale=i == 0))
        with TemporaryDirectory(dir=a.HERE) as temp, patch.multiple(
                v, PANELS=panels, SOURCES=3, BASELINE={}, DRAWS=100):
            root = Path(temp)
            p.publish(root, data, draws=100)
            p.cost(root, data, elapsed=1., cpu=.9, peak_mib=20.)
            v.verify(root)
            for path in root.glob("*.csv"):
                self.assertNotIn("private", path.read_text())
            self.assertTrue((root/"alarm_decision.md").is_file())
            for name, change in [
                    ("protection", lambda r: r[0].update(lost_long="999")),
                    ("f1_source", lambda r: r.pop()),
                    ("clean", lambda r: r.append(r[0])),
                    ("alarm_gate", lambda r: r[0].update(status="PASS", alarm_pass=1)),
                    ("alarm_gate", lambda r: r[0].update(clean_ok=0)),
                    ("alarm_ci", lambda r: r[0].update(invalid_draws=11))]:
                path = root/(name+".csv")
                original = path.read_bytes()
                with path.open() as f:
                    saved = list(csv.DictReader(f))
                change(saved)
                with path.open("w") as f:
                    w = csv.DictWriter(f, fieldnames=saved[0])
                    w.writeheader()
                    w.writerows(saved)
                with self.assertRaises(ValueError, msg=name):
                    v.verify(root)
                path.write_bytes(original)

    def test_resampled_ratio(self):
        import report16 as p
        x = np.array([[2, 0, 10], [6, 4, 10]], float)
        y = np.array([[1, 2, 9], [2, 4, 10]], float)
        draws = np.array([[1, 1, 1], [2, 0, 1], [1, 2, 0]])
        np.testing.assert_allclose(p.effect(x, y, draws),
                                   [12/20-12/16, 14/22-11/14, 2/14-5/10])


if __name__ == "__main__":
    unittest.main()

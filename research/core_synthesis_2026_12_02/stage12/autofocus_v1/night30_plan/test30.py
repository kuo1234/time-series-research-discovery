"""Hand-constructed software checks only. No experiment data or network."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import audit30 as a
import pack30 as pack
import rank30 as r
import visual30 as v
import zoom30 as z
from run30 import run

EMPTY_D = np.empty((0, 4), np.int64)
EMPTY_L = np.empty((0, 2), np.int64)


class Visual(unittest.TestCase):
    def test_plateau(self):
        self.assertEqual(list(v.peaks([2, 1, 3, 3, 1, np.nan, 4, 1, 2])), [(2, 4)])
        self.assertEqual(list(v.peaks([2, 2, 2])), [])

    def test_energy(self):
        x = np.tile(np.array([0, 0, 1, 2])[:, None], (1, 15))
        q = v.paint(1081, 240, 1, [120, 360, 600, 840], x, "E")
        self.assertTrue(np.isnan(q[:120]).all() and np.isnan(q[-1]))
        np.testing.assert_equal(q[120::240][:-1], [.25, .25, .625, .875])
        with self.assertRaises(ValueError):
            v.paint(1081, 240, 1, [120, 360, 601, 840], x, "E")

    def test_freq(self):
        x = np.ones((4, 15, 30))
        q = v.paint(240, 60, 0, [0, 60, 120, 180], x, "F")
        self.assertTrue((q == .5).all())
        self.assertTrue(np.isnan(v.paint(180, 60, 0, [0, 60, 120], x[:3], "F")).all())
        with self.assertRaises(ValueError):
            v.paint(60, 30, 0, [0, 30], x[:2], "F")

    def test_layer_seats(self):
        e = np.zeros((3, 2, 50))
        for j, t in enumerate([5, 10, 15]):
            e[j, :, t:t+3] = 1
        e[:, :, 21] = .6
        d = run("D", dict(e=e, u=np.arange(50), q60=np.zeros((2, 50))))
        np.testing.assert_equal(d["SPLIT"][:, 2], [7, 12, 17, 21])
        np.testing.assert_equal(d["SPLIT_CENTER"][:, 2], [6, 11, 16, 21])
        self.assertTrue((d["SPLIT_VETO"][:, 2] == -1).all())
        self.assertEqual(len(set(d["MEAN"][:, 2])), 4)

    def test_repeated_empty(self):
        e = np.zeros((3, 2, 40))
        e[:, :, 8] = 1
        d, skips = v.seats(v.pools(e, np.ones((2, 40)), np.ones(40)))
        np.testing.assert_equal(d[:, 2], [8, -1, -1, -1])
        np.testing.assert_equal(skips, [0, 1, 1, 1])
        e[0, 0, 8] = np.nan
        with self.assertRaises(ValueError):
            v.depth(e, 40)

    def test_segments(self):
        e = np.zeros((3, 2, 130))
        e[:, :, [12, 47]] = 1
        f = np.zeros((2, 130))
        f[:, 10:110] = .95
        f[1, 50] = np.nan
        d = run("L240", dict(e=e, f240=f))
        np.testing.assert_equal(d["FREQ"], [[10, 50], [51, 110]])
        np.testing.assert_equal(d["LOW"], [[10, 50]])
        d = run("L", dict(e=e, f240=f, f60=f, f960=np.full_like(f, np.nan)))
        np.testing.assert_equal(d["MAIN"], d["FREQ"])
        np.testing.assert_equal(d["BOTH"], [[10, 50]])

    def test_no_hidden_key(self):
        with self.assertRaises(ValueError):
            run("D", dict(e=0, u=1, q60=1, y=0))


class Rank(unittest.TestCase):
    def setUp(self):
        self.x = np.arange(1001, dtype=float)
        self.m = np.zeros(1001, bool)
        self.f = np.zeros((2, 1001))
        self.d = np.array([[10, 20, 12, 4]])

    def test_tie(self):
        self.x[987:993] = 991
        code, fixed = r.ledger(self.x)
        self.assertTrue(fixed[987:993].all())
        self.assertTrue((code[987:993] != code[987]).any())
        for j, k in enumerate([10, 11, 10, 11, 6, 21]):
            self.assertEqual(int(((code >> j) & 1).sum()), k)

    def test_permutation(self):
        d = run("RD", dict(base=self.x, lock=self.m, d=self.d))
        self.assertEqual(d["fixed"][12], 19)
        self.assertEqual(d["fixed_changed_points"], 2)
        self.m[12] = True
        y, _ = r.rerank(self.x, self.m, self.d, EMPTY_L, self.f)
        np.testing.assert_equal(y, self.x)

    def test_six_lists(self):
        self.f[:, 960] = .99
        y, _ = r.rerank(self.x, self.m, EMPTY_D, np.array([[959, 999]]), self.f)
        self.assertGreater(y[960], self.x[960])
        np.testing.assert_equal(r.ledger(y)[0], r.ledger(self.x)[0])
        np.testing.assert_equal(np.sort(y), self.x)
        self.assertEqual(y[-1], self.x[-1])

    def test_conflict_both_cancel(self):
        y, log = r.rerank(self.x, self.m, self.d, np.array([[30, 40]]), self.f)
        self.assertEqual(log["conflicts"], 2)
        np.testing.assert_equal(y, self.x)

    def test_exchange_reject(self):
        y, log = r.exchange(self.x, self.m, self.m, self.d, EMPTY_L)
        self.assertEqual(log[-1], "run_increase")
        self.assertEqual(y.sum(), 10)
        _, log = r.exchange(self.x, self.m, ~self.m, self.d, EMPTY_L)
        self.assertEqual(log[-1], "no_donor")

    def test_exchange_paid(self):
        self.x[500:505] = [1100, 1103, 1104, 1101, 1102]
        d = np.array([[490, 500, 499, 4]])
        y, log = r.exchange(self.x, self.m, self.m, d, EMPTY_L)
        self.assertEqual(log, (499, 996, "paid"))
        self.assertTrue(y[499] and not y[996] and y.sum() == 10)


    def test_duplicate_seats(self):
        with self.assertRaises(ValueError):
            r.requests(1001, np.repeat(self.d, 2, axis=0), EMPTY_L)
        with self.assertRaises(ValueError):
            r.requests(1001, np.repeat(self.d, 5, axis=0), EMPTY_L)

    def test_background(self):
        segments = np.array([[20, 75], [82, 130], [150, 190]])
        f = np.zeros((2, 210))
        np.testing.assert_equal(v.flanks(segments, f), [[150, 190]])
        f[1, 135] = np.nan
        self.assertEqual(v.flanks(segments, f).shape, (0, 2))

    def test_pipeline(self):
        e = np.zeros((3, 2, 1001))
        e[:, :, 53:60] = .9
        self.f[:, 300:380] = .95
        params = dict(e=e, u=self.x, q60=np.ones_like(self.f), f240=self.f, f960=self.f,
                      f60=self.f, wide_rx=self.x[::-1], w_rx=self.x, lock=self.m, parent=self.m)
        out = run("PIPE", params)
        self.assertEqual(out["SPLIT"][0, 2], 59)
        np.testing.assert_equal(out["MAIN"], [[300, 380]])
        for arm in ("R_D", "R_L", "R_DL"):
            np.testing.assert_equal(r.ledger(out[arm])[0], r.ledger(self.x[::-1])[0])
        self.assertEqual(out["pay_floor"].sum(), 10)


class ZoomAndAudit(unittest.TestCase):
    def test_geometry(self):
        with self.assertRaises(ValueError):
            z.geometry(65, 30)
        d = z.choose(np.arange(66), np.zeros(66, bool), 30, np.ones((6, 13)))
        self.assertEqual(d["ODD"]["cells"], 9)
        self.assertEqual(d["EVEN"]["cells"], 5)
        for row in d.values():
            self.assertEqual((row["ties"], row["pick"], row["strict"]), (9, 34, -1))

    def test_legal(self):
        m = np.ones(80, bool)
        d = z.choose(np.arange(80), m, 34, np.ones((6, 13)))
        self.assertEqual(d["PAIR"]["pick"], -1)
        m[35] = False
        d = z.choose(np.arange(80), m, 34, np.ones((6, 13)))
        self.assertEqual(d["ODD"]["pick"], 35)

    def test_same_cell_bound(self):
        y = np.zeros(240, bool)
        y[[41, 106, 170]] = True
        pool = np.zeros_like(y)
        pool[170] = True
        metrics = a.same_cell_bound(y, pool, np.array([40, 104, 168]), np.array([40, 104, 168]))
        self.assertEqual(metrics["same_cell_gain"], 1)
        self.assertEqual(metrics["other_cell_only"], 1)
        self.assertEqual(metrics["blocked_only"], 1)
        with self.assertRaises(ValueError):
            a.same_cell_bound(y, pool, np.array([40, 41]), np.array([40, 41]))

    def test_blank(self):
        b = np.ones((15, 15, 896))
        self.assertTrue((z.column_scores(b, b) == 0).all())

    def test_event_ledger(self):
        y = np.zeros(200, bool)
        y[[2, 6]] = True
        y[10:100] = True
        after = y.copy()
        after[[6, 46]] = False
        after[7] = True
        d = a.compare(y, y, after)
        self.assertEqual((d["lost"], d["decline"], d["dense_lost"], d["inner_delta"]), (1, 1, 1, -1))
        self.assertEqual(d["k"], d["distinct"]+d["duplicate"]+d["normal"])

    def test_old_control(self):
        y = np.arange(100) == 20
        names = list(a.OLD+a.CORE) + a.NEG
        names += [str(j) for j in range(49-len(names))]
        x = {k: np.arange(100) == 0 for k in names}
        x["G_SAME"] = y
        self.assertEqual(a.replay(y, x)[0, 512], 1)
        x["G_E12"] = y
        self.assertEqual(a.replay(y, x)[0, 512+256+4], 1)


class Transport(unittest.TestCase):
    def test_missing_result_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "private"
            work.mkdir()
            for k in pack.TEXT:
                (work/k).write_text("not run")
            def meta(kind):
                (work/"manifest.json").write_text(json.dumps(dict(
                    line="night30", kind=kind, exposed=True, deployment=False, privacy_reviewed=True,
                    zero_shot=True, family=pack.MAIN)))
            meta("cpu")
            (work/"locks.json").write_text(json.dumps({k: "a"*64 for k in
                "plan_zip host inputs s0 s1 s2 s3 witness cpu_zip".split()}))
            import csv
            for table, extra in pack.TABLE.items():
                with (work/(table+".csv")).open("w", newline="") as f:
                    w = csv.DictWriter(f, pack.BASE + extra.split(), extrasaction="ignore")
                    w.writeheader()
                    primary = table in ("paired", "ranking")
                    proto = "LABEL_DIAGNOSTIC" if table == "overlap" else "META"
                    for job in sorted(pack.JOBS) if table == "jobs" else ["R30"]:
                        for name in pack.MAIN if primary else ["none"]:
                            w.writerow(dict(job=job, panel="All870", arm=name, cell="all", version="30.1",
                                            scope="primary" if primary else "other", expected=870, units=0,
                                            missing=870, status="NOT_RUN", reason="fixture", base="WIDE_RX",
                                            protocol="NATIVE" if primary else proto, p=1, holm3=1))
            for kind in ("cpu", "gpu"):
                meta(kind)
                path = pack.build(work, Path(tmp), kind)
                pack.verify(path)
                path.with_suffix(".zip.sha256").write_text("wrong")
                with self.assertRaises(ValueError):
                    pack.verify(path)
            (work/"extra").touch()
            with self.assertRaises(ValueError):
                pack.build(work, Path(tmp))


if __name__ == "__main__":
    unittest.main()

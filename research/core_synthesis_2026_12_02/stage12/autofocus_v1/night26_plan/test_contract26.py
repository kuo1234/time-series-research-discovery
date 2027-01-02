"""Hand-authored software contracts. No encoder, data reader or native scorer."""
import unittest
import numpy as np

from visual26 import budget, select, route, surround, promote, rankings, summit_controls
from regions26 import pool, schedule, exchange
from zoom26 import anchors, views, nominate
from eval26 import classify, edit, factorial, capacity, event_bins, shapley, holm3
from long26 import bands, remote_control


class Contracts(unittest.TestCase):
    def test_quota_and_ties(self):
        x = np.ones(199)
        self.assertEqual([budget(len(x), c) for c in ("half","floor","ceil","double")], [1,1,2,4])
        self.assertEqual(select(x, "late_ceil").tolist(), [198,197])
        self.assertFalse(select(np.ones(99)).size)

    def test_support(self):
        x = np.array([1.,2.])
        wide = np.array([[.4,np.nan], [np.nan,.8]])
        self.assertFalse(route(x, -x, wide)[1])
        wide[0,1] = .5
        a, ok = route(x, -x, wide)
        self.assertTrue(ok)
        np.testing.assert_equal(a, x)
        with self.assertRaises(ValueError):
            route(x, x, np.full((2,2), np.inf))

    def test_bid(self):
        x = np.r_[20.,20.,19.,18.,10.,8.,1.]
        y = promote(x, [0,0,0,0,0,0,1])
        np.testing.assert_equal(y[:2], x[:2])
        np.testing.assert_equal(np.sort(y), np.sort(x))
        self.assertGreater(y[-1], x[-1])
        np.testing.assert_equal(promote(x, np.zeros(len(x))), x)

    def test_surround_and_lock(self):
        x = np.arange(512.) % 59
        q = np.full((2,512), .1)
        q[:,128:384] = .9
        a = surround(q, len(x))
        self.assertGreater(a[128], 0)
        self.assertEqual(a[127], 0)
        rows = dict(rankings(x, q, -x, x[::-1], -x))
        self.assertEqual(len(rows), 8)
        for code in ("floor", "late_floor", "ceil", "late_ceil"):
            self.assertEqual(set(select(rows["J_KEEP"],code)), set(select(x,code)))
        q[:] = np.nan
        for v in summit_controls(x, -x, -x, q).values():
            np.testing.assert_equal(v, x)

    def test_regions(self):
        x = np.array([9,9,3,4,7,0,2,2])
        m = x > 0
        ids, cost = schedule(m,x,4)
        self.assertEqual(ids.tolist(), [0,6,4,1])
        self.assertEqual(cost, (2,1,1))
        self.assertEqual(len(schedule(m,x,4,"one_only")[0]), 2)
        self.assertEqual(schedule(m,x,0)[0].size, 0)
        self.assertEqual(schedule(m,x,2,"point")[0].tolist(), [0,1])
        self.assertEqual(pool([np.ones(100)]*4).sum(), 1)

    def test_exchange(self):
        m = np.array([1,1,1,0,0,1],bool)
        fixed = np.array([0,1,0,1,0,0],bool)
        new, log = exchange(m,[5,4,3,2,1,6],fixed,[3,4,4])
        self.assertEqual(log, [(2,4)])
        self.assertEqual(int(new.sum()), 4)
        self.assertTrue(new[0] and new[5])

    def test_cf(self):
        y = np.zeros(400,int)
        y[[0,1,2,100,399]] = 1
        x = np.zeros(400)
        x[[0,3,4,100,200]] = [1,9,8,7,6]
        x[2] = 10
        f,o,t = classify(x,y)
        self.assertEqual(f[[399,0,3,100,2]].tolist(), [0,1,2,-1,-1])
        # .01 x 400 gives four positions: 2,3,4,100
        self.assertEqual(int(t.sum()), 4)
        self.assertEqual(o[3], 1)
        for subset in range(16):
            np.testing.assert_equal(np.sort(edit(x,f,o,subset)), np.sort(x))
        v, phi = factorial(x, y, lambda z: [float(z[0]), float(z[2])])
        np.testing.assert_allclose(phi.sum(0), v[15]-v[0], atol=1e-10)
        self.assertEqual(len(list(remote_control(x,y))), 2)
        self.assertEqual(len(bands(x,y)[0]), 3)

    def test_d_and_owner(self):
        y = np.zeros(200,int)
        y[[0,1,20]] = 1
        x = np.zeros(200)
        x[[0,20,70,199]] = [2,1,5,4]
        f,o,_ = classify(x,y)
        self.assertEqual((f[70],o[70]), (3,1))
        self.assertEqual(f[199], 3)
        with self.assertRaises(ValueError):
            classify(x,np.full(200,-1))

    def test_edges(self):
        sizes = [1,2,15,16,60,61,240,241,960,961]
        y = np.concatenate([np.r_[np.ones(k,bool),False] for k in sizes])
        self.assertEqual(event_bins(y)[1].tolist(), [0,1,1,2,2,3,3,4,4,5])
        with self.assertRaises(ValueError):
            shapley(np.ones((15,1)))
        self.assertEqual(holm3(dict(L=.02,S=.01,J=1)), dict(S=.03,L=.04,J=1.))

    def test_six_way_and_mask(self):
        from eval26 import by_length
        from long26 import competitor_count
        x = np.arange(10.)
        y = np.array([0,0,1,0,1,1,1,0,0,0])
        old = np.array([0,1,1,0,0,0,0,0,1,0],bool)
        f, _, _ = classify(x, y, mask=old)
        self.assertEqual(f[[1,4,8]].tolist(), [2,0,3])
        v, phi = by_length(x, y, lambda z: [z[2], z[6]])
        self.assertEqual(phi.shape, (6,2))
        np.testing.assert_allclose(phi.sum(0), v[-1]-v[0], atol=1e-10)
        np.testing.assert_allclose(competitor_count(5, 2, 2), [.8,.3])
        self.assertEqual(competitor_count(0,0,0), (0.,1.))

    def test_long_rank_and_edges(self):
        x = np.ones(200)
        y = np.zeros(200, int)
        y[:61] = 1
        early, counts = bands(x, y)
        late, other = bands(x, y, "late_floor")
        self.assertEqual(early[0]["best_rank"], 1)
        self.assertEqual(late[0]["best_rank"], 140)
        self.assertEqual(early[0]["left_hits"], 2)
        self.assertEqual(early[0]["interior_points"], 0)
        self.assertEqual((counts["empty_runs"], other["empty_runs"]), (0, 1))
        self.assertEqual(counts["far_normals"], 79)

    def test_capacity(self):
        y = np.array([1,0,1,0,1,0])
        old = np.array([1,1,0,0,0,0],bool)
        out = capacity(y,old,old)
        self.assertEqual([out[k] for k in ("missed","quota_gap","supply_gap","max_new")], [2,1,1,0])
        self.assertEqual(capacity(y, old, np.ones_like(old))["max_new"], 1)

    def test_zoom(self):
        x = np.arange(201.)
        m = np.zeros(len(x), bool)
        self.assertLessEqual(len(anchors(x,x,x,x,m,m)), 2)
        z = np.ones((15,15,3))
        for w in (15,30,60):
            self.assertEqual(len(views(len(x),100,w)), 2)
            p = nominate(100,x,m,w,[z,z],z)
            self.assertEqual(p["options"],9)
            self.assertEqual(p["image"],104)


if __name__ == "__main__":
    unittest.main()

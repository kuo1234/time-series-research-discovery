"""Run on the originating host before locking S0. No external inputs."""
import itertools
import unittest
import numpy as np
import path24 as p
import rank24 as r
import state24 as s
import inverse24 as inv
import envelope24 as audit


class TestBlind(unittest.TestCase):
    def test_domains(self):
        for n in (15, 30, 45, 60, 135):
            for q in range(n-14):
                full = [i for i in range(n-14) if p.disjoint(i, q)]
                self.assertEqual(p.pool(n, q, cap=500).tolist(), full)
        with self.assertRaises(ValueError):
            p.pool(32, 0)

    def test_dp(self):
        a = np.arange(5)
        for order in (a, a[::-1], np.array([0, 2, 2, 3, 4])):
            cost = (a[:, None]-order[None, :])**2
            e, free, path = p.trace_cost(cost)
            brute = []
            for middle in itertools.product(range(5), repeat=3):
                route = np.r_[0, middle, 4]
                if np.isin(np.diff(route), [0, 1, 2]).all() and max(abs(route-a)) <= 2:
                    brute.append(cost[a, route].sum())
            self.assertEqual(sum(e+free), min(brute))
            self.assertTrue(np.all(e >= 0))
            self.assertEqual(path[-1], 4)
        self.assertGreater(p.trace_cost((a[:, None]-a[::-1])**2)[0].sum(), 0)

    def test_state(self):
        v = np.repeat(np.eye(2)[[0, 1, 0]], 4, axis=0)
        cuts, _ = s.partition(v, np.arange(13), penalty=.1)
        np.testing.assert_array_equal(cuts, [0, 4, 8, 12])
        a = np.eye(2)[np.tile([0, 1, 0, 1, 0], 3)]
        b = np.eye(2)[np.tile([0, 0, 0, 1, 1], 3)]
        np.testing.assert_equal(s.embed(a, "single"), s.embed(b, "single"))
        self.assertFalse(np.array_equal(s.embed(a), s.embed(b)))
        self.assertFalse(s.state_grid(np.ones((30, 4)))[1].any())

    def test_locked(self):
        rng = np.random.default_rng(2412)
        for n in (1, 15, 100, 200, 211, 971):
            for b in [np.ones(n), rng.random(n), rng.integers(0, 20, n).astype(float)]:
                q = rng.random(n)
                q[::7] = np.nan
                for mode in ("HEAD", "TAIL", "SET", "OPEN"):
                    y, g = r.rerank(b, q, mode)
                    np.testing.assert_equal(np.sort(y), np.sort(b))
                    np.testing.assert_equal(y[g < 0], b[g < 0])
                    if mode != "OPEN":
                        for sign in (1, -1):
                            def top(x, k):
                                return set(sorted(range(n), key=lambda i: (-x[i], sign*i))[:k])
                            for k in r.budgets(n):
                                self.assertEqual(top(b, k), top(y, k))
        b = np.arange(400., 0., -1.)
        q = np.zeros(400)
        q[3] = 1.
        y, _ = r.rerank(b, q)
        self.assertGreater(y[3], b[3])
        with self.assertRaises(ValueError):
            r.rerank(b, q+2)

    def test_open_is_distinguishable(self):
        b = np.arange(200., 0., -1.)
        q = np.zeros(200)
        q[120] = 1.
        y, g = r.rerank(b, q, "OPEN")
        self.assertEqual(y[120], b[0])
        with self.assertRaises(ValueError):
            r.check_locks(b, y, g, "SET")

    def test_grids(self):
        n = 1470
        rng = np.random.default_rng(2400)
        j = rng.random(n)
        bank = {}
        for w in (60, 240):
            t = np.unique(np.r_[np.arange(0, n-w+1, w//2), n-w])
            bank[w] = (t, rng.random((len(t), 15, 30)))
            for phase in (0, 1):
                st, z = r.regular(n, w, phase, *bank[w])
                self.assertTrue(np.all(st+w <= n))
                if phase:
                    self.assertNotIn(n-w, st)
        a, _, _ = r.predict(j, bank)
        self.assertEqual(tuple(a), r.PRIMARY)
        from controls24 import family
        all_curves, _ = family(j, bank)
        self.assertEqual(len(all_curves), 37)
        for key in r.PRIMARY:
            np.testing.assert_array_equal(a[key], all_curves[key])
        # Dropping the extra tail is invalid even if a regular grid never uses it.
        t, x = bank[240]
        with self.assertRaises(ValueError):
            r.regular(n, 240, 0, t[:-1], x[:-1])
        for curve in a.values():
            self.assertTrue(np.isfinite(curve).all())
        with self.assertRaises(ValueError):
            r.predict(j, {60: bank[60]})

    def test_calibration_and_inverse(self):
        x = np.zeros(40)
        self.assertFalse(r.calibrate(x, np.ones(40, int)).any())
        a = inv.cover([[1, 2], [2, 3], [3]], 1, 3)
        np.testing.assert_allclose(a.sum(1), 1)
        z, b = inv.inverse(a, np.zeros(3))
        self.assertEqual(sum(z+b), 0)
        with self.assertRaises(ValueError):
            inv.cover([[0]], 1, 3)


class TestZoom(unittest.TestCase):
    def test_mask(self):
        from zoom24 import masked
        x = np.zeros((2, 240, 240), dtype=float)
        y = masked(x, 9)
        self.assertEqual(y.sum(), 9*16*240)
        self.assertEqual(x.sum(), 0)
        np.testing.assert_equal(masked(y, 9), y)

    def test_holdout(self):
        from zoom24 import plan, observations
        x = {key: np.ones((15, 30)) for key in plan()}
        a, y, held, _ = observations(x, hold=3)
        for key in x:
            if key[:2] == (60, 3):
                x[key] *= 3
        u, v, _, _ = observations(x, hold=3)
        np.testing.assert_equal(a, u)
        np.testing.assert_equal(y, v)
        self.assertEqual(held.shape, (15, 120))


    def test_no_evidence(self):
        from zoom24 import plan, proposals
        class Mock:
            starts = (0,)
            length = 305
        blank = {key: np.zeros((15, 30)) for key in plan()}
        for mode in ("inverse", "direct", "direct_gated"):
            self.assertEqual(proposals(None, Mock(), 0, blank, mode), [])


class TestEvaluation(unittest.TestCase):
    def test_relaxation(self):
        # One event, zero extension. Brute AP for each allowed permutation.
        y = np.array([0, 1, 1, 0, 0, 0])
        v = np.array([6., 2., 3., 2., 1., 4.])
        g = np.array([-1, 0, 0, 0, 0, -1])
        bound = audit.upper_window(v, g, y, y, [(1, 2)], thresholds=len(y))
        for perm in itertools.permutations(v[g == 0]):
            z = v.copy()
            z[g == 0] = perm
            masks = z[None, :] >= np.sort(z)[::-1, None]
            tp = masks @ y
            score = np.dot(np.diff(tp / y.sum(), prepend=0), tp/masks.sum(1))
            self.assertLessEqual(score, bound+1e-12)

    def test_correction(self):
        z = audit.holm3(dict(PATH_SET=.02, STATE_SET=.01))
        self.assertAlmostEqual(z["STATE_SET"], .03)
        self.assertAlmostEqual(z["PATH_SET"], .04)
        self.assertEqual(z["JOINT_SET"], 1.)
        self.assertIsNone(audit.paired([1], [0.])["p"])


if __name__ == "__main__":
    unittest.main()

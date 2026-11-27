"""Pure evaluator unit tests for the R3 AP defect (stdlib unittest; no model, no data).
Run:  python test_ap_evaluator.py"""
import os, sys, unittest
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r3_erratum_1_ap import (ap_old_replay, ap_sklearn, ap_tiegroup, ap_scores_tiegroup, tie_stats, er_half)


def mk(pos, neg):
    """Build (vec, span, negmask) with positives at [0:len(pos)] and negatives after."""
    vec = np.array(list(pos) + list(neg), float)
    span = (0, len(pos))
    m = np.zeros(len(vec), bool)
    m[len(pos):] = True
    return vec, span, m


class TestAP(unittest.TestCase):
    def test_all_tied_is_prevalence(self):
        vec, span, m = mk([1.0] * 4, [1.0] * 96)
        self.assertAlmostEqual(ap_sklearn(vec, span, m), 0.04, places=12)
        self.assertAlmostEqual(ap_tiegroup(vec, span, m), 0.04, places=12)
        self.assertEqual(ap_old_replay(vec, span, m), 1.0)           # documented defect of the sealed evaluator

    def test_mixed_tie_hand_value(self):
        # pos {3,2}, neg {2,1}: thresholds 3 -> P=1,R=.5 ; 2 -> tp=2,fp=1,P=2/3,R=1 ; AP = .5*1 + .5*2/3 = 5/6
        vec, span, m = mk([3, 2], [2, 1])
        for f in (ap_sklearn, ap_tiegroup):
            self.assertAlmostEqual(f(vec, span, m), 5 / 6, places=12)
        self.assertEqual(ap_old_replay(vec, span, m), 1.0)           # old: positive ranked first in the tie

    def test_mixed_tie_all_pos_inside_one_group(self):
        # pos {1,1}, neg {1,1,0}: single threshold group with tp=2, fp=2 -> AP = 0.5
        vec, span, m = mk([1, 1], [1, 1, 0])
        for f in (ap_sklearn, ap_tiegroup):
            self.assertAlmostEqual(f(vec, span, m), 0.5, places=12)
        self.assertEqual(ap_old_replay(vec, span, m), 1.0)

    def test_no_ties_old_equals_new(self):
        r = np.random.default_rng(1)
        for _ in range(50):
            vec = r.normal(size=60)
            span = (10, 14)
            m = np.ones(60, bool); m[5:20] = False
            a, b, c = ap_old_replay(vec, span, m), ap_sklearn(vec, span, m), ap_tiegroup(vec, span, m)
            self.assertAlmostEqual(a, b, places=12)
            self.assertAlmostEqual(c, b, places=12)
            self.assertEqual(tie_stats(vec, span, m)["cross_groups"], 0)

    def test_perfect_and_worst_no_ties(self):
        vec, span, m = mk([10, 9], [1, 2, 3])
        self.assertAlmostEqual(ap_sklearn(vec, span, m), 1.0)
        vec, span, m = mk([0, -1], [1, 2, 3])
        self.assertAlmostEqual(ap_sklearn(vec, span, m), (1 / 4 + 2 / 5) / 2)
        self.assertAlmostEqual(ap_tiegroup(vec, span, m), (1 / 4 + 2 / 5) / 2)

    def test_random_heavy_ties_vs_sklearn(self):
        r = np.random.default_rng(2)
        worst_gap = 0.0
        for _ in range(400):
            n, k = int(r.integers(20, 200)), int(r.integers(1, 6))
            vec = r.integers(0, int(r.integers(2, 8)), size=n).astype(float)     # few distinct values -> many ties
            span = (3, 3 + k)
            m = np.ones(n, bool); m[0:3 + k] = False
            a = ap_sklearn(vec, span, m); b = ap_tiegroup(vec, span, m)
            self.assertAlmostEqual(a, b, places=12)
            worst_gap = max(worst_gap, ap_old_replay(vec, span, m) - a)
        self.assertGreater(worst_gap, 0.0)                                      # old replay inflates under ties

    def test_old_bias_is_not_one_directional(self):
        # old replay puts positives first INSIDE a tie group, but sklearn credits every positive of the group with the
        # group-end precision.  When many negatives rank above a pure-positive tie group, old < new; when negatives
        # share the group, old > new.  So the defect has no fixed sign.
        vec, span, m = mk([5, 5, 5, 5], [9] * 100 + [1] * 10)
        self.assertLess(ap_old_replay(vec, span, m), ap_sklearn(vec, span, m))
        vec, span, m = mk([3, 2], [2, 1])
        self.assertGreater(ap_old_replay(vec, span, m), ap_sklearn(vec, span, m))

    def test_tie_stats(self):
        vec, span, m = mk([3, 2], [2, 1])
        s = tie_stats(vec, span, m)
        self.assertEqual((s["cross_groups"], s["pos_in_cross"], s["neg_in_cross"], s["all_tied"]), (1, 1, 1, False))
        vec, span, m = mk([1] * 4, [1] * 6)
        self.assertTrue(tie_stats(vec, span, m)["all_tied"])


class TestER(unittest.TestCase):
    def test_all_tied_is_half(self):
        vec, span, m = mk([1.0] * 4, [1.0] * 30)
        self.assertAlmostEqual(er_half(vec, (8, 12), np.r_[np.zeros(10, bool), np.ones(24, bool)]), 0.5)

    def test_iid_null_is_k_over_k_plus_1(self):
        # E[ER] for the max of k iid continuous scores ranked against many iid negatives = k/(k+1)
        r = np.random.default_rng(4)
        for k, span in ((20, (100, 104)), (32, (100, 116))):
            vals = []
            for _ in range(4000):
                vec = r.normal(size=1440)
                neg = np.ones(1440, bool); neg[span[0] - 16:span[1] + 16] = False
                vals.append(er_half(vec, span, neg))
            self.assertEqual(span[1] - span[0] + 16, k)
            self.assertAlmostEqual(float(np.mean(vals)), k / (k + 1), delta=0.004)

    def test_no_tie_exact(self):
        vec = np.arange(10.0)
        neg = np.ones(10, bool); neg[7:] = False
        self.assertAlmostEqual(er_half(vec, (8, 9), neg), 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

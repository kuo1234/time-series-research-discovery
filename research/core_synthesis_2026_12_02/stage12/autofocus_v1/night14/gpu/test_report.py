"""Check the private-to-public mapping on fabricated evidence."""
import unittest
import report


class Checks(unittest.TestCase):
    def test_effect_accounting(self):
        real = [[[2., 1., 0., 1.]]*3 for _ in range(6)]
        sham = [[[0., 0., 0., 0.]]*3 for _ in range(6)]
        real[0] = [[1., 1., 1., 1.]]*3
        real[1] = [[2., 1., 0., -1.]]*3
        sham[2] = [[1., 1., 0., 1.]]*3
        passed = [False]*3+[True]*3
        arm = dict(real=real, sham=sham, votes=passed, passed=[[x]*3 for x in passed],
                   net=[[x]*3 for x in (0., 1., 0., 1., 1., 1.)], central=[1.]*6,
                   pass4=False, pass_veto=False, near_copies=0)
        for w in (60, 240):
            counts = report.audit([arm], w)
            for key in ("background_block", "sham_block", "direction_block"):
                self.assertEqual(counts[key], 1)
            self.assertEqual(counts["votes"], 3)
        arm["pass4"] = True
        with self.assertRaises(AssertionError):
            report.audit([arm], 60)

    def test_refusal(self):
        pair = [dict(case="missing", panel="short_grid", width=60, arms={}, sign=s,
                     column=0, status="NO_SIX") for s in (-1, 1)]
        r = report.summary(pair, "early", "pass4")
        self.assertEqual(r["no_six"], 2)
        self.assertEqual(r["status"], "NO_SIX")
        self.assertEqual(r["rejected"], 0)

    def test_two_copies_veto_four_votes(self):
        margins = [0., 0., 1., 1., 1., 1.]
        votes = [bool(x) for x in margins]
        arm = dict(real=[[[x, x, 0., x]]*3 for x in margins], sham=[[[0.]*4]*3]*6,
                   net=[[x]*3 for x in margins], passed=[[x]*3 for x in votes],
                   votes=votes, central=margins, flank=[0.]*6, pass4=True, pass_veto=False, near_copies=2)
        pair = [dict(case="single", panel="smoke", width=60, arms={"recall": arm, "early": arm},
                     sign=s, column=0, status="OK") for s in (-1, 1)]
        before, after = (report.summary(pair, "recall", policy) for policy in report.POLICIES)
        self.assertEqual(before["accepted"], 2)
        self.assertEqual(after["accepted"], 0)
        self.assertEqual(after["veto_drop"], after["lost"])
        self.assertEqual(after["false_reject"], 2)
        self.assertEqual(after["exact_copies"], 4)


if __name__ == "__main__":
    unittest.main()

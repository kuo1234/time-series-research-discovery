import unittest
import numpy as np
from compare import controls, score, verdict


class Comparison(unittest.TestCase):
    def setUp(self):
        self.centers = [6, 67, 128, 191]
        self.events = [(7, 8), (65, 68), (69, 72), (125, 206)]
        self.answers = {6: 7, 67: None, 128: 127, 191: 190}
        self.scores = np.zeros(240)

    def compare(self, boxes=(), events=None):
        arms = controls(self.centers, self.scores, self.answers,
                        np.random.Generator(np.random.PCG64(4218427)))
        return score(arms, boxes, self.events if events is None else events)

    def test_contrasts(self):
        r = self.compare()
        self.assertEqual((r["windows"]["short_touch"], r["windows"]["short_ceiling"]), (3, 2))
        self.assertEqual(r["windows"]["long_ceiling"], 1)
        self.assertEqual(r["center"]["duplicate"], 1)
        self.assertEqual(r["vlm"]["single_gain"], 1)
        self.assertEqual(r["vlm"]["two60_lost"], 1)
        self.assertEqual(r["fallback"]["short"], 2)
        self.assertEqual(r["accepted_center"]["short"], 0)
        self.assertEqual(r["quota_center"]["short"], 1)
        self.assertEqual(r["vlm"]["points"], r["quota_center"]["points"])
        self.assertEqual(r["windows"]["full_miss"], 1)
        self.assertEqual(r["vlm"]["full_rescue"], 1)
        # Equal total short hits, one fewer normal point vs quota. The lost
        # 2–60 event stays visible even when the development gate passes.
        self.assertEqual(verdict(r), "EXPLORE")

    def test_event_already_touched_at_distant_end(self):
        r = self.compare([(200, 203)])
        self.assertEqual(r["windows"]["long_ceiling"], 0)
        self.assertEqual(r["vlm"]["already"], 2)
        self.assertEqual(r["vlm"]["normal"], 0)
        self.assertEqual(r["vlm"]["long"], 0)
        self.assertEqual(r["windows"]["full_miss"], 0)

    def test_normal_and_no_answers(self):
        self.answers = dict.fromkeys(self.centers)
        r = self.compare(events=[])
        self.assertEqual(r["windows"]["empty"], 4)
        self.assertEqual(r["windows"]["normal_exposed"], 20)
        self.assertEqual(r["fallback"]["normal_file_points"], 4)
        self.assertEqual(r["vlm"]["points"], 0)
        self.assertEqual(r["accepted_random"]["points"], 0)
        self.assertEqual(verdict(r), "INSUFFICIENT")
        self.assertEqual(verdict(self.compare()), "STOP")

    def test_random_draws_paired_and_legal(self):
        a = controls(self.centers, self.scores, self.answers, np.random.default_rng(4218427))
        self.assertEqual(a["maximum"], [[4, 65, 126, 189]])
        self.assertEqual(len(a["random"]), 100)
        for x, y in zip(a["random"], a["accepted_random"]):
            self.assertEqual(y, [x[0], x[2], x[3]])
            self.assertTrue(all(abs(p-c) <= 2 for p, c in zip(x, self.centers)))
        self.answers[6] = 9
        with self.assertRaises(ValueError):
            controls(self.centers, self.scores, self.answers, np.random.default_rng())

    def test_file_with_no_windows(self):
        self.centers = []
        r = self.compare()
        self.assertEqual(r["windows"]["short_ceiling"], 0)
        self.assertEqual(verdict(r), "INSUFFICIENT")

    def test_only_expand_if_quota_comparison_also_wins(self):
        r = self.compare(events=[(7, 8)])
        self.assertEqual(verdict(r), "EXPLORE")
        r["vlm"]["long_lost"] = 1
        self.assertEqual(verdict(r), "STOP")
        self.answers = {6: 6, 67: 67, 128: 128, 191: None}
        tie = self.compare(events=[(6, 7)])
        self.assertLess(tie["vlm"]["normal"], tie["center"]["normal"])
        self.assertEqual(tie["vlm"], tie["quota_center"])
        self.assertEqual(verdict(tie), "STOP")

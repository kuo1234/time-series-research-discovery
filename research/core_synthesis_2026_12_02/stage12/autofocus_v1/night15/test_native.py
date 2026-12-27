import unittest
import numpy as np
import native15 as n


class Native(unittest.TestCase):
    def test_queue(self):
        rows = {k:dict(n=i, clean=i == 2) for i,k in enumerate("abc")}
        jobs = list(n.queue(rows))
        self.assertEqual(jobs[0], ("b", "R15"))
        self.assertEqual(len(set(jobs)), 26)
        self.assertEqual({k for k,_ in jobs}, {"a", "b"})

    def test_check(self):
        v = {"VUS-PR": .59, "check": 0., "AP": .5, "AUC-PR": .5, "Standard-F1": .6}
        n.validate(v)
        for k, a in [("AUC-PR", .4), ("AP", np.nan), ("check", 2e-9), ("VUS-PR", 1.1)]:
            with self.assertRaises(ValueError):
                n.validate(dict(v, **{k:a}))

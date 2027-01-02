"""Host smoke tests. Does not require project datasets."""
import unittest
import numpy as np

from bridge18 import build, seal, apply, MAPS
from open18 import cells
from rank18 import exchange, predict, pairs
from outside18 import propose


class Plan(unittest.TestCase):
    def test_pairs(self):
        x = np.array([.30, .32, .995, .33])
        cue = np.array([1., 0., 0., 0.])
        band = np.array([0., 0., 0., .9])
        self.assertEqual(pairs(x, x, cue, band), [(0, 1)])
        self.assertEqual(sorted(exchange(x, [(0, 1)])), sorted(x))
        with self.assertRaises(ValueError):
            exchange(x, [(0, 1), (1, 3)])

    def test_null(self):
        a = np.ones(300)
        curves, _ = predict(dict.fromkeys(("fine","local","c","c2","deep"), a), a)
        for v in curves.values():
            np.testing.assert_array_equal(v, a)

    def test_slots(self):
        x = np.zeros(854)
        out = propose(list(range(0,610,61)), [610], x, x, x)
        for row in out.values():
            self.assertEqual(row["starts"], [0,61,122,183,244])
            self.assertEqual(len(row["marks"]), 25)
            self.assertTrue(np.all(np.diff(sorted(row["marks"])) >= 3))

    def test_handoff(self):
        maps = {k: np.eye(12)[8 if i < 3 else 4] for i,k in enumerate(MAPS)}
        case = build(maps, [(0,12)], [0], [0])
        self.assertEqual(apply(case, "stay", seal(case)), [0,8])
        self.assertEqual(apply(case, "other", seal(case)), [0,4])
        counts = cells(12, [(0,1),(4,5),(10,12)], [0],[8],[4],[0])
        self.assertEqual(counts["short2","0","0","0","0"], 1)
        self.assertEqual(sum(counts.values()), 3)


if __name__ == "__main__":
    unittest.main()

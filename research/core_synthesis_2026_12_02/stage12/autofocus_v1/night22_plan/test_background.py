import unittest
import numpy as np
from background22 import axes, references, column_map, revise, paint, peak_report, signed30


class BackgroundContract(unittest.TestCase):
    def test_tail(self):
        t, a, b = axes(1000, 240)
        self.assertEqual(a[-1], 760)
        self.assertFalse(set(a) & set(b))
        self.assertEqual(set(a) | set(b), set(t))
        for i, group in enumerate(references(a, 240, 64)):
            self.assertTrue((abs(a[group]-a[i]) >= 240).all())
        v, c = column_map(np.zeros((len(a), 15, 30)), a, 240)
        self.assertTrue((v == .5).all() and (c < 8).all())
        _, count = paint(1000, a, 240, v, np.ones(len(a), int))
        self.assertTrue((count == 1).all())

    def test_veto_and_ties(self):
        j = np.array([1., .5, .2, 0.])
        wide = np.array([0., .7, 0., 0.]), np.array([8, 8, 7, 8])
        fine = np.array([0., 0., 0., .95]), np.full(4, 8)
        x, s = revise(j, {60:fine, 240:wide, 960:wide})
        np.testing.assert_array_equal(x, [.9, .5, .2, 0.])
        np.testing.assert_array_equal(s, [1, 0, 0, 0])
        m = peak_report([1,1,0], [0,1,1])
        self.assertEqual((m["first"], m["nearest"]), (False, 0))

    def test_token_axis(self):
        x = np.zeros((1, 15, 15, 896), np.float32)
        x[..., 0] = 1
        self.assertFalse(signed30(x, x).any())
        with self.assertRaises(ValueError):
            signed30(-x, x*0)


if __name__ == "__main__":
    unittest.main()

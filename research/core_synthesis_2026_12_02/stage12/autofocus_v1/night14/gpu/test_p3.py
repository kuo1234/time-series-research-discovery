"""Data-free checks. No model or renderer needed."""
import unittest
import numpy as np
import p3


class Tests(unittest.TestCase):
    def test_gate(self):
        self.assertTrue(p3.gate("single", 20, 18, 18))
        self.assertFalse(p3.gate("single", 20, 18, 17))
        self.assertFalse(p3.gate("seam", 20, 18, 2))
        self.assertFalse(p3.gate("background", 20, 17, 0))
        self.assertTrue(p3.gate("regular83", 20, 20, 2))
        self.assertFalse(p3.gate("self", 20, 20, 1))
        self.assertFalse(p3.gate("redraw", 20, 0, 0))

    def test_panel(self):
        rows = list(p3.seeded(14001, 1))
        self.assertEqual(len(rows), 12)
        cases = {k: z for k, z, _, _ in rows}
        for (k, z, p, w), again in zip(rows, p3.seeded(14001, 1), strict=True):
            np.testing.assert_array_equal(z, again[1])
            self.assertTrue(np.logical_and(z >= 0, z <= 1).all())
            self.assertEqual(w, 240 if k in ("mixed_long", "step") else 60)
        s = slice(p//60*60, p//60*60+60)
        for k in ("regular", "late_regular", "changed_regular", "regular83"):
            np.testing.assert_allclose(cases[k][s], cases["single"][s], atol=1e-14)
        self.assertFalse(np.array_equal(cases["regular"], cases["late_regular"]))
        self.assertEqual(np.count_nonzero(cases["single"]-cases["flat_control"]), 1)
        self.assertEqual(np.count_nonzero(cases["double"]-cases["flat_control"]), 2)

    def test_geometry(self):
        for width in (60, 240):
            st = np.arange(0, 2881-width, 60)
            for pt in (0, 2879):
                i, col = p3.select(st, pt, width)
                self.assertEqual(col, 14 if pt else 0)
                self.assertTrue(st[i] <= pt < st[i]+width)
            grid = np.zeros((6, 240, 240), np.float32)
            self.assertIsNone(p3.gpu.references(grid, st[:6], 1, 3, width, []))


if __name__ == "__main__":
    unittest.main()

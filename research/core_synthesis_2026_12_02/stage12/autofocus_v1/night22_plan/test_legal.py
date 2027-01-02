import unittest
from legal import Edit, File, choose, nominate, peak95, reasons, slate, supported

START = (0, 61, 122, 183, 244)
O = tuple(a+j for a in START for j in (4, 14, 24, 34, 44))
F = File(305, START, O, (14,))


class Contract(unittest.TestCase):
    def test_domain(self):
        for wrong in (O[:-1], (True,)+O[1:], (4, 4)+O[2:]):
            with self.assertRaises(ValueError):
                File(305, START, wrong)
        self.assertEqual(slate(F, []), O)
        self.assertIn("fixed", reasons(F, Edit(0, 8, 14)))
        self.assertIsNone(slate(F, [Edit(0, 5, 4)]))
        self.assertIsNotNone(slate(F, [Edit(0, 5, 4)], far=False))
        self.assertFalse(supported(F, 110, (70, 132)))
        self.assertTrue(supported(F, 110, (70, 131)))

    def test_joint(self):
        x, y = Edit(0, 60, 44), Edit(61, 61, 65)
        self.assertTrue(slate(F, [x]) and slate(F, [y]))
        self.assertIsNone(slate(F, [x, y]))
        self.assertIsNone(slate(F, [Edit(0, 8, 4, 24), Edit(0, 28, 24)], limit=2))
        q = {a: [] for a in START}
        q[0], q[61] = [x], [y]
        self.assertEqual(choose(F, q), slate(F, [x]))
        self.assertIsNone(slate(F, [x, x], limit=2))

    def test_order(self):
        v = [0.0]*61
        for i, p in enumerate((4, 14, 24, 38, 50)):
            v[p] = 10-i
        self.assertEqual(sum(peak95(v, j) for j in range(61)), 3)
        self.assertFalse(nominate(F, 0, v, mode="L1"))
        self.assertEqual([row[0].p for row in nominate(F, 0, v)], [38, 50])
        self.assertFalse(nominate(F, 0, [1.0]*61))
        with self.assertRaises(ValueError):
            nominate(F, 0, [float("nan")]*61)


if __name__ == "__main__":
    unittest.main()

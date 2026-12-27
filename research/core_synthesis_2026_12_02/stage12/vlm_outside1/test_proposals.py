import unittest
import numpy as np
from proposals import nominate


class Proposals(unittest.TestCase):
    def test_plateau_left_cell_and_rank_ties(self):
        d, fine, layer = np.zeros((3, 300))
        d[9:12] = 7
        d[[40, 70, 130, 190, 250]] = [7, 5, 4, 3, 2]
        fine[[40, 70, 130, 190, 250]] = [2, 3, 4, 5, 9]
        layer[[40, 70, 130, 190, 250]] = [2, 3, 4, 9, 5]
        arms, union = nominate(d, fine, layer, [])
        self.assertEqual(arms["RAW"], [9, 70, 130, 190])
        self.assertEqual(arms["AGREE"], [190, 250, 130, 70])
        self.assertEqual(union, [9, 70, 130, 190, 250])

    def test_filter_before_selecting_cell_winners(self):
        d, fine, layer = np.zeros((3, 252))
        d[[1, 20, 30, 58, 61, 62, 121, 122, 250]] = [9, 8, 4, 9, 7, 7, 8, 8, 10]
        fine[117] = 3
        layer[242] = 6
        arms, union = nominate(d, fine, layer, [[22, 25]])
        self.assertEqual(union, [30, 117, 242])
        self.assertEqual(arms["RAW"], union)
        self.assertEqual(arms["AGREE"], union)  # identical lower ranks, earliest first

    def test_flat_or_fully_masked(self):
        d = np.zeros(240)
        self.assertEqual(nominate(d, d, d, [])[1], [])
        d[66] = 1
        self.assertEqual(nominate(d, d, d, [[0, 240]])[1], [])

    def test_bad_inputs(self):
        d = np.zeros(240)
        for bad in (d[:-1], d[:, None], d + np.nan):
            with self.assertRaises(ValueError):
                nominate(d, d, bad, [])
        for boxes in ([[-1, 5]], [[5, 5]], [[80, 241]], [[10, 20], [18, 30]]):
            with self.assertRaises(ValueError):
                nominate(d, d, d, boxes)

"""Synthetic checks only. Run with python -I test_donor.py."""

import importlib.util
from pathlib import Path
import unittest

import numpy as np


spec = importlib.util.spec_from_file_location('donor', Path(__file__).with_name('donor.py'))
donor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(donor)
decide = donor.decide


def sample(pix=1, l4=1, l8=1, l12=1):
    return {k: np.array([0, 0, value, 0, 0], dtype=float)
            for k, value in zip(('PIX', 'L4', 'L8', 'L12'), (pix, l4, l8, l12))}


class DonorTests(unittest.TestCase):
    def check(self, old, new, pix, consensus, ink):
        result = decide(old, new)
        self.assertEqual(result, {'PIX': pix, 'CONSENSUS': consensus, 'INK': ink})
        self.assertTrue(all(type(v) is bool for v in result.values()))

    def test_ties_and_zero(self):
        for row in (sample(), sample(0, 0, 0, 0)):
            self.check(row, row, False, False, False)
        self.check(sample(0), sample(1, 2, 2, 2), True, True, False)
        self.check(sample(), sample(0, 2, 2, 2), False, True, False)

    def test_layer_majority_and_pixel_control(self):
        self.check(sample(), sample(2, 2, 1, 0), True, False, False)
        self.check(sample(), sample(1, 2, 1, 2), False, True, True)
        self.check(sample(), sample(1, 0, 2, 2), False, True, True)

    def test_proportional_ink_and_same_layer_votes(self):
        old = sample(1, .5, .5, .5)
        self.check(old, sample(2, 1, 1, 1), True, True, False)
        self.check(old, sample(2, 1.5, 1.5, 1), True, True, True)
        new = sample(2, 1.5, 1, 1.5)
        new['L12'][0] = 2  # efficient but less prominent; only L4 passes both
        self.check(old, new, True, True, False)

    def test_never_move_to_neighbor_or_discard_sharper_peak(self):
        for center in (.5, 1.5):
            new = {k: np.array([0, 2, center, 0, 0]) for k in sample()}
            self.check(sample(), new, False, False, False)

    def test_clamped_left_and_right_endpoints(self):
        for step in (1, -1):
            old = {k: np.array([1, 1, 1, 0, 0])[::step] for k in sample()}
            self.check(old, sample(1, 2, 2, 2), False, True, True)
            flat = {k: np.full(5, 2) for k in sample()}
            self.check(old, flat, False, False, False)

    def test_independence_order_and_read_only(self):
        old, new = sample(), dict(reversed(list(sample(1, 2, 2, 1).items())))
        for row in (old, new):
            for values in row.values():
                values.flags.writeable = False
        self.check(old, new, False, True, True)
        self.check(new, old, False, False, False)
        self.check(old, new, False, True, True)

    def test_invalid_inputs(self):
        missing = sample()
        del missing['L8']
        bad = [missing, dict(sample(), other=np.zeros(5)), dict(sample(), PIX=np.zeros((5, 1)))]
        for v in (np.nan, np.inf, -np.inf):
            row = sample()
            row['L4'][-1] = v
            bad.append(row)
        for row in bad:
            for args in ((row, sample()), (sample(), row)):
                with self.assertRaises(ValueError):
                    decide(*args)


if __name__ == '__main__':
    unittest.main()

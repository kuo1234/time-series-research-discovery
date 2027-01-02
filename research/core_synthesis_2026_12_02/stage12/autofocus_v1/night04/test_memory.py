"""Synthetic checks: python -I test_memory.py"""

import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np


sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location('memory', Path(__file__).with_name('memory.py'))
memory = importlib.util.module_from_spec(spec)
spec.loader.exec_module(memory)


def columns(n):
    x = np.zeros((n, 15, 896), np.float32)
    x[:, :, 0] = 0.5
    return {key: x.copy() for key in ('L4', 'L8', 'L12')}


def mask(t):
    pos = np.arange(t) % 60
    return (pos >= 2) & (pos <= 57)


class MemoryTest(unittest.TestCase):
    def check(self, st, x, ok):
        result = memory.propose(st, x, ok)
        self.assertEqual(set(result), {'MEM', 'HALF', 'L4'})
        count = min(2, len(set(np.flatnonzero(ok) // 60)))
        for row in result.values():
            self.assertIs(type(row), list)
            self.assertEqual(len(row), count)
            self.assertEqual(len({p // 60 for p in row}), count)
            for p in row:
                self.assertIs(type(p), int)
                self.assertTrue(0 <= p < len(ok) and ok[p])
        return result

    def test_layers_control_and_ties(self):
        st = np.arange(16) * 60
        x = columns(len(st))
        ok = mask(960)
        x['L4'][2, 4, 0] = -0.5
        x['L4'][3, 5, :2] = (0, 0.5)
        for key in ('L8', 'L12'):
            x[key][12, 5, 0] = -0.5
            x[key][13, 6, :2] = (-0.3, 0.4)
        ok[741] = False  # second of the two central points wins
        ok[261:263] = False  # HALF must recheck legality, not shift the output
        for a in (*x.values(), st, ok):
            a.flags.writeable = False
        result = self.check(st, x, ok)
        self.assertEqual(result, {'MEM': [742, 805], 'HALF': [260, 325], 'L4': [137, 201]})

    def test_nonoverlap_and_normalization(self):
        st = np.array([60, 0, 59])
        x = columns(3)
        for a in x.values():
            a[0, 0, 0] = -0.25
            a[0, 1, 0] = 0.125
            a[0, 2, 0] = 0
        for score in memory._rarity(st, x):
            np.testing.assert_array_equal(score[:, :3], [[2, 0, 1], [2, 0, 1], [-1, -1, -1]])

    def test_joint_reference(self):
        x = columns(3)
        x['L8'][1, 0, 0] *= -1
        x['L12'][2, 0, 0] *= -1
        mem, l4 = memory._rarity(np.arange(3) * 60, x)
        self.assertAlmostEqual(float(mem[0, 0]), 2 / 3, places=6)
        self.assertEqual(l4[0, 0], 0)

    def test_sparse_coverage_and_empty_inputs(self):
        ok = np.zeros(311, bool)
        for n in (0, 1, 2):
            for points in ([], [7, 8], [7, 8, 307], [65, 137, 210, 300]):
                ok[:] = False
                ok[points] = True
                self.check(np.arange(n), columns(n), ok)
        self.check(np.array([], int), columns(0), mask(0))

    def test_bank_and_batch_boundaries(self):
        n = 257
        st = np.arange(n) * 60
        x = columns(n)
        for a in x.values():
            a[-1, 1:3, 0] = -0.5  # both in one cell
            a[2, 3, :2] = (0, 0.5)
        result = self.check(st, x, mask(n * 60))
        self.assertEqual(result['MEM'], [int(st[-1]) + 5, 133])
        self.assertEqual(result['L4'], result['MEM'])


if __name__ == '__main__':
    unittest.main()

"""Run with python3 -I test_gate.py; only synthetic visual arrays are used."""

import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location('gate', Path(__file__).with_name('gate.py'))
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


def sample():
    return dict(d=np.zeros(240), fine=np.zeros(240), local=np.zeros(240),
                dual=np.zeros((4, 60)), starts=np.arange(0, 240, 60),
                boxes=np.empty((0, 2), dtype=int))


class GateTest(unittest.TestCase):
    def check(self, x, seeds, centers, support, stroke):
        result = gate.decide(x, seeds, centers)
        self.assertEqual(result, {'SUPPORT': support, 'STROKE': stroke,
                                  'BOTH': [a and b for a, b in zip(support, stroke)]})
        for arm in result.values():
            self.assertIs(type(arm), list)
            self.assertTrue(all(type(b) is bool for b in arm))

    def test_empty_and_flat(self):
        x = sample()
        self.check(x, [], [], [], [])
        for name in ('d', 'fine', 'local', 'dual'):
            x[name].fill(7)
        self.check(x, [2, 237], [0, 239], [False, False], [False, False])

    def test_independent_preserve_order_and_inputs(self):
        x = sample()
        x['d'][144] = x['local'][144] = 1
        x['dual'][0, 20] = 1
        for v in x.values():
            v.flags.writeable = False
        self.check(x, [142, 22], [143, 20], [True, False], [False, True])

    def test_half_open_and_no_relocation(self):
        x = sample()
        x['boxes'] = np.array([[0, 60], [65, 100]])
        x['fine'][60] = x['local'][60] = x['dual'][1, 3] = 1
        self.check(x, [62], [63], [True], [True])
        self.check(x, [62], [62], [True], [False])
        self.check(x, [61], [63], [False], [False])
        self.check(x, [63], [63], [False], [False])

    def test_distinct_points_and_tied_ink(self):
        x = sample()
        x['fine'][20] = x['local'][21] = x['d'][23] = 1
        x['dual'][0, 20:22] = 1
        self.check(x, [20], [20], [False], [False])

    def test_maximum_is_not_enough(self):
        x = sample()
        for name in ('d', 'fine', 'local'):
            x[name][:] = np.linspace(0, 1, 240)
        x['dual'][:, 3::4] = np.linspace(0, 1, 60).reshape(4, 15)
        self.check(x, [237], [239], [False], [False])
        x['dual'][-1, -1] = 10
        self.check(x, [237], [239], [False], [True])

    def test_overlapping_tail_first_cover(self):
        x = sample()
        x['starts'][-1] = 178
        x['dual'][3, 1] = 10
        self.check(x, [177], [179], [False], [False])
        x['dual'][2, 59] = 10
        self.check(x, [177], [179], [False], [True])


if __name__ == '__main__':
    unittest.main()

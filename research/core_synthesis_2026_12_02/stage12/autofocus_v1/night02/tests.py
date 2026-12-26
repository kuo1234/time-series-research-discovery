"""CPU checks for the adjacent surgery.py. Run with python -I tests.py."""

import itertools
import math
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import surgery


MODES = ('QK', 'QQKK', 'VV', 'V')


def tokens(rows):
    return torch.tensor(rows, dtype=torch.float32, device='cpu')[None, None]


def fixture():
    q = tokens([[1, 0], [0, 2], [-1, 1]])
    k = tokens([[0, 1], [1, -1], [2, 0]])
    v = tokens([[1, 0], [0, 1], [-1, 0]])
    return q, k, v


def batch():
    rng = torch.Generator(device='cpu').manual_seed(73)
    return tuple(torch.randn(2, 3, 5, 4, generator=rng, dtype=torch.float32,
                             device='cpu') for _ in range(3))


class ReadTests(unittest.TestCase):
    def checked(self, q, k, v, mode):
        out = surgery.read(q.clone(), k.clone(), v.clone(), mode)
        self.assertIsInstance(out, torch.Tensor)
        self.assertEqual(out.shape, v.shape)
        self.assertEqual(out.dtype, torch.float32)
        self.assertEqual(out.device.type, 'cpu')
        self.assertTrue(torch.isfinite(out).all().item(), mode)
        if mode == 'V':
            self.assertTrue(torch.equal(out, v))
        return out

    def close(self, actual, expected):
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)

    def test_hand_computed_rows(self):
        q, k, v = fixture()

        # Hand-derived dot products below; with these three values the
        # weighted sum is (p0 - p2, p1). No torch attention as oracle.
        def row(a, b, c):
            x, y, z = (math.exp(t / math.sqrt(2)) for t in (a, b, c))
            return [(x - z) / (x + y + z), y / (x + y + z)]

        qq = tokens([row(1, 0, -1), row(0, 4, 2), row(-1, 2, 2)])
        kk = tokens([row(1, -1, 0), row(-1, 2, 2), row(0, 2, 4)])
        expected = {
            'QK': tokens([row(0, 1, 2), row(2, -2, 0), row(1, -2, -2)]),
            'QQKK': (qq + kk) / 2,  # Average AFTER normalization.
            'VV': tokens([row(1, 0, -1), row(0, 1, 0), row(-1, 0, 1)]),
            'V': v,
        }
        for mode in MODES:
            with self.subTest(mode=mode):
                self.close(self.checked(q, k, v, mode), expected[mode])

    def test_extreme_logits_and_ties(self):
        # QK: all-negative row with two tied maxima, unique positive
        # maximum, then a uniform row. KK always picks the middle token.
        q = tokens([[1000], [-1000], [0]])
        k = tokens([[-1000], [-2000], [-1000]])
        v = tokens([[-1024], [1024], [0]])
        expected = {
            'QK': tokens([[-512], [1024], [0]]),
            'QQKK': tokens([[0], [1024], [512]]),
            'VV': v,
            'V': v,
        }
        for mode in MODES:
            with self.subTest(mode=mode):
                self.close(self.checked(q, k, v, mode), expected[mode])

    def test_sample_and_head_isolation(self):
        q, k, v = batch()
        for mode in MODES:
            with self.subTest(mode=mode):
                out = self.checked(q, k, v, mode)
                for b, h in itertools.product(range(2), range(3)):
                    idx = (slice(b, b + 1), slice(h, h + 1))
                    solo = self.checked(q[idx], k[idx], v[idx], mode)
                    self.close(out[idx], solo)

    def test_token_permutation_equivariance(self):
        q, k, v = batch()
        p = [3, 0, 4, 2, 1]
        for mode in MODES:
            with self.subTest(mode=mode):
                out = self.checked(q, k, v, mode)
                permuted = self.checked(q[:, :, p], k[:, :, p], v[:, :, p], mode)
                self.close(permuted, out[:, :, p])

    def test_swap_symmetry_and_input_independence(self):
        q, k, v = fixture()
        for mode in MODES:
            with self.subTest(mode=mode):
                out = self.checked(q, k, v, mode)
                swapped = self.checked(k, q, v, mode)
                if mode == 'QK':
                    self.assertGreater((out - swapped).abs().max().item(), 0.1)
                else:
                    self.close(out, swapped)
                if mode in ('VV', 'V'):
                    self.close(out, self.checked(q * 0, k * 0, v, mode))

    def test_equal_inputs_and_constant_values(self):
        q, k, v = fixture()
        same = self.checked(v, v, v, 'QK')
        for mode in ('QQKK', 'VV'):
            with self.subTest(equal_inputs=mode):
                self.close(self.checked(v, v, v, mode), same)
        constant = tokens([[2, -3]] * 3)
        for mode in MODES:
            with self.subTest(constant_values=mode):
                self.close(self.checked(q, k, constant, mode), constant)

    def test_nondegenerate_modes(self):
        q, k, v = fixture()
        outputs = {mode: self.checked(q, k, v, mode) for mode in MODES}
        for mode, out in outputs.items():
            with self.subTest(token_variation=mode):
                self.assertGreater((out - out[:, :, :1]).abs().max().item(), 0.1)
        for a, b in itertools.combinations(MODES, 2):
            with self.subTest(distinct=(a, b)):
                self.assertGreater((outputs[a] - outputs[b]).abs().max().item(), 0.1)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)

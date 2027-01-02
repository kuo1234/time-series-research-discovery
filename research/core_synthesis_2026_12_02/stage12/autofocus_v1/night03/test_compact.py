"""CPU only: python -IB test_compact.py (NumPy and PyTorch, no weights)."""

import importlib.util
from pathlib import Path
import unittest

import numpy as np
import torch
from torch import nn

spec = importlib.util.spec_from_file_location('compact', Path(__file__).with_name('compact.py'))
compact = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compact)


class FakeNet(nn.Module):
    """Distinct two-coordinate patch vectors; no attention, replay or pool API."""

    def __init__(self):
        super().__init__()
        self.visual = nn.Module()
        self.visual.transformer = nn.Module()
        self.visual.transformer.resblocks = nn.ModuleList(nn.Identity() for _ in range(12))
        self.batches = []
        self.fail = False

    def encode_image(self, x):
        assert not torch.is_grad_enabled()
        assert x.device.type == 'cpu' and x.dtype == torch.float32
        assert x.shape[1:] == (3, 240, 240) and torch.equal(x, x[:, :1].expand_as(x))
        self.batches.append(len(x))
        signal = x[:, 0].reshape(-1, 15, 16, 15, 16).mean((2, 4)).flatten(1)
        y = x.new_zeros((len(x), 226, 896))
        y[:, 1:, 0] = 1
        blocks = self.visual.transformer.resblocks
        # Mix layouts and reuse the buffer to test each hook's snapshot.
        y[:, 1:, 1] = signal
        blocks[3](y.transpose(0, 1))
        if self.fail:
            raise RuntimeError('interrupted forward')
        y[:, 1:, 1] = 2 * signal
        blocks[7](y)
        y[:, 1:, 1] = 3 * signal
        return None, y[:, 1:]


def expected(image, paper, j):
    center = min(239, j * 240 // 59)
    masked = image.copy()
    band = np.abs(np.arange(240) - (center - .5)) < 2
    masked[:, band] = paper[:, band]
    answer = {'PIX': float(np.abs(image - masked).sum())}
    start = 16 * (center // 16)
    a, b = [v[:, start:start + 16].reshape(15, -1).mean(1, dtype=np.float64)
            for v in (image, masked)]
    for layer, k in [('L4', 1), ('L8', 2), ('L12', 3)]:
        # One minus cosine of [1, k*a] and [1, k*b], independently of torch.
        dist = 1 - (1 + k*k*a*b) / (np.hypot(1, k*a) * np.hypot(1, k*b))
        answer[layer] = np.sort(dist)[-3:].mean()
    return answer


class TestCompact(unittest.TestCase):
    def setUp(self):
        self.net = FakeNet().eval()
        self.paper = np.full((240, 240), .125, dtype=np.float32)
        self.images = {7: np.linspace(0, 1, 240**2, dtype=np.float32).reshape(240, 240),
                       2: -self.paper.copy()}
        self.model = compact.Features(self.net, self.paper)
        self.addCleanup(self.model.close)

    def test_readouts_order_and_counts(self):
        before = {i: a.copy() for i, a in self.images.items()}
        self.assertEqual(self.model.response({}, []), [])
        self.assertEqual(self.net.batches, [])
        ask = [(7, 0), (2, 59), (7, 4), (7, 30), (2, 8)] * 2 + [(7, 59)]
        rows = self.model.response(self.images, ask)
        self.assertEqual(self.net.batches, [12, 2])
        self.assertEqual((self.model.views, self.model.masked), (3, 11))
        for row, (i, j) in zip(rows, ask, strict=True):
            ref = expected(before[i], self.paper, j)
            self.assertEqual(row.keys(), ref.keys())
            self.assertEqual(row['PIX'], ref['PIX'])
            for key in ('L4', 'L8', 'L12'):
                np.testing.assert_allclose(row[key], ref[key], rtol=1e-5, atol=1e-7)
        for i, a in self.images.items():
            np.testing.assert_array_equal(a, before[i])
        self.model.response([self.images[2]], [(0, 1)])
        self.assertEqual((self.model.views, self.model.masked), (4, 12))

    def test_foreign_hooks_survive_success_failure_and_close(self):
        blocks = self.net.visual.transformer.resblocks
        seen = []
        for layer in (4, 8, 11):
            handle = blocks[layer - 1].register_forward_hook(
                lambda m, x, y, layer=layer: seen.append(layer))
            self.addCleanup(handle.remove)
        counts = [len(block._forward_hooks) for block in blocks]
        self.net.fail = True
        with self.assertRaisesRegex(RuntimeError, 'interrupted forward'):
            self.model.response(self.images, [(7, 0)])
        self.assertEqual([len(b._forward_hooks) for b in blocks], counts)
        self.net.fail = False
        self.model.response(self.images, [(7, 0)])
        self.assertEqual([len(b._forward_hooks) for b in blocks], counts)
        self.model.close()
        self.model.close()
        blocks[3](torch.zeros(1))
        blocks[10](torch.zeros(1))
        self.assertEqual(seen, [4, 4, 8, 4, 11])


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()

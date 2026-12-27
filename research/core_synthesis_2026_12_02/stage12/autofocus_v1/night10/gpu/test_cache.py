"""Synthetic checks only. Run with python -B test_cache.py."""
import io
import unittest
import numpy as np
from cache import counts, check_npz, digest, validate_block


class CacheTest(unittest.TestCase):
    def test_windows(self):
        for n in (1000, 2639, 2640, 2641, 900000):
            expected = {}
            for w in (240, 480):
                if w == 480 and n < 2640:
                    continue
                starts = range(0, n - w + 1, w // 4)
                expected['w' + str(w)] = len(starts) + (starts[-1] != n - w)
            self.assertEqual(counts(n), expected)

    def test_archive(self):
        a = np.zeros((14, 15), dtype='f')
        for arrays, valid in [({'w240': a}, True), ({'w240': a[:-1]}, False),
                              ({'w240': a, 'w480': a}, False), ({'w240': a + np.nan}, False)]:
            buf = io.BytesIO()
            np.savez(buf, **arrays)
            raw = buf.getvalue()
            if valid:
                check_npz(raw, digest(raw), 1000)
            else:
                with self.assertRaises(ValueError):
                    check_npz(raw, digest(raw), 1000)
            with self.assertRaises(ValueError):
                check_npz(raw + b'!', digest(raw), 1000)

    def test_checkpoint(self):
        data = bytes(15 * 1792 * 4)
        raw = data + bytes.fromhex(digest(b'job:0' + data))
        self.assertEqual(validate_block(raw, b'job:0', 1).shape, (1, 15, 1792))
        for block, key in [(raw[:-1], b'job:0'), (raw, b'job:1')]:
            with self.assertRaises(ValueError):
                validate_block(block, key, 1)


if __name__ == '__main__':
    unittest.main()

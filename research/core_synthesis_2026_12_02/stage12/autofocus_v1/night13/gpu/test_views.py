import unittest
import numpy as np

from d13_views import pair_views, blind_batch


class Views(unittest.TestCase):
    def test_pair_refusal_and_order(self):
        x = np.ones((5, 240, 240), np.float32)
        starts = np.arange(5)*60
        targets = dict(short=[120, 0], long=[120], bands=[[0, 241]], outside=[])
        boxes = [(0, 60), (120, 180)]
        a, b = pair_views(x, starts, 60, boxes, targets)
        self.assertEqual(a, (2, 0, (1, 3)))
        self.assertEqual(b, (0, 0, (1, 3)))
        self.assertEqual(pair_views(x, starts, 240, boxes, targets), ['missing_view'])
        self.assertEqual(pair_views(x, starts, 60, [(0, 300)], targets), ['missing_pair']*2)

    def test_reject_metadata(self):
        x = np.ones((3, 240, 240), np.float32)
        with self.assertRaises(ValueError):
            pair_views(x, np.arange(3)*60, 60, [], dict(short=[], long=[], bands=[], extra=1))

    def test_small_batch(self):
        import hashlib
        import json
        targets = dict(short=[1], long=[], bands=[], outside=[])
        files = {f'{i:032x}': dict(meta=dict(targets=targets)) for i in reversed(range(396))}
        raw = json.dumps(dict(files=files, replay=396)).encode()
        with self.assertRaises(ValueError):
            blind_batch(raw, '0'*64)
        selected = blind_batch(raw, hashlib.sha256(raw).hexdigest())
        self.assertEqual(list(selected), sorted(files)[:4])
        self.assertEqual(list(selected.values()), [targets]*4)

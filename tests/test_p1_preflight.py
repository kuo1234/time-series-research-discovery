import unittest
import tempfile
import json
from pathlib import Path
from unittest.mock import patch
from io import BytesIO

import numpy as np

from tools.p1_preflight import (
    WINDOW, render_joint, render_single, stable_pair,
    window_starts, window_support, transformation_cases, _uniform_indices,
    Downloader, audit,
)


class RepresentationTests(unittest.TestCase):
    def test_window_grid_and_support(self):
        starts = window_starts(400, stride=56, window=224)
        self.assertEqual(starts, [0, 56, 112, 168])
        self.assertEqual(window_support(56, window=224), (56, 280))
        self.assertEqual(window_starts(223, stride=56, window=224), [])

    def test_pair_selection_uses_fit_halves_and_stable_sign(self):
        t = np.arange(512, dtype=float)
        a = np.sin(t / 12)
        b = a * 0.9 + np.cos(t / 31) * 0.02
        c = np.cos(t / 7)
        x = np.column_stack([a, b, c])
        pair, info = stable_pair(x, min_abs_r=0.5)
        self.assertEqual(pair, (0, 1))
        self.assertGreaterEqual(info['min_abs_r'], 0.5)

    def test_joint_render_has_fixed_panels_and_swappable_pixel_mapping(self):
        t = np.arange(WINDOW, dtype=float)
        a = np.sin(t / 9)
        b = np.cos(t / 11)
        image, meta = render_joint(a, b)
        swapped, swapped_meta = render_joint(b, a)
        self.assertEqual(image.size, (224, 224))
        self.assertEqual(image.mode, 'RGB')
        self.assertEqual(meta['panels'], [{'channel': 'A', 'y0': 0, 'y1': 112}, {'channel': 'B', 'y0': 112, 'y1': 224}])
        self.assertNotEqual(image.tobytes(), swapped.tobytes())
        self.assertEqual(meta['panel_time_map'], swapped_meta['panel_time_map'])

    def test_uniform_indices_use_frozen_floor_rule(self):
        self.assertEqual(_uniform_indices(10, 4), [0, 3, 6, 9])

    def test_transformations_keep_label_swap_as_same_raster_inputs(self):
        a = np.arange(WINDOW, dtype=float)
        b = a * 2
        cases = transformation_cases(a, b)
        self.assertTrue(np.array_equal(cases['label_swap'][0], a))
        self.assertTrue(np.array_equal(cases['label_swap'][1], b))
        self.assertEqual(int(np.isnan(cases['prescribed_lag_16'][1]).sum()), 16)
        self.assertTrue(np.array_equal(cases['phase_order'][1], b[::-1]))

    def test_single_and_half_height_keep_fixed_frame(self):
        signal = np.linspace(-2, 2, WINDOW)
        full, full_meta = render_single(signal, half_height=False)
        half, half_meta = render_single(signal, half_height=True)
        self.assertEqual(full.size, (224, 224))
        self.assertEqual(half.size, (224, 224))
        self.assertEqual(full_meta['signal_rows'], 14)
        self.assertEqual(half_meta['signal_rows'], 7)
        self.assertEqual(half_meta['panel_rows'], [0, 112])
        self.assertEqual(half_meta['signal_rows_bounds'], [0, 112])
        self.assertNotEqual(full.tobytes(), half.tobytes())

    def test_half_b_matches_joint_bottom_pixels(self):
        a = np.linspace(-4, 4, WINDOW)
        joint, _ = render_joint(a, a)
        half, _ = render_single(a, half_height=True, panel=1)
        self.assertEqual(joint.crop((0,112,224,224)).tobytes(), half.crop((0,112,224,224)).tobytes())
        self.assertEqual(set(half.crop((0,0,224,112)).tobytes()), {255})

    def test_download_cap_persists_and_never_retries_exhaustion(self):
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d) / 'train.txt'
            with patch('urllib.request.urlopen', return_value=BytesIO(b'abcdefgh')) as call:
                downloader = Downloader(cap=5, ledger=Path(d)/'ledger.json')
                with self.assertRaises(RuntimeError):
                    downloader.fetch('train', dest)
                self.assertEqual(call.call_count, 1)
                self.assertEqual(downloader.total, 5)
            resumed = Downloader(cap=5, ledger=Path(d)/'ledger.json')
            with patch('urllib.request.urlopen') as call:
                with self.assertRaises(RuntimeError):
                    resumed.fetch('train', dest)
                call.assert_not_called()

    def test_bad_manifest_denies_network(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            (path/'frozen_manifest.json').write_text(json.dumps({'manifest_sha256':'bad'}))
            with patch('urllib.request.urlopen') as call:
                with self.assertRaises(ValueError):
                    audit(path, 'bad')
                call.assert_not_called()

    def test_interrupted_audit_cannot_restart(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            (path/'audit_started.json').write_text('{}')
            with patch('urllib.request.urlopen') as call:
                with self.assertRaises(FileExistsError):
                    audit(path, 'unused')
                call.assert_not_called()


if __name__ == '__main__':
    unittest.main()

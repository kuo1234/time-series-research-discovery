"""Regression checks for the corrected leakage-safe outer-fold harness."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROUTING = HERE.parent
sys.path.insert(0, str(ROUTING))

import s2_harness as routing  # noqa: E402


class OuterFoldRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items, cls.labels, _, _ = routing.build_data()

    def test_held_normal_perturbation_cannot_change_held_fold_gate_or_tau(self):
        held = "AR2_202612010001"
        gate_before = routing.normal_calibrations(self.items)[held]
        _, _, taus_before, gate_before_fold = routing.run_outer_fold(
            self.items, self.labels, held, gate_before
        )

        modified = dict(self.items)
        for cond in ("N0", "N1"):
            item = self.items[(held, cond)]
            changed = dict(item)
            for field in ("lmp", "tile", "num", "raw", "lmp_views"):
                changed[field] = item[field] * 100.0
            modified[(held, cond)] = changed

        gate_after = routing.normal_calibrations(modified)[held]
        _, _, taus_after, gate_after_fold = routing.run_outer_fold(
            modified, self.labels, held, gate_after
        )
        self.assertEqual(gate_before, gate_after)
        self.assertEqual(gate_before_fold, gate_after_fold)
        self.assertEqual(taus_before, taus_after)

    def test_registered_cp_search_is_inside_half_open_lmp_run(self):
        # A deterministic toy verifies that the primary search does not see
        # change points in the ±32 halo while the post-hoc arm does.
        x = np.zeros(routing.T)
        lmp = np.zeros(routing.T)
        lmp[100:180] = 5.0
        raw = np.zeros(routing.T)
        raw[75] = 10.0
        raw[181] = 10.0
        thresholds = {
            "lmp_hi": 1.0, "cp_hi": 5.0,
            "tile_hi": 1.0, "num_hi": 1.0,
            "tile_low": 0.5, "num_low": 0.5,
        }
        inp = {
            "lmp": lmp, "tile": x, "num": x, "raw": raw,
            "thresholds": thresholds,
        }
        primary, _ = routing.make_mask("CP_SEGMENT", inp, "num")
        posthoc, _ = routing.make_mask("CP_SEGMENT_PM32", inp, "num")
        self.assertFalse(primary.any())
        self.assertTrue(posthoc.any())


if __name__ == "__main__":
    unittest.main()

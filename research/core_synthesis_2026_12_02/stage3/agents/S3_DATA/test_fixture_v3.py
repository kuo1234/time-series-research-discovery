"""Integrity/unit tests for the data fixture only (never a detector test)."""
from __future__ import annotations

import argparse
import unittest
from pathlib import Path

import numpy as np

from fixture_v3 import (
    CONDITIONS_PER_BASE,
    N_VIEWS,
    SEED_NAMESPACE,
    T,
    acf_summary,
    conditions_for_base,
    downsample_factor,
    render_views,
    robust_range,
    rng_for,
    visible_event_views,
    load_renderer,
)


class FixtureV3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument(
            "--renderer",
            default="~/i96_r1/code_v5/vendor_i94/i94_pipeline.py",
        )
        args, _ = parser.parse_known_args()
        cls.renderer = load_renderer(Path(args.renderer).expanduser())

    def _base(self):
        rng = np.random.default_rng(1701)
        t = np.arange(T, dtype=np.float64)
        x0 = 0.8 * np.sin(2 * np.pi * t / 72.0) + 0.12 * rng.standard_normal(T)
        x0 += 0.0005 * t
        x1 = 0.7 * np.sin(2 * np.pi * (t + 11) / 72.0) + 0.15 * rng.standard_normal(T)
        x1 += 0.0003 * t
        acf = acf_summary(x0)
        return {
            "name": "UNIT_SYNTHETIC",
            "seed": 202712060001,
            "x0": x0,
            "x1": x1,
            "rb": robust_range(x0),
            "meta": {"source": "unit-test-only", "acf": acf},
        }

    def test_seed_namespace_and_integer_stride_rule(self):
        self.assertEqual(SEED_NAMESPACE, "S3:CONF3:v1")
        a = rng_for(202712060001, "base", "layout").integers(0, 2**31, 8)
        b = rng_for(202712060001, "base", "layout").integers(0, 2**31, 8)
        self.assertTrue(np.array_equal(a, b))
        self.assertEqual(downsample_factor({"period": 240}), 1)
        self.assertEqual(downsample_factor({"period": 480}), 4)

    def test_29_conditions_and_event_schema(self):
        cases = conditions_for_base(self._base())
        self.assertEqual(len(cases), CONDITIONS_PER_BASE)
        self.assertEqual(
            list(cases)[:4], ["N0", "N1", "BEN_LVL", "BEN_AMP"]
        )
        for name, case in cases.items():
            self.assertEqual(case["x"].shape, (T,), name)
            self.assertEqual(case["labels"]["T"], T)
            for event in case["labels"]["events"]:
                self.assertIn(event["cls"], ("weak", "strong"))
                self.assertGreater(event["end"], event["start"])
                self.assertGreaterEqual(event["start"], 0)
                self.assertLessEqual(event["end"], T)
                self.assertTrue(event["type"])
        self.assertEqual(cases["W|CTXPHASE96"]["labels"]["events"][0]["end"]
                         - cases["W|CTXPHASE96"]["labels"]["events"][0]["start"], 96)
        self.assertEqual(cases["W|CTXFLAT64"]["labels"]["events"][0]["end"]
                         - cases["W|CTXFLAT64"]["labels"]["events"][0]["start"], 64)

    def test_renderer_geometry_and_visible_pixel_columns(self):
        base = self._base()
        cases = conditions_for_base(base)
        ref = render_views(base["x0"], self.renderer)
        altered = cases["W|SPIKE4_a0.4"]
        images = render_views(altered["x"], self.renderer)
        self.assertEqual(ref.shape, (N_VIEWS, 240, 240))
        event = altered["labels"]["events"][0]
        self.assertTrue(visible_event_views(images, ref, event))


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import unittest

import numpy as np

import s2_fixture_v2 as fx


class FixtureV2Tests(unittest.TestCase):
    def test_seed_namespaces_are_disjoint(self):
        result = fx.verify_known_seed_disjointness()
        self.assertFalse(result["overlap"])
        self.assertEqual(len(fx.GENSMOKE_SEEDS), 3)
        self.assertFalse(set(fx.GENSMOKE_SEEDS) & set(fx.CONF2_SEED_RANGE))

    def test_processes_are_deterministic_and_family_specific(self):
        for family in fx.GENERATORS:
            a = fx.base_series(family, fx.GENSMOKE_SEEDS[0])
            b = fx.base_series(family, fx.GENSMOKE_SEEDS[0])
            self.assertEqual(a.shape, (fx.T,))
            np.testing.assert_array_equal(a, b)
            self.assertTrue(np.isfinite(a).all())
            self.assertGreater(fx.robust_range(a), 0)
        series = [fx.base_series(g, fx.GENSMOKE_SEEDS[0]) for g in fx.GENERATORS]
        self.assertTrue(all(not np.array_equal(series[0], x) for x in series[1:]))

    def test_condition_matrix_and_randomized_safe_spans(self):
        base_a = fx.make_base(
            fx.GENERATORS[0], fx.GENSMOKE_SEEDS[0], "GENSMOKE"
        )
        base_b = fx.make_base(
            fx.GENERATORS[0], fx.GENSMOKE_SEEDS[1], "GENSMOKE"
        )
        cases = fx.conditions(base_a)
        self.assertEqual(len(cases), 27)
        self.assertEqual(
            set(cases) & {"N0", "N1", "BEN_LVL", "BEN_AMP"},
            {"N0", "N1", "BEN_LVL", "BEN_AMP"},
        )
        self.assertIn("W|FREQ96_a0.1", cases)
        self.assertEqual(
            len([key for key in cases if key.startswith("WS|")]), 12
        )
        centers_a = {
            (key, case["meta"].get("strong_center"))
            for key, case in cases.items() if key.startswith("WS|")
        }
        centers_b = {
            (key, case["meta"].get("strong_center"))
            for key, case in fx.conditions(base_b).items()
            if key.startswith("WS|")
        }
        self.assertNotEqual(centers_a, centers_b)
        for case in cases.values():
            self.assertEqual(case["x"].shape, (fx.T,))
            self.assertTrue(np.isfinite(case["x"]).all())
            for start, end in fx.event_spans(case):
                self.assertGreaterEqual(start, 1)
                self.assertLess(end, fx.T)
                self.assertTrue(fx.views_any((start, end)))

    def test_i94_amplitude_scale_and_seeded_frequency_packet(self):
        base = fx.make_base(
            fx.GENERATORS[1], fx.GENSMOKE_SEEDS[0], "GENSMOKE"
        )
        spec = fx.parse_spec("FREQ96_a0.1")
        a, span_a = fx.inject(
            base.x0, spec, base.weak_center, 1.0, base.rb,
            base.seed, "weak",
        )
        b, span_b = fx.inject(
            base.x0, spec, base.weak_center, 1.0, base.rb,
            base.seed, "weak",
        )
        self.assertEqual(span_a, span_b)
        np.testing.assert_array_equal(a, b)
        delta = a - base.x0
        self.assertLessEqual(float(np.max(np.abs(delta))), spec.amplitude * base.rb + 1e-12)

    def test_conf2_cannot_be_created_without_freeze(self):
        with self.assertRaises(PermissionError):
            fx.bases("CONF2", authorization=None)


if __name__ == "__main__":
    unittest.main()

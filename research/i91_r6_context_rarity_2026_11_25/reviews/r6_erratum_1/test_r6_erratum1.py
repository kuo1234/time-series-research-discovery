"""Tests for the R6 step-1 erratum-1 re-check.  Run:  python test_r6_erratum1.py <out_dir>   (or pytest)
Part 1 = pure-function unit tests (no data).  Part 2 = consistency tests over the generated tables/JSON
(`out_dir`, default ./tables).  No Round 5 data are needed to run the tests."""
from __future__ import annotations

import csv
import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r6_erratum1_lib import classify, ext_ci, qci, same  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else Path(__file__).resolve().parent / "tables"


def rd(name):
    return list(csv.DictReader(open(OUT / name, encoding="utf-8")))


class TestPure(unittest.TestCase):
    def test_classify_cases(self):
        num = np.array([1.0, 0.0, 2.0, 0.0, np.nan])
        den = np.array([2.0, 0.0, 0.0, 3.0, 1.0])
        c = classify(num, den)
        self.assertEqual((c["n_valid_positive"], c["n_0_over_0"], c["n_positive_over_0"],
                          c["n_valid_zero_ratio(num=0,den>0)"], c["n_undefined_empty_subset"]), (1, 1, 1, 1, 1))
        self.assertEqual(sum(v for k, v in c.items() if k != "n_draws"), c["n_draws"])

    def test_qci_drops_nonfinite(self):
        x = np.r_[np.arange(1.0, 101.0), np.inf, np.nan]
        lo, hi = qci(x)
        self.assertTrue(math.isfinite(lo) and math.isfinite(hi) and hi <= 100)

    def test_ext_ci_keeps_inf_without_substitution(self):
        x = np.r_[np.arange(1.0, 101.0), [np.inf] * 100, [np.nan] * 5]       # 50% inf, nan excluded
        lo, hi = ext_ci(x)
        self.assertTrue(math.isinf(hi))
        self.assertTrue(math.isfinite(lo) and lo < 10)                       # lower bound is a real data order statistic

    def test_ext_ci_all_nan(self):
        lo, hi = ext_ci(np.array([np.nan, np.nan]))
        self.assertTrue(math.isnan(lo) and math.isnan(hi))

    def test_same_nan_semantics(self):
        self.assertTrue(same(float("nan"), float("nan")))
        self.assertFalse(same(float("nan"), 1.0))
        self.assertTrue(same(1.0, 1.0 + 1e-7))

    def test_missing_probability_and_seeded_draws(self):
        # (29/30)^30 theory and the seeded draws used by the original diag (FIT 18, HO_G 18, HO_T 30; B=2000)
        self.assertAlmostEqual((29 / 30) ** 30, 0.36166, places=4)
        rng = np.random.default_rng(202611250001)
        rng.integers(0, 18, size=(2000, 18))
        rng.integers(0, 18, size=(2000, 18))
        ht = rng.integers(0, 30, size=(2000, 30))
        n_missing = int((ht != 23).all(1).sum())                              # key series = HO_T index 23
        self.assertEqual(n_missing, 688)

    def test_coverage_geometry(self):
        T, W, STEP = 720, 240, 60
        m = np.zeros(T, int)
        for v in range(9):
            m[STEP * v: STEP * v + W] += 1
        self.assertEqual({k: int((m == k).sum()) for k in (1, 2, 3, 4)}, {1: 120, 2: 120, 3: 120, 4: 360})
        self.assertEqual(int((m < 4).sum()), 360)


class TestTables(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (OUT / "r6_erratum1_summary.json").exists():
            raise unittest.SkipTest(f"tables not found in {OUT}")
        cls.summ = json.load(open(OUT / "r6_erratum1_summary.json", encoding="utf-8"))

    def test_no_event_bearing_file_opened(self):
        fo = self.summ["files_opened"]
        self.assertFalse(fo["event_bearing_score_file_opened"])
        self.assertEqual(sorted(fo["other_files"]), ["generator_seed_manifest.json", "rank_calibration_tables.npz",
                                                     "round5_scale_view_plugin.py", "series_manifest.json",
                                                     "timestamp_mapping_manifest.json"])

    def test_contract_checks_no_fail(self):
        cc = self.summ["contract_checks"]
        self.assertEqual(cc["FAIL"], [])
        self.assertEqual(len(cc["GAP"]), 2)                                  # rank-table / per-file Round 5 hash records absent

    def test_regression_vs_original(self):
        self.assertTrue(self.summ["regression"]["ratios_all_match"])
        self.assertTrue(self.summ["regression"]["het_all_match"])
        self.assertEqual(self.summ["regression"]["n_ratio_checked"], 55)

    def test_draw_classification_sums(self):
        rows = rd("A1_ratio_bootstrap_validity.csv")
        self.assertEqual(len(rows), 55)
        for r in rows:
            tot = sum(int(r[k]) for k in ("n_valid_positive", "n_valid_zero_ratio(num=0,den>0)", "n_0_over_0",
                                         "n_positive_over_0", "n_undefined_empty_subset"))
            self.assertEqual(tot, 2000, r["ratio"])

    def test_primary_ratio_validity(self):
        r = rd("A1_ratio_bootstrap_validity.csv")[0]
        self.assertEqual(r["ratio"], "e(m=1)/e(m=4)")
        self.assertEqual((int(r["n_valid_positive"]), int(r["n_positive_over_0"]), int(r["n_0_over_0"])), (1312, 688, 0))
        self.assertEqual(self.summ["key_series_info"]["n_draws_missing"], 688)
        self.assertTrue(self.summ["key_series_info"]["draws_e(m=4)==0_identical_to_missing_key_draws"])
        self.assertTrue(math.isinf(float(r["extended_real_ci_hi"])))

    def test_key_series_holds_all_m4_exceedances(self):
        k = self.summ["key_series_info"]
        self.assertEqual((k["m4_exceed_total_HO"], k["m4_exceed_in_key_series"]), (52.0, 52.0))

    def test_contrast_identity(self):
        rows = rd("A2_paired_differences_same_draws.csv")
        for sub in {r["subset"] for r in rows}:
            for met in ("e", "w"):
                g = {r["contrast"][:2]: float(r["point"]) for r in rows if r["subset"] == sub and r["metric"] == met}
                self.assertAlmostEqual(g["C "], g["D1"] - g["D2"], places=5)

    def test_paired_differences_all_draws_valid(self):
        for r in rd("A2_paired_differences_same_draws.csv"):
            self.assertEqual(int(r["n_draws_valid"]), 2000)

    def test_coverage_counts(self):
        self.assertEqual(self.summ["coverage_points_per_m"], {"1": 120, "2": 120, "3": 120, "4": 360})

    def test_count_weighted_vs_equal(self):
        rows = {(r["family"], r["scale"]): r for r in rd("B2_overall_rate_count_weighted.csv")}
        cv = rows[("CV_post", "LMP_RAW")]
        self.assertGreater(float(cv["e_overall_equal_weight (=original e_overall_HO)"]), float(cv["e_overall_count_weighted"]))
        ph = rows[("PH", "P")]
        self.assertAlmostEqual(float(ph["e_overall_equal_weight (=original e_overall_HO)"]), float(ph["e_overall_count_weighted"]), places=6)
        self.assertEqual(int(rows[("CS_post", "LMP_RAW")]["domain_points_per_series"]), 360)

    def test_iqr_table_defined(self):
        rows = rd("B1_q50_q99_pooled_IQR_table.csv")
        self.assertTrue(rows)
        self.assertTrue(all(r["IQR_status"] == "ok" for r in rows))


if __name__ == "__main__":
    sys.argv = [sys.argv[0]]
    unittest.main(verbosity=2)

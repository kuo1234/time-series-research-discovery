from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from p5_real_analysis import (
    event_intervals,
    patch_neighbor_contamination,
    summarize_p_real,
)


class PRealAnalysisTests(unittest.TestCase):
    def test_event_intervals_use_half_open_bounds(self):
        self.assertEqual(event_intervals([0, 1, 1, 0, 1]), [(1, 3), (4, 5)])

    def test_patch_neighbors_exclude_query_overlap_and_allow_inactive_nan(self):
        starts = np.asarray([0, 120, 240, 360], dtype=np.int64)
        labels = np.zeros(240, dtype=np.uint8)
        labels[8:12] = 1  # Select column zero.
        contaminated = np.asarray([False, True, True, False])
        distances = np.full((225, 4), np.nan, dtype=np.float32)
        distances[0] = [0.0, 0.0, 0.2, 0.3]
        for row in range(1, 15):
            distances[row * 15] = [0.1, 0.1, 0.3, 0.4]

        result = patch_neighbor_contamination(
            distances,
            query_start=0,
            reference_starts=starts,
            reference_contaminated=contaminated,
            labels=labels,
            k=2,
        )

        self.assertEqual(len(result), 15)
        first = result[0]
        self.assertEqual(first["nearest_reference_start"], 240)
        self.assertTrue(first["nearest_reference_is_contaminated"])
        self.assertEqual(first["k_neighbors"], 2)
        self.assertEqual(first["contamination_rate_k10"], 0.5)

    def test_summary_aggregates_series_to_groups_before_correlations(self):
        rows = []
        strata = ("UCR", "MULTI", "NONUCR")
        for stratum_i, stratum in enumerate(strata):
            for i in range(4):
                value = float(stratum_i * 10 + i)
                row = {
                    "series": f"{stratum}-{i}",
                    "group": f"{stratum}-g{i}",
                    "stratum": stratum,
                    "contamination_rate_k10_PCW": value / 20.0,
                    "contamination_rate_k10_RAW": value / 25.0,
                    "event_count": value + 1,
                    "mean_event_length": value + 2,
                    "median_event_length": value + 3,
                    "PCW_TDR_max": value,
                    "PCW_delta_R3_max": value,
                    "PCW_NR_max": value,
                    "PCW_G3_max": value,
                }
                rows.append(row)
                if stratum == "UCR" and i == 0:
                    duplicate = dict(row)
                    duplicate["series"] = f"{stratum}-{i}-replicate"
                    rows.append(duplicate)

        report, groups = summarize_p_real(pd.DataFrame(rows))

        self.assertEqual(len(groups), 12)
        self.assertEqual(report["overall"]["ALL"]["n_groups"], 12)
        self.assertEqual(report["strata"]["UCR"]["n_groups"], 4)
        self.assertEqual(
            groups.loc[groups.group.eq("UCR-g0"), "PCW_TDR_max"].item(),
            0.0,
        )
        self.assertAlmostEqual(
            report["strata"]["UCR"]["correlations"][
                "PCW_TDR_max/PCW_contamination"
            ]["rho"],
            1.0,
        )

    def test_source_group_can_span_strata_and_counts_once_overall(self):
        rows = []
        values = {
            ("shared", "UCR", "u1"): 0.0,
            ("shared", "MULTI", "m1"): 10.0,
            ("ucr_only", "UCR", "u2"): 1.0,
            ("multi_only", "MULTI", "m2"): 9.0,
            ("nonucr_only", "NONUCR", "n1"): 4.0,
        }
        for (group, stratum, series), value in values.items():
            rows.append(
                {
                    "group": group,
                    "stratum": stratum,
                    "series": series,
                    "contamination_rate_k10_PCW": value / 20.0,
                    "contamination_rate_k10_RAW": value / 25.0,
                    "event_count": value + 1,
                    "mean_event_length": value + 2,
                    "median_event_length": value + 3,
                    "PCW_TDR_max": value,
                    "PCW_delta_R3_max": value,
                    "PCW_NR_max": value,
                    "PCW_G3_max": value,
                }
            )

        report, groups = summarize_p_real(pd.DataFrame(rows))

        self.assertEqual(len(groups), 5)  # shared contributes once in each stratum
        self.assertEqual(report["groups"], 4)
        self.assertEqual(report["groups_spanning_multiple_strata"], 1)
        self.assertEqual(report["overall"]["ALL"]["n_groups"], 4)
        self.assertEqual(report["strata"]["UCR"]["n_groups"], 2)
        self.assertEqual(report["strata"]["MULTI"]["n_groups"], 2)
        shared = groups.loc[groups.group.eq("shared")]
        self.assertEqual(set(shared.stratum), {"UCR", "MULTI"})


if __name__ == "__main__":
    unittest.main()

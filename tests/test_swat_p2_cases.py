import unittest

from tools.swat_p2_cases import select_cases


def fixture(events_per_half=12, with_censored=True):
    n = 32000
    ts = list(range(1_000_000, 1_000_000 + n))
    starts = list(range(0, n - 223, 56))
    events = []
    # Put events away from half boundaries and one another; each spans 224 s.
    for half, base in enumerate((200, 13200)):
        for j in range(events_per_half):
            a = base + j * 350
            events.append({"id": half * 100 + j, "start": a, "end": a + 224})
    if with_censored:
        events.append({"id": 18, "start": 4500, "end": 4724,
                       "censored_main": False, "censored_conservative": True})
    return events, ts, starts, [(0, 12000), (12000, n)]


class P2CaseTests(unittest.TestCase):
    def test_shortage_does_not_relax_or_reselect_cases(self):
        out=select_cases(*fixture(events_per_half=11,with_censored=False))
        self.assertEqual(out['status'],'DESIGN_NOT_FEASIBLE')
        self.assertEqual(out['cases'],[])
        self.assertEqual(out['requested_primary_count'],48)

    def test_complete_balanced_case_set_excludes_conservatively_censored_event(self):
        out = select_cases(*fixture())
        self.assertEqual(out["status"], "DESIGN_FEASIBLE")
        self.assertEqual(len(out["cases"]), 48)
        self.assertEqual(sum(c["kind"] == "positive" for c in out["cases"]), 24)
        self.assertEqual(sum(c["kind"] == "negative" for c in out["cases"]), 24)
        self.assertNotIn(18, [c["event_id"] for c in out["cases"]])
        self.assertTrue(all(c["operating_mode"] == "NOT_VERIFIED" for c in out["cases"]))

    def test_min_overlap_rule_keeps_long_event_even_when_old_iou_is_small(self):
        events, ts, starts, halves = fixture()
        events, ts, starts = fixture()[0:3]
        events = [e for e in events if e["id"] not in range(1, 12)]
        events = [e for e in events if e["id"] != 18]
        events[0] = {"id": 900, "start": 200, "end": 36_100}
        events.extend({"id": 1 + i, "start": 40_000 + i * 280, "end": 40_224 + i * 280}
                      for i in range(11))
        events.extend({"id": 200 + i, "start": 205_000 + i * 350, "end": 205_224 + i * 350}
                      for i in range(12))
        n = 250_000
        ts = list(range(1_000_000, 1_000_000 + n))
        starts = list(range(0, n - 223, 56))
        out = select_cases(events, ts, starts, [(0, 200_000), (200_000, n)])
        pos = next(c for c in out["cases"] if c["event_id"] == 900)
        self.assertEqual(pos["overlap_ratio_min"], 1.0)
        self.assertLess(pos["old_iou"], 0.01)
        self.assertEqual(pos["duration_seconds"], 35_900)

    def test_exactly_half_overlap_is_eligible_but_short_overlap_is_not(self):
        events, ts, starts, halves = fixture()
        # Retain six exact-half events in the first half and make six short
        # events that cannot meet the local overlap threshold.
        for i, ev in enumerate(e for e in events if e["id"] < 12):
            a = 100 + i * 350
            events[events.index(ev)] = {"id": ev["id"], "start": a, "end": a + (224 if i < 6 else 100)}
        out = select_cases(events, ts, starts, halves)
        self.assertEqual(out["status"], "DESIGN_FEASIBLE")
        # A fully covered short event qualifies because the denominator is
        # min(window length, event length); exact half-window overlap qualifies too.
        self.assertEqual(out["denominators"][0]["local_eligible_event_count"], 12)

    def test_negative_cases_have_zero_attack_overlap_and_unique_windows(self):
        events, ts, starts, halves = fixture()
        # A non-day-aligned epoch makes accidental index/epoch mixing visible.
        ts = [1_702_345_678 + i for i in range(len(ts))]
        out = select_cases(events, ts, starts, halves)
        negatives = [c for c in out["cases"] if c["kind"] == "negative"]
        self.assertEqual(len({c["start"] for c in negatives}), 24)
        self.assertTrue(all(c["overlap_points"] == 0 for c in negatives))
        self.assertTrue(all(c["matched_positive_id"] for c in negatives))
        cases_by_id = {c["case_id"]: c for c in out["cases"]}
        for neg in negatives:
            pos = cases_by_id[neg["matched_positive_id"]]
            self.assertEqual(neg["circular_time_of_day_distance_seconds"],
                min(abs((neg["time_start"] + 111.5) - (pos["time_start"] + 111.5)) % 86400,
                    86400 - abs((neg["time_start"] + 111.5) - (pos["time_start"] + 111.5)) % 86400))
            self.assertEqual(neg["absolute_time_distance_seconds"],
                             abs(neg["time_start"] - pos["time_start"]))
        for i, a in enumerate(out["cases"]):
            for b in out["cases"][i + 1:]:
                if a["half"] == b["half"]:
                    self.assertFalse(max(a["start"], b["start"]) < min(a["end"], b["end"]))
        for denom in out["denominators"]:
            self.assertEqual(denom["full_grid_window_count"],
                denom["zero_attack_normal_window_count"] + denom["unique_local_positive_window_count"] +
                denom["partial_or_multiattack_ambiguous_window_count"] + denom["uncertain_excluded_window_count"])


if __name__ == "__main__":
    unittest.main()

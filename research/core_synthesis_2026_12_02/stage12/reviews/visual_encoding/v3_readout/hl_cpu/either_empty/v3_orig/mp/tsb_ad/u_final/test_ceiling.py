"""Run on the lab CPU before opening real labels. Only the standard library is needed."""
from collections import Counter
from itertools import product
import unittest

import ceiling as c


def alarm(start, end, t, u):
    return [start, end, {"N2": t, "U": u, "L": u, "G": t, "D000": u}]


def exhaustive(choices, events):
    return max(sum(any(a <= t < b for t in assignment) for a, b in events)
               for assignment in product(*choices))


class TestRoom(unittest.TestCase):
    def test_first_last_single_and_empty(self):
        r = c.per_bin([alarm(0, 1, 0, 0), alarm(8, 10, 9, 9)],
                      [[0, 1], [9, 10]], c.BASE, set())
        self.assertEqual((r["N"], r["K_cand"], r["P_N2"]), (2, 2, 2))
        self.assertEqual(c.per_bin([], [[1, 2]], c.BASE, set())["K_any"], 0)
        blank = c.per_bin([], [], c.BASE, set())
        self.assertEqual(c.summary(blank, c.BASE)["room"], "INSUFFICIENT")
        edge = c.per_bin([alarm(0, 1, 0, 0)], [[1, 2]], c.BASE, set())
        self.assertEqual(edge["C"], 0)

    def test_one_alarm_two_widths(self):
        bins = c.event_bins([[1, 2], [6, 9]])
        rows = {k: c.per_bin([alarm(0, 10, 1, 7)], events, c.BASE, {0})
                for k, events in bins.items()}
        self.assertEqual(rows["short"]["C"], 2)
        self.assertEqual(rows["short"]["K_any"], 1)
        self.assertEqual(rows["short"]["K_cand"], 1)
        self.assertEqual(rows["one"]["K_cand"] + rows["two60"]["K_cand"], 2)
        self.assertEqual((rows["short"]["new_U"], rows["short"]["lost_U"]), (1, 1))

    def test_no_candidate_and_no_budget(self):
        a = [alarm(1, 7, 2, 5)]
        missing = c.per_bin(a, [[3, 4]], c.BASE, {0})
        self.assertEqual((missing["K_any"], missing["K_pool"]), (1, 0))
        off = c.per_bin(a, [[5, 6]], c.BASE, set())
        self.assertEqual((off["K_pool"], off["K_cand"]), (1, 0))
        self.assertEqual(c.summary(off, c.BASE)["gap"], -1)

    def test_duplicate_hits_and_exhaustive(self):
        alarms = [alarm(1, 5, 3, 1), alarm(6, 10, 7, 9), alarm(12, 14, 12, 13)]
        events = [[1, 2], [3, 8], [9, 10], [11, 12], [13, 14]]
        c.validate_intervals(alarms, 14, c.BASE)
        c.validate_intervals(events, 14)
        for mask in product([0, 1], repeat=len(alarms)):
            take = {j for j, flag in enumerate(mask) if flag}
            r = c.per_bin(alarms, events, c.BASE, take)
            self.assertEqual(r["P_N2"], 1)
            self.assertEqual(r["K_any"], exhaustive([range(a, b) for a, b, _ in alarms], events))
            options = [set(p.values()) if j in take else {p["N2"]}
                       for j, (_, _, p) in enumerate(alarms)]
            self.assertEqual(r["K_cand"], exhaustive(options, events))

    def test_best_whole_policy_and_two_pp(self):
        s = Counter(N=50, K_cand=2, P_N2=1, P_U=1)
        self.assertEqual(c.summary(s, c.BASE)["room"], "PASS")
        self.assertEqual(c.summary(s, c.BASE)["P_best"], 1)
        s["N"] = 51
        self.assertEqual(c.summary(s, c.BASE)["room"], "FAIL")

    def test_invalid_records_and_vote(self):
        for raw in ([[1, 1]], [[-1, 2]], [[0, 2], [2, 3]], [[0, 4]], [[False, 2]]):
            with self.assertRaises(ValueError):
                c.validate_intervals(raw, 3)
        with self.assertRaises(ValueError):
            c.validate_intervals([alarm(0, 2, 2, 0)], 3, c.BASE)
        with self.assertRaises(ValueError):
            c.validate_intervals([alarm(0, 2, 1, 0)], 3, c.BASE + ("p7",))
        self.assertEqual(c.vote(dict(N2=4, U=2, G=4, L=2, D000=3)), 4)
        self.assertEqual(c.vote(dict(N2=4, U=2, G=3, L=2, D000=3)), 2)

    def test_long_protection(self):
        alarms = [alarm(0, 80, 1, 72), alarm(81, 88, 85, 81)]
        bins = c.event_bins([[0, 61], [72, 73], [85, 86]])
        r = {k: c.per_bin(alarms, events, c.BASE, {0, 1}) for k, events in bins.items()}
        self.assertEqual(c.summary(r["short"], c.BASE)["gap"], 1)
        self.assertEqual(r["all"]["K_cand"] - r["long"]["P_N2"], 1)

    def test_lock_and_scope(self):
        # Artificial keys, no real data. Both cohorts use the same one-call selection.
        groups = [g for g, n in c.OVERLAP.items() for _ in range(n)]
        shared = len(groups)
        groups += ["D" + str(i % 19) for i in range(len(c.KEYS) - shared)]
        labels = [dict(key=k, T=8, dataset=g, overlap=int(i < shared), events=[[5, 6]])
                  for i, (k, g) in enumerate(zip(c.KEYS, groups, strict=True))]
        raw = [dict(key=k, T=8, alarms=[alarm(0, 7, 1, 5)]) for k in c.KEYS]
        b = c.lock(raw, c.BASE, 1)
        _, gates = c.audit(c.load(c.payload(b)), labels)
        self.assertEqual([r["files"] for r in gates], [350, 279])
        self.assertEqual(gates[0]["send"], 1)
        self.assertEqual(gates[0]["K_cand"], 1)
        self.assertEqual(gates[1]["send"], int(b["selected"][0][0] in c.KEYS[shared:]))
        b["selected"] = []
        with self.assertRaises(ValueError):
            c.audit(b, labels)


if __name__ == "__main__":
    unittest.main()

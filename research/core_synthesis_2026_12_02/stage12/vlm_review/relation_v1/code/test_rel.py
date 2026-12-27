"""Original-machine sanity tests only. No model, archive or labels required."""
import unittest

from metrics import capacity, compare, events, matching, protected_short, score
from protocol import decode_pair, point, predictions, relation, supply


class ProtocolTest(unittest.TestCase):
    def test_order(self):
        self.assertEqual(decode_pair(["NEW SAME", "SAME NEW"], [[0, 1], [1, 0]], relation), ("NEW", "SAME"))
        self.assertIsNone(decode_pair(["NEW SAME"]*2, [[0, 1], [1, 0]], relation))
        self.assertRaises(ValueError, relation, "NEW", [0, 1])

    def test_letters(self):
        orders = [list(range(5)), [2, 3, 4, 0, 1]]
        self.assertEqual(decode_pair(["A", "D"], orders, point), 0)
        self.assertIsNone(decode_pair(["A", "A"], orders, point))
        self.assertIsNone(decode_pair(["MULTIPLE", "MULTIPLE"], orders, point))
        self.assertRaises(ValueError, point, "", orders[0])

    def test_global(self):
        ids, lengths = events([0, 1, 1, 1, 0, 1, 0])
        c, _, _ = score(ids, lengths, [[0, 2, 0], [2, 7, 2]], {0: 1, 1: 5})
        self.assertEqual((c["repeat"], c["second"], c["repair"], c["new"]), (1, 1, 0, 1))

    def test_long_swap(self):
        ids, lengths = events([0]+[1]*61+[0]+[1]*61)
        d = compare(ids, lengths, [[0, 124, 0]], {0: 1}, {0: 63})
        self.assertEqual((d["gain_long"], d["loss_long"], d["lost_parent_long"]), (1, 1, 1))
        self.assertRaises(ValueError, compare, ids, lengths, [[0, 124, 0]], {}, {0: 1})

    def test_edges(self):
        edges = {0: {1, 2}, 1: {1}}
        self.assertEqual(len(matching(edges)), 2)
        self.assertEqual(len(matching(edges, 1)), 1)
        self.assertEqual(len(matching(edges, 0)), 0)
        ids, lengths = events([0, 1, 0, 1, 0, 0, 0])
        caps, _ = capacity(ids, lengths, [[0, 7, 0]], {0: [1]}, 1)
        self.assertEqual(caps["single"], 1)

    def test_protection(self):
        ids, lengths = events([0]+[1]*61+[0, 1, 0, 0, 0, 0])
        parents = [[0, 68, 0]]
        r = protected_short(ids, lengths, parents, {0: [1, 63]}, {0: 2})
        self.assertEqual((r["forced"], r["new_short"]), (1, 0))
        r = protected_short(ids, lengths, parents, {0: [63]}, {0: 2})
        self.assertEqual(r["status"], "infeasible")

    def test_schedule(self):
        plan = supply([1.0]*600, [[60*i, 60*i+60, 60*i+30] for i in range(10)])
        self.assertEqual((len(plan["pool"]), plan["k"]), (8, 4))
        votes = {}
        for r in plan["pool"]:
            a, b = r["starts"]
            self.assertGreaterEqual(abs(b-a), 5)
            i = r["i"]
            votes[i] = dict(plain=None, sham=None, true=("SAME", "NEW") if i == 6 else None,
                            offset=[None, None])
        arms = predictions(plan, votes)
        self.assertEqual(len(arms["REFUSE"]), 1)
        self.assertEqual(len(arms["V4"]), 4)
        self.assertIn(6, arms["V4"])
        self.assertEqual(arms["HEIGHT_GRID"], arms["plain_micro"])
        self.assertEqual(supply([1.0]*20, [[6, 9, 7]])["k"], 0)

    def test_fail_closed(self):
        self.assertRaises(ValueError, supply, [0]*30, [[0, 15, 1], [14, 17, 15]])
        self.assertRaises(ValueError, supply, [float("nan")], [])
        self.assertRaises(ValueError, events, [0, 2, 0])


if __name__ == "__main__":
    unittest.main()

from collections import Counter
import unittest
from schema6 import (by_slot, consensus, fixed, historical_pairs, pair_counts, paired_bases,
                     read_fixed, restore_h, schedule)


class Protocol(unittest.TestCase):
    def test_history(self):
        h = '{"kind":"points","ids":[0,60]}'
        self.assertEqual(restore_h(h, "stop", 3, True), ("points", (63, 3)))
        self.assertEqual(restore_h('```json\n'+h+'\n```', "stop", 0, False)[1], (0, 60))
        self.assertEqual(restore_h('{"kind":"none","ids":[]}', "stop", 0, False), ("none", ()))
        for bad in ('[true]', '[1,1]', '[61]', '[]', '[0.0]', '[0,1,2]'):
            with self.assertRaises(ValueError):
                restore_h(h.replace('[0,60]', bad), "stop", 0, False)
        with self.assertRaises(ValueError):
            restore_h(h, "length", 0, False)
        keys = [str(i) for i in range(960)]
        self.assertEqual(len(historical_pairs(keys)), 2880)
        with self.assertRaises(ValueError):
            historical_pairs(keys[:-1])

    def test_slots(self):
        self.assertFalse(fixed("C", 2)["additionalProperties"])
        self.assertEqual(read_fixed('{"row_2":"SAME","row_1":"UNSURE"}', "stop", "C", 2),
                         ("UNSURE","SAME"))
        for bad in ('{"answer":"EVENT","answer":"NORMAL"}', '{"answer":"NO"}',
                    '{"answer":"NORMAL","x":1}', '{}'):
            with self.assertRaises(ValueError):
                read_fixed(bad, "stop", "B")
        q = by_slot(["A","E"], [(1, {"A":60}), (0, {"E":3})])
        self.assertEqual(consensus({0:3,1:60}, q), q)
        with self.assertRaises(ValueError):
            by_slot(["A"], [(1, {"A":None})])

    def test_factorial(self):
        rows = [r for r in schedule() if r["arm"] == "R0" and r["task"] == "A"]
        self.assertEqual(len(rows), 240)
        for i in (0, 1):
            counts = Counter((r["front_letters"][i], r["front_sides"][i])
                             for r in rows if not r["reverse"])
            self.assertEqual(sorted(counts.values()), [30]*4)
        data = [(r["rid"], {0: True, 1:True}) for r in rows]
        self.assertEqual(sum(paired_bases(data, "A", "R0").values()), 120)
        with self.assertRaises(ValueError):
            paired_bases(data[:-1], "A", "R0")
        self.assertEqual(pair_counts({1:False,2:True}, {1:True,2:False})["p"], 1.0)


if __name__ == "__main__":
    unittest.main()

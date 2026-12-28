import json
import unittest
import numpy as np
from control3 import variants
from judge3 import VIEWS, decide, render_order, restore
from bridge18 import build, seal, apply, MAPS


class Controls(unittest.TestCase):
    def test_counterfactual(self):
        for g in (1, 3, 12, 48):
            (k,a,x,pos), (_,b,y,_) = list(variants(np.zeros(241), g, 1))[:2]
            for p in pos:
                np.testing.assert_array_equal(a[p-6:p+7], b[p-6:p+7])
            self.assertEqual(np.count_nonzero(x != y), 2*g)
            self.assertTrue(x[pos[1]+7] and not x[pos[1]-7])

    def test_views(self):
        for bit in (0, 1):
            replies = {}
            for v in VIEWS:
                layout = render_order(v,bit)
                picked = "B" if layout["B"] == "other" else "A"
                x = {"pair": "BREAK", "pick": picked, "A": "CONT", "B": "CONT"}
                x[picked] = "FRESH"
                replies[v] = ("stop", json.dumps(x))
            self.assertEqual(decide(replies,bit), ("other","switch"))
            replies["F0"] = replies["F1"]
            self.assertEqual(decide(replies,bit), ("stay","conflict"))
            replies.pop("R0")
            self.assertEqual(decide(replies,bit), ("stay","missing"))
        with self.assertRaises(ValueError):
            restore('{"A":"U","A":"U","B":"U","pick":"U","pair":"U"}', "F0", 0)

    def test_h18(self):
        maps = {k: np.eye(14)[10 if i < 3 else 5] for i,k in enumerate(MAPS)}
        case = build(maps, [(0,14)], [0], [0, 1])
        pin = seal(case)
        self.assertEqual(apply(case,"other",pin),[0,1,5])
        case["k"] = 0
        with self.assertRaises(ValueError):
            apply(case,"stay",pin)


if __name__ == "__main__":
    unittest.main()

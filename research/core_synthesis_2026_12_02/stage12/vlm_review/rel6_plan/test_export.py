import unittest
import numpy as np
from export_lc1 import compute
from legal import digest
from test_legal import F


class Export(unittest.TestCase):
    def test_receipt(self):
        h = "a"*64
        x = np.zeros((5,61), dtype=np.float64)
        meta = dict(key="dummy", n=F.length, starts=list(reversed(F.starts)), O=F.original,
                    P0=F.fixed, raw_digest=h, d0_digest=h, parent_digest=h, axis_digest=h,
                    score_digest=digest([x.tolist(),x.tolist()]), lc1_digest=F.seal("dummy", h, h))
        d = dict(z21=x, z15=x)
        output = compute(meta, d)
        self.assertEqual(output["visual"], F.original)
        self.assertEqual(sum(len(r["checks"]) for r in output["windows"]), 61*25)
        with self.assertRaises(ValueError):
            compute({**meta, "source":"not allowed"}, d)
        x[0,0] = .1
        with self.assertRaises(ValueError):
            compute(meta, d)


if __name__ == "__main__":
    unittest.main()

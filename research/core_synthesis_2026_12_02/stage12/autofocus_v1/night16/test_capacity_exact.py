import itertools
import unittest
import numpy as np
import controls
from capacity16 import upper


class Exact(unittest.TestCase):
    def test_one_paid_window(self):
        # Exhaust all informative subsets. Five legal marks can always be
        # completed from the 61 positions: each chosen mark blocks at most five.
        y = np.zeros(244,int)
        y[[61,63,66,68,71,73,75,77,79,81,120,122,125]] = 1
        y[144:207] = 1
        ref = dict(starts=[122],marks=[122,125,128,131,150])
        for keep in ("none","long","all"):
            best = -1
            for start in (61,122):
                singles = [i for i in np.flatnonzero(y[:144]) if start<=i<start+61]
                if keep!="none" and start!=122:
                    continue
                quota = 5-(keep!="none")
                for n in range(min(quota,len(singles))+1):
                    for pts in itertools.combinations(singles,n):
                        if keep=="all" and not {122,125}.issubset(pts):
                            continue
                        if all(b-a>=3 for a,b in zip(pts,pts[1:])):
                            best = max(best,n)
            result = upper(y,[],0,[61,122],ref,keep)
            self.assertEqual(result["status"],"OPTIMAL")
            self.assertEqual(result["exact"],best)
        self.assertEqual(upper(y,[],0,[61],ref,"long")["status"],"INFEASIBLE")

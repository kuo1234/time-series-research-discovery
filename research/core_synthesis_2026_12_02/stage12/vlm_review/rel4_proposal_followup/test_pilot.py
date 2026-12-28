"""Contract tests only. No model or private series."""
from itertools import combinations
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import pilot
import nulls


def point(x):
    return "stop", '{"kind":"points","ids":['+str(x)+']}'


class Checks(unittest.TestCase):
    def test_schedule(self):
        sizes = [1]*23
        sizes[17:20] = [18,2,13]
        sizes[0] += 822-sum(sizes)
        roster = {f"k{i}-{j}":f"S{i:02d}" for i,n in enumerate(sizes) for j in range(n)}
        jobs = pilot.plan_h(roster)
        self.assertEqual(jobs,pilot.plan_h(dict(reversed(list(roster.items())))))
        self.assertEqual([len(x) for x in pilot.sample_h(roster)],[33,39,24])
        self.assertEqual(sum(r[1]=="find" for r in jobs),720)
        with self.assertRaises(ValueError):
            pilot.plan_h(dict(list(roster.items())[1:]))

    def test_mapping_and_failure(self):
        for i in range(61):
            y = pilot.combine(101,point(i),point(60-i))
            self.assertTrue(y["valid"])
            self.assertEqual(y["common"],(101+i,))
        self.assertEqual(pilot.combine(0,point(8),point(8))["common"],())
        self.assertEqual(pilot.combine(0,point(30),point(30))["common"],(30,))
        f = ("stop",'{"kind":"points","ids":[2,1]}')
        b = ("stop",'{"kind":"points","ids":[59,58]}')
        self.assertEqual(pilot.combine(100,f,b)["common"],(102,101))
        self.assertFalse(pilot.combine(0,f,b)["same_order"])
        self.assertFalse(pilot.combine(0,f,("length",b[1]))["valid"])
        self.assertTrue(pilot.combine(0,f,("stop",'{"kind":"none","ids":[]}'))["valid"])
        self.assertFalse(pilot.combine(0,point(61),point(0))["valid"])

    def test_replay(self):
        starts = {"abc":[0,63,150,220,320]}
        dot = int(pilot.token("dot","abc",0),16)%61
        jobs = [(pilot.token("question","read","abc",0,r),"read","abc",0,r,dot) for r in (False,True)]
        receipts = [(q[0],*point(60-dot if q[4] else dot)) for q in jobs]
        result = pilot.replay(jobs,receipts,starts)
        self.assertTrue(result["read","abc",0]["correct"])
        for bad in (receipts[:1],receipts*2,[("other",*point(1)),receipts[1]]):
            with self.assertRaises(ValueError):
                pilot.replay(jobs,bad,starts)
        with self.assertRaises(ValueError):
            pilot.replay(jobs,receipts,{"abc":[0,60,150,220,320]})

    def test_seam(self):
        old = tuple(range(0,75,3))
        self.assertEqual(pilot.strict_window(73,old,[74,75]),((74,75),(75,)))
        with self.assertRaises(ValueError):
            pilot.strict_window(73,old,[74,74])

    def test_exact_null(self):
        target = {1,5,10,33}
        p = [1,5]
        for mode in ("uniform","shift"):
            obs,mu,tail,pmf = nulls.distribution([(p,target),([],target)],mode)
            pool = (list(combinations(range(61),2)) if mode=="uniform" else
                    [tuple((i+d)%61 for i in p) for d in range(61)])
            oracle = np.bincount([len(target.intersection(x)) for x in pool])/len(pool)
            np.testing.assert_allclose(pmf,oracle)
            self.assertEqual(obs,2)
            self.assertAlmostEqual(mu,8/61)
            self.assertAlmostEqual(tail,oracle[2])
        self.assertEqual(nulls.distribution([([],target)])[:3],(0,0.,1.))

    def test_placebo(self):
        self.assertEqual(nulls.within_file([[([30],{30})]*5]),(5,5.,1.))
        observed,_,p = nulls.within_file([[([i],{i}) for i in range(5)]])
        self.assertEqual(observed,5)
        self.assertLess(p,.05)


if __name__=="__main__":
    unittest.main()

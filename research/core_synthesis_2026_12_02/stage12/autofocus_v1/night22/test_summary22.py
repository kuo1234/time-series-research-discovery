import unittest,sys
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import summary22 as s

class Test(unittest.TestCase):
    def test_distinct_weights(self):
        rows=[dict(pairs=10,old_cost2=10,new_cost2=0,old_tied=0,tie_delta2=0,strict_delta2=-10),
              dict(pairs=2,old_cost2=0,new_cost2=4,old_tied=0,tie_delta2=2,strict_delta2=2),
              dict(pairs=0,old_cost2=0,new_cost2=0,old_tied=0,tie_delta2=0,strict_delta2=0)]
        z=s.pairs(rows)
        self.assertEqual((z['files'],z['weighted'],z['file_mean']),(2,4/24,.5))
        self.assertIsNone(s.pairs(rows[2:])['weighted'])
        rows[0]['new_cost2']=1
        with self.assertRaises(AssertionError):s.pairs(rows)

    def test_one_policy(self):
        row=dict(score=dict(M2=.2,R=.8,S=.7),fail=dict(M2=[0]*5,R=[0,0,1,0,0],S=[0,0,0,1,0]))
        z=s.library([row])
        self.assertEqual([z[k]['mean'] for k in ['all','normal','empty','cost']],[.8,.7,.8,.2])
        self.assertEqual(z['cost']['only_m2'],1)
        self.assertEqual(z['normal']['eligible'],2)
        self.assertEqual(z['cost']['rejected_normal'],1)
        row['fail']['M2'][0]=1
        with self.assertRaises(AssertionError):s.library([row])

    def test_reference(self):
        tables=defaultdict(list)
        z={'60A':dict(missing=1,frames=0,columns=0),
           '60B':dict(missing=0,frames=3,columns=15,supported=1,contaminated=5,same_long=3,n0=2,n8=1)}
        s.reference(tables,'R22',[z,z])
        self.assertEqual(tables['reference'][0]['absent'],2)
        self.assertEqual(tables['reference'][0]['missing'],0)
        z['60B']['n0']=0
        with self.assertRaises(AssertionError):s.reference(tables,'R22',[z])

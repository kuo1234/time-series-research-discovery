import sys,unittest,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from fixture_score22 import np,measure,score,context,paired,stress
from test_fixture_read22 import sample,readout

class Checks(unittest.TestCase):
    def test_equal_and_abstain(self):
        t=np.arange(1440)
        v=np.zeros(1440)
        self.assertEqual(measure(v,t,[],True,3)['paid'],0)
        self.assertEqual(measure(v,t,[],False,3)['far'],2)
        v[[0,2]]=1
        spans=[(0,1),(2,3)]
        self.assertEqual(measure(v,t,spans,False,1)['double'],1)
        self.assertEqual(measure(v,t,spans,False,3)['double'],0)
        self.assertEqual(measure(v,t,spans,True,3)['paid'],1)
        v[-1]=2
        self.assertEqual(measure(v,t,[(0,70),(1439,1440)],False,3)['boundary'],1)
        with self.assertRaises(AssertionError):measure(v,t[::-1],spans,False,3)

    def test_main_and_stress(self):
        x=readout(sample(1440),0,1440)
        v=score(x,[(600,601)])
        self.assertEqual(v['global/energy_P/pay']['paid'],2)
        self.assertEqual(v['overlap/signed_both/offer']['points'],181)
        self.assertEqual(v['crop660/energy_15/pay']['singles'],0)
        self.assertEqual(paired(x,x,[(600,601)])['energy_P']['diff'],0)
        long=readout(sample(11520),0,11520)
        u=score(long,[(0,2880)])
        self.assertGreater(u['prefix/signed_240_64/pay']['points'],0)
        self.assertNotIn('global/signed_penalty_64/pay',u)
        z=stress(long)
        self.assertEqual(z['energy_960_64']['points'],960)
        for case in (v,u,z):
            self.assertEqual(json.loads(json.dumps(case,allow_nan=False)),case)
        long['count960_8'][600]=0
        with self.assertRaises(AssertionError):stress(long)

    def test_seam(self):
        cell=dict(brightness=[.5]*11,rows={'4/3':dict(medians=[.1,.2,.15],base=0.,repost=0.)})
        r=context(cell)
        self.assertEqual(r['4/3']['above_seam'],0)
        cell['brightness'][2]=.6
        with self.assertRaises(AssertionError):context(cell)

if __name__=='__main__':unittest.main()

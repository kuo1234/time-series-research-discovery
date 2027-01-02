import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import stats22 as st
from stats22 import np

class Stats(unittest.TestCase):
    def test_reweight_and_missing(self):
        groups=[np.arange(3),np.array([3])]
        a=np.array([.1,.2,.3,.8])
        r,rows=st.summarize(a,groups)
        self.assertAlmostEqual(r['mean'],.35)
        self.assertAlmostEqual(r['equal'],.5)
        self.assertAlmostEqual(rows[0]['omit'],.8)
        self.assertAlmostEqual(rows[1]['omit'],.2)
        self.assertEqual(st.holm({'R22':.03}),{'R22':.06,'S22':1.})
        self.assertEqual(st.holm({'R22':.04,'S22':.01}),{'R22':.04,'S22':.02})
        with self.assertRaises(AssertionError):st.summarize(a,[np.arange(3),np.array([2])])
        with self.assertRaises(AssertionError):st.summarize(a,groups[:1])
        self.assertEqual(st.summarize(a-a,groups)[0]['p'],1.)

    def test_contrasts(self):
        x={k:np.array([v]) for k,v in dict(R22=.3,R22_TAIL=.2,S22=.5,S22_TAIL=.1).items()}
        self.assertAlmostEqual(st.contrasts(x)['interaction'][0],.3)
        del x['S22']
        self.assertEqual(st.contrasts(x),{})
        ref=np.array([.3,.4,.6])
        z=st.opportunity(ref,np.array([.3,.8,.6]),np.array([False,True,False]))
        self.assertAlmostEqual(z['ceiling'],1.9/3)
        self.assertEqual(z['possible70'],0)
        self.assertEqual(st.decision(.70,.69)['over70'],0)

    def test_guards(self):
        net=[4,4,2,0]
        paid={k:dict(single=671) for k in ('O','L0',*st.CONTROLS)}
        paid['LC1']=dict(single=681)
        self.assertTrue(all(st.location_gates(paid,net,0).values()))
        self.assertFalse(all(st.location_gates(paid,net,1).values()))
        self.assertFalse(all(st.location_gates(paid,[5,5,0,0],0).values()))
        paid['equal_uniform']['single']=681
        self.assertFalse(all(st.location_gates(paid,net,0).values()))

    def test_macro(self):
        counts=[dict(edges=3,empty=0,missed=0),dict(edges=0,empty=4,missed=2)]
        a=st.macro(counts,'author')
        self.assertEqual(a.mean(),.5)
        self.assertAlmostEqual(st.macro_delta(a,a)['mean'],0.)
        with self.assertRaises(AssertionError):st.macro_delta(a,a[:1])

    def test_alarm_proof(self):
        y=np.zeros(130,bool)
        y[1:66]=True
        y[[70,73]]=True
        proof=dict(boxes=[[0,5],[65,74]],covered=[5,1,1],hit=[0,1,2],exact=[0,2],raw=[0,1])
        row=dict(points=14,tp_points=7,normal=7,boxes=2,edges=4,missed=0,empty=0)
        st.check_boxes(y,row,proof)
        for bad in [dict(proof,hit=[0,1]),dict(proof,covered=[6,1,0]),dict(proof,raw=[1,1]),
                    dict(proof,boxes=[[0,5],[4,13]])]:
            with self.assertRaises(AssertionError):st.check_boxes(y,row,bad)
        with self.assertRaises(AssertionError):st.check_boxes(y,dict(row,edges=3),proof)

if __name__=='__main__':unittest.main()

"""Host-only synthetic contracts, independent of the real experiment."""
from pathlib import Path
import sys
import unittest
import tempfile
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import space21 as s
import locate21 as loc
import phase21 as phase
import post21


class Host(unittest.TestCase):
    def test_axis(self):
        for w in (15,30,60,240,960):
            self.assertEqual(s.columns(w)[[0,-1]].tolist(),[0,14])
            for n in (w,w+1,w+w//2,2*w,2*w+1,3*w-1):
                t,a,b = s.geometry(n,w)
                self.assertEqual(sorted([*a,*b]),list(range(len(t))))
                self.assertTrue(np.all(t+w<=n))
                for grid in (a,b):
                    score = np.arange(len(grid)*15).reshape(-1,15)
                    actual = s.paint(n,w,t,grid,score)
                    for p in range(n):
                        hits = [(abs(2*(p-t[i])-w+1),t[i],k) for k,i in enumerate(grid) if t[i]<=p<t[i]+w]
                        if not hits:
                            self.assertTrue(np.isnan(actual[p]))
                            continue
                        _,start,k = min(hits)
                        col = min(14,240*(p-start)//(w-1)//16)
                        self.assertEqual(actual[p],score[k,col])
        self.assertEqual(s.columns(15).tolist(),list(range(15)))
        idx,c = phase.aligned(60)
        self.assertTrue(len(idx) and (c[2]-c[0]==1).all())

    def test_tails(self):
        flat = np.ones((2,15,30),np.float32)
        self.assertTrue((s.depth(flat)==0).all())
        flat[0,7]=2
        self.assertEqual(int(s.depth(flat).argmax()),7)
        self.assertTrue((s.depth(s.profile(flat,segment=True))==0).all())
        source = np.random.default_rng(21).integers(0,4,(2,15,30)).astype(float)
        d = np.vstack([np.repeat(np.eye(2),15,axis=1),
                       2*np.random.default_rng(2101).integers(0,2,(24,30))-1])
        ref = []
        for sample in source.reshape(-1,30):
            vals = []
            for direction in d:
                v = (source@direction).ravel()
                a = sample@direction
                mass = (2*min(sum(v<a),sum(v>a))+sum(v==a))/len(v)
                vals.append(-np.log(mass))
            ref.append(np.mean(vals))
        np.testing.assert_allclose(s.depth(source).ravel(),ref,atol=1e-12)

    def test_bank(self):
        for n,zoom in ((120,True),(960,False),(1501,False)):
            rng = np.random.default_rng(2102)
            bank = {}
            for w in (s.ZOOM if zoom else s.GLOBAL):
                t = s.starts(n,w)
                bank[w] = t,{l:rng.random((len(t),15,30),dtype=np.float32) for l in s.LAYERS}
            with tempfile.TemporaryDirectory() as tmp:
                f = Path(tmp)/'bank.npz'
                s.save(f,bank)
                scores,masks = s.read(n,s.load(f,n,zoom),zoom)
                check,_ = s.read(n,dict(reversed(list(bank.items()))),zoom)
                for k in scores:
                    np.testing.assert_array_equal(scores[k],check[k])
                self.assertIn(60,masks)
                if not zoom:
                    self.assertTrue(np.all(scores['P21']<=scores['P21_ONE']))
                    self.assertEqual(len(scores),14)
            t,x = bank[60]
            bank[60] = (t+1,x)
            with self.assertRaises(ValueError):
                s.read(n,bank,zoom)
            bank[60] = t,x
            x[4][0,0,0] = np.nan
            with self.assertRaises(ValueError):
                s.read(n,bank,zoom)

    def test_local(self):
        starts = [100+80*i for i in range(5)]
        o = [a+j for a in starts for j in (3,16,28,42,57)]
        v = {a:np.zeros(61) for a in starts}
        self.assertEqual(loc.replace(1000,starts,o,[],v)['marks'],o)
        v[100][9] = 2
        r = loc.replace(1000,starts,o,[],v)
        self.assertTrue(109 in r['marks'] and len(r['marks'])==25)
        self.assertEqual(len(r['attempts']),1)
        self.assertEqual(loc.replace(1000,starts,o,o,v)['marks'],o)
        self.assertFalse(loc.covered(100,[160],[],300))
        self.assertTrue(loc.covered(100,[99,101],[],300))
        coarse = np.zeros(1000)
        coarse[730] = 1
        added = loc.supply(coarse,[(0,40)],40,starts)
        self.assertTrue(700 in added)
        v[700] = np.zeros(61)
        v[700][30] = 1.
        result = loc.window_trial(1000,starts,o,[700],coarse,v)
        self.assertEqual(result['quota'],5)
        self.assertIn(730,result['marks'])
        with self.assertRaises(ValueError):
            loc.replace(1000,starts,o[:-1],[],v)
        case = dict(k=1,n=1000,keep=[731],options=[dict(lo=702,hi=759,stay=708)])
        self.assertEqual(loc.secondary(case,coarse),708)

    def test_event_loss(self):
        y = np.zeros(200,dtype=int)
        y[1] = 1
        y[60:135] = 1
        r = post21.compare(y,[0,61],[1,70],[0,61],[3,72])
        self.assertEqual(r['union_lost'],[1,0,0])
        self.assertEqual(r['normal_delta'],1)
        self.assertEqual(r['lost_long_edges'],0)


if __name__=='__main__':
    unittest.main()

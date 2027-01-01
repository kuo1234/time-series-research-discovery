"""Synthetic contract checks only, no TSB-AD inputs."""
import unittest
import itertools
import numpy as np
from prototype32 import (runs, head, body, bids, reorder, run_exchange, translate,
                         long_certificate, refine)


class Checks(unittest.TestCase):
    def test_fuzz(self):
        rng = np.random.default_rng(32)
        for trial in range(320):
            n = int(rng.choice([1,2,4,43,79,100,101,200,811,2049]))
            x = rng.integers(0,15,n).astype(float) if trial%2 else rng.random(n)
            q,f = rng.random((2,n)),rng.random((2,n))
            q[rng.random(q.shape)<.03]=np.nan
            lock,guard = rng.random(n)<.06,rng.random(n)<.08
            d = rng.random(n)
            b,h,p,live,scale = bids(x,q,f,d)
            self.assertTrue(np.isfinite(b).all())
            self.assertTrue((b>=0).all() and (b<=1).all())
            for mode in ['SIX','ONE','OPEN']:
                y = reorder(x,b,lock,live,mode)
                self.assertTrue(np.array_equal(np.sort(y),np.sort(x)))
                self.assertFalse(((x!=y)&(lock|~live|(x==x.max()))).any())
                if mode=='SIX':
                    for k in (n//100,(n+99)//100,(n+199)//200,(n+49)//50):
                        for a,c in [(x,y),(x[::-1],y[::-1])]:
                            self.assertTrue(np.array_equal(head(a,k),head(c,k)))
            y,log=run_exchange(x,b,lock,live,guard)
            self.assertTrue(np.array_equal(np.sort(y),np.sort(x)))
            self.assertFalse(((x!=y)&(lock|~live|(x==x.max()))).any())
            self.assertEqual(len(runs(head(x,n//100))),len(runs(head(y,n//100))))
            self.assertEqual(sum(e[2] for e in log),(head(y,n//100)&~head(x,n//100)).sum())
            m,a=rng.random(n)<.77,rng.random(n)<.65
            u,move=translate(m,a,lock,guard,b)
            self.assertEqual(len(runs(m)),len(runs(u)))
            self.assertTrue(np.array_equal(np.diff(runs(m)),np.diff(runs(u))))
            self.assertFalse((m&(guard|lock)&~u).any())

    def test_shift(self):
        n=20
        m=np.zeros(n,bool);m[4:9]=True
        a=np.roll(m,2)
        u,d=translate(m,a,m&a,m&~m,np.arange(n))
        self.assertTrue(np.array_equal(u,a))
        self.assertEqual(d[0][2],2)
        self.assertTrue(np.array_equal(translate(m,a,m,m,np.arange(n))[0],m))

    def test_exchange(self):
        x=np.zeros(200);x[8]=4;x[9]=3;x[95]=2
        # The top run has the maximum and cannot be surrendered.
        b=np.zeros_like(x);b[120:122]=1
        f=x<0
        self.assertEqual(run_exchange(x,b,f,~f,f)[1],[])
        x[9]=0;b[121]=0
        z,a=run_exchange(x,b,f,~f,f)
        self.assertEqual(a[0][:3],(95,120,1))
        self.assertEqual(z[120],2)
        self.assertEqual(run_exchange(x,b,f,~f,x==2)[1],[])

    def test_guard(self):
        for n in range(1,7):
            masks=[np.array(row,bool) for row in itertools.product([0,1],repeat=n)]
            for a,b in itertools.product(masks,repeat=2):
                expected=all(not a[i:j].any() or b[i:j].any()
                             for i in range(n) for j in range(i+3,n+1))
                self.assertEqual(long_certificate(a,b,3),expected)

    def test_degenerate(self):
        n=200
        x=np.ones(n)
        a=np.full((2,n),np.nan)
        z=np.zeros(n,bool)
        for kind in ['BOTH','PEAK','BODY','XA','FREQ','SHIFT']:
            b,h,d,live,_=bids(x,a,a,x,kind)
            self.assertTrue((h==0).all() and (d==0).all())
            self.assertTrue(np.array_equal(reorder(x,b,z,live),x))
        with self.assertRaises(ValueError):bids(x,a[:1],a,x)
        with self.assertRaises(ValueError):bids(x,a,a,-x)
        with self.assertRaises(ValueError):reorder(x,x,z,x)
        q=np.tile(np.arange(n)/n,(2,1))
        self.assertGreater(body(q,q)[0].max(),.6)

    def test_mark(self):
        m=np.ones(33,bool);m[8]=False
        old=[4,7,18,23]
        new=refine(m,old,[6,9,20,24],np.arange(len(m)),np.arange(len(m))==23)
        self.assertEqual(list(new),[4,7,20,23])
        with self.assertRaises(ValueError):refine(m,[7,8],[5,8],np.arange(len(m)),m)
        self.assertEqual(len(refine(m,np.array([],int),np.array([],int),np.arange(len(m)),m)),0)


if __name__=='__main__':
    unittest.main()

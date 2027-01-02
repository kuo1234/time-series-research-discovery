import unittest
import numpy as np
import visual23 as v

class Test23(unittest.TestCase):
    def test_grid(self):
        rng=np.random.default_rng(71)
        t=np.array([0,240,480,720,960,1010],np.int64)
        x=rng.normal(size=(6,15,30))
        z,c,idx=v.cross(x,t,240)
        y,_,_=v.cross(x,t,240,64,'same')
        self.assertTrue((z<=y+1.e-12).all())
        for i,d in enumerate(idx):
            for w in d:
                self.assertEqual(len(set(w[:,0])),3)
                self.assertTrue((abs(t[w[:,0]]-t[i])>=240).all())
        self.assertEqual(c[-1],4)
        self.assertTrue(np.isfinite(v.project(1250,240,t,z,c)).all())
    def test_support(self):
        x=np.zeros((4,15,30))
        t=np.arange(4,dtype=np.int64)*960
        y,c,p=v.cross(x,t,960)
        self.assertTrue((p[0,:,0,0]==1).all() and (p[:,:,:,1]==0).all())
        self.assertTrue((v.project(3840,960,t,y,c)==.5).all())
        r,q,w=v.cross(x[:3],t[:3],960)
        self.assertTrue(np.isnan(r).all() and (w==-1).all())
        self.assertEqual(len(v.eligible(np.arange(100)*240,5,240,64)),64)
        for width in [240,960]:
            frames=np.arange(0,7680,width)
            for shift in (-width//4,0,width//4):
                query=3840+shift-width//2
                self.assertGreaterEqual(np.count_nonzero(abs(frames-query)>=width),6)
        x[0,0,0]=np.nan
        with self.assertRaises(ValueError):v.cross(x,t,960)
    def test_rank(self):
        n=1000
        j=np.linspace(0,1,n)
        views={w:np.zeros((2,n)) for w in [240,960]}
        self.assertTrue(np.array_equal(j,v.rank23(j,views,j*0+.9)))
        self.assertTrue((v.rank23(j,views,j*0)<j).all())
        for r in views.values():r[:]=1.
        x=v.rank23(j,views,j,'B')
        self.assertTrue(np.allclose(x[120:-120],j[120:-120]+.1))
        self.assertTrue(np.array_equal(j[:120],x[:120]))
        for r in views.values():r[0]=np.nan
        self.assertTrue(np.array_equal(j,v.rank23(j,views,j)))
    def test_location(self):
        import legal
        a=tuple(range(0,305,61))
        f=legal.File(310,a,tuple(i+j for i in a for j in [3,11,21,31,41]))
        frozen={}
        for i in a:
            u=np.zeros(61)
            slots,accept=v.offers23(legal,f,i,u,u)
            self.assertFalse(accept)
            u[16]=1.
            slots,accept=v.offers23(legal,f,i,u,u)
            self.assertEqual(accept[0].p,i+16)
            self.assertLessEqual(len(slots),2)
            frozen[i]=accept
        paid=legal.choose(f,frozen)
        self.assertEqual(len(paid),25)
        self.assertTrue(legal.spaced(paid))

if __name__=='__main__':unittest.main()

"""Toy checks only. No production archives or weights needed."""
import unittest as ut
import numpy as np
from review25 import apply, cached, decide, peers, queue, runs, x960
from review25 import revised, layout
from upper25 import ceiling
from rescue25 import rescue
from edge25 import flag
from layout25 import tiles
from transport25 import blank, paint, images, check_parent, reversed_tiles


class Checks(ut.TestCase):
    def test_queue_constant_and_early(self):
        m = np.array([0,1,1,0,1,0,1],bool)
        self.assertEqual(queue(np.ones(7),m),[(1,3,1),(4,5,4),(6,7,6)])
        x = np.array([2.,4,6,3,7,3,5])
        q = queue(x,m,2)
        self.assertEqual(q,[(4,5,4),(1,3,2)])
        np.testing.assert_equal(apply(x,q,[2,1]),[2,3,4,3,2,3,5])
        with self.assertRaises(ValueError):
            apply(x,q*2,[0]*4)

    def test_asymmetry_and_intersections(self):
        for n in (1000,2001,10030):
            for box in [(0,9,0),(2,85,70),(n-9,n,n-2),(n//2,n//2+15,n//2+6),
                        (0,n//3,n//6),(200,201,200)]:
                group = tiles(n,box)
                if group is None:
                    continue
                again = reversed_tiles(n,reversed_tiles(n,group))
                for j,(g,l,r) in enumerate(group):
                    np.testing.assert_equal(g,again[j][0])
                    self.assertTrue((g>=0).all() and (g<=n).all())
                    self.assertTrue(((g[1:,3]<=box[0])|(g[1:,0]>=box[1])).all())
                    self.assertTrue((g[:,1]<=g[:,4]).all() and (g[:,5]<=g[:,2]).all())
                    self.assertEqual(len(peers(g,np.ones((len(g),2)))),9)
        self.assertIsNone(tiles(100,(0,100,3)))
        self.assertIsNone(layout(2000,(0,20,4)))
        self.assertTrue(flag(2000,(0,20,4),'first'))
        self.assertFalse(flag(2000,(0,20,4),'last'))
        self.assertIsNotNone(tiles(2000,(0,20,4)))
        self.assertEqual(len(tiles(1000,(310,470,360))),4)

    def test_gutters(self):
        n = 2000
        bank = tiles(n,(320,350,337))
        g = bank[0][0]
        draw = lambda a,w,h: np.full((h,w),int(a[0])%201,dtype=np.uint8)
        x = np.arange(n)
        data = paint(x,g,draw)
        b = blank(data)
        self.assertTrue((b[:,:,47:193]==255).all())
        ids = peers(g,np.ones((len(g),3)))
        mix = images(data,ids)
        np.testing.assert_equal(mix[0,0],data[0])
        np.testing.assert_equal(mix[2,3,:,:48],data[ids[2],:,:48])
        np.testing.assert_equal(mix[2,3,:,48:192],data[ids[3],:,48:192])
        def dummy(batch,part):
            return np.ones((len(batch),3))
        self.assertEqual(check_parent(bank,x,draw,dummy)[:2],(0,0))

    def test_rule(self):
        self.assertEqual(decide(None),0)
        v = np.ones((2,3,9,3))
        self.assertEqual(decide(v),0)
        v[:,:,:,0] = [0,.01,-.01,.02,.6,-.6,2,-2,8]
        self.assertEqual(decide(v),2)
        v[1,:,0]=[-999.,0,0]
        self.assertEqual(decide(v),0)
        v[0,0,0,0]=np.nan
        with self.assertRaises(ValueError):
            decide(v)

    def test_replay(self):
        x = np.array([1.,0,2,1])
        w = np.array([[0.,.8,.5,np.nan],[0.,.9,.7,1.]])
        np.testing.assert_allclose(x960(x,w,[.91,0,0,0]),[1.,.06,2,1])
        self.assertEqual(cached((0,1,0),w,np.zeros(4)),2)
        self.assertEqual(cached((3,4,3),w,np.zeros(4)),0)
        a,b,c = revised(x,x,[(0,1,0)],[0],[2],[2],[True])
        self.assertEqual((b,c),([2],[1]))
        self.assertEqual(a['BRIDGE5'][0],.5)

    def test_oracle(self):
        x = np.array([0.,4,0,7,0,8])
        b = [(1,2,1),(3,4,3),(5,6,5)]
        u = ceiling(x,b,[True,True,False],[0,0,0,1,0,0],lambda z: -abs(z[1]-2))
        self.assertEqual((u['choices'],u['upper'],u['witness']),(3,0.,(1,0,0)))

        u=ceiling(x,b,[True]*3,[0,0,0,1,0,0],lambda z: -abs(z[1]-2),caps=[1,2,0])
        self.assertEqual((u['choices'],u['all_empty'],u['witness']),(2,0.,(1,0,0)))
        u=ceiling(x,[],np.array([],bool),[0,0,0,1,0,0],lambda z: z.sum())
        self.assertEqual((u['choices'],u['upper']),(1,x.sum()))

    def test_fixed_budget(self):
        n = 400
        m = np.zeros(n,bool)
        m[10:100]=True
        x = np.zeros(n)
        x[10]=3
        x[201:290]=1
        x[250]=2
        w = np.full((2,n),.9)
        k = np.zeros(n,bool)
        q,z = rescue(x,x,w,m,m,k,(10,100,10))
        self.assertIsNotNone(z)
        self.assertEqual(int(q.sum()),90)
        self.assertEqual(len(runs(q)),1)
        k[10]=True
        self.assertIsNone(rescue(x,x,w,m,m,k,(10,100,10))[1])


    def test_sustained(self):
        from review25 import sustained
        x=np.zeros(200)
        y=np.r_[np.ones(60),-np.ones(61),np.zeros(10),np.ones(69)]
        np.testing.assert_equal(sustained(x,y),np.r_[np.zeros(60),y[60:]])
        self.assertEqual(revised(x,y,[],[],[],[],[])[0]['BRIDGE5'][0],0.)

    def test_controls(self):
        from controls25 import selected,descriptor,shift_actions,no_floor_tie,matched_shift
        x=np.arange(2000.)
        g=tiles(len(x),(1100,1150,1110))[0][0]
        f=np.ones((len(g),9))
        for mode in ('standard','uniform','hard'):
            ix=selected(g,f,x,mode)
            self.assertEqual((ix[0],len(set(ix))),(0,9))
        raw=np.ones((2,15,15,2))
        raw[1,:,4,0]=2
        self.assertTrue(np.allclose(descriptor(raw,raw[0],'flanks'),0.))
        self.assertTrue(descriptor(raw,raw[0],'core')[1].any())
        self.assertEqual(shift_actions([1,2,0]),[0,1,2])
        z=no_floor_tie(x,[(0,4,3)],[2])
        self.assertTrue((np.diff(z[:4])>0).all() and z[3]<0)
        np.testing.assert_array_equal(matched_shift([0,0,0,0,0],[.2,-1,.5,-2,0]),[.5,-2,.2,-1,0])


if __name__=='__main__':
    ut.main()

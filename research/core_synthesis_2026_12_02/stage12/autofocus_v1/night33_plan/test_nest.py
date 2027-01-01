"""Small exact checks of the new structure and isolated pilot decisions."""
import unittest

import numpy as np

from experts33 import decode
from evaluation33 import nest_metrics, nest_summary
from gate33 import decide, ready
from multiscale import intra_only, requests, scan
from nest33 import nested, windows
from site33 import global_input


def exhaustive(m, edges):
    """Enumerate outer tilings and every admissible child explicitly, for tiny m."""
    z = 0.
    sums = np.zeros((4,m))
    def visit(pos, weight, draw):
        nonlocal z
        if pos == m:
            z += weight
            sums[:] += weight*draw
            return
        visit(pos+1,weight,draw)
        for k,d,w in edges:
            if pos+d > m:
                continue
            marked = draw.copy()
            marked[k,pos:pos+d] = 1.
            mass = weight*np.exp(w[pos])
            visit(pos+d,mass,marked)
            if k==1 and d>=4:
                for i in range(pos+1,pos+d-1):
                    with_child = marked.copy()
                    with_child[3,i] = 1.
                    visit(pos+d,mass*np.exp(edges[0][2][i])/(d-2),with_child)
    visit(0,1.,np.zeros_like(sums))
    return sums/z


class NestedTests(unittest.TestCase):
    def test_parent_and_child(self):
        p = np.full(4,-np.inf)
        p[1] = np.log(2)
        e = [(0,1,p),(1,4,np.array([np.log(3)]))]
        a,b = nested(4,e)
        self.assertAlmostEqual(a[1,1],6/9)
        self.assertAlmostEqual(b[1],3/9)
        self.assertAlmostEqual(a[0,1]+b[1],5/9)
        self.assertAlmostEqual(a[:,1].sum(),8/9)
        self.assertAlmostEqual(decode(4,e)[0,1],1/3)
        self.assertAlmostEqual(intra_only(4,e)[0,1],2/3)
        shifted,wrong = nested(4,e,'SHIFT_CHILD')
        np.testing.assert_array_equal(shifted,decode(4,e))
        self.assertFalse(wrong.any())

    def test_enumeration(self):
        g = np.random.default_rng(11)
        e = [(k,d,g.normal(size=9-d)) for k,d in [(0,1),(2,1),(1,2),(1,4),(1,8)]]
        a,b = nested(8,e)
        np.testing.assert_allclose(np.vstack((a,b)),exhaustive(8,e),atol=2e-13)
        self.assertTrue((a.sum(0)<=1+1e-12).all())
        self.assertTrue((b<=a[1]).all())

    def test_no_spurious_child(self):
        for d in (2,4,8):
            p = np.full(8,-np.inf)
            p[[0,7]] = 0.
            e = [(0,1,p),(1,d,np.zeros(9-d))]
            a,b = nested(8,e)
            np.testing.assert_array_equal(a,decode(8,e))
            self.assertFalse(b.any())
        for d in (4,8):
            a,b = nested(d,[(0,1,np.zeros(d)),(1,d,np.zeros(1))])
            # Constant local odds. Child-present and child-absent have equal mass.
            self.assertAlmostEqual(b.sum(),a[1,0]/2)

    def test_window_bounds(self):
        x = np.random.default_rng(8).random(157)
        for d in (2,6,14,30,62,126):
            np.testing.assert_allclose(windows(x,d),np.convolve(x,np.ones(d),'valid'))

    def test_scan_and_no_gpu_route(self):
        g = np.random.default_rng(7)
        for n in (100,240,601,5100):
            data = global_input(n,lambda w,a:g.random((3,15,30)))
            for arm in ('NEST','SHIFT_CHILD'):
                r = scan(data,arm)
                self.assertTrue((r['child8']<=r['state8']+1e-10).all())
                self.assertTrue((r['pulse8']<=r['score'][::8]+1e-10).all())
                self.assertNotIn('centers',r)
                with self.assertRaises(ValueError):
                    requests(r,'HIGH60')

    def test_no_nested_truth_from_one_run(self):
        y = np.zeros(160,dtype=int)
        y[10:120] = 1
        results = {}
        for arm in ('MIX','NEST','SHIFT_CHILD','INTRA_ONLY'):
            results[arm] = dict(parent=np.array('same'),arm=np.array(arm),
                                pulse8=np.eye(20)[5],score=np.zeros(160))
        row = nest_metrics(y,results,0)
        self.assertEqual(row['NEST']['long'],1)
        self.assertEqual(row['NEST']['short'],0)
        y[135] = 1
        results['NEST']['pulse8'] = np.eye(20)[16]
        other = nest_metrics(y,results,1)
        totals = nest_summary([row,other])
        self.assertEqual((totals['gain'],totals['long_lost']),(1,1))
        results['NEST']['parent'] = np.array('other')
        with self.assertRaises(ValueError):
            nest_metrics(y,results,0)

    def test_nest_alone_can_expand(self):
        cells = dict(files=350,seats=200,short=dict(MIX=8,NEST=11,SHIFT_CHILD=9,INTRA_ONLY=10),
                     normal_before=100,normal_after=90,gain=4,lost=1,positive_sources=2,long_lost=0)
        root = 'c'*64
        r = dict(verified=True,dv=-.001,dap=0.,equal_dv=0.,extra_images=0,cells=cells)
        data = dict(root=root,files=350,scope='U350',verified=True,
                    protocol='TSB_AD_1.5_NONE_opt250',res_rx=.717790778948982,
                    base=dict(real=100000,pad=0,white=32,repeat=0),branches=dict(NEST=r))
        permits = decide(data,root)
        self.assertTrue(permits['NEST']['hint'])
        self.assertFalse(permits['NEST']['rank'])
        done = 'BU VU JU NU IU EU QU LU HU TU EL EH ET ENU GATE VR'.split()
        actions = ready(done,permits)
        for k in ('IR','NR','JR','BR'):
            self.assertEqual(actions[k],'READY')
        self.assertEqual(actions['XR'],'NOT_RUN')
        self.assertEqual(ready(done+['JR'],permits)['HR'],'NOT_RUN')
        cells['long_lost'] = 1
        self.assertFalse(decide(data,root)['NEST']['allow'])
        r.update(dv=.004,equal_dv=.001)
        self.assertTrue(decide(data,root)['NEST']['rank'])
        r['extra_images'] = 1
        self.assertFalse(decide(data,root)['NEST']['allow'])

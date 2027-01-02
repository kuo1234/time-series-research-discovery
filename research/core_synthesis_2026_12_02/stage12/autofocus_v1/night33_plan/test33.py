import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from evaluation33 import measure, summarize
from experts33 import decode, proposals
from gate33 import decide, lane, marks, ready
from io33 import digest, read, write
from multiscale import (GRAPH, POLICIES, combine, intra_only, mixture, pair, requests, route, scan, split,
                        split_requests)
from site33 import global_input, grids, packet


def blank(w,a):
    return np.zeros((3,15,30), np.float32)


def main_result():
    n = 5100
    axis = (n+7)//8
    pulse = np.zeros((3,2,axis))
    pulse[2,:,50] = .85
    event = np.zeros((2,axis))
    event[:,[70,100,150]] = 1
    roles = np.zeros((3,axis))
    roles[0,70], roles[1,100], roles[2,150] = 1,1,1
    selected = route(n,pulse,event,roles)
    return dict(score=np.full(n,.4),pulse8=np.zeros(axis),state8=np.zeros(axis),
                child8=np.zeros(axis),parent=np.array('p'),arm=np.array('MIX'),**selected)


def strong(w,a):
    # Absolute points 404 and 405 tie after the pair. The third favours 405.
    v = blank(w,a)
    v[2,(405-a)//(w//15),0] = 1
    return v


def bill(real,pad=0):
    return dict(real=real,pad=pad,repeat=0,white=0)


class Test33(unittest.TestCase):
    def test_grids(self):
        for w in (60,90,120,180,240):
            x = np.arange(w)
            np.testing.assert_array_equal(x//(w//15), np.minimum(14,(240*x//(w-1))//16))
        self.assertEqual([len(x) for x in grids(719)], [2,2])

    def test_intra_only(self):
        # Two overlapping state intervals and an independent pulse.
        edges = [(1,2,np.zeros(2)),(0,1,np.array([-np.inf,0.,-np.inf]))]
        intra = 1-np.prod(1-intra_only(3,edges),axis=0)
        self.assertAlmostEqual(intra[1],5/6)
        self.assertAlmostEqual(decode(3,edges).sum(axis=0)[1],3/4)
        self.assertAlmostEqual((1-np.prod(1-decode(3,edges,'FREE'),axis=0))[1],7/8)

    def test_union_before_registration(self):
        g = np.random.default_rng(34)
        data = global_input(600,lambda w,a:g.random((3,15,30)))
        phase = []
        for j in (0,1):
            edges = mixture([proposals(x) for x in data[f'phase{j}']])
            occ = intra_only(30,edges)
            phase.append(np.repeat(occ,16,axis=1)[:,120*(1-j):480-120*j])
        correct = np.mean([1-np.prod(1-x,axis=0) for x in phase],axis=0)
        wrong = 1-np.prod(1-np.mean(phase,axis=0),axis=0)
        self.assertGreater(np.max(abs(correct-wrong)),1e-5)
        actual = scan(data,'INTRA_ONLY')
        np.testing.assert_allclose(actual['score'][120:480],correct,atol=1e-13)
        self.assertNotIn('centers',actual)

    def test_depth(self):
        g = np.random.default_rng(33)
        data = global_input(750,lambda w,a:np.repeat(g.random((1,15,30)),3,axis=0))
        r = scan(data)
        for arm in ('L4','L8','L12','DROP4','DROP8','DROP12'):
            np.testing.assert_allclose(scan(data,arm)['score'],r['score'],atol=1e-12)
        self.assertAlmostEqual(mixture([[(0,1,np.array([0.]))],
                                      [(0,1,np.array([-np.inf]))]])[0][2][0],-np.log(2))
        with self.assertRaises(ValueError):
            scan(dict(data,phase0=data['phase0'][0]))

    def test_blank(self):
        for n in (80,240,3200,5100):
            r = scan(global_input(n,blank))
            self.assertEqual(len(r['centers']),0)
            self.assertFalse(r['score'].any())
            for policy in POLICIES:
                q = pair(r,policy,packet(r,policy,blank))
                np.testing.assert_array_equal(q['score'],r['score'])

    def test_no_false_agreement(self):
        n = 5100
        x = np.zeros((3,2,638))
        x[0,0,50] = x[1,1,50] = 1
        e = np.zeros((2,638))
        role = np.zeros((3,638))
        self.assertFalse(route(n,x,e,role)['high'].any())
        x[1,:,50::30] = 1
        self.assertFalse(route(n,x,e,role)['high'].any())

    def test_routing(self):
        r = main_result()
        self.assertEqual(r['widths'].tolist(),[60,90,180,120])
        self.assertEqual(requests(r,'HIGH60').tolist(),[[60,374,376]])
        self.assertEqual(requests(r,'HIGH90').tolist(),[[90,359,362]])
        self.assertEqual(requests(r,'CONTEXT')[:,0].tolist(),[90,180,120])
        r['strength'][0] = .799
        with self.assertRaises(ValueError):
            requests(r,'HIGH60')

    def test_active_split(self):
        r = main_result()
        q = pair(r,'HIGH60',packet(r,'HIGH60',strong))
        self.assertEqual(split_requests(q).tolist(),[[60,377]])
        s = split(q,packet(q,'SPLIT',strong))
        self.assertEqual(marks(q['score'],q['centers']).tolist(),[404])
        self.assertEqual(marks(s['score'],q['centers']).tolist(),[405])
        self.assertEqual(marks(s['mirror'],q['centers']).tolist(),[404])
        for a in (s,q):
            self.assertAlmostEqual(r['score'].sum(),a['score'].sum())
            self.assertTrue((a['score']>=0).all() and (a['score']<=1).all())
        q = pair(r,'HIGH60',packet(r,'HIGH60',blank))
        self.assertEqual(len(split_requests(q)),0)

    def test_combine(self):
        r = main_result()
        hi = pair(r,'HIGH60',packet(r,'HIGH60',strong))
        mid = pair(r,'CONTEXT',packet(r,'CONTEXT',blank))
        combo = combine(r,mid,hi,'HIGH60')
        np.testing.assert_array_equal(combo['score'],hi['score'])
        mid['score'][404] = .9
        with self.assertRaises(ValueError):
            combine(r,mid,hi,'HIGH60')

    def test_wrong_parent(self):
        r = main_result()
        packet0 = packet(r,'HIGH60',blank)
        for key, bad in [('parent',np.array('wrong')),('starts',packet0['starts']+1)]:
            with self.assertRaises(ValueError):
                pair(r,'HIGH60',{**packet0,key:bad})
        with TemporaryDirectory() as folder:
            path = Path(folder)/'x.npz'
            write(path,r)
            self.assertEqual(digest(read(path,GRAPH)),digest(r))
            with self.assertRaises(FileExistsError):
                write(path,r)
            with self.assertRaises(ValueError):
                read(path,GRAPH+' labels')

    def test_price_scales_with_images(self):
        row = dict(seats=200,old_exact=1,verified=True,pair=bill(400),
                   refs={k:dict(exact=1,dv=0.) for k in ('mirror','HIGH90')},
                   total=dict(gain=0,lost=0,long_lost=0,short_lost=0,
                              normal_before=0,normal_after=0,dv=.001,dap=0.))
        self.assertTrue(lane('HIGH60',row,40000)['rank'])
        row['pair']['repeat'] = 1
        self.assertFalse(lane('HIGH60',row,40000)['allow'])
        del row['refs']['HIGH90']
        with self.assertRaises(ValueError):
            lane('HIGH60',row,40000)

    def test_budget_and_stage(self):
        r = main_result()
        q = pair(r,'HIGH60',packet(r,'HIGH60',strong))
        s = split(q,packet(q,'SPLIT',strong))
        scores = dict(MIX=r['score'],HIGH60=q['score'],SPLIT=s['score'],
                      mirror=s['mirror'],HIGH90=r['score'])
        y = np.zeros(5100)
        y[405] = 1
        row = measure('SPLIT',y,q['centers'],scores,{k:(.4,.4) for k in scores},q['third'][:,0])
        total = summarize([row]*350,bill(700),bill(350))
        root = 'a'*64
        data = dict(scope='U350',root=root,files=350,base=bill(50000),
                    protocol='TSB_AD_1.5_NONE_opt250',res_rx=.717790778948982,
                    verified=True,branches=dict(SPLIT=dict(total,verified=True)))
        permits = decide(data,root)
        self.assertTrue(permits['SPLIT']['hint'])
        self.assertFalse(permits['SPLIT']['rank'])
        self.assertEqual(set(ready([],None)),{'BU','VU'})
        done = 'BU VU JU IU NU QU EU LU HU TU EL EH ET ENU GATE'.split()
        self.assertEqual(ready(done,None)['VR'],'WAIT_RECEIPT')
        self.assertEqual(ready(done,permits)['VR'],'READY')
        more = done+['VR','JR']
        self.assertEqual(ready(more,permits)['HR'],'READY')
        self.assertEqual(ready(more,permits)['LR'],'NOT_RUN')
        self.assertEqual(ready(more,permits)['XR'],'NOT_RUN')
        total['third']['pad'] = 180000
        self.assertFalse(decide(data,root)['SPLIT']['allow'])
        total['third']['pad'] = 0
        total['step']['long_lost'] = 1
        self.assertFalse(decide(data,root)['SPLIT']['allow'])
        with self.assertRaises(ValueError):
            decide(data,'f'*64)
        with self.assertRaises(ValueError):
            decide(dict(data,files=870),root)


if __name__ == '__main__':
    unittest.main()

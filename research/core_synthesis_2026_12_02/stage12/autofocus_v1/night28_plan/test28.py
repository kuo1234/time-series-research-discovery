"""Hand-written, data-free software contracts. No model or official score calls."""
import csv
import io
import json
import tempfile
import unittest
from itertools import product
from pathlib import Path

import numpy as np
import counter28 as c
import diagnostic28 as d
import exchange28 as e
import pack28 as p
import run28 as r
import vision28 as v


def toy(n=240):
    x = np.zeros(n)
    x[119] = 1
    data = {k:x for k in r.CPU if not k.startswith('q')}
    for w in v.WIDTHS:
        k = w//15
        y = np.zeros((2,n))
        y[:,80-k//2:160+k//2] = .95
        data['q'+str(w)] = y
    return data


class Geometry(unittest.TestCase):
    def test_fit(self):
        a = v.estimate([4,16,64],[[84]*2,[96]*2,[144]*2])
        self.assertTrue(a['reliable'])
        self.assertEqual((a['intercept'],a['beta']),(80.,1.))
        self.assertFalse(v.estimate([4,16],[[2]*2,[20]*2])['reliable'])
        self.assertFalse(v.estimate([4,16,64],[[84]*2,[96]*2,[210,80]])['reliable'])

    def test_bounds(self):
        for left in (0,4):
            for t,k in product(range(left,10),(1,2,3,5,10,50)):
                a,b = v.centered(left,10,t,k)
                self.assertTrue(left<=a<=t<b<=10 and b-a==min(k,10-left))

    def test_blind(self):
        z,log = r.execute('SOR',toy())
        self.assertEqual(len(log['objects']),1)
        self.assertEqual(log['objects'][0]['kind'],'long')
        self.assertEqual(log['objects'][0]['length'],80)
        for k in v.PRIMARY:
            self.assertTrue(np.isfinite(z[k]).all())
        self.assertEqual(np.count_nonzero(z['OBJECT_ONLY']),80)
        self.assertEqual(np.count_nonzero(z['POINT']>.5),1)

    def test_censor(self):
        data = toy()
        data['q960'][:,:80]=np.nan
        _,log = r.execute('SOR',data)
        self.assertEqual(log['objects'][0]['kind'],'uncertain')
        self.assertEqual(log['objects'][0]['right']-log['objects'][0]['left'],1)

    def test_unresolved(self):
        data = toy()
        for w in v.WIDTHS:
            k = w//15
            q = data['q'+str(w)]
            q[:] = 0
            q[:,119-k//2:120+k//2]=.95
        _,log = r.execute('SOR',data)
        self.assertEqual(log['objects'][0]['kind'],'unresolved')

    def test_missing(self):
        data = toy()
        for w in v.WIDTHS:
            data['q'+str(w)][:] = np.nan
        z,log = r.execute('SOR',data)
        self.assertFalse(log['objects'])
        np.testing.assert_equal(z['R28_LIFT'],data['W_RX'])
        np.testing.assert_equal(z['R28_MAP'],z['U_ONLY']*.5)

    def test_split(self):
        q = {w:np.zeros((2,30)) for w in v.WIDTHS}
        for a in q.values():
            a[:,4:22]=.8
            a[:,[6,19]]=.99
        u = np.zeros(30)
        u[[6,19]]=.99
        rows,strength = v.scan(q,u)
        self.assertEqual(len(v.objects(rows)),1)
        obj = v.split_control(rows,u)
        self.assertEqual(len(obj),2)
        self.assertLess(obj[0].right,obj[1].left)
        self.assertEqual(v.fields(obj,strength,30)[0][7],0)

    def test_reissue(self):
        x = np.array([9,9,6,5,4,3,2,1])
        y = v.promote(x,[0,0,0,0,0,0,1,1])
        np.testing.assert_equal(np.sort(y),np.sort(x))
        np.testing.assert_equal(y==9,x==9)
        self.assertGreater(y[-1],1)

    def test_no_old_rank_in_map(self):
        a = toy()
        b = dict(a,W_RX=-a['W_RX'],S=-a['S'],WIDE_RX=-a['WIDE_RX'])
        np.testing.assert_equal(r.execute('SOR',a)[0]['R28_MAP'],r.execute('SOR',b)[0]['R28_MAP'])

    def test_standalone_map(self):
        z = toy()
        full,_ = r.execute('SOR',z)
        pure,_ = r.execute('MAP',{k:z[k] for k in r.PURE})
        np.testing.assert_equal(pure['R28_MAP'],full['R28_MAP'])
        with self.assertRaises(ValueError):
            r.execute('MAP',z)
        self.assertEqual(np.count_nonzero(full['MAP_K']>.5),2)
        np.testing.assert_equal(full['MAP_FOUR'],pure['R28_MAP'])
        for key in ('HIST','LIFT_POINT','LIFT_OBS'):
            np.testing.assert_equal(np.sort(full[key]),np.sort(z['W_RX']))

    def test_probe_callback(self):
        frame = np.zeros((240,240,3),np.uint8)
        blank = np.ones((15,15,896))
        def encode(batch):
            self.assertEqual(batch.shape,(5,240,240,3))
            return [blank]*5
        log,scores = c.probe(frame,frame,7,encode,blank,np.zeros((8,15,15)))
        self.assertEqual(log['remote_before'],0)
        self.assertEqual(len(scores),5)

    def test_balance(self):
        out = v.balanced_four([(0,960,.95),(0,120,1),(1000,480,.99),(1700,120,.98)])
        self.assertEqual([z[1] for z in out],[960,480,120])

    def test_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            src,dst = Path(tmp)/'in.npz',Path(tmp)/'out.npz'
            np.savez(src,**toy())
            r.run('SOR',src,dst)
            with np.load(dst,allow_pickle=False) as z:
                self.assertTrue(json.loads(z['private_log'].tobytes())['objects'])
            with self.assertRaises(FileExistsError):
                r.run('SOR',src,dst)
            with self.assertRaises(ValueError):
                r.execute('SOR',dict(toy(),labels=np.zeros(240)))

    def test_bad_geometry(self):
        with self.assertRaises(ValueError):
            r.execute('SOR',dict(toy(),q60=np.ones((1,240))))
        with self.assertRaises(ValueError):
            r.execute('SOR',dict(toy(),q60=np.full((2,240),np.inf)))


class Isolation(unittest.TestCase):
    def test_oracles(self):
        _,log = r.execute('SOR',toy())
        obj = [v.Object28(**o) for o in log['objects']]
        y = np.zeros(240)
        y[117:121]=1
        u = np.zeros(240)
        self.assertEqual(d.p01(u,y)[1].sum(),4)
        for mode in ('3','3shuffle','4L','5'):
            self.assertEqual(np.count_nonzero(d.diagnostic_map(u,obj,y,mode)),4)
        self.assertEqual(list(d.errors(y,obj))[0][:3],(4,1,80))
        self.assertEqual(d.ledger_upper([[.2,.3]],[[False,False]]),(1,None))

    def test_gross(self):
        m = np.array([1,0,1,0],bool)
        n = np.array([0,0,1,1],bool)
        a = d.receipt([1,0,1,0],m,n)
        self.assertEqual((a['dense_lost'],a['single']['lost'],a['normal']),(1,1,1))

    def test_run_delta(self):
        for x in product([False,True],repeat=5):
            m = np.array(x)
            for i,j in product(np.flatnonzero(~m),np.flatnonzero(m)):
                z = m.copy()
                z[i],z[j]=True,False
                self.assertEqual(e.run_delta(m,[i],[j]),len(v.runs(z))-len(v.runs(m)))

    def test_payment(self):
        m = np.array([1,1,1,0,1,1,1,0,0,0],bool)
        f = np.zeros(len(m),bool)
        data = dict(base=m,priority=np.array([0,9,5,0,4,8,1,0,0,0]),fixed=f,parents=f,offers=[9,3])
        out,log = r.execute('D',data)
        self.assertEqual(log['pair']['entered'],2)
        self.assertEqual(log['single']['entered'],1)
        self.assertEqual(len(v.runs(out['pair'])),len(v.runs(m)))
        f[9] = True
        self.assertFalse(r.execute('D',data)[0]['free'][9])
        with self.assertRaises(ValueError):
            e.exchange(**dict(data,offers=[9,9]))

    def test_intervention(self):
        a = np.zeros((240,240,3),np.uint8)
        z = c.variants(a,a+1,7)
        np.testing.assert_equal(z['reinsert'],a)
        self.assertEqual(z['center'].sum(),16*240*3)
        self.assertFalse(a.any())
        self.assertEqual(c.grid(20,3,60),[])
        scores = {k:np.ones(15) for k in z}
        scores['center'][7]=0.
        self.assertEqual(c.contrasts(scores,7)['center_vs_sham'],1.)
        scores['reinsert'][3]=0
        with self.assertRaises(ValueError):
            c.contrasts(scores,7)

    def test_schedule(self):
        schedules = list(c.synthetic_schedule())
        self.assertEqual(len(schedules),24*3*18)
        self.assertEqual(len({r[:3] for r in schedules}),len(schedules))
        for _,_,task,t,segments in schedules:
            for a,b,sign in segments:
                self.assertTrue(0<=a<b<=15360 and sign in (-1,1))
            if task.startswith("pair"):
                self.assertEqual(segments[1][0]-segments[0][1],int(task[4:]))
            if task.startswith("plus"):
                self.assertTrue(segments[0][0]<=t<segments[0][1])

    def test_gallery(self):
        views = c.grid(15360,7680,960)
        starts = np.arange(0,15360,960)
        d,g = c.references(starts,960,views)
        self.assertTrue(d not in g and len(g)>=8)
        for i in [d]+g:
            self.assertTrue(all(starts[i]+960<=a or starts[i]>=b for a,b,_ in views))
        self.assertIsNone(c.references(starts[:8],960,views))
        with self.assertRaises(ValueError):
            c.references(np.arange(12),960,views)

    def test_entry(self):
        def item(t,c,kind):
            return v.Object28(t,t,t+1,c,kind,v.WIDTHS,1,1)
        q = [item(1,.8,'unresolved'),item(10,.99,'long'),item(2,.9,'short'),
             item(1200,.8,'long'),item(5,.95,'uncertain')]
        hit = c.query_objects(q)
        self.assertEqual(hit['long'].anchor,1200)
        self.assertEqual(e.offers28(q,np.zeros(2000)).tolist(),[2,1])
        self.assertEqual(e.offers28(q,np.zeros(2000),'uncertain').tolist(),[5])

    def test_reference(self):
        x = np.ones((15,15))
        g = np.stack([x*k for k in range(8)])
        np.testing.assert_allclose(c.distance(x,g),np.sqrt(15))
        z = c.drop_column([[1,1,.7],[.5,.6,.6]],[[0,0,1],[0,1,1]],1)
        self.assertTrue(np.isnan(z).sum()==4)


class Packing(unittest.TestCase):
    def setUp(self):
        self.data = {k:b'demo' for k in p.TEXT}
        self.data['manifest.json'] = json.dumps(dict(line='night28',exposed=True,deployment=False,
            privacy_reviewed=True,threshold=.71,zero_shot=True)).encode()
        self.data['locks.json'] = b'{"demo":1}'
        for t,h in p.TABLES.items():
            dst = io.StringIO()
            w = csv.DictWriter(dst,p.BASE+h.split())
            w.writeheader()
            arms = sorted(p.MAIN if t=='ranking' else p.JOBS if t=='jobs' else ['BASE28'])
            for arm in arms:
                mode = {'ranking':'NATIVE','quota':'LABEL_DIAGNOSTIC',
                        'ceilings':'LABEL_DIAGNOSTIC','exchange':'SHADOW'}.get(t,'META')
                w.writerow(dict(version='28.1',job='R28' if t=='ranking' else arm,
                           panel='All870',scope='primary',arm=arm,cell='all',protocol=mode,
                           expected=870,units=0,missing=870,status='NOT_RUN',reason='fixture'))
            self.data[t+'.csv']=dst.getvalue().encode()

    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'stage'
            root.mkdir()
            for k,v in self.data.items():
                (root/k).write_bytes(v)
            z = p.build(root,Path(tmp)/'dist')
            z.with_suffix('.zip.sha256').write_text('changed')
            with self.assertRaises(ValueError):
                p.verify(z)

    def test_refuse(self):
        p.check(self.data)
        for key,old,new in [('ranking.csv',b'R28_LIFT',b'R28_MAP'),
                            ('quota.csv',b'LABEL_DIAGNOSTIC',b'NATIVE'),
                            ('jobs.csv',b'870,0,870',b'870,0,0')]:
            with self.assertRaises(ValueError):
                p.check({**self.data,key:self.data[key].replace(old,new)})
        with self.assertRaises(ValueError):
            p.check({**self.data,'private.npz':b'demo'})


if __name__=='__main__':
    unittest.main()

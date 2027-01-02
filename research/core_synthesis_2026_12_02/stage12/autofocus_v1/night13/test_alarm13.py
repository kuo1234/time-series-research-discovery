"""Synthetic only: no scorer CLI, label adapter, private files or credentials."""
import unittest
import csv
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import alarm13 as a
from judge13 import reads, event_table
from metrics11 import evaluate
import alarm13_stats as stats


class Geometry(unittest.TestCase):
    def test_top_and_interpolation(self):
        x = np.array([1., 3., 3., 3., 0.])
        for k in range(len(x)+1):
            self.assertEqual(np.flatnonzero(a.top(x,k)).tolist(),
                             sorted(np.argsort(-x,kind='stable')[:k]))
        base = np.array([2., 2., 0., 0., 0.])
        for scale,expected in [(1.,.5),(200.,0.)]:
            b = np.array([1., 0., 1., 0., 0.])*scale
            h,mask,w = a.equal_boxes(base,b,a.top(b,2),2,1)
            self.assertEqual(w,expected)
            np.testing.assert_array_equal(mask,base>0)
            np.testing.assert_array_equal(h,base+w*(b-base))

    def test_splits_merges_and_degradation(self):
        y = np.zeros(140,bool)
        y[[0,2,139]] = True
        y[6:67] = y[70:132] = True
        m = y.copy()
        m[1] = m[5] = True
        m[16:25] = m[66] = m[70:132] = False
        t = a.Truth(y)
        ref = t.measure(y,y)
        r = t.measure(m,m)
        self.assertEqual(r['peaks'].tolist(),[0,5,25,139])
        row = t.compare(ref,r)
        self.assertEqual((row['edges'],row['tp11'],row['empty'],row['missed']),(5,3,0,1))
        self.assertEqual((row['merged_boxes'],row['split_events'],row['peak_normal']),(1,1,1))
        self.assertEqual((row['lost_long'],row['less_long'],row['drop_points_long']),(1,2,72))
        self.assertEqual((row['lost_peak_single'],row['lost_single']),(1,0))
        self.assertEqual((row['fragments_long'],row['max_gap_long']),(1,62))
        self.assertAlmostEqual(row['sum_iou_long'],41/61)
        self.assertEqual((row['start_abs_long'],row['end_abs_long']),(1,1))
        self.assertEqual((row['dense_merged'],row['dense_gap_alarms']),(1,1))

    def test_independent_oracles(self):
        rng = np.random.default_rng(13)
        for n in [1,60,61,222,3600]:
            for p in [0.,.02,.5,1.]:
                y = rng.random(n)<p
                x = rng.integers(0,5,n)
                m = rng.random(n)>.55
                t = a.Truth(y)
                r = t.measure(x,m)
                row = t.compare(t.measure(y,y),r)
                old = evaluate(y,dict(M2=y,A=m),dict(M2=a.runs(y)[:,0],A=r['peaks']))['A']
                for k in old.keys() & row.keys():
                    self.assertEqual(row[k],old[k],k)
                for k,v in event_table(y,m,r['peaks']).items():
                    if k!='length':
                        np.testing.assert_array_equal(r[k],v)
                for j,(lo,hi) in enumerate(a.runs(y)):
                    gaps = a.runs(~m[lo:hi])
                    self.assertEqual(r['gap'][j],max((b-l for l,b in gaps),default=0))
                    iou = max((max(0,min(hi,b)-max(lo,l))/(max(hi,b)-min(lo,l))
                               for l,b in a.runs(m)),default=0)
                    self.assertAlmostEqual(r['iou'][j],iou)

    def test_all_policies(self):
        rng = np.random.default_rng(13)
        n = 24200
        y = rng.random(n)>.99
        curves = dict(M2=rng.random(n),CAP240=np.zeros(n),W2=rng.random(n))
        rows = a.score_file(y,curves,{},[])
        self.assertEqual(len(rows),13*len(curves))
        for mode in ('Bi','CAP240'):
            for policy,alpha in zip(a.POLICIES,[.1,.01,.001,.1,.1]):
                masks,peaks = reads(curves,mode,alpha,policy=='points')
                old = evaluate(y,masks,peaks)
                for arm in curves:
                    r = rows[mode,policy,arm]
                    if policy=='boxes_points':
                        self.assertEqual((r['points'],r['boxes']),
                                         (old['M2']['points'],old['M2']['boxes']))
                    else:
                        for k in old[arm].keys() & r.keys():
                            self.assertEqual(r[k],old[arm][k],k)
        self.assertEqual(rows['RAW','a0.1','CAP240']['points'],0)
        self.assertEqual(rows['Bi','a0.1','CAP240']['two_stage'],1)
        self.assertEqual(rows['RAW','a0.1','CAP240']['two_stage'],0)
        with self.assertRaises(ValueError):
            a.score_file(y,dict(M2=np.full(n,np.nan)),{},[])

    def test_full_synthetic_prediction(self):
        from branches13 import predict,MAPS
        rng = np.random.default_rng(13)
        x = {k:rng.random(1200) for k in MAPS+['R6','R7']}
        x['boxes'] = np.array([[150,270]])
        curves,meta = predict(x)
        self.assertEqual(set(curves),set(a.ARMS))
        rows = a.score_file(np.zeros(1200,bool),curves,meta['diag'],[])
        self.assertEqual(len(rows),22*13)
        for r in rows.values():
            self.assertEqual(r['points'],r['normal'])
            self.assertEqual(r['boxes'],r['empty'])
            self.assertEqual(r['point_f1'],0)


class Summary(unittest.TestCase):
    def test_gate_before_open(self):
        from contextlib import chdir
        from unittest.mock import patch
        with self.assertRaises(ValueError):
            a.main('bad')
        with chdir(a.HERE), patch('score13.preflight',side_effect=ValueError('seal rejected')), \
                patch('score13.get') as get, patch('seal13.write') as write:
            with self.assertRaisesRegex(ValueError,'seal rejected'):
                a.main('0'*64)
            get.assert_not_called()
            write.assert_not_called()

    def test_cluster_pairing(self):
        from judge13 import source_ci
        src = ['b','a','a','c','a']
        c = stats.Clusters(src)
        v = np.array([1.,3.,4.,2.,-5.])
        old = source_ci(src,v)
        row = c.intervals(dict(n=np.ones(5),single=v),dict(n=np.ones(5),single=np.zeros(5)))
        s = row['single']
        np.testing.assert_allclose([s['lo'],s['hi']],old['ci'])
        np.testing.assert_allclose(s['loo'],old['loo'])
        self.assertAlmostEqual(s['delta'],old['delta'])
        self.assertAlmostEqual(s['drop_best_file'],.25)

    def test_public_aggregates(self):
        rng = np.random.default_rng(42)
        cases,meta = [],[]
        for i,source in enumerate(['PRIVATE_A','PRIVATE_A','PRIVATE_B','PRIVATE_C',None]):
            x = rng.random(300)
            y = np.zeros(len(x),bool)
            if source:
                y[0:61] = True
                y[[111,154,156]] = True
            cases.append(stats.pack(a.score_file(y,dict(M2=x,C_JOINT=y.astype(float)),{},[])))
            meta.append(dict(source=source,clean=not source,pilot=i==2,outside=i!=3))
        with TemporaryDirectory(dir=Path(__file__).parent) as root:
            out = Path(root)
            stats.publish(out,meta,cases)
            def read(name):
                op = gzip.open if name.endswith('.gz') else open
                with op(out/name,'rt',encoding='utf-8') as f:
                    rows = list(csv.DictReader(f))
                self.assertTrue(rows)
                self.assertNotIn('PRIVATE',str(rows))
                self.assertTrue(all({'panel','policy','arm','n','reference','status'}<=r.keys() for r in rows))
                return rows
            rows = read('alarm.csv.gz')
            sources = read('f1_source.csv')
            for row in rows:
                if row['panel']!='U350':
                    continue
                selected = [v for v in sources if all(v[k]==row[k] for k in ('panel','arm','mode','policy'))]
                self.assertEqual(len(selected),3)
                self.assertAlmostEqual(float(row['author_f1']),np.mean([float(v['author_f1']) for v in selected]))
                self.assertEqual(int(row['points']),sum(int(v['points']) for v in selected))
                if row['policy'] in a.ALPHAS:
                    self.assertGreaterEqual(float(row['author_oracle']),float(row['author_f1']))
                self.assertEqual(float(row['point_micro']),a.f1(*[int(row[k]) for k in ('tp_points','normal','fn_points')]))
            for r in read('events_paired.csv.gz'):
                self.assertEqual(int(r['hit']),int(r['kept'])+int(r['gain']))
                self.assertEqual(int(r['old']),int(r['kept'])+int(r['lost']))
                if r['kind']=='coverage' and r['size']=='long':
                    self.assertTrue(0<=float(r['long_iou'])<=1)
            read('source_ci.csv')
            read('leave_out.csv')
            read('clean.csv')
            self.assertIn('C_JOINT',(out/'decision.md').read_text(encoding='utf-8'))

    def test_whole_source_f1_and_rates(self):
        src = ['a','b','b','c']
        c = stats.Clusters(src)
        d = dict(edges=np.array([4,2,0,1]),empty=np.array([0,1,7,0]),
                 missed=np.array([0,4,0,0]),boxes=np.array([4,3,7,1]),n=np.ones(4))
        ref = dict(d,edges=np.zeros(4),missed=np.ones(4))
        rows = c.intervals(d,ref)
        idx = np.random.default_rng(13).integers(3,size=(10000,3))
        mac = np.array([1.,.25,1.])[idx].mean(1)
        rate = np.array([0,8,0])[idx].sum(1)/np.array([4,10,1])[idx].sum(1)
        for k,boot in [('author_f1',mac),('empty_rate',rate)]:
            r = rows[k]
            np.testing.assert_allclose([r['abs_lo'],r['abs_hi']],np.quantile(boot,[.025,.975]))
        self.assertEqual(rows['author_f1']['value'],.75)
        self.assertEqual(rows['author_f1']['drop_best_file'],.625)

    def test_zero_denominator_draws(self):
        c = stats.Clusters(['a','b','b'])
        d = dict(n=np.ones(3),empty=np.array([1,0,0]),boxes=np.array([2,0,0]))
        r = c.intervals(d,d)['empty_rate']
        self.assertTrue(0<r['valid_draws']<10000)
        self.assertEqual((r['abs_lo'],r['abs_hi'],r['lo'],r['hi']),(.5,.5,0.,0.))

    def test_patch_overlap_and_baseline_drift(self):
        y = np.arange(95)==60
        t = a.Truth(y,[60])
        m = np.arange(95)==59
        r = t.measure(m,m)
        row = t.compare(r,r)
        self.assertEqual(row['patch60_single'],0)
        self.assertEqual(row['within1_single'],1)
        self.assertEqual(row['lost_vs_d0_single'],1)
        with self.assertRaises(ValueError):
            a.score_file(y,dict(M2=m.astype(float)),{},[],prior={'empty':10})
        with self.assertRaises(ValueError):
            a.score_file(y,dict(M2=m.astype(float)),{},[],original=np.array([[0,1]]))


if __name__ == '__main__':
    unittest.main()

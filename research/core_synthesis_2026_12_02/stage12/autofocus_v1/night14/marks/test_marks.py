"""Synthetic only: python3 -B -m unittest discover -s marks."""
import itertools
import tempfile
import unittest
from pathlib import Path

import numpy as np

import marks14 as m
from batch14 import allocate
import mark_stats as stats
from curves14 import predict
from supplement14 import supplement
from test14 import fixture


def sample(clean=False):
    x = fixture()
    z, meta = predict(x)
    ext = supplement(x,z,meta,.9995)[1]
    y = np.zeros(len(x['ink']), bool)
    if not clean:
        y[[0, 143, 145, 147, 200, 510, 3199]] = True
        y[710:780] = True
    quota = {} if clean else dict.fromkeys(m.RULES, 25)
    return y, meta, [] if clean else [510, 740], quota, ext, x


class Geometry(unittest.TestCase):
    def setUp(self):
        y = np.zeros(400, bool)
        y[[0, 5, 60, 62, 265, 300, 399]] = True
        y[125:195] = True
        y[250:253] = True
        self.t = m.Truth(y, [[250, 270]], 240, [250, 260])

    def test_append(self):
        a = self.t.measure([0, 125, 190, 250, 260, 265, 300, 398])
        r = a.row
        self.assertEqual((r['sent'], r['normal'], r['repeats'], r['old_events']), (8, 2, 1, 3))
        self.assertEqual((r['repeated_d0'], r['inside_fix_single'], r['new_single'],
                          r['outside_single'], r['d0_added_single']), (2, 1, 1, 2, 3))
        self.assertEqual((r['near1'], r['near2'], r['same_patch']), (4, 4, 4))
        self.assertEqual(r['union5'], 6*5+3+4)
        b = self.t.measure([5, 190, 250, 260])
        p = self.t.compare(b, a)
        self.assertEqual((p['new_single_gain'], p['new_single_lost'], p['new_single_net']), (1, 1, 0))
        self.assertEqual(p['old_long_lost'], 0)
        for illegal in [[0, 0], [-1], [400], [3.5]]:
            with self.assertRaises(ValueError):
                self.t.measure(illegal)

    def test_windows(self):
        w = self.t.windows([61, 0, 122])
        a = self.t.measure([5, 60, 62, 125, 190])
        # A point outside the union must fail even when the file index is legal.
        with self.assertRaises(ValueError):
            w.grid(a)
        a = self.t.measure([5, 60, 62, 125])
        g = w.grid(a)
        self.assertEqual((g[0]['isolated_hit'], g[1]['dense_hit'], g[1]['dense_all']), (1, 2, 0))
        for bad in [[0, 60], [180], [-1], [340], [0, 0]]:
            with self.assertRaises(ValueError):
                self.t.windows(bad)

    def test_capacity_with_adjacent_windows(self):
        singles = [[0, 4, 58, 60], [62, 65, 100, 103, 106, 109, 112]]
        for gap, reserve in itertools.product((2, 3), (0, 2, 5)):
            best = 0
            for bits in itertools.product([0, 1], repeat=11):
                take = list(itertools.compress(sum(singles, []), bits))
                counts = [sum(p in w for p in take) for w in singles]
                if (sum(max(reserve, n) for n in counts) <= 10
                        and all(b-a >= gap for a, b in zip(take, take[1:]))):
                    best = max(best, len(take))
            self.assertEqual(m.spaced_cap(singles, gap, reserve), best)


class Sampling(unittest.TestCase):
    def test_refit_allocations_and_copies(self):
        keys = list('abcde')
        groups = np.array([0, 0, 0, 1, 2])
        weights = np.array([[1,1,1], [2,0,1], [0,1,2], [0,0,3], [0,0,0]])
        cap = np.array([0, 3, 20, 940, 70])
        demand = np.array([0, 1, 40, 120, 1])
        for reserve in (0, 3):
            for sl, slots, extra in stats.refit(keys, cap, demand, reserve, groups, weights):
                for i, w in enumerate(weights[sl]):
                    c = {(k,j): c for k,c,g in zip(keys, cap, groups) for j in range(w[g])}
                    plan = {(k,j): min(c[k,j], reserve) for k,j in c}
                    for _ in range(sum(min(x, 25) for x in c.values())-sum(plan.values())):
                        def priority(pair):
                            k,j = pair
                            return (-max(1,demand[keys.index(k)])/(1+plan[pair]-reserve),
                                    stats.tie(k), j)
                        p = min((p for p in c if plan[p] < c[p]), key=priority)
                        plan[p] += 1
                    if np.all(w == 1):
                        z = allocate(dict(zip(keys,cap)), dict(zip(keys,demand)),
                                     sum(min(n,25) for n in cap), reserve)
                        self.assertEqual(list(z.values()), slots[i].tolist())
                    for p, n in plan.items():
                        k, j = p
                        q = keys.index(k)
                        self.assertEqual(n, slots[i,q]+int(j < extra[i,q]))

    def test_ratio(self):
        src = ['a', 'a', 'b', 'c']
        study = stats.Study(src, draws=100)
        data = dict(sent=np.array([10,10,0,5]), new_single=np.array([3,2,0,1]))
        base = dict(sent=np.array([1,2,0,2]), new_single=np.array([1,0,0,2]))
        ci, dropped, worst = study.pair(data, base, 'per100_single')
        self.assertAlmostEqual(ci['delta'], 24-60)
        self.assertAlmostEqual(ci['equal_source'], (25-100/3+20-100)/2)
        self.assertTrue(ci['valid_draws'] < 100)
        self.assertEqual(len(dropped), 4)
        self.assertEqual(len(worst), 3)
        _,_,cost = study.pair(data,base,'sent')
        self.assertEqual(cost[0]['delta'],9)

    def test_refit_prefix_totals(self):
        keys = list('abc')
        capacity = {'a':60,'b':50,'c':8}
        demand = {'a':40,'b':20,'c':50}
        quota = allocate(capacity,demand,58,3)
        study = stats.Study(keys,draws=100)
        data = []
        for i,k in enumerate(keys):
            sent = np.arange(capacity[k]+1)
            data.append(dict(key=k,capacity=capacity[k],peaks=demand[k],quota={'peaks_3':quota[k]},
                             prefix={'sent':sent,'normal':sent//(i+1)}))
        fresh = study.reallocate(data,'peaks_3')
        for i,w in enumerate(study.w[study.draws:],study.draws):
            kept = [k for k,z in zip(keys,w) if z]
            limit = sum(min(25,capacity[k]) for k in kept)
            plan = allocate({k:capacity[k] for k in kept},{k:demand[k] for k in kept},limit,3)
            self.assertEqual(fresh['sent'][i],limit)
            self.assertEqual(fresh['normal'][i],sum(n//(keys.index(k)+1) for k,n in plan.items()))


class Pipeline(unittest.TestCase):
    def test_all_prefixes(self):
        result = m.evaluate(*sample())
        row = result.rows['context.5','ink_g3_r0']
        self.assertEqual(row['sent'], 25)
        self.assertEqual(result.paired['context.5','ink_g3_r0','ink_g3_r5']['sent_delta'], 0)
        self.assertEqual(result.rows['context.3','ink_g3_r0']['sent'], 15)
        self.assertEqual(result.rows['context.1','S_g2_r0']['sent'], 5)
        p = result.paired[m.PRIMARY]
        self.assertEqual(p['dense_all_gain']-p['dense_all_lost'],
                         row['dense_all']-result.rows['context.5','ink_g3_r5']['dense_all'])
        self.assertEqual(result.rows['ranked','mix']['d0_added_single'], 2)
        self.assertEqual(result.rows['matched','S']['sent'], result.rows['matched','mix']['sent'])
        fx,eq = (result.paired[p,'mix','S'] for p in ('outside','matched'))
        self.assertEqual(fx['new_single_net'],eq['new_single_net']+fx['extra_single_net'])
        self.assertEqual(fx['normal_delta'],eq['normal_delta']+fx['extra_normal_delta'])
        for key, row in result.rows.items():
            c = result.capacity[key]
            self.assertTrue(c['free'] >= c['eligible'] >= c['gated'] >= c['spaced'] >= row['outside_single'])
        self.assertEqual(result.batch['prefix']['new_single'][25], result.rows['batch','fixed']['new_single'])

    def test_errors(self):
        y, meta, d, q, ext, x = sample()
        with self.assertRaises(ValueError):
            m.evaluate(y,meta,d,dict(q, fixed=23),ext,x)
        ext['matched']['mix'].append(1)
        with self.assertRaises(ValueError):
            m.evaluate(y,meta,d,q,ext,x)
        ext['matched']['mix'].pop()
        ext['prefix']['1']['single']['arms']['ink_g3_r0'][0] = -1
        with self.assertRaises(ValueError):
            m.evaluate(y,meta,d,q,ext,x)

    def test_empty_mix_and_fill(self):
        y,_,d,q,_,x = sample()
        x['ink'].fill(0)
        z,meta = predict(x)
        ext = supplement(x,z,meta,.9995)[1]
        result = m.evaluate(y,meta,d,q,ext,x,[[508,513],[738,743]])
        self.assertEqual(result.rows['matched','ink']['sent'],0)
        self.assertEqual(result.rows['batch','fixed']['fill'],25)
        self.assertEqual(result.rows['dynamic','calibrated']['zero_files'],1)
        self.assertEqual(result.rows['batch','fixed']['d0_plus_long'],1)
        self.assertEqual(result.base['d0_union'],10)
        meta['short']['batch_prefix'][0:2] = meta['short']['batch_prefix'][1::-1]
        with self.assertRaises(ValueError):
            m.evaluate(y,meta,d,q,ext,x)

    def test_public_tables(self):
        import verify_marks
        real = m.evaluate(*sample())
        clean = m.evaluate(*sample(clean=True))
        report = m.Report()
        for i in range(4):
            prior = dict(source='synthetic-source-'+str(i),clean=False,pilot=i==0,outside=i<2)
            report.add('synthetic-key-'+str(i), prior, real)
        report.add('synthetic-clean',dict(clean=True),clean)
        panels = dict(U350=4,U279=2,OTHER71=2,OMIT30=3,CLEAN16=1)
        targets = {k:4*real.rows[k]['new_single'] for k in verify_marks.TARGETS}
        with tempfile.TemporaryDirectory(dir=m.HERE) as dest:
            dest = Path(dest)
            report.export(dest,targets,draws=30)
            verify_marks._verify(dest,panels,targets,30,4)
            for path in dest.iterdir():
                self.assertNotIn('synthetic-',path.read_text())
            p = dest/'marks.csv'
            rows = p.read_text().splitlines()
            i = rows[0].split(',').index('normal')
            values = rows[1].split(',')
            values[i] = str(int(values[i])+1)
            rows[1] = ','.join(values)
            p.write_text('\n'.join(rows)+'\n')
            with self.assertRaises(ValueError):
                verify_marks._verify(dest,panels,targets,30,4)


if __name__ == '__main__':
    unittest.main()

"""In-memory fixtures only. Run with python -B -m unittest test_replay_public."""
import unittest
from unittest.mock import patch
import hashlib

import numpy as np
import pandas as pd

import replay_public as replay


class ReplayTest(unittest.TestCase):
    def test_group_draws_and_file_weighting(self):
        # Three sources, six files. First column is the sum of file differences.
        sums, n = np.array([.5, -.2, .1]), np.array([3, 1, 2])
        plan = replay.Draws(['a', 'b', 'c'])
        point, lo, hi, by, drop, valid = plan.stats(sums, n)
        draws = np.random.Generator(np.random.PCG64(4218402)).integers(3, size=(10000, 3))
        samples = [100 * sum(sums[i]) / sum(n[i]) for i in draws]
        np.testing.assert_allclose([lo, hi], np.percentile(samples, [2.5, 97.5]))
        np.testing.assert_allclose(by, 100 * sums / n)
        np.testing.assert_allclose(drop, [-100 / 30, 12, 7.5])
        self.assertAlmostEqual(point, 100 * .4 / 6)
        self.assertEqual(valid, 10000)

    def test_max_after_pooling_and_subset(self):
        # The first two files prefer opposite thresholds. Removing one changes the winner.
        data = []
        for tp in ([5, 0, 1], [0, 4, 0], [0, 0, 1]):
            data.append(pd.DataFrame({'TP': tp, 'FP': [0]*3, 'FN': [max(tp)-x for x in tp]}))
        frames = [pd.DataFrame([t.iloc[i] for t in data], index=list('xyz')) for i in range(3)]
        groups = pd.Series(['a', 'a', 'b'], index=list('xyz'))
        np.testing.assert_allclose(replay.f1(frames, groups), [10/14, 1])
        np.testing.assert_allclose(replay.f1(frames, groups.drop('x')), [1, 1])

    def test_u_fixture(self):
        # Entirely fabricated. Each file has one event per width, perfectly detected
        # at each threshold. Every paired and leave-one-out difference must be zero.
        keys = [f'u{i:04d}' for i in range(1,351)]
        digest = hashlib.sha256('\n'.join(keys[:71]).encode()).hexdigest()
        ro = [dict(key=k, order=i+1, dataset=f'g{i%2+21 if i<71 else i%21:02d}',
                   U350='1', U279=str(int(i>=71)), frozen71=str(int(i<71)), two_class='1',
                   T=200, n_positive=64) for i,k in enumerate(keys)]
        x = dict.fromkeys(replay.COUNTS + replay.TRANS, 0)
        x.update(events=3, alerts=3, TP=3, covered=3, exact=3, tp11=3, inside=64, normal_points=136)
        for b,n in zip(replay.BINS,[1,1,1,2,3]):
            for v in ('N','C','E','ex_both','cov_both'):
                x[b+'_'+v] = n
        methods = [replay.N, replay.C]
        risk = [dict(x, level='file', key=k, method=m, alpha=a)
                for k in keys for m in methods for a in replay.ALPHA]
        tables = dict(roster=ro, risk=risk,
            series=[dict(key=k,method=m,alpha='',status='OK',value='0.5') for k in keys for m in methods],
            matched_k=[dict(x,key=k,scored=m,K=3,n_orig=3,dropped=0,K_zero=0,alpha='0.1',
                            side='method' if m==replay.C else 'ref') for k in keys for m in methods],
            swap_peaks=[dict(x,key=k,segments_from=m,peaks_from=p,mask_sha256='a'*64,n_segments=3,
                             segment_points=64,common_segments=3,peaks_changed=0,dist_sum=0,dist_none=0,alpha='0.1')
                        for k in keys for m in methods for p in methods], paired=[],drop_one=[])
        decision = dict(missing=[],decision='NO_STABLE_DOUBLE_WIN',U={'stable_both':False})
        for name, sub in [('U350',ro),('U279',ro[71:])]:
            n = len(sub)
            names = sorted(set(row['dataset'] for row in sub))
            g = len(names)
            for group in names+['ALL']:
                mass = n if group=='ALL' else sum(row['dataset']==group for row in sub)
                risk.extend(dict({k:v*mass for k,v in x.items()},level='ALL' if group=='ALL' else 'group',
                                 group=group,scope=name,method=m,alpha='0.1') for m in methods)

            def pair(metric, val, mode='fixed', kind='count', denominator=None):
                unit = 'count' if kind=='count' else 'pp'
                base = dict(scope=name,metric=metric,unit=unit,mode=mode,kind=kind,
                            alpha='' if mode in ('max','rank') else '0.1',
                            weight=dict(count='total',file_mean='equal_file',ratio='pooled_ratio',author='equal_group')[kind])
                values = {k+'_'+unit:0 for k in ('delta','lo','hi','drop_min','worst_delta')}
                tables['paired'].append(dict(base,**values,denominator=denominator,left_value=val,right_value=val,
                    n_common=n,n_total=n,n_left=n,n_right=n,n_two_class=n,n_error=0,complete=True,draws=10000,
                    draws_valid=10000,n_groups=g,n_groups_valid=g,drop_all_finite=True,positive=False,win=0,tie=g,
                    loss=0,worst_group=names[0],drop_min_group=names[0]))
                tables['drop_one'].extend(dict(base,removed=grp,removed_units=1,**{'group_delta_'+unit:0,
                        'delta_after_removal_'+unit:0}) for grp in names)

            pair('VUS-PR',.5,'rank','file_mean')
            for metric in ('author_F1','match_F1'):
                pair(metric,1,'fixed','author')
                pair(metric+'max',1,'max','author')
            pair('FPR',0,kind='ratio',denominator=136*n)
            for b in replay.BINS:
                for k in ('cover_rate','exact_rate'):
                    pair(b+'_'+k,1,kind='ratio',denominator=x[b+'_N']*n)
            for k in ['FP','outside','FN','missed_all','empty','alerts','pulses_hit','pure_normal_alerted']+replay.HITS:
                pair(k,x[k]*n)
            for k in ['FP','outside','FN']+replay.HITS:
                pair('matchedK_'+k,x[k]*n,'matched_K')
            primary = dict(delta_pp=0,lo_pp=0,hi_pp=0,drop_min_pp=0,drop_min_group=names[0],complete=True,
                           positive=False,draws_valid=10000)
            items = {b+'_'+k:dict(delta=0,N=n,ok=True) for b in replay.WIDTHS for k in ('covered','exact')}
            items.update(FN=dict(delta=0,ok=True),missed_all=dict(delta=0,ok=True))
            decision['U'][name] = dict(V=primary,F1=primary,L=dict(items=items,ok=True,zero_denominator=[]),
                                      R=dict(delta_FP=0,delta_outside=0,delta_FP_matched=0,ok=False))
        fake = {k:pd.DataFrame(v) for k,v in tables.items()}
        freeze = {'u':{'U279_exclude_keys_sha256':digest}}
        with patch.object(replay,'read_tables',return_value=fake), patch('builtins.print'):
            replay.verify_u(replay.Path('fixture'), decision, freeze)
            fake['paired'].loc[0,'hi_pp'] = 1
            with self.assertRaisesRegex(ValueError,'hi_pp'):
                replay.verify_u(replay.Path('fixture'), decision, freeze)
            fake['swap_peaks'] = fake['swap_peaks'].iloc[1:]
            with self.assertRaisesRegex(ValueError,'incomplete'):
                replay.verify_u(replay.Path('fixture'), decision, freeze)

    def test_reject_bad_or_missing_values(self):
        for bad in ({}, {'x': 'nan'}, {'x': 'inf'}, {'x': '0.26'}):
            with self.assertRaises((KeyError, ValueError)):
                replay.compare(bad, {'x': .25}, 'fixture')
        with self.assertRaises(ValueError):
            replay.index(pd.DataFrame({'key': ['a', 'a']}), ['key'], ['a', 'b'])


if __name__ == '__main__':
    unittest.main()

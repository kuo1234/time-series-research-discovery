"""Independent, read-only replay from extracted public tables. Python, NumPy and pandas.

python -B code/replay_public.py PUBLIC [--include-u]
Default: both synthetic splits. Opt in to U only after the final decision is published.
The inputs are per-file scores and counts; this cannot verify the original scoring of signals.
"""
import argparse
import hashlib
import json
import math
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

N, C, G, S = 'N0', 'ctx_flank', 'ctx_center', 'ctx_swap'
ALPHA = ['0.1', '0.01', '0.001']
WIDTHS = ['one', 'two60', 'long']
BINS = WIDTHS + ['short', 'all']
HITS = [b+'_'+v for b in BINS for v in 'CE']
COUNTS = ('events alerts TP FP FN covered exact repeated tp11 fp11 fn11 inside outside normal_points '
          'missed_all empty pure_normal pure_normal_alerted pure_normal_FP split_events long_split '
          'merged_alarms shared_events pulses_N pulses_hit').split() + HITS + [b+'_N' for b in BINS]
TRANS = [b+'_'+k+'_'+t for b in BINS for k in ('cov', 'ex') for t in ('both', 'new', 'lost', 'neither')]
TRANS += [b+'_ex_lost_'+t for b in BINS for t in ('no_alarm', 'peak_moved')]


def require(ok, label):
    if not np.all(ok):
        raise ValueError(label)


def compare(row, expected, label):
    for k, v in expected.items():
        x = row[k]
        where = f'{label}.{k}'
        if isinstance(v, dict):
            compare(x, v, where)
            continue
        if isinstance(v, (bool, np.bool_)):
            ok = str(x) == str(v)
        elif isinstance(v, (int, float, np.number)):
            # Public CSV export round-trips floats. Counts and flags remain exact.
            ok = not isinstance(x, bool) and math.isclose(float(x), v, rel_tol=0,
                    abs_tol=0 if isinstance(v, (int, np.integer)) else 2e-11)
        else:
            ok = x == v
        require(ok, f'{where}: published {x!r}, replay {v!r}')


def index(frame, columns, keys):
    x = frame.set_index(columns, verify_integrity=True)
    require(set(x.index) == set(keys), f'incomplete or unexpected keys: {columns}')
    return x.sort_index()


class Draws:
    """Direct indexing with replacement. A unit is a source, or one base within a family."""
    def __init__(self, names, size=None):
        self.names, self.size = names, size or 1
        rng = np.random.Generator(np.random.PCG64(6122103 if size else 4218402))
        g = len(names)
        self.draw = (np.hstack([i*size + rng.integers(size, size=(10000, size)) for i in range(g)])
                     if size else rng.integers(g, size=(10000, g)))

    def stats(self, sums, denominator=None):
        def total(a):
            a = np.asarray(a, float)
            groups = a.reshape(len(self.names), self.size).sum(1)
            return np.r_[a.sum(), a[self.draw].sum(1), groups, a.sum()-groups]
        x = total(sums)
        if denominator is not None:
            n = total(denominator)
            x = np.divide(x*100, n, out=np.full_like(x, np.nan), where=n > 0)
        boot = x[1:10001]
        boot = boot[np.isfinite(boot)]
        lo, hi = np.percentile(boot, [2.5, 97.5], method='linear')
        by, drop = np.split(x[10001:], 2)
        return x[0], lo, hi, by, drop, len(boot)


def f1(frames, groups, columns=('TP', 'FP', 'FN'), fixed=False):
    values = []
    for frame in frames[:1] if fixed else frames:
        tp, fp, fn = frame.loc[groups.index, list(columns)].groupby(groups, sort=True).sum().values.T
        den = 2*tp + fp + fn
        values.append(np.divide(2*tp, den, out=np.zeros(len(tp)), where=den > 0))
    return np.max(values, axis=0)


def mechanism(pairs, design, decision):
    methods = [(N, 'P')] + list(product((C, G, S), ('new', 'mixed')))
    units = [f'{i}:{j}' for i in range(4) for j in range(design.size)]
    cells = list(product(units, ['X', 'Y'], ['1', '7'], ['extra', 'missing']))
    cols = ['unit', 'background', 'width', 'direction']
    index(pairs, cols+['method', 'layer'], [a+b for a,b in product(cells, methods)])
    require((pairs.query_identical_across_banks == '1') & (pairs.centre_multiset_equal == '1'), 'M identity')
    pulse = pairs.direction == 'extra'
    require((pairs.has_pulse == pulse.astype(int).astype(str)) &
            (pairs.canonical_query == pairs.background + pairs.has_pulse), 'M query')
    require(pairs.anomalous_bank.isin(['bank0','bank1']) & pairs.normal_bank.isin(['bank0','bank1']), 'bank id')
    for bank in ('bank0', 'bank1'):
        anomalous = (pairs.background == 'X') ^ pulse
        require((pairs.anomalous_bank == bank) == (pairs[bank+'_name'] == np.where(anomalous, '甲', '乙')), 'M bank')
        require((pairs.anomalous_bank == bank) == (pairs.normal_bank != bank), 'M bank pairing')
    delta = pairs.z_anomalous.astype(float) - pairs.z_normal.astype(float)
    score = np.where(delta > 1e-7, 1., np.where(delta < -1e-7, 0., .5))
    require(np.isfinite(delta) & (abs(delta-pairs.delta.astype(float)) < 2e-14) &
            (score == pairs.score.astype(float)) & ((score == .5) == pairs.tie.astype(int)), 'M delta/score')
    t = pairs[pairs.layer == 'new'].copy()
    t['acc'] = 100*pd.Series(score, index=pairs.index)
    scales = t.z_normal.astype(float).groupby(t.method).median()
    require(scales > 0, 'M scales')
    scale = t.method.map(scales)
    t['margin'] = delta.loc[t.index]/scale
    require((abs(scale-t.scale.astype(float)) < 2e-14) &
            (abs(t.margin-t.delta_std.astype(float)) < 2e-11), 'M standardisation')
    results = {}
    for d in ('extra', 'missing'):
        base = t[t.direction == d].groupby(['unit','method'])[['acc','margin']].mean().unstack().loc[units]
        a, z = base.acc, base.margin
        stats = {}
        for name, v in {'acc_C':a[C], 'acc_G':a[G], 'acc_S':a[S], 'C-G':a[C]-a[G], 'C-S':a[C]-a[S],
                        'std_C-G':z[C]-z[G], 'std_C-S':z[C]-z[S]}.items():
            mean, low, high, _, drop, valid = design.stats(v, np.full(len(v), 100))
            stats[name] = dict(delta=mean, lo=low, hi=high, drop_min=min(drop), draws_valid=valid, complete=True)
        old = {'accuracy_C>0.5':a[C].mean()>50, 'accuracy_C>accuracy_G':stats['C-G']['delta']>0,
               'accuracy_C>accuracy_S':stats['C-S']['delta']>0}
        amended = {'accuracy_C>0.5':a[C].mean()>50, 'std_C-G>0':stats['std_C-G']['delta']>0,
                   'std_C-S>0':stats['std_C-S']['delta']>0}
        results[d] = dict(n_bases=len(units), n_queries=4*len(units), stats=stats, conditions=amended,
                          passed=all(amended.values()), v1_reference_conditions=old, v1_reference_pass=all(old.values()))
        print('M', d, 'accuracy % C/G/S', *a[[C,G,S]].mean(), 'standardized C-G/C-S (point, 95% CI)',
              *[(float(stats[k]['delta']),float(stats[k]['lo']),float(stats[k]['hi'])) for k in ('std_C-G','std_C-S')])
    passed = all(r['passed'] for r in results.values())
    old_pass = all(r['v1_reference_pass'] for r in results.values())
    compare(decision, dict(gate_version='v1.1', scales=scales.to_dict(), directions=results,
                           passed=passed, v1_reference_pass=old_pass), 'M')
    print('M v1:', old_pass, 'v1.1:', passed)
    return passed


def read_tables(folder, synthetic):
    names = ['roster', 'series', 'risk', 'matched_k', 'swap_peaks', 'paired', 'drop_one']
    if synthetic:
        names.append('pairs')
    tables = {}
    for name in names:
        path = folder/(name + ('.csv.gz' if name == 'series' else '.csv'))
        require(not path.is_symlink() and not folder.is_symlink(), 'symlink in package')
        t = pd.read_csv(path, dtype=str, keep_default_na=False)
        require(set(t.stage) == ({'dev','confirm'} if synthetic else {'U'}), name+' stages')
        if 'direction' in t and name != 'pairs':
            t = t[t.direction == 'Bi']
        if name == 'series':
            t = t[(t.metric == 'VUS-PR') & (t['mode'] == 'rank') & t.method.isin([C,N])]
        if name == 'risk':
            t = t[t.method.isin([C,N])]
        if name in ('paired', 'drop_one', 'matched_k'):
            t = t[(t.method == C) & (t.ref_method == N)]
        if name in ('paired', 'drop_one'):
            t = t[t['mode'] != 'oracle']
        tables[name] = t
    return tables


def counts(t, fields):
    x = t[fields].astype(float)
    require(np.isfinite(x) & (x >= 0) & (x == np.floor(x)), 'invalid counts')
    return x.astype('int64')


def identities(x, ref=None, swap=False):
    require((x.FN == x.events-x.covered) & (x.repeated == x.TP-x.covered) & (x.FP <= x.alerts) &
            (x.tp11 == x.events-x.fn11) & (x.tp11 == x.alerts-x.fp11) & (x.outside <= x.normal_points) &
            (x.missed_all == ((x.events>0) & (x.covered==0))) & (x["empty"] == (x.alerts==0)) &
            (x.events == x.all_N) & (x.covered == x.all_C) & (x.exact == x.all_E), 'risk identities')
    for v in 'NCE':
        require((x['short_'+v] == x['one_'+v]+x['two60_'+v]) &
                (x['all_'+v] == x['short_'+v]+x['long_'+v]), 'width totals')
    for b in BINS:
        n = x[b+'_N']
        require((x[b+'_E'] <= x[b+'_C']) & (x[b+'_C'] <= n), b+' hit bounds')
        if ref is None:
            continue
        require(n == ref[b+'_N'], b+' denominator')
        for v, kind in [('E','ex')] if swap else [('E','ex'),('C','cov')]:
            both, new, lost, neither = [x[f'{b}_{kind}_{s}'] for s in ('both','new','lost','neither')]
            require((both+new == x[b+'_'+v]) & (both+lost == ref[b+'_'+v]) &
                    (both+new+lost+neither == n), b+' '+kind+' transitions')
        require(x[b+'_ex_lost'] == x[b+'_ex_lost_no_alarm']+x[b+'_ex_lost_peak_moved'], b+' losses')


def files(t, roster):
    keys = roster.index
    s = index(t['series'], ['method','key'], product([N,C], keys))
    require(s.alpha == '', 'rank alpha')
    two = roster.two_class == '1'
    risk = t['risk']
    risk = index(risk[risk.level == 'file'], ['method','alpha','key'], product([N,C], ALPHA, keys))
    mk = index(t['matched_k'], ['scored','key'], product([N,C], keys))
    sw = index(t['swap_peaks'], ['segments_from','peaks_from','key'], product([N,C], [N,C], keys))
    require((mk.alpha == '0.1').all() and (sw.alpha == '0.1').all(), 'operating point')
    scores, frames, matched, swaps = {}, {}, {}, {}
    for m in (N,C):
        a = s.loc[m].loc[keys]
        require((a.status == np.where(two,'OK','NO_POSITIVE')) & ((a.value != '') == two), 'VUS completeness')
        scores[m] = a.loc[two,'value'].astype(float)
        require(scores[m].between(0,1), 'VUS range')
        frames[m] = [counts(risk.loc[(m,al),:].loc[keys], COUNTS+TRANS) for al in ALPHA]
        for i, x in enumerate(frames[m]):
            identities(x, frames[N][i])
            require(x.normal_points == roster['T'].astype(int)-roster['n_positive' if 'dataset' in roster else 'n_label_points'].astype(int), 'normal points')
            require(x.pulses_N == np.where(two,0,12), 'D0 pulse denominator')
            require((x.events > 0) == two, 'positive event denominator')
            if 'variant' in roster:
                for width in WIDTHS:
                    require(x[width+'_N'] == roster['events_'+width].astype(int), 'D width count')
            require(x.pulses_hit <= x.pulses_N, 'D0 pulses')
    k = np.minimum(frames[N][0].alerts, frames[C][0].alerts)
    for m in (N,C):
        native = frames[m][0]
        a = mk.loc[m].loc[keys]
        require(a.side == ('method' if m == C else 'ref'), 'K side')
        y = matched[m] = counts(a, COUNTS+['K','K_zero','dropped','n_orig'])
        identities(y)
        require((y.K == k) & (y.K_zero == (k==0)) & (y.alerts == k) & (y.n_orig == native.alerts) &
                (y.dropped == native.alerts-k) & (y.FP <= native.FP) & (y.outside <= native.outside), 'matched K')
        require(y[[b+'_N' for b in BINS]] == native[[b+'_N' for b in BINS]], 'K denominator')
        require(y[HITS] <= native[HITS], 'K hits exceed native')
        for p in (N,C):
            a = sw.loc[(m,p),:].loc[keys]
            y = swaps[m,p] = counts(a, COUNTS+[v for v in TRANS if '_ex_' in v]+[
                'n_segments','segment_points','common_segments','peaks_changed','dist_sum','dist_none'])
            identities(y, native, swap=True)
            same = [v for v in COUNTS if m == p or (v != 'exact' and not v.endswith('_E'))]
            require(y[same] == native[same], 'swap changed fixed quantities')
            mask = sw.loc[(m,m),:].loc[keys].mask_sha256
            require((a.mask_sha256 == mask) & mask.str.fullmatch('[0-9a-f]{64}') &
                    (y.n_segments == native.alerts) & (y.segment_points == native.inside+native.outside) &
                    (y.peaks_changed <= (0 if m == p else native.alerts)), 'swap segments')
            require(y.common_segments == swaps[N,N].common_segments, 'swap common segments')
            require((y.all_ex_lost_no_alarm == 0) & (y.all_ex_lost <= y.peaks_changed) &
                    (y.all_ex_new <= y.peaks_changed), 'swap transition bounds')
    return scores, frames, matched, swaps


def scope(t, data, groups, units, design, name):
    scores, frames, matched, swaps = data
    keys = groups.index
    synth = name == 'D'
    paired = t['paired']
    rows = paired[paired.scope == name].set_index('metric', verify_integrity=True)
    drops = t['drop_one']
    drops = drops[drops.scope == name].set_index(['metric','removed'], verify_integrity=True)
    ranked = keys.intersection(scores[C].index)
    n = len(keys)
    print(name, n, 'files,', len(ranked), 'ranked;', len(design.names), 'groups')

    def pool(series):
        return series.groupby(units).sum().reindex(units.unique()).to_numpy(float)

    def check(metric, left, right, den=None, mode='fixed', kind='count'):
        # Pooled denominators (files, sources, events or normal points) are identical on both sides.
        unit = 'count' if den is None else 'pp'
        divisor = 1 if den is None else den.sum()
        require(divisor > 0, metric+' denominator')
        lv, rv = left.sum()/divisor, right.sum()/divisor
        difference = pool(scores[C].loc[ranked]-scores[N].loc[ranked]) if mode == 'rank' else left-right
        delta, lo, hi, by, drop, valid = design.stats(difference, den)
        weight = {'file_mean':'equal_file','count':'total','ratio':'pooled_ratio','author':'equal_group'}[kind]
        positive = bool(delta>0 and lo>0 and min(drop)>0 and np.isfinite(drop).all() and valid==10000)
        common = len(ranked) if mode == 'rank' else n
        expected = dict(left_value=lv, right_value=rv, n_common=common, n_left=common, n_right=common,
                        n_total=n, n_two_class=len(ranked), n_error=0, complete=True, unit=unit,
                        mode=mode, kind=kind, weight=weight, alpha='' if mode in ('rank','max') else '0.1',
                        draws=10000, draws_valid=valid, n_groups=len(by), n_groups_valid=np.isfinite(by).sum(),
                        drop_all_finite=np.isfinite(drop).all(), positive=positive,
                        win=(by>0).sum(), tie=(by==0).sum(), loss=(by<0).sum())
        if kind == 'ratio':
            expected['denominator'] = divisor
            print(metric, 'N0', rv, 'C', lv, 'denominator', int(divisor))
        values = dict(delta=delta, lo=lo, hi=hi, drop_min=np.nanmin(drop), worst_delta=np.nanmin(by))
        expected.update({k+'_'+unit:v for k,v in values.items()})
        row = rows.loc[metric]
        compare(row, expected, name+' '+metric)
        for field, arr in [('drop_min',drop),('worst',by)]:
            i = design.names.index(row[field+'_group'])
            compare({'min':arr[i]}, {'min':np.nanmin(arr)}, field+' '+metric)
        require(set(drops.loc[metric].index) == set(design.names), metric+' drop groups')
        for g, b, d in zip(design.names, by, drop):
            compare(drops.loc[(metric,g),:], {'removed_units':design.size, 'unit':unit, 'weight':weight, 'kind':kind,
                    'mode':mode, 'alpha':expected['alpha'],
                    'group_delta_'+unit:b if np.isfinite(b) else '',
                    'delta_after_removal_'+unit:d if np.isfinite(d) else ''}, name+' '+metric+' '+g)
        if mode in ('rank','max') or kind == 'author':
            print(metric, 'N0', rv, 'C', lv, 'delta_pp', delta, '95%', lo, hi,
                  'drop_min_pp', min(drop), row.drop_min_group, 'positive', positive)
        return dict(delta_pp=delta, lo_pp=lo, hi_pp=hi, drop_min_pp=min(drop),
                    drop_min_group=row.drop_min_group, complete=True, draws_valid=valid, positive=positive)

    # Compute differences per file before pooling for the primary ranking contrast.
    v = check('VUS-PR', pool(scores[C].loc[ranked]), pool(scores[N].loc[ranked]),
              pool(pd.Series(1,index=ranked)), 'rank', 'file_mean')
    judgement = {'V':v}
    if not synth:
        for metric, cols in [('author_F1',('TP','FP','FN')), ('match_F1',('tp11','fp11','fn11'))]:
            for fixed in [False, True]:
                left, right = [f1(frames[m], groups, cols, fixed) for m in (C,N)]
                result = check(metric if fixed else metric+'max', left, right, np.ones(len(left)),
                               'fixed' if fixed else 'max', 'author')
                if metric == 'author_F1' and not fixed:
                    judgement['F1'] = result

    x, y = [frames[m][0].loc[keys] for m in (C,N)]
    a, b = [matched[m].loc[keys] for m in (C,N)]
    require(a.K.sum() > 0, 'all K zero')
    for k in ['FP','outside','FN','missed_all','empty','alerts','pulses_hit','pure_normal_alerted'] + HITS:
        check(k, pool(x[k]), pool(y[k]))
    for k in ['FP','outside','FN'] + HITS:
        check('matchedK_'+k, pool(a[k]), pool(b[k]), mode='matched_K')
    ratios = {'FPR':('outside','normal_points')}
    if synth:
        ratios['pulse_hit_rate'] = ('pulses_hit','pulses_N')
    for width in BINS:
        for suffix, label in [('C','cover'), ('E','exact')]:
            ratios[width+'_'+label+'_rate'] = (width+'_'+suffix, width+'_N')
    for metric,(num,den) in ratios.items():
        check(metric,pool(x[num]),pool(y[num]),pool(x[den]),kind='ratio')

    # Reconcile all fixed-point counts, including individual gains and losses, against public totals.
    r = t['risk']
    total_scope = t['roster'].stage.iloc[0] if synth else name
    summary = r[(r.level != 'file') & (r.scope == total_scope) & (r.alpha == '0.1')]
    totals = index(summary, ['group','method'], product(['ALL']+design.names,[N,C]))
    for m, f in [(N,y),(C,x)]:
        sums = f.groupby(groups).sum()
        sums.loc['ALL'] = f.sum()
        require(counts(totals.xs(m,level='method').loc[sums.index], COUNTS+TRANS) == sums, 'risk totals '+m)
        print(m, 'fixed', f[COUNTS].sum().to_dict(), 'matched', matched[m].loc[keys, ['K','K_zero','FP','outside','FN']].sum().to_dict())
    print('C relative to N0:', x[TRANS].sum().to_dict())
    for (seg,peak), f in swaps.items():
        fields = ['FP','FN','outside','covered','exact','all_ex_new','all_ex_lost','n_segments',
                  'segment_points','common_segments','peaks_changed','dist_sum','dist_none']+HITS
        print('segments',seg,'peaks',peak,'VUS-PR',scores[seg].loc[ranked].mean(),
              'author F1 at 0.1',f1([f],groups).mean(),'vs native peaks',f.loc[keys,fields].sum().to_dict())

    left, right = x.sum(), y.sum()
    diff = left-right
    mk = int(a.FP.sum()-b.FP.sum())
    items = {}
    for w in WIDTHS:
        denom = int(left[w+'_N'])
        require(denom > 0, w+' denominator')
        for suffix, label in [('C','covered'),('E','exact')]:
            k = w+'_'+suffix
            value = int(diff[k])
            amount = dict(value=value,left=int(left[k]),right=int(right[k])) if synth else dict(delta=value)
            items[w+'_'+label] = dict(N=denom, ok=value>=0, **amount)
    if synth:
        conditions = {'delta_VUS_PR>0':dict(value=v['delta_pp'],ok=v['delta_pp']>0,n_common=len(ranked),n_two_class=len(ranked)),
                      'delta_FP_matched<0':dict(value=mk,ok=mk<0)}
        for k in ['FP','outside','FN','missed_all','pulses_hit']:
            label = 'D0_pulses_hit' if k == 'pulses_hit' else k
            conditions['delta_'+label+'<=0'] = dict(left=int(left[k]),right=int(right[k]),value=int(diff[k]),ok=diff[k]<=0)
        conditions['L'] = dict(items=items,ok=all(v['ok'] for v in items.values()))
        failed = [k for k,r in conditions.items() if not r['ok']]
        return dict(conditions=conditions, failed=failed, passed=not failed, status='FAIL' if failed else 'PASS',
                    missing_denominator=[],matched_K_all_zero=False)
    for k in ['FN','missed_all']:
        items[k] = dict(delta=int(diff[k]),ok=diff[k]<=0)
    judgement['L'] = dict(items=items,ok=all(v['ok'] for v in items.values()),zero_denominator=[])
    judgement['R'] = dict(delta_FP=int(diff.FP),delta_outside=int(diff.outside),delta_FP_matched=mk,
                          ok=bool(diff.FP<0 and diff.outside<=0 and mk<0))
    return judgement


def synthetic(root, decision):
    tables = read_tables(root/'synth', True)
    require(decision['synthetic_dev']['exploratory'] is True, 'dev split')
    for stage, size in [('dev',8), ('confirm',32)]:
        print(stage)
        published = decision['synthetic_dev'] if stage == 'dev' else decision
        t = {k:v[v.stage == stage] for k,v in tables.items()}
        r = t['roster'].set_index('key', verify_integrity=True)
        require((r.split == stage) & (r.module == 'D') & (r.two_class == (r.variant != 'D0').astype(int).astype(str)), 'D roster')
        units = [f'{i}:{j}' for i in range(4) for j in range(size)]
        index(r, ['unit','variant'], product(units,[f'D{i}' for i in range(9)]))
        r = r.loc[r.unit.map(dict(zip(units,range(len(units))))).sort_values().index]
        families = list(r.family.unique())
        require(len(families)==4 and list(r.family)==list(np.repeat(families,size*9)), 'D families')
        pairs = t['pairs']
        require(pairs.family == pairs.unit.map(r.groupby('unit').family.first()), 'M families')
        design = Draws(families,size)
        m = mechanism(pairs, design, published['M'])
        d = scope(t,files(t,r),r.family,r.unit,design,'D')
        compare(published['D'], d, stage+' D')
        print(stage,'D',d['status'])
    compare(decision, {'M':{'split':'confirm'}, 'D':{'split':'confirm'}}, 'confirm')
    return m and d['passed']


def verify_roster(r, digest):
    require(list(r.index) == [f'u{i:04d}' for i in range(1,351)] and list(r.order.astype(int)) == list(range(1,351)), 'U order')
    require((r.U350 == '1') & r.U279.isin(['0','1']) & (r.frozen71.astype(int)+r.U279.astype(int) == 1) &
            (r.two_class == '1') & (r.dataset != ''), 'U flags or missing ranking denominator')
    excluded = list(r.index[r.U279 == '0'])
    # freeze records the digest of the ordered keys. Accept text or JSON list serializations.
    encodings = ['\n'.join(excluded), ','.join(excluded), json.dumps(excluded), json.dumps(excluded,separators=(',',':'))]
    require(len(excluded)==71 and any(hashlib.sha256((e+end).encode()).hexdigest() == digest
            for e in encodings for end in ('','\n')), 'frozen U279 exclusions')


def verify_u(root, decision, freeze):
    require(decision['missing']==[] and decision.get('U') and decision['decision'] not in ('INCOMPLETE','INSUFFICIENT'), 'U is not final')
    tables = read_tables(root/'u', False)
    r = tables['roster'].set_index('key', verify_integrity=True)
    verify_roster(r, freeze['u']['U279_exclude_keys_sha256'])
    data = files(tables,r)
    stable = guard = True
    for name, n, g in [('U350',350,23),('U279',279,21)]:
        groups = r.loc[r[name]=='1','dataset'].sort_values(kind='stable')
        names = sorted(groups.unique(), key=str.encode)
        require(len(groups)==n and len(names)==g, name+' scope')
        result = scope(tables,data,groups,groups,Draws(names),name)
        compare(decision['U'][name],result,name)
        flags = {k:v['positive' if k in ('V','F1') else 'ok'] for k,v in result.items()}
        print(name,flags)
        stable &= flags['V'] and flags['F1']
        guard &= flags['R'] and flags['L']
    state = ('ADOPT_C' if guard else 'HOLD_RISK') if stable else 'NO_STABLE_DOUBLE_WIN'
    compare(decision, {'U':{'stable_both':stable},'decision':state}, 'decision')
    print('stable_both',stable,'decision',state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('public', type=Path, help='root of the extracted public package')
    parser.add_argument('--include-u', action='store_true', help='also verify completed U350 and U279')
    args = parser.parse_args()
    root = args.public
    require(not any((root/k).is_symlink() for k in ['decision.json','freeze.json']), 'symlink in package')
    freeze = json.loads((root/'freeze.json').read_text(encoding='utf-8'))
    compare(freeze, {'design_version':'v1.1','seeds':{'synth_bootstrap':6122103,'u_bootstrap':4218402}}, 'freeze')
    require(any(a['id']=='v1.1-M-gate' for a in freeze['amendments_before_confirm']), 'M amendment')
    decision = json.loads((root/'decision.json').read_text(encoding='utf-8'))
    released = synthetic(root,decision)
    if args.include_u:
        require(released,'synthetic gate closed')
        verify_u(root,decision,freeze)
    print('REPLAY OK:', 'synthetic + U350 + U279' if args.include_u else 'synthetic only')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, KeyError, OSError, TypeError, IndexError) as error:
        raise SystemExit(f'REPLAY FAILED: {error}') from None

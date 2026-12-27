"""Post-opening P2 scorer. From ~/night14: bash run.sh marks/marks14.py PIN.

All coordinates, event IDs, keys and source assignments stay in process memory.
outside excludes events touched by M2; new also excludes the first 61-point
review. d0_added excludes only the events hit by the protected centers.
"""
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(p) for p in (HERE, ROOT, ROOT.parent/'night14_plan', ROOT.parent/'night12')]
from curves14 import by_window, greedy, merge_orders, old, priority, r, weak
from scipy.ndimage import maximum_filter1d
import events
import mark_stats as stats

KINDS = ('context', 'group', 'single', 'm2')
RULES = ('fixed', 'n_0', 'peaks_0', 'peaks_3', 'strict_3')
MATCH = ('S', 'U', 'mix', 'ink', 'fine')
PRIMARY = ('context.5', 'ink_g3_r0', 'ink_g3_r5')


def check(condition, message):
    if not condition:
        raise ValueError(message)


def indices(points, n):
    a = np.asarray(points)
    check(a.ndim == 1 and (not len(a) or
          (a.dtype.kind in 'iu' and a.min() >= 0 and a.max() < n and
           len(set(points)) == len(a))), 'invalid or repeated position')
    return a.astype(int, copy=False)


def earliest(points, gap, last=-61):
    for p in points:
        if p-last >= gap:
            yield p
            last = p


def spaced_cap(windows, gap, reserve):
    """Singleton upper bound with compulsory per-window slots, ignoring filler conflicts.

    At fixed count the earliest feasible last point dominates every later end.
    Carry across touching windows; even a 1-sample normal valley matters.
    """
    limit = 5*len(windows)
    state = {(0, 0): -61}
    for points in windows:
        nxt = {}
        for (cost, hits), last in state.items():
            for k, end in enumerate([last, *earliest(points, gap, last)]):
                spent = cost+max(reserve, k)
                if spent > limit:
                    break
                key = spent, hits+k
                nxt[key] = min(end, nxt.get(key, end))
        state = nxt
    return max(hits for _, hits in state)


@dataclass
class Result:
    points: np.ndarray
    sets: dict
    row: dict


class Truth:
    def __init__(self, y, boxes, first, d0, old_windows=None):
        self.n = n = len(y)
        check(n >= 61 and 0 <= first <= n-61, 'invalid first window')
        self.box = np.zeros(n, bool)
        end = -1
        for a, b in boxes:
            check(end < a < b <= n, 'invalid M2 boxes')
            self.box[a:b] = True
            end = b
        self.free = ~self.box
        self.free[first:first+61] = False
        self.c = c = events.first(y, boxes, [first, first])
        self.ids = c['ids']
        self.prefix = c['prefix']
        self.extra = np.r_[0, self.free.cumsum()]
        self.extra_normal = np.r_[0, (self.free & ~y).cumsum()]
        self.seen, self.old = c['seen'], c['old']
        d = indices(d0, n)
        check(self.box[d].all(), 'D0 not in M2')
        self.centers = set(d0)
        self.protected = set(self.ids[d])-{0}
        self.projected = {}
        if old_windows is not None:
            check(len(old_windows) == len(d), 'D0 projection length')
            saved = np.zeros(n, bool)
            for a,b in old_windows:
                check(0 <= a < b <= n and self.box[a:b].all() and not saved[a:b].any(), 'D0 union')
                saved[a:b] = True
            self.projected = dict(extra_d0=np.r_[0,(~saved).cumsum()],
                                  extra_d0_normal=np.r_[0,(~saved & ~y).cumsum()])
        length = c['size']
        self.sizes = {'single': set(np.flatnonzero(length == 1)),
                      'short2': set(np.flatnonzero((length > 1) & (length <= 60))),
                      'long': set(np.flatnonzero(length > 60))}
        starts, ends = r.runs(y).T
        gaps = np.r_[np.inf, starts[1:]-ends[:-1], np.inf]
        nearest = np.minimum(gaps[1:], gaps[:-1])
        self.gaps = {name: set(1+np.flatnonzero(mask)) for name, mask in (
            ('gap1', nearest == 1), ('gap2_5', (nearest > 1) & (nearest <= 5)),
            ('gap6_60', (nearest > 5) & (nearest <= 60)),
            ('gap_gt60', (nearest > 60) & np.isfinite(nearest)), ('alone', ~np.isfinite(nearest)))}
        self.singles = starts[ends-starts == 1]
        self.missing = self.singles[~self.box[self.singles]]
        self.targets = self.singles[self.free[self.singles]]
        self.patches = Counter(self.patch(p) for p in self.singles)
        self.base = dict(points=n, boxes=len(boxes), alarm_points=int(self.box.sum()),
                         alarm_normal=int((self.box & ~y).sum()), empty=sum(not y[a:b].any() for a,b in boxes),
                         centers=len(d0), center_normal=int((~y[d]).sum()),
                         **self.count('events', set(range(1, len(length)))),
                         **self.count('covered', self.old), **self.count('d0', self.protected),
                         **self.count('seen', self.seen))
        if self.projected:
            self.base.update(d0_union=int(saved.sum()), d0_union_normal=int((saved & ~y).sum()))

    def patch(self, p):
        start = min(p//60*60, self.n-60)
        return start, (p-start)//4

    def count(self, tag, ids):
        return {tag+'_total': len(ids),
                **{tag+'_'+k: len(ids & group) for k, group in self.sizes.items()}}

    def projection(self, points, width):
        """Centered 5/61 reviews. Clip ends, charge union and report overlap separately."""
        raw = empty = 0
        spans = []
        for p in points:
            a, b = max(0, p-width//2), min(self.n, p+width//2+1)
            raw += b-a
            empty += int(self.prefix[a] == self.prefix[b])
            if spans and a <= spans[-1][1]:
                spans[-1][1] = b
            else:
                spans.append([a,b])
        touched = set()
        merged = fragments = gap_normal = 0
        for a, b in spans:
            part = set(self.ids[a:b])-{0}
            fragments += len(part & touched)
            touched |= part
            if len(part) > 1:
                merged += 1
                pos = np.flatnonzero(self.ids[a:b])
                gap_normal += pos[-1]-pos[0]+1-len(pos)
        union = sum(b-a for a,b in spans)
        def total(pref):
            return sum(pref[b]-pref[a] for a,b in spans)
        z = dict(union=union, overlap=raw-union, normal=union-total(self.prefix), empty=empty,
                 merged=merged, fragments=fragments, gap_normal=gap_normal,
                 extra_seen=total(self.extra), extra_seen_normal=total(self.extra_normal),
                 projected_single=len(touched & self.sizes['single']))
        z.update({k:total(v) for k,v in self.projected.items()})
        return {k+str(width): v for k,v in z.items()} | self.count('win'+str(width), touched-self.seen)

    def measure(self, points):
        p = indices(points, self.n)
        ids = self.ids[p]
        hit = set(ids)-{0}
        groups = dict(exact=hit, outside=hit-self.old, new=hit-self.seen,
                      inside_fix=(hit & self.old)-self.protected, d0_added=hit-self.protected)
        normal = int((ids == 0).sum())
        old_long = self.protected & self.sizes['long']
        appended = self.protected | hit
        row = dict(sent=len(p), zero_files=int(not len(p)), normal=normal,
                   repeats=len(p)-normal-len(hit), old_events=len(hit & self.seen),
                   inside=int(self.box[p].sum()), inside_normal=int(self.box[p[ids == 0]].sum()),
                   repeated_d0=len(self.centers.intersection(p)), repeated_d0_events=len(hit & self.protected),
                   old_long_lost=len(old_long-appended), old_long_kept=len(old_long & appended))
        row.update(self.count('d0_plus',appended))
        row.update(self.count('d0_lost',self.protected-appended))
        for tag, selected in groups.items():
            row.update(self.count(tag, selected))
            row[tag+'_files'] = int(bool(selected))
            row[tag+'_single_files'] = int(bool(selected & self.sizes['single']))
        for name, group in self.gaps.items():
            singles = self.sizes['single'] & group
            row[name+'_eligible'] = len(singles-self.seen)
            row[name+'_hit'] = len(singles & groups['new'])
            row.update(self.count(name+'_exact',hit & group))
        check(row['sent'] == normal+row['repeats']+row['old_events']+row['new_total'], 'mark ledger')
        ordered = sorted(map(int, p))
        row['adjacent'] = sum(b-a == 1 for a,b in zip(ordered, ordered[1:]))
        for width in (5, 61):
            row.update(self.projection(ordered, width))
        row['same_patch'] = sum(self.patches[v] for v in {self.patch(q) for q in ordered})
        for radius in (1, 2):
            near = {j for q in ordered for j in range(max(0, q-radius), min(self.n, q+radius+1))}
            row['near'+str(radius)] = sum(self.ids[j] in self.sizes['single'] for j in near)
        check(row['near2'] == row['projected_single5'], '5-point union')
        return Result(p, groups, row)

    def compare(self, before, after, density=None):
        """Pair within file only. Appending never removes any protected D0 event."""
        out = {k+'_delta': after.row[k]-before.row[k] for k in
               ('sent', 'normal', 'repeats', 'repeated_d0', 'normal5', 'normal61', 'zero_files')}
        out['unequal_files'] = int(out['sent_delta'] != 0)
        out['old_long_lost'] = after.row['old_long_lost']
        out['old_long_kept'] = after.row['old_long_kept']
        for tag, a in before.sets.items():
            b = after.sets[tag]
            for name, group in dict(total=a|b, **self.sizes).items():
                base, now = a & group, b & group
                gain, lost = now-base, base-now
                key = tag+'_'+name+'_'
                for field, v in dict(before=len(base), kept=len(base & now), after=len(now),
                                     gain=len(gain), lost=len(lost), net=len(gain)-len(lost),
                                     max_loss=len(lost), affected=int(bool(gain or lost))).items():
                    out[key+field] = v
                if tag == 'new' and name == 'single':
                    for g, ids in (self.gaps | (density or {})).items():
                        out[g+'_gain'] = len(gain & ids)
                        out[g+'_lost'] = len(lost & ids)
                        out[g+'_before'] = len(base & ids)
                        out[g+'_after'] = len(now & ids)
        return out

    def windows(self, starts):
        return Windows(self, starts)


class Windows:
    def __init__(self, t, starts):
        self.starts = indices(starts, t.n-60)
        check(len(starts) <= 5 and np.all(np.diff(np.sort(self.starts)) >= 61)
              and t.c['legal'][self.starts].all(), 'overlap or protected window')
        self.budget = 5*len(starts)
        self.targets = []
        self.density = {'dense': set(), 'isolated': set()}
        self.stats = []
        self.legal = set()
        seen = set()
        for a in self.starts:
            self.legal.update(range(a, a+61))
            ids = t.ids[a:a+61]
            group = set(ids)-{0}
            pts = (a+np.flatnonzero(t.c['size'][ids] == 1)).tolist()
            kind = 'dense' if len(pts) >= 2 else 'isolated' if pts else 'none'
            if pts:
                self.density[kind].update(t.ids[pts])
            self.targets.append(pts)
            self.stats.append(dict(windows=1, window_points=61, window_overlap=0,
                                   window_normal=int((ids == 0).sum()), window_empty=int(not group),
                                   event_overlap=len(group & seen), visible=len(pts), **{kind+'_windows': 1}))
            seen |= group

    def grid(self, result):
        check(self.legal.issuperset(result.points), 'mark outside selected windows')
        out = []
        for a, pts, base in zip(self.starts, self.targets, self.stats, strict=True):
            local = {v for v in result.points if a <= v < a+61}
            got = len(local.intersection(pts))
            row = dict(base, sent=len(local), hit=got, max_sent=len(local))
            for name in ('dense', 'isolated', 'none'):
                live = name+'_windows' in base
                for k,v in dict(windows=1, visible=len(pts), hit=got, sent=len(local),
                                unmarked=int(not local), all=int(bool(pts) and got == len(pts)),
                                one=int(got == 1), zero=int(not got)).items():
                    row[name+'_'+k] = v if live else 0
            out.append(row)
        return out


def comparisons(policy, arms):
    if policy.split('.')[0] in KINDS:
        for arm in arms:
            refs = {'ink_g3_r5'}
            if arm in ('shift', 'even'):
                refs.add('ink_g3_r0')
            elif arm != 'old_ink3':
                signal, gap, reserve = arm.split('_')
                refs.update((f'{signal}_{gap}_r5', f'{signal}_g3_{reserve}',
                             f'ink_{gap}_{reserve}', f'S_{gap}_{reserve}'))
            for ref in sorted(refs-{arm}):
                yield arm,ref
    elif policy == 'batch':
        for arm in RULES[1:]:
            yield arm,'fixed'
    elif policy == 'ranked':
        yield 'weak','strong'
        yield 'mix','strong'
        yield 'mix','weak'
    elif policy in ('outside', 'matched'):
        for arm in arms:
            if arm != 'S':
                yield arm,'S'
        yield 'mix','ink'
        yield 'mix','U'
    else:
        for arm in ('dynamic','calibrated'):
            if arm in arms:
                for ref in ('U','mix'):
                    if ref in arms:
                        yield arm,ref
        if 'dynamic' in arms and 'calibrated' in arms:
            yield 'calibrated','dynamic'


class File:
    def __init__(self,t):
        self.t = t
        self.rows, self.capacity, self.grid, self.paired = {}, {}, {}, {}
        self.batch = None
        self.oracle = {k:events.oracle(t.c,k) for k in (1,3,5)}
        self.base = t.base
        self._cache = {}

    def score(self, points):
        # Many prefixes/controls coincide. Never share mutable accounting across arms.
        key = tuple(points)
        if key not in self._cache:
            self._cache[key] = self.t.measure(points)
        return self._cache[key]

    def group(self, policy, arms, limits, pools, w=None, spacing=None, fills=None):
        """limits are actual per-file budgets; uncapped detectors spend their issued count."""
        t = self.t
        data = {}
        for arm, points in arms.items():
            key = policy,arm
            result = data[arm] = self.score(points)
            row = self.rows[key] = result.row.copy()
            if policy != 'ranked':
                check(t.free[result.points].all(), 'protected point')
            if w is None:
                check(not row['adjacent'], 'gap-2 violation')
            cap = limits[arm]
            check(len(points) <= cap, 'overspend')
            raw, retained = pools[arm]
            domain = len(t.missing) if policy == 'ranked' else len(t.targets)
            bound = min(cap,raw) if spacing is None else spacing[arm]
            check(domain >= raw >= bound >= row['outside_single']
                  and raw >= retained >= row['outside_single'], 'impossible capacity')
            self.capacity[key] = dict(missing=len(t.missing), remaining=len(t.targets),
                free25=min(25,len(t.missing)), free=min(cap,len(t.missing)), eligible=min(cap,domain),
                free_delivered=min(len(points),len(t.missing)), legal_pool=domain,
                gated_pool=raw, gated=min(cap,raw), spaced=bound,
                survivors=retained, survivor_cap=min(cap,retained), actual=row['outside_single'],
                **{'oracle'+str(k):v for k,v in self.oracle.items()})
            row.update(cap=cap, unused=cap-len(points), fill=0, fill_normal=0, fill_single=0,
                        fill_new=0, remaining=len(t.targets), missing=len(t.missing))
            low = result.points[self.fine[result.points] < .90]
            low_single = (set(t.ids[low]) & t.sizes['single'])
            row.update(low_f_sent=len(low), low_f_normal=int((t.ids[low] == 0).sum()),
                       low_f_new_single=len(low_single-t.seen), low_f_outside_single=len(low_single-t.old))
            if fills is not None:
                supply = fills['supply']
                kept = self.score(points[:supply]).row
                row.update(fill=max(0,len(points)-supply), fill_normal=row['normal']-kept['normal'],
                           fill_single=row['new_single']-kept['new_single'],
                           fill_new=row['new_total']-kept['new_total'], supply=supply,
                           capacity=len(fills['batch_prefix']), strict=fills['dynamic_n'])
            if w is not None:
                grid = w.grid(result)
                check(sum(a['sent'] for a in grid) == cap and
                      sum(a['hit'] for a in grid) == row['new_single'], 'grid reconciliation')
                for slot,record in enumerate(grid,1):
                    self.grid[policy,arm,slot] = record
                for name in ('isolated_hit','dense_hit','dense_all','dense_zero','dense_sent'):
                    row[name] = sum(a[name] for a in grid)
        for arm, ref in comparisons(policy, arms):
            pair = t.compare(data[ref],data[arm],w.density if w else None)
            if w is not None:
                for field in ('dense_all','dense_zero'):
                    changes = [self.grid[policy,arm,j][field]-self.grid[policy,ref,j][field]
                               for j in range(1,len(w.starts)+1)]
                    pair[field+'_gain'] = changes.count(1)
                    pair[field+'_lost'] = changes.count(-1)
            self.paired[policy,arm,ref] = pair

    def grid_group(self, kind, k, record, controls, scores):
        starts = record['starts']
        w = self.t.windows(starts)
        local = sorted(w.targets, key=lambda a: a[0] if a else -1)
        visible = sum(map(len,local))
        check(visible <= self.oracle[k], 'window oracle')
        arms = record['arms'] | controls
        nominal, bounds = {}, {}
        for gap in (2,3):
            for reserve in (0,2,5):
                bound = spaced_cap(local,gap,reserve)
                for name,v in scores.items():
                    arm = f'{name}_g{gap}_r{reserve}'
                    nominal[arm] = by_window(v,starts,gap,reserve)
                    bounds[arm] = bound
        ink = scores['ink']
        nominal['old_ink3'] = [a+j for a in starts for j in
                               old.top(ink[a:a+61], np.ones(61,bool), 5,3)]
        bounds['old_ink3'] = sum(min(5,len(list(earliest(a,3)))) for a in local)
        if k == 5:
            nominal.update(shift=by_window(np.roll(ink,len(ink)//2),starts,3,0),
                           even=[a+j for a in starts for j in (6,18,30,42,54)])
            bounds.update(shift=bounds['ink_g3_r0'],even=sum(min(5,len(a)) for a in local))
        check(arms == nominal, 'grid or control drift')
        policy = f'{kind}.{k}'
        self.group(policy, arms, dict.fromkeys(arms,w.budget),dict.fromkeys(arms,(visible,visible)),w,bounds)
        for arm in arms:
            self.capacity[policy,arm].update(visible=visible, pooled=min(visible,w.budget),
                window_oracle=self.oracle[k], window_oracle_cap=min(w.budget,self.oracle[k]),
                each5=sum(min(5,len(a)) for a in local), each5_gap3=bounds['old_ink3'],
                pooled_gap3=bounds['ink_g3_r0'])


def evaluate(y, meta, d0, quota, ext, x, old_windows=None):
    """Score only sealed lists. Reconstruct uncapped gates for label-side bounds and checks."""
    d = meta['short']
    check(y.shape == (d['n'],) == x['ink'].shape and y.dtype == bool and
          x['boxes'].tolist() == meta['boxes'], 'alignment')
    t = Truth(y,meta['boxes'],d['first'],d0,old_windows)
    report = File(t)
    ink = x['ink']
    s, active, f = old.singleton(x)
    report.fine = f
    u, valid = weak(ink)
    negative, neg = weak(-ink)
    scores = dict(ink=ink,S=s,U=u)
    check(set(meta['windows']) == set(KINDS), 'window kinds')
    for kind in KINDS:
        full = meta['windows'][kind]
        for k in (1,3,5):
            record = full if k == 5 else ext['prefix'][str(k)][kind]
            check(record['starts'] == full['starts'][:k], 'wrong window prefix')
            report.grid_group(kind,k,record,ext['grid_controls'][kind] if k == 5 else {},scores)

    low = valid & (f < .90)
    masks = dict(S=active,U=valid,mix=active | low,U_low=low,U_neg=neg,
                 ink=np.ones(t.n,bool),fine=f == maximum_filter1d(f,3,mode='nearest'),
                 dynamic=valid & (u >= .995) & (old.s.strength(ink) >= 3))
    signals = dict(scores, U_low=u,U_neg=negative,fine=f,dynamic=u)
    def order(arm, free):
        if arm == 'mix':
            return merge_orders(order('S',free),order('U_low',free))
        return priority(signals[arm],masks[arm] & free)

    def pool(arm, domain, points):
        raw = int(masks[arm][domain].sum())
        survived = len(set(domain).intersection(points))
        return raw,survived

    sets, pools = {}, {}
    for alias, arm in [('strong','S'),('weak','U'),('mix','mix')]:
        ledger = greedy(order(arm,True),2)
        sets[alias] = ledger[:25]
        pools[alias] = pool(arm,t.missing,ledger)
    check(sets == d['ranked'], 'ranked drift')
    check([p for p in sets['mix'] if low[p]] == d['low_mix'], 'mix route')
    report.group('ranked',sets,dict.fromkeys(sets,25),pools)
    outside = d['outside']
    check(set(outside) == {*MATCH,'U_low','U_neg'}, 'outside arms')
    pools = {}
    for arm in [*outside,'dynamic']:
        ledger = greedy(order(arm,t.free),2)
        pools[arm] = pool(arm,t.targets,ledger)
        if arm == 'dynamic':
            check(ledger == d['dynamic'] and len(ledger) == d['dynamic_n'], 'strict drift')
        else:
            check(ledger[:25] == outside[arm], 'outside drift')
        if arm == 'mix':
            mix = ledger
    report.group('outside',outside,dict.fromkeys(outside,25),pools)
    common = min(len(outside[a]) for a in MATCH)
    check(ext['matched'] == {a:outside[a][:common] for a in MATCH}, 'common prefix')
    report.group('matched',ext['matched'],dict.fromkeys(MATCH,common),pools)
    for arm in MATCH:
        full, equal = report.rows['outside',arm],report.rows['matched',arm]
        for field in ('sent','normal','new_single','new_total','repeats'):
            full['extra_'+field] = full[field]-equal[field]
            check(full['extra_'+field] >= 0, 'prefix extension')
    for arm,ref in comparisons('matched',MATCH):
        full,equal = (report.paired[p,arm,ref] for p in ('outside','matched'))
        for field in ('sent_delta','normal_delta','new_single_net','new_total_net'):
            full['extra_'+field.removeprefix('new_')] = full[field]-equal[field]

    calibrated = ext['calibrated']
    check(calibrated == d['dynamic'][:len(calibrated)], 'calibrated must be strict U prefix')
    # Only the calibrated post-spacing list is provided; no estimate of a pre-spacing gate.
    kept = len(set(t.targets).intersection(calibrated))
    pools['calibrated'] = kept,kept
    detect = dict(dynamic=d['dynamic'],calibrated=calibrated,U=outside['U'],mix=outside['mix'])
    report.group('dynamic',detect,{a:len(v) if a in ('dynamic','calibrated') else 25
                                   for a,v in detect.items()},pools)
    for detector in ('dynamic','calibrated'):
        for ref in ('U','mix'):
            q = min(len(detect[detector]),len(detect[ref]))
            arms = {a:detect[a][:q] for a in (detector,ref)}
            report.group(f'equal.{detector}.{ref}',arms,dict.fromkeys(arms,q),pools)
    # Descriptive rejection curve: nested prefixes of the already issued dynamic list.
    curve = {str(cut):[p for p in d['dynamic'] if u[p] >= cut]
             for cut in (.995,.997,.999,.9995,.9999)}
    curve_pools = {a:(int((masks['dynamic'][t.targets] & (u[t.targets] >= float(a))).sum()),
                      len(set(t.targets).intersection(v))) for a,v in curve.items()}
    report.group('refusal',curve,{a:len(v) for a,v in curve.items()},curve_pools)

    if quota:
        prefix = d['batch_prefix']
        size = len(prefix)
        z = indices(prefix,t.n)
        check(d['supply'] == len(mix) and size <= 8750 and prefix[:len(mix)] == mix[:8750]
              and np.all(np.diff(np.sort(z)) >= 2) and t.free[z].all(), 'batch prefix')
        if len(mix) < 8750:
            used = np.zeros(t.n,bool)
            used[mix] = True
            free = t.free & ~maximum_filter1d(used.astype('u1'),3,mode='constant').astype(bool)
            check(prefix[len(mix):] == greedy(priority(u,free),2,8750-len(mix)), 'batch filler order')
        check(set(quota) == set(RULES) and quota['fixed'] == min(25,size) and
              all(0 <= q <= size for q in quota.values()), 'quota')
        ledger = len(set(t.targets).intersection(prefix))
        report.group('batch',{a:prefix[:quota[a]] for a in RULES},quota,
                     dict.fromkeys(RULES,(ledger,ledger)),fills=d)
        for a in RULES:
            report.capacity['batch',a].update(mix_gated=pools['mix'][0], mix_spaced=pools['mix'][1])
        report.batch = dict(capacity=size,peaks=len(mix),strict=d['dynamic_n'],n=t.n,
                            quota=quota,prefix=stats.prefix_counts(t,d))
    return report


def header(panel, policy, arm, ref, n, status='ok'):
    return dict(panel=panel,arm=arm,reference=ref,mode='P2',policy=policy,n=n,status=status)


def write(dest, name, rows):
    check(rows, 'empty table')
    fields = dict.fromkeys(k for row in rows for k in row)
    with (dest/(name+'.csv')).open('x',encoding='utf-8',newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n',restval='NA')
        writer.writeheader()
        writer.writerows(rows)


def ratio(num,den):
    return num/den if den else 'NA'


def infer(policy,arm,ref,panel):
    if policy == 'batch':
        return True
    if policy in ('matched','outside','ranked','dynamic') or policy.startswith('equal.'):
        return arm in ('mix','dynamic','calibrated') or panel == 'U350'
    if (policy,arm,ref) == PRIMARY:
        return True
    return panel == 'U350' and (policy.endswith('.5') and ref == 'ink_g3_r5'
                                or (arm,ref) == PRIMARY[1:])


METRICS = ('new_single','new_short2','new_long','new_total','normal','sent','repeats','zero_files','new_single_files',
           'recall_single','per100_single','normal_per_single')
EXTRA_METRICS = ('outside_single','outside_recall','d0_added_single','d0_added_total',
                 'inside_fix_single','normal5','normal61')


class Report:
    def __init__(self):
        self.keys = set()
        self.n = Counter()
        self.base = defaultdict(Counter)
        self.totals = {k:defaultdict(Counter) for k in ('rows','paired','capacity','grid')}
        self.sent = defaultdict(list)
        self.ci = defaultdict(list)
        self.sources = defaultdict(list)
        self.batch = []
        self.ci_pairs = set()

    def add(self, key, prior, data):
        check(key not in self.keys and prior['clean'] == (data.batch is None), 'duplicate or wrong batch')
        self.keys.add(key)
        if prior['clean']:
            check(not data.base['events_total'] and not data.base['centers'], 'CLEAN16')
            panels = ['CLEAN16']
        else:
            panels = ['U350','U279' if prior['outside'] else 'OTHER71']
            if not prior['pilot']:
                panels.append('OMIT30')
            self.batch.append(dict(data.batch,key=key))
        for panel in panels:
            self.n[panel] += 1
            self.base[panel].update(data.base)
            for table, collection in self.totals.items():
                if panel == 'CLEAN16' and table in ('paired','grid','capacity'):
                    continue
                for idx,values in getattr(data,table).items():
                    dest = collection[panel,*idx]
                    if table in ('paired','grid'):
                        for k,v in values.items():
                            if k.endswith('_max_loss') or k == 'max_sent':
                                dest[k] = max(dest[k],v)
                            else:
                                dest[k] += v
                    else:
                        dest.update(values)
                    if table == 'rows':
                        self.sent[panel,*idx].append(values['sent'])
            if panel == 'CLEAN16':
                continue
            self.sources[panel].append(prior['source'])
            use = set()
            for policy,arm,ref in data.paired:
                if infer(policy,arm,ref,panel):
                    self.ci_pairs.add((panel,policy,arm,ref))
                    use.update(((policy,arm),(policy,ref)))
            for idx in use:
                row = data.rows[idx]
                fields = (*METRICS,*EXTRA_METRICS,'remaining','missing','fill')
                self.ci[panel,*idx].append({k:row[k] for k in fields if k not in stats.RATIOS})

    def inference(self, output, draws):
        study = {p:stats.Study(v,draws) for p,v in self.sources.items()}
        vectors = {idx:{k:np.array([r[k] for r in rows]) for k in rows[0]} for idx,rows in self.ci.items()}
        for panel,policy,arm,ref in sorted(self.ci_pairs):
            a,b = vectors[panel,policy,arm],vectors[panel,policy,ref]
            methods = ['fixed_quota','reallocated'] if policy == 'batch' and panel == 'U350' else [
                'fixed_quota' if policy == 'batch' else 'paired']
            metrics = METRICS+('fill',) if policy == 'batch' else METRICS+EXTRA_METRICS
            for method in methods:
                fresh = study[panel].reallocate(self.batch,arm) if method == 'reallocated' else None
                for metric in metrics:
                    ci,leave,tail = study[panel].pair(a,b,metric,fresh)
                    base = dict(header(panel,policy,arm,ref,self.n[panel]),allocation=method)
                    for name,rows in [('source_ci',[ci]),('leave_out',leave),('tail',tail)]:
                        for row in rows:
                            item = base | row
                            if row['delta'] == 'NA':
                                item['status'] = 'undefined_denominator'
                            output[name].append(item)

    def export(self, dest, targets, draws=10000):
        out = defaultdict(list)
        for (policy,arm),expected in targets.items():
            value = self.totals['rows']['U350',policy,arm]['new_single']
            status = 'ok' if value == expected else 'mismatch'
            out['preflight'].append(dict(header('U350',policy,arm,'NIGHT13',self.n['U350'],status),
                                         metric='new_single',value=value,expected=expected))
        write(dest,'preflight',out.pop('preflight'))
        check(all(self.totals['rows']['U350',*k]['new_single'] == v for k,v in targets.items()),
              'NIGHT13 window regression; inspect preflight.csv')
        for (panel,policy,arm),v in self.totals['rows'].items():
            n = self.n[panel]
            h = header(panel,policy,arm,'D0' if policy == 'ranked' else 'M2+first',n)
            if policy == 'batch':
                h['allocation'] = 'fixed_quota'
            sent = sorted(self.sent[panel,policy,arm],reverse=True)
            z = self.base[panel]
            budget = dict(h,**{k:v[k] for k in (
                'cap','sent','unused','normal','repeats','repeated_d0','old_events','zero_files','inside',
                'inside_normal','new_single','new_total','new_single_files','new_files','fill','fill_single',
                'fill_normal','fill_new','remaining','missing')})
            for k in ('supply','strict','capacity'):
                if k in v:
                    budget[k] = v[k]
            if policy == 'outside' and arm in MATCH:
                for field in ('sent','normal','new_single','new_total','repeats'):
                    budget['extra_'+field] = v['extra_'+field]
            total = v['sent']
            uncapped = policy == 'refusal' or (policy == 'dynamic' and arm in ('dynamic','calibrated'))
            budget.update(points=z['points'], active=n-v['zero_files'], refusal=ratio(v['zero_files'],n),
                actual_budget=total, uncapped=int(uncapped), max_sent=sent[0], top10_sent=sum(sent[:10]),
                max_share=ratio(sent[0],total), top10_share=ratio(sum(sent[:10]),total),
                hhi=ratio(sum(q*q for q in sent),total**2), normal_per_10000=ratio(10000*v['normal'],z['points']),
                per100_single=ratio(100*v['new_single'],total), per100_total=ratio(100*v['new_total'],total),
                normal_per_single=ratio(v['normal'],v['new_single']), normal_per_total=ratio(v['normal'],v['new_total']),
                per100_d0_added=ratio(100*v['d0_added_total'],total),
                delivery='NA' if uncapped else ratio(total,v['cap']))
            if panel == 'CLEAN16':
                # No historical D0 on this panel. The M2 alarm and its peaks are observable.
                out['clean'].append(dict(budget,original_d0='NA',original_peaks=z['boxes'],
                    original_points=z['alarm_points'],empty=z['empty'],added_marks=total,
                    marks_per_file=total/n,normal5=v['normal5'],normal61=v['normal61']))
                continue
            out['budget'].append(budget)
            out['marks'].append(dict(h,**z,**v))
            cap = self.totals['capacity'][panel,policy,arm]
            stage = ('post_spacing' if arm == 'calibrated' else 'batch_prefix' if policy == 'batch'
                     else 'visible_window' if policy.split('.')[0] in KINDS else 'candidate_gate')
            out['capacity'].append(dict(h,**cap,cap=v['cap'],sent=total,
                pool_stage=stage,
                pooled_free=min(total,cap['missing']),pooled_eligible=min(total,cap['legal_pool']),
                pooled_gated=min(total,cap['gated_pool']), pooled_survivor=min(total,cap['survivors']),
                pooled_free25=min(25*n,cap['missing']),rescued_files=v['outside_single_files']))
        for (panel,policy,arm,slot),v in self.totals['grid'].items():
            h = header(panel,policy,arm,'M2+first',self.n[panel])
            out['window_grid'].append(dict(h,slot=slot,**v,
                dense_all_rate=ratio(v['dense_all'],v['dense_windows']),
                isolated_rate=ratio(v['isolated_hit'],v['isolated_windows'])))
        for key,v in self.totals['paired'].items():
            panel,policy,arm,ref = key
            h = header(panel,policy,arm,ref,self.n[panel])
            if policy == 'batch':
                h['allocation'] = 'fixed_quota'
            if key == ('U350',*PRIMARY):
                passed = (v['new_single_net'] > 0 and v['normal_delta'] <= 0 and
                          v['new_total_net'] >= 0 and v['old_long_lost'] == 0 and not v['unequal_files'])
                h['decision'] = 'PASS' if passed else 'FAIL'
            out['mark_pairs'].append(dict(h,**v))
        self.inference(out,draws)
        for name,rows in out.items():
            write(dest,name,rows)


def main(pin):
    from opening14 import load, cases, extra, blind
    import verify_marks
    check(__debug__, 'assertions required')
    os.umask(0o077)
    dest = ROOT/'marks_pub'
    check(not dest.exists(), 'marks_pub already exists')
    book = load(pin)
    report = Report()
    for k,prior,y,meta,d0,quota in cases(book):
        data = evaluate(y,meta,d0,quota,extra(book,k),blind(book,k),book['rows'][k].get('windows'))
        report.add(k,prior,data)
        if len(report.keys) % 25 == 0:
            print('P2 scored',len(report.keys),flush=True)
    check(report.n == verify_marks.PANELS and len(set(report.sources['U350'])) == 23,
          'incomplete P2 panels')
    dest.mkdir(mode=0o700)
    report.export(dest, verify_marks.TARGETS)
    verify_marks.verify(dest)
    print('P2 verified',len(report.keys),flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])

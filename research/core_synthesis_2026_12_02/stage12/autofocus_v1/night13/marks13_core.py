"""C2 scoring primitives. No filesystem access to data. Labels never enter select()."""
from collections import Counter, defaultdict
from itertools import combinations_with_replacement
import json

import numpy as np
from scipy.ndimage import maximum_filter1d

import branches13 as blind
import events
from judge13 import reads
from rank13 import runs

WINDOWS = ('context', 'group', 'single', 'm2')
SIZES = ('single', 'short2', 'long', 'short', 'total')


def replay(d, boxes, centers, grid, detail):
    """Replay VP2 methods.project and localize.refine from protected D centers.

    L1 projection with mandatory spacing. Ties: lexicographically first optimum.
    Preserve original slot order within each parent (not chronological order).
    """
    out = []
    for i, ((a, b), old, (ii, slots)) in enumerate(zip(boxes, grid, detail, strict=True)):
        p = a + d[a:b].argmax()
        k = len(slots)
        if tuple(old) != (a, b, p, k) or ii != i or not 1 <= k <= 4:
            raise ValueError('D0 parent mismatch')
        pts = centers[len(out):len(out)+k]
        if len(pts) != k or pts[0] != p or len(set(pts)) != k or not a <= min(pts) <= max(pts) < b:
            raise ValueError('D0 center mismatch')
        w = min(5, (b-a)//k)
        j = np.arange(k)
        t = np.sort(pts)-w//2-j*w
        knots = np.unique(np.clip(t, a, b-w*k))
        choices = np.array(list(combinations_with_replacement(knots, k)))
        left = choices[np.abs(choices-t).sum(axis=1).argmin()] + j*w
        lookup = dict(zip(sorted(pts), left, strict=True))
        for order, (v, row) in enumerate(zip(pts, slots, strict=True)):
            l = int(lookup[v])
            if (len(row) != 14 or (order, v, l, l+w) != (row[0], row[2], *row[-2:])):
                raise ValueError('D0 slot/window mismatch')
            out.append((l, l+int(w)))
    if len(out) != len(centers):
        raise ValueError('D0 count mismatch')
    return out


def trace(score, eligible, cap):
    """Resolve distance-2 competition *before* the cap, including tied plateaus."""
    ids = np.flatnonzero(eligible)
    kept, sent = set(), []
    for j in ids[np.argsort(-score[ids], kind='stable')]:
        p = int(j)
        if p-1 not in kept and p+1 not in kept:
            kept.add(p)
            if len(sent) < cap:
                sent.append(p)
    return kept, sent


def select(x, meta):
    """Verify all full lists against the blind replay, derive 1/3-window prefixes.

    Short prefixes reallocate on the first k windows only; never drop points
    from later windows after allocating across all five. No oracle arguments.
    """
    z = {k: np.asarray(x[k], float) for k in blind.MAPS}
    score, active, fine = blind.singleton(z)
    review = meta['review']
    if blind.marks(z, x['boxes'], score, active, fine) != review:
        raise ValueError('sealed marks changed')
    kept, sent = trace(score, active, 25)
    if sent != meta['targets']['short']:
        raise ValueError('short path changed')
    ink = z['ink']
    pad = np.pad(ink, 8, mode='edge')
    flank = [pad[8+i:8+i+len(ink)] for i in (-8, -6, -4, -3, 3, 4, 6, 8)]
    positive = ink > np.median(flank, axis=0)
    peak = score == maximum_filter1d(score, 3, mode='nearest')
    if not np.array_equal(active, (ink > 0) & positive & (fine >= .90) & (score >= .97) & peak):
        raise ValueError('gate decomposition mismatch')
    plans, traces = {}, {'C_JOINT': (None, kept, sent)}
    free = np.ones(len(ink), bool)
    for a, b in x['boxes']:
        free[a:b] = False
    first = review['first'][0]
    mixed = ~free
    free[first:first+61] = False
    mixed |= free
    for kind, legal in [('direct', free), ('joint', mixed)]:
        pts = dict(review[kind])
        reject = 'free_reject' if kind == 'direct' else 'all_reject'
        keep, actual = trace(score, active & legal, 25)
        if actual != pts[reject]:
            raise ValueError('direct gate mismatch')
        traces[reject] = (legal, keep, actual)
        for method, points in review[kind].items():
            if len(points) > 25 or not legal[points].all() or np.any(np.diff(sorted(points)) < 2):
                raise ValueError('invalid direct marks')
            if method not in (reject, 'split'):
                if len(points) < len(actual):
                    raise ValueError('matched prefix unavailable')
                pts['budget_'+method] = points[:len(actual)]
        plans[5, kind] = pts
    for name in WINDOWS:
        row = review['windows'][name]
        for k in (1, 3, 5):
            starts = row['starts'][:k]
            ids = np.array(sorted(j for a in starts for j in range(a, a+61)), int)
            cap = 5*len(starts)
            pts = {a: v[:cap] for a, v in row['marks'].items()
                   if a in ('ink3', 'clip3', 's3', 's2', 's1', 'uniform', 'shift')}

            # Gap is measured on the original axis, even across disjoint windows.
            legal = np.zeros(len(score), bool)
            legal[ids] = True
            pts['pool'] = blind.top(score, legal, cap, 2)
            pts['reject'] = blind.top(score, legal & active, cap, 2)
            n = len(pts['reject'])
            pts.update(budget_s=pts['pool'][:n], budget_ink=blind.top(ink, legal, n, 2),
                       budget_clip=blind.top(fine, legal, n, 2))
            if k == 5:
                if pts != row['marks']:
                    raise ValueError('window replay changed')
                keep, actual = trace(score, active & legal, cap)
                if actual != pts['reject']:
                    raise ValueError('window gate mismatch')
                traces[name+'.reject'] = (legal, keep, actual)
                pts = row['marks']
            plans[k, name] = pts
    return plans, (score, fine, positive, peak, traces)


def patch(p, n):
    # First W60 containing p, including partially overlapping tail. cf13.column
    # gives the same 0..14 bins as integer division by four for all 60 offsets.
    start = min(p//60*60, n-60)
    return start, (p-start)//4


def expansion(points, width, prefix):
    """Centered, clipped, never wrapped. Repeated dots pay individually."""
    n = len(prefix)-1
    intervals = []
    raw = empty = 0
    for p in sorted(points):
        if not 0 <= p < n:
            raise ValueError('invalid point')
        a, b = max(0, p-width//2), min(n, p+width//2+1)
        raw += b-a
        empty += int(prefix[b] == prefix[a])
        if intervals and intervals[-1][1] >= a:
            intervals[-1] = (intervals[-1][0], b)
        else:
            intervals.append((a, b))
    union = sum(b-a for a, b in intervals)
    normal = union-sum(int(prefix[b]-prefix[a]) for a, b in intervals)
    return dict(union=union, normal=normal, overlap=raw-union, empty=empty, intervals=intervals)


def count(ids, sizes):
    bins = Counter(1 if sizes[i] == 1 else 2 if sizes[i] <= 60 else 3 for i in ids)
    return dict(single=bins[1], short2=bins[2], long=bins[3], short=bins[1]+bins[2],
                total=len(ids))


def compare(before, after, sizes):
    out = {}
    for tag, ids in [('before', before), ('kept', before & after), ('gain', after-before),
                     ('lost', before-after), ('after', after)]:
        for g, v in count(ids, sizes).items():
            out[g+'_'+tag] = v
    for g in SIZES:
        gain, lost = out[g+'_gain'], out[g+'_lost']
        out[g+'_net'] = gain-lost
        out[g+'_affected'] = int(bool(gain or lost))
        out[g+'_max_loss'] = lost
    return out


def tagged(tag, row):
    return {tag+k: v for k, v in row.items()}


def one_rank(z, p):
    order = np.argsort(-z, kind='stable')
    inv = np.empty_like(order)
    inv[order] = np.arange(1, len(z)+1)
    return inv[p]


def single_records(c, x, curves, signals, d0, plans, stream, key):
    """One private record per true singleton. Separate parallel smoother paths."""
    score, fine, positive, peak, traces = signals
    n = len(score)
    a, b = runs(c['ids'] > 0).T
    which = np.flatnonzero(b-a == 1)
    ps = a[which]
    if not len(ps):
        return []
    ranks = {k: one_rank(curves[k], ps) for k in ('W2', 'PERM', 'C_LONG', 'C_JOINT')}
    alarms = {}
    for mode in ('Bi', 'CAP240'):
        masks, peaks = reads({k: curves[k] for k in ('M2', 'C_LONG', 'C_JOINT')}, mode)
        for arm in ('C_LONG', 'C_JOINT'):
            alarms[mode, arm] = masks[arm], set(peaks[arm])
    patches = {name: {patch(p, n) for p in sent} for name, (_, _, sent) in traces.items()}
    exact = defaultdict(list)
    for (k, kind), choices in plans.items():
        if k == 5:
            for arm, points in choices.items():
                for p in points:
                    exact[p].append(kind+'.'+arm)
    out = []
    for j, (i, p) in enumerate(zip(which.tolist(), ps.tolist(), strict=True)):
        gaps = ([p-b[i-1]] if i else []) + ([a[i+1]-p-1] if i+1 < len(a) else [])
        gap = min(gaps, default=n)
        start, col = patch(p, n)
        off = p-start
        state = 'd0_hit' if p in d0 else 'inside_missed' if i+1 in c['old'] else 'outside'
        ink = float(x['ink'][p])
        row = dict(key=key, event=i+1, p=p, state=state, first_window=i+1 in c['first'],
                   gap='none' if not gaps else '1' if gap == 1 else '2-5' if gap <= 5
                   else '6-60' if gap <= 60 else 'gt60',
                   sign='positive' if ink > 0 else 'negative' if ink < 0 else 'zero',
                   seam=min(off, 59-off), edge=min(off % 4, 3-off % 4),
                   structure='mixed' if np.any(b-a >= 61) else 'short_only',
                   ink=ink, S=float(score[p]), f=float(fine[p]), ranks={k: int(v[j]) for k, v in ranks.items()},
                   exact_marks=exact[p], paths={})
        for mode in ('Bi', 'CAP240'):
            for tag, arm in (('pre', 'C_LONG'), ('post', 'C_JOINT')):
                mask, peaks = alarms[mode, arm]
                row[mode+'_'+tag] = dict(alarm=bool(mask[p]), peak=p in peaks)
        for name, (legal, keep, sent) in traces.items():
            gates = dict(candidate=legal is None or bool(legal[p]), ink=ink > 0,
                         residual=bool(positive[p]), fine=bool(fine[p] >= .90),
                         score=bool(score[p] >= .97), local_max=bool(peak[p]),
                         spacing=p in keep, quota=p in sent, exact=p in sent)
            dist = min((abs(p-v) for v in sent), default=n)
            path = dict(gates=gates, near1=dist <= 1, near2=dist <= 2,
                        patch=(start, col) in patches[name], win5=dist <= 2, win61=dist <= 30)
            for mode in ('Bi', 'CAP240'):
                stages = dict(gates, **row[mode+'_post'])
                path[mode] = next((k for k, v in stages.items() if not v), 'success')
            row['paths'][name] = path
        stream.write(json.dumps(row, allow_nan=False, separators=(',', ':'))+'\n')
        out.append(row)
    return out


def funnel(records):
    stats = defaultdict(Counter)
    for r in records:
        groups = ['all', 'gap_'+r['gap'], 'ink_'+r['sign'], 'patch_edge_'+str(r['edge']),
                  'seam_'+(str(r['seam']) if r['seam'] <= 2 else 'gt2'), r['structure'],
                  'in_first' if r['first_window'] else 'not_first']
        for name, path in r['paths'].items():
            t = Counter(events=1)
            live = True
            for stage, passed in path['gates'].items():
                live &= passed
                t['survive_'+stage] = int(live)
            for k in ('near1', 'near2', 'patch', 'win5', 'win61'):
                t[k] = int(path[k])
            for k, rank in r['ranks'].items():
                t['rank_sum_'+k] = rank
            t['rank_improved'] = int(r['ranks']['C_LONG'] > r['ranks']['C_JOINT'])
            for mode in ('Bi', 'CAP240'):
                t['first_'+mode+'_'+path[mode]] = 1
                for k in ('alarm', 'peak'):
                    for phase in ('pre', 'post'):
                        t[mode+'_'+phase+'_'+k] = int(r[mode+'_'+phase][k])
                    t['survive_'+mode+'_'+k] = int(live and r[mode+'_post'][k])
            for g in groups:
                stats[name, r['state'], g].update(t)
    return stats


def capacity(points, k):
    # NIGHT12 limits12.capacity, also used when the optional reporting modules
    # imported by limits12 are absent on the score host.
    last, spaced = -3, 0
    for p in points:
        if p-last >= 3:
            last, spaced = p, spaced+1
    return min(k, len(points)), min(k, spaced)


def window_stats(c, starts, k, oracle, ink):
    ids, sizes, prefix = c['ids'], c['size'], c['prefix']
    out = Counter(windows=len(starts), window_cap=k, oracle=oracle, window_points=61*len(starts))
    density = {}
    for a in starts:
        if not c['legal'][a]:
            raise ValueError('window enters protected space')
        h = ids[a:a+61]
        single = np.flatnonzero(sizes[h] == 1)
        out['visible'] += len(single)
        out['window_normal'] += 61-int(prefix[a+61]-prefix[a])
        out['window_empty'] += int(not h.any())
        kind = 'dense' if len(single) >= 2 else 'isolated' if len(single) else 'none'
        density[a] = (kind, len(single))
        out['windows_'+kind] += 1
        # Historical limits12 diagnostic only. Ten dots never enter C2 decisions.
        ink10 = blind.top(ink[a:a+61], np.ones(61, bool), 10, 3)
        for q in (1, 3, 5, 10):
            any_k, spaced = capacity(single, q)
            hits = len(set(ink10[:q]).intersection(single))
            if not hits <= spaced <= any_k:
                raise ValueError('historical capacity mismatch')
            out['ink3_hit'+str(q)] += hits
            out['count'+str(q)] += any_k
            out['spaced'+str(q)] += spaced
    out['pooled_cap'] = min(5*len(starts), out['visible'])
    if out['visible'] > oracle:
        raise ValueError('visibility exceeds oracle')
    return out, density


def long_stats(c, boxes):
    """Unchanged M2 only: review windows never become official alarm boxes."""
    z = Counter()
    for l, r in runs(c['ids'] > 0):
        if r-l < 61:
            continue
        parts = [(a, b) for a, b in boxes if a < r and b > l]
        covered = sum(min(b, r)-max(a, l) for a, b in parts)
        gaps = [max(0, b-a) for a, b in zip([l]+[b for _, b in parts],
                                            [a for a, _ in parts]+[r], strict=True)]
        z.update(long_points=int(r-l), long_covered_points=int(covered),
                 long_fraction_sum=float(covered/(r-l)), long_full=int(covered == r-l),
                 long_fragments=max(0, len(parts)-1), long_max_gap_sum=int(max(gaps)))
        if parts:
            def iou(pair):
                a, b = pair
                return (min(r, b)-max(l, a))/(max(r, b)-min(l, a))
            a, b = max(parts, key=iou)
            z.update(long_iou_sum=float(iou((a, b))), start_abs_sum=int(abs(a-l)),
                     end_abs_sum=int(abs(b-r)))
    return z


def measure(c, points, boxes, d0, prefixes, cap, window, density):
    size, ids = c['size'], c['ids']
    if len(set(points)) != len(points) or len(points) > cap:
        raise ValueError('duplicate or excess charge')
    hit = set(ids[points])-{0}
    inside = [p for p in points if boxes[p]]
    outside = [p for p in points if not boxes[p]]
    new = hit-c['seen']
    normal = int((ids[points] == 0).sum())
    row = Counter(window)
    row.update(cap=cap, sent=len(points), normal=normal, unused=cap-len(points),
               active=int(bool(points)), unsent=int(not points), no_new=int(not new),
               no_new_single=int(not count(new, size)['single']),
               inside=len(inside), outside=len(outside), repeat_d0=len(d0.intersection(points)),
               inside_normal=int((ids[inside] == 0).sum()), outside_normal=int((ids[outside] == 0).sum()),
               adjacent=int((np.diff(sorted(points)) == 1).sum()),
               repeat_event=len(points)-normal-len(hit))
    for k, v in count(new, size).items():
        row['new_'+k] = v
    for a, (kind, visible) in density.items():
        local = [p for p in points if a <= p < a+61]
        got = int((size[ids[local]] == 1).sum())
        row['sent_'+kind] += len(local)
        row['hit_'+kind] += got
        row['unmarked_'+kind] += int(not local)
        if kind == 'dense':
            row['dense_all'] += int(got == visible)
            row['dense_one'] += int(got == 1)
            row['dense_missed'] += int(not got)
    expanded = {}
    for width in (5, 61):
        stats = expansion(points, width, c['prefix'])
        spans = stats.pop('intervals')
        for name, value in stats.items():
            row[name+str(width)] = value
        seen = set()
        merged = gap_normal = 0
        for a, b in spans:
            touched = set(ids[a:b])-{0}
            seen.update(touched)
            if len(touched) > 1:
                merged += 1
                hit_points = np.flatnonzero(ids[a:b])
                gap_normal += int(hit_points[-1]-hit_points[0]+1-len(hit_points))
        expanded[width] = seen
        for name, prefix in prefixes.items():
            row[name+str(width)] = sum(int(prefix[b]-prefix[a]) for a, b in spans)
        row['merged'+str(width)] = merged
        row['gap_normal'+str(width)] = gap_normal
    return row, hit, new, expanded


def file_rows(y, x, curves, meta, plans, signals, centers, old_windows, stream, key):
    if len(y) != len(x['d']) or not np.array_equal(curves['M2'], x['d']):
        raise ValueError('truth or M2 alignment')
    review, boxes = meta['review'], x['boxes']
    c = events.first(y, boxes, review['first'])
    ids, sizes = c['ids'], c['size']
    total = set(range(1, len(sizes)))
    mask = np.zeros(len(y), bool)
    for a, b in boxes:
        mask[a:b] = True
    d0 = set(centers)
    if len(d0) != len(centers) or any(not 0 <= p < len(y) or not mask[p] for p in centers):
        raise ValueError('invalid D0')
    protected = set(ids[centers])-{0}
    start = review['first'][0]
    seen = mask.copy()
    seen[start:start+61] = True
    old = np.zeros_like(mask)
    for a, b in old_windows:
        old[a:b] = True
    def pref(v):
        return np.r_[0, v.cumsum()]
    prefixes = dict(extra_seen=pref(~seen), extra_seen_normal=pref(~seen & (y == 0)),
                    extra_d0=pref(~old), extra_d0_normal=pref(~old & (y == 0)))
    smooth = blind.r.bi(curves['M2'], max(1, len(y)//100))
    peaks = [a+smooth[a:b].argmax() for a, b in boxes]
    p0 = set(ids[peaks])-{0}
    base = dict(points=len(y), boxes=len(boxes), alarms=int(mask.sum()),
                empty=sum(int(not y[a:b].any()) for a, b in boxes),
                normal=int((mask & (y == 0)).sum()), centers=len(d0),
                d0_normal=int((ids[centers] == 0).sum()), d0_union=int(old.sum()),
                d0_union_normal=int((old & (y == 0)).sum()),
                **count(total, sizes), **tagged('covered_', count(c['old'], sizes)),
                **tagged('d0_', count(protected, sizes)), **tagged('seen_', count(c['seen'], sizes)),
                **tagged('peak_', count(p0, sizes)), **long_stats(c, boxes))
    records = single_records(c, x, curves, signals, d0, plans, stream, key)
    states = {r['p']: r['state'] for r in records}
    singles = set(states)
    by_patch = Counter(patch(p, len(y)) for p in singles)
    for name, points in [('d0', centers), ('peak', peaks)]:
        for radius in (1, 2, 30):
            nearby = set(q for p in points for q in range(p-radius, p+radius+1))
            base[f'{name}_near{radius}'] = len(singles & nearby)
        base[name+'_same_patch'] = sum(by_patch[v] for v in {patch(p, len(y)) for p in points})
    base['d0_projected_single'] = sum(int(old[p]) for p in singles)
    if (len(singles) != base['single'] or base['d0_single'] != sum(s == 'd0_hit' for s in states.values())
            or base['covered_single'] != sum(s != 'outside' for s in states.values())):
        raise ValueError('singleton denominators disagree')
    result = dict(base=base, budget={}, marks={}, paired={}, funnel=funnel(records))
    oracles = {k: events.oracle(c, k) for k in (1, 3, 5)}
    for (k, kind), choices in plans.items():
        fixed = {'joint': 'all_s', 'direct': 'free'}.get(kind, 'pool')
        reject = {'joint': 'all_reject', 'direct': 'free_reject'}.get(kind, 'reject')
        starts = review['windows'][kind]['starts'][:k] if kind in WINDOWS else []
        window, density = window_stats(c, starts, k, oracles[k], x['ink']) if kind in WINDOWS else ({}, {})
        cap = 5*k
        data = {a: measure(c, pts, mask, d0, prefixes, cap, window, density)
                for a, pts in choices.items()}
        for arm, (budget, hit, new, expanded) in data.items():
            idx = k, kind, arm
            base_budget, base_hit, base_new, _ = data[fixed]
            gain = hit-protected if kind == 'joint' else new
            reference = base_hit-protected if kind == 'joint' else base_new
            budget['no_new'] = int(not gain)
            budget['no_new_single'] = int(not count(gain, sizes)['single'])
            budget['available'] = 5*len(starts) if kind in WINDOWS else cap
            budget['eligible_files'] = int(bool(budget['available']))
            budget['empty_delivery'] = int(bool(budget['available']) and not budget['sent'])
            budget['matched_cap'] = data[reject][0]['sent']
            budget['fixed_sent'] = base_budget['sent']
            budget['fixed_normal'] = base_budget['normal']
            budget.update(tagged('gain_', count(gain, sizes)))
            budget.update(saved_normal=base_budget['normal']-budget['normal'],
                          saved_sent=base_budget['sent']-budget['sent'],
                          missed_fixed=len(reference-gain), gained_fixed=len(gain-reference),
                          missed_fixed_single=count(reference-gain, sizes)['single'],
                          gained_fixed_single=count(gain-reference, sizes)['single'])
            if kind in WINDOWS:
                if budget['new_single'] > window['pooled_cap']:
                    raise ValueError('pooled capacity exceeded')
                if arm in ('ink3', 's3', 'clip3') and budget['new_single'] > window['spaced5']:
                    raise ValueError('spaced capacity exceeded')
                if arm == 'ink3' and budget['new_single'] != window['ink3_hit5']:
                    raise ValueError('signed ink replay differs')
            result['budget'][idx] = budget
            row = tagged('d0_', compare(protected, protected | hit, sizes))
            row.update(tagged('peak_', compare(p0, p0 | hit, sizes)))
            row.update(tagged('m2_', compare(c['old'], c['old'] | hit, sizes)))
            for width, touched in expanded.items():
                row.update(tagged(f'win{width}_', count(touched-c['seen'], sizes)))
                row[f'expanded{width}_single'] = count(touched, sizes)['single']
            pts = choices[arm]
            row['near1'] = len(singles.intersection(q for p in pts for q in (p-1, p, p+1)))
            row['near2'] = len(singles.intersection(q for p in pts for q in range(p-2, p+3)))
            row['same_patch'] = sum(by_patch[v] for v in {patch(p, len(y)) for p in pts})
            if row['near2'] != row['expanded5_single']:
                raise ValueError('tolerance disagrees with union')
            row.update(tagged('new_', count(new, sizes)))
            row.update(tagged('exact_', count(hit, sizes)))
            row.update(tagged('inside_', count((hit-protected) & c['old'], sizes)))
            for state in ('outside', 'inside_missed', 'd0_hit'):
                row['single_'+state] = sum(states.get(p) == state for p in pts)
            result['marks'][idx] = row
            # Event IDs compared directly, so churn with zero net is visible.
            refs = {fixed}
            if kind in WINDOWS:
                refs.add('ink3')
            if arm == reject:
                refs.update(a for a in choices if a.startswith('budget_'))
            for ref in sorted(refs-{arm}):
                other, old_hit, old_new, _ = data[ref]
                if ref.startswith('budget_') and other['sent'] != budget['sent']:
                    raise ValueError('unequal delivery')
                before, after = (old_hit-protected, hit-protected) if kind == 'joint' else (old_new, new)
                paired = compare(before, after, sizes)
                paired.update(normal_delta=budget['normal']-other['normal'],
                              sent_delta=budget['sent']-other['sent'])
                for a, (group, _) in density.items():
                    interval_ids = set(ids[a:a+61])-{0}
                    for tag, changed in [('gain', after-before), ('lost', before-after)]:
                        field = group+'_'+tag
                        paired[field] = paired.get(field, 0)+count(changed & interval_ids, sizes)['single']
                result['paired'][k, kind, arm, ref] = paired
    return result

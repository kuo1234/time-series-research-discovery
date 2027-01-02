"""NIGHT11: blind supplemental five-sample reviews. Only score sees y and D.

propose returns pool (at most five records, descending B), short (fixed
NIGHT10 S6 list) and arms (ordered lists of supplemental centers):

  L6    unchanged L6 + S6
  W2    unchanged W2 prefix at L6's file budget
  peak  strongest B in the new pool + S6
  area  strongest area in the same pool + S6
  equal area only for an existing L6 slot; retain L6 if pool empty + S6
  gate  area winner only if B >= 3.5 and E > 0 + S6 (no backfill)

peak and area can open a long slot without an old L6. Each long center
precedes S6; neither the original boxes nor D are part of these lists.
"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'night10'))
try:
    import locate
finally:
    sys.path.pop(0)


def _long_geometry(legal, prefix):
    out = np.zeros_like(legal)
    out[30:-30] = legal[30:-30] & (prefix[61:] == prefix[:-61])
    return out


def _valley(x):
    """Veto a fine-scale 3-point trough >=1 z below BOTH adjacent 15s."""
    z = (locate._strength(x['fine']) + locate._strength(x['local'])) / 2
    sides = np.convolve(z, np.ones(15) / 15, 'valid')
    middle = np.convolve(z, np.ones(3) / 3, 'valid')
    veto = np.zeros(z.size, bool)
    veto[16:-16] = middle[15:-15] + 1 <= np.minimum(sides[:-18], sides[18:])
    return veto


def _pool(x, legal, prefix, short):
    """B = NIGHT10 L6 max of separate experts' weakest 15 means in 61.

    One peak per contiguous B>=2 region on box-free 61 spans, *before*
    cell/spacing/trough exclusions so a plateau cannot fill the pool.
    W counts the union of those spans [left,right). E is the winning
    expert's 61 mean minus the higher of two 30-point flank means outside
    that union (truncate at file edges; E=0 if either flank absent).
    Ties: NIGHT10 first plateau lower midpoint, coarse before deep,
    higher B before earlier center. Keep nonoverlapping 61-point peaks.
    """
    free = locate._exclude(legal, short)
    if not _long_geometry(free, prefix).any():
        return []
    free &= ~_valley(x)
    coarse = np.minimum(locate._strength(x['c']), locate._strength(x['c2']))
    deep = locate._strength(x['deep'])
    bc, bd = locate._sustained(coarse), locate._sustained(deep)
    b = np.maximum(bc, bd)
    supported = (b >= 2) & (prefix[61:] == prefix[:-61])
    edges = np.flatnonzero(np.diff(supported, prepend=False, append=False))
    candidates = []
    for lo, hi in edges.reshape(-1, 2):
        peak = locate._best(b[lo:hi], free[lo+30:hi+30], 2, lo+30)
        if peak:
            c = peak[0]
            candidates.append((float(b[c-30]), c, int(lo), int(hi+60)))
    pool = []
    for B, c, left, right in sorted(candidates, key=lambda t: (-t[0], t[1])):
        if any(abs(c - p['center']) < 61 for p in pool):
            continue
        z = coarse if bc[c-30] >= bd[c-30] else deep
        E = 0.
        if left and right < len(z):
            flank = max(z[max(0, left-30):left].mean(), z[right:right+30].mean())
            E = float(z[c-30:c+31].mean() - flank)
        W = right - left
        area = .3 * B + .4 * E + .8 * np.clip(np.log2(W / 61), 0, 4)
        pool.append(dict(center=c, left=left, right=right, B=B, E=E, W=W, area=float(area)))
        if len(pool) == 5:
            break
    return pool


def _arms(old, pool):
    s = list(old['S6'])
    l = list(old['L6'])
    best = max(pool, key=lambda p: p['area'], default=None)
    area = [best['center']] if best else []
    gate = area if best and best['B'] >= 3.5 and best['E'] > 0 else []
    return dict(L6=l+s, W2=old['W2'][:len(l+s)],
                peak=[p['center'] for p in pool[:1]] + s, area=area+s,
                equal=(area if l and area else l) + s, gate=gate+s)


def propose(x, boxes, old):
    """Use the eight NIGHT10 float64 maps and the original locate.propose output."""
    n = x['d'].size
    for key in ('d', 'w2', 'c', 'c2', 'local', 'fine', 'deep', 'ink'):
        a = x[key]
        if a.shape != (n,) or a.dtype != np.float64 or not np.isfinite(a).all():
            raise ValueError(f'{key}: expected {n} finite float64 scores')
    legal, prefix = locate._geometry(n, boxes)
    short = list(old['S6'])
    pool = _pool(x, legal, prefix, short)
    return dict(pool=pool, short=short, arms=_arms(old, pool))


def _validate(old, result, legal, long_ok):
    n = len(legal)
    pool = result['pool']
    pts = locate._centers([p['center'] for p in pool], n)
    short = locate._centers(old['S6'], n)
    long = locate._centers(old['L6'], n)
    w2 = locate._centers(old['W2'], n)
    if (len(pts) > 5 or any(b-a < 61 for a, b in zip(sorted(pts), sorted(pts)[1:]))
            or len(short) > 1 or len(long) > 1 or len(w2) > 2
            or not locate._exclude(long_ok, short)[pts + long].all()
            or not legal[short + w2].all() or len(w2) == 2 and abs(w2[0]-w2[1]) < 5):
        raise ValueError('illegal pool or control')
    arms = result['arms']
    if result['short'] != short or arms != _arms(old, pool):
        raise ValueError('supplemental arms inconsistent with pool or controls')
    for points in arms.values():
        locate._centers(points, n)
        if len(points) > len(w2) or len(points) == 2 and abs(points[0]-points[1]) < 5:
            raise ValueError('unmatched budget or overlapping reviews')
    return pts, short, w2


def score(y, boxes, D, old, result):
    """Return additive Python int rows, one per arm plus a file-level funnel.

    Suffixes total, long (>=61), short (1..60), single (subset of short)
    count distinct positive runs. remaining_* excludes runs touching any
    original box or hit at a D center. geom_* allows any legal five-point
    center; geom61_* also requires box-free 61. pool_* is all pool centers
    plus S6; first_* is area winner plus S6 before gating/budgeting.
    pool_L/first_L count just the long route; pool_S counts S6.

    Arm rows: bare suffixes are actual new exact hits; gain/lost are gross
    set differences vs L6+S6. ref_* is W2 truncated to this arm's sent
    count, w2_gain/lost are differences vs that prefix. hit5_* allows
    any of five samples (diagnostic only). normal/normal5 count normal
    centers/samples; empty counts all-normal windows. repeat is duplicate
    positive centers, D_repeat and extension count distinct D hits and
    box-touched non-D hits. D/merged/D_lost use all runs. long_L_only,
    long_S_only and long_both attribute new long events to routes.

    funnel: every file contributes, including abstentions. L6/W2/peak/
    gate/equal_* are exact new hits. both_zero_active flags files actually
    sent by L6 with zero new events for both L6 and matched W2; both_zero
    includes inactive files. stage_* is one-hot by furthest stage reached
    by any remaining event: no_remaining, geometry blocked, pool missed,
    rank missed, first hit. Filter before summing for subgroup breakdowns.
    """
    y = np.asarray(y)
    if y.ndim != 1 or y.dtype.kind not in 'biuf' or not np.all((y == 0) | (y == 1)):
        raise ValueError('expected binary 1-D labels')
    legal, prefix = locate._geometry(len(y), boxes)
    long_ok = _long_geometry(legal, prefix)
    pts, short, w2 = _validate(old, result, legal, long_ok)
    fixed = locate._centers(D, len(y))
    arms = result['arms']

    edges = np.diff(y.astype(np.int8), prepend=0, append=0)
    starts, stops = np.flatnonzero(edges > 0), np.flatnonzero(edges < 0)
    lengths = np.r_[0, stops-starts]
    ids = (edges[:-1] > 0).cumsum()
    ids[y == 0] = 0

    def hits(points):
        return set(ids[points].tolist()) - {0}

    def counts(events, key=''):
        long = sum(int(lengths[i] >= 61) for i in events)
        single = sum(int(lengths[i] == 1) for i in events)
        return {key+'total': len(events), key+'long': long,
                key+'short': len(events)-long, key+'single': single}

    d = hits(fixed)
    remaining = set((1 + np.flatnonzero(prefix[stops] == prefix[starts])).tolist()) - d
    geom = hits(legal & (y == 1)) & remaining
    pool = hits(pts + short) & remaining
    new = {arm: hits(points) & remaining for arm, points in arms.items()}
    base, first = new['L6'], new['area']
    common = dict(files=1, **counts(remaining, 'remaining_'), **counts(geom, 'geom_'),
                  **counts(hits(long_ok & (y == 1)) & remaining, 'geom61_'),
                  **counts(pool, 'pool_'), **counts(hits(pts) & remaining, 'pool_L_'),
                  **counts(hits(short) & remaining, 'pool_S_'), **counts(first, 'first_'),
                  **counts(hits(arms['area'][:len(arms['area'])-len(short)]) & remaining, 'first_L_'))
    both_zero = not base and not new['W2']
    active = bool(arms['L6'])
    funnel = dict(common, active=int(active), both_zero=int(both_zero),
                  both_zero_active=int(active and both_zero), pool_size=len(pts),
                  long_slots=len(old['L6']), short_slots=len(short), sent=len(arms['L6']))
    for arm, events in new.items():
        funnel.update(counts(events, arm+'_'))
    assert first <= pool <= geom <= remaining
    stages = ('no_remaining', 'geometry', 'pool', 'rank', 'first')
    depth = sum(map(bool, (remaining, geom, pool, first)))
    for i, stage in enumerate(stages):
        funnel['stage_'+stage] = int(i == depth)

    def reviews(points):
        events = hits(points)
        windows = [ids[c-2:c+3] for c in points]
        inside = {int(i) for window in windows for i in window if i}
        normal = len(points) - int(np.count_nonzero(ids[points]))
        return dict(sent=len(points), normal=normal, empty=sum(not w.any() for w in windows),
                    normal5=sum(5-int(np.count_nonzero(w)) for w in windows),
                    repeat=len(points)-normal-len(events), D_repeat=len(events & d),
                    extension=len(events - d - remaining), **counts(events & remaining),
                    **counts(inside & remaining, 'hit5_'))

    rows = {'funnel': funnel}
    for arm, points in arms.items():
        now = new[arm]
        ref_points = w2[:len(points)]
        ref = hits(ref_points) & remaining
        merged = hits(fixed + points)
        s = short if arm != 'W2' else []
        l = points[:len(points)-len(s)] if arm != 'W2' else []
        a, b = hits(l) & now, hits(s) & now
        row = dict(common, active=int(bool(points)), long_slots=len(l), short_slots=len(s),
                   D_sent=len(fixed), merged_sent=len(fixed)+len(points), **reviews(points))
        row.update({'ref_'+k: v for k, v in reviews(ref_points).items()})
        for key, events in [('gain_', now-base), ('lost_', base-now), ('w2_gain_', now-ref),
                            ('w2_lost_', ref-now), ('D_', d), ('merged_', merged),
                            ('D_lost_', d-merged)]:
            row.update(counts(events, key))
        row.update(long_L_only=counts(a-b)['long'], long_S_only=counts(b-a)['long'],
                   long_both=counts(a & b)['long'])
        assert row['D_lost_total'] == 0 and row['sent'] == row['ref_sent']
        assert row['sent'] == sum(row[k] for k in ('normal', 'repeat', 'D_repeat', 'extension', 'total'))
        rows[arm] = row
    return rows

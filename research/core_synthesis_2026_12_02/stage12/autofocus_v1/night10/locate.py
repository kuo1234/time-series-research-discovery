"""NIGHT10 supplemental reviews. Only score() receives labels and fixed D."""
import numpy as np


def _geometry(n, boxes):
    """Legal five-point centers and prefix counts of samples covered by Bi."""
    b = np.asarray(boxes)
    if isinstance(boxes, (tuple, list)) and not boxes:
        b = np.empty((0, 2), dtype=int)
    if b.ndim != 2 or b.shape[1] != 2 or b.dtype.kind not in 'iu':
        raise ValueError('expected integer [M, 2] boxes')
    left, right = b.T
    if np.any(left < 0) or np.any(left >= right) or np.any(right > n):
        raise ValueError('invalid half-open box')
    depth = np.zeros(n + 1, dtype=np.intp)
    np.add.at(depth, left, 1)
    np.add.at(depth, right, -1)
    prefix = np.r_[0, np.cumsum(depth[:-1].cumsum() > 0)]
    legal = np.zeros(n, bool)
    cell = np.arange(2, n - 2) % 60
    legal[2:-2] = (cell >= 2) & (cell <= 57) & (prefix[5:] == prefix[:-5])
    return legal, prefix


def _strength(a, low=False):
    """NIGHT09 whole-map scaling; L7 tries the lower-tail estimate first."""
    v = a / max(np.max(np.abs(a)), np.finfo(float).tiny)
    if low:
        q05, q20 = np.quantile(v, [.05, .20])
        scale = (q20 - q05) / .80323
        if scale > 1e-12:
            return np.clip((v - (q20 + .84162 * scale)) / scale, 0., 12.)
    delta = v - np.median(v)
    scale = 1.4826 * np.median(np.abs(delta))
    if scale == 0:
        scale = delta.max() / 12
    return np.clip(delta / max(scale, 1e-12), 0., 12.)


def _sustained(z):
    means = np.convolve(z, np.ones(15), mode='valid') / 15
    return np.lib.stride_tricks.sliding_window_view(means, 47).min(axis=1)


def _best(values, legal, floor, offset=0):
    """Lower midpoint of the first highest plateau on the legal domain."""
    ties = np.flatnonzero(legal & (values == np.max(values, where=legal, initial=-np.inf))
                          & (values >= floor))
    if not ties.size:
        return []
    gaps = np.flatnonzero(np.diff(ties) > 1)
    end = ties[gaps[0]] if gaps.size else ties[-1]
    return [int((ties[0] + end) // 2 + offset)]


def _exclude(legal, centers):
    free = legal.copy()
    for p in centers:
        free[max(0, p - 4):p + 5] = False
    return free


def propose(x, boxes):
    """Return ordered W2 and zero/one each of L6, S6, L7, S7 as int lists.

    Each review fits one zero-based 60-sample cell. Different reviews may
    share a cell, but their five samples must be disjoint within an arm.
    """
    n = x['d'].size
    for k in ('d', 'w2', 'c', 'c2', 'local', 'fine', 'deep', 'ink'):
        a = x[k]
        if a.shape != (n,) or a.dtype != np.float64 or not np.isfinite(a).all():
            raise ValueError(f'{k}: expected {n} finite float64 scores')
    legal, prefix = _geometry(n, boxes)
    out = {k: [] for k in ('W2', 'L6', 'S6', 'L7', 'S7')}
    if not legal.any():
        return out
    for _ in range(2):
        candidates = np.flatnonzero(_exclude(legal, out['W2']))
        if candidates.size:
            out['W2'].append(int(candidates[np.argmax(x['w2'][candidates])]))

    votes = [_strength(x[k]) for k in ('d', 'fine', 'local', 'ink')]
    votes[-1][x['ink'] <= 0] = 0.
    short = np.partition(votes, 1, axis=0)[1]
    for tag in ('6', '7'):
        if n >= 61:
            coarse = np.minimum(_strength(x['c'], tag == '7'), _strength(x['c2'], tag == '7'))
            deep = _strength(x['deep'], tag == '7')
            support = np.maximum(_sustained(coarse), _sustained(deep))
            allowed = legal[30:-30] & (prefix[61:] == prefix[:-61])
            out['L' + tag] = _best(support, allowed, 3.5, 30)
        out['S' + tag] = _best(short, _exclude(legal, out['L' + tag]), 3.)
    return out


def _centers(points, n):
    if any(not isinstance(p, (int, np.integer)) or isinstance(p, bool)
           or not 0 <= int(p) < n for p in points):
        raise ValueError('invalid center')
    pts = list(map(int, points))
    if len(set(pts)) != len(pts):
        raise ValueError('duplicate center')
    return pts


def score(y, boxes, D, proposals):
    """Evaluation only. Return additive Python int rows W2, L6 (=L6+S6), L7.

    W2 uses its full list. ref_* is W2 truncated per file to that row's
    sent count. gain_*/lost_* are distinct event ID differences against
    that prefix. short includes single; long starts at 61. Only exact
    center hits on runs untouched by Bi and missed by D earn credit.
    normal5 counts normal samples, empty counts all-normal reviews.
    D_* and merged_* count all exact hits, including box-touched runs.
    """
    y = np.asarray(y)
    if y.ndim != 1 or y.dtype.kind not in 'biuf' or not np.all((y == 0) | (y == 1)):
        raise ValueError('expected binary 1-D labels')
    n = len(y)
    legal, prefix = _geometry(n, boxes)
    fixed = _centers(D, n)
    p = {k: _centers(proposals[k], n) for k in ('W2', 'L6', 'S6', 'L7', 'S7')}
    for k, pts in p.items():
        if len(pts) > (2 if k == 'W2' else 1) or not legal[pts].all():
            raise ValueError('illegal supplemental review')
        if k.startswith('L') and any(c < 30 or c + 30 >= n or
                                     prefix[c + 31] != prefix[c - 30] for c in pts):
            raise ValueError('illegal long support')

    # Positive run IDs start at 1. An overlap anywhere excludes the entire run.
    edges = np.diff(y.astype(np.int8), prepend=0, append=0)
    starts, stops = np.flatnonzero(edges > 0), np.flatnonzero(edges < 0)
    lengths = np.r_[0, stops - starts]
    touched = np.r_[False, prefix[stops] != prefix[starts]]
    ids = (edges[:-1] > 0).cumsum()
    ids[y == 0] = 0

    def hits(pts):
        return set(ids[pts].tolist()) - {0}

    old = hits(fixed)

    def reviews(pts):
        events = hits(pts)
        new = {i for i in events - old if not touched[i]}
        normals = [5 - int(np.count_nonzero(y[c - 2:c + 3])) for c in pts]
        normal = len(pts) - int(np.count_nonzero(ids[pts]))
        counts = dict(sent=len(pts), normal=normal, normal5=sum(normals),
                      empty=normals.count(5), repeat=len(pts) - normal - len(events),
                      D_repeat=len(events & old), extension=len(events - old - new))
        return new, counts

    groups = {'short': lengths <= 60, 'single': lengths == 1, 'long': lengths >= 61}
    rows = {}
    for arm in ('W2', 'L6', 'L7'):
        longs = [] if arm == 'W2' else p[arm]
        shorts = [] if arm == 'W2' else p['S' + arm[1]]
        pts = p['W2'] if arm == 'W2' else longs + shorts
        ref = p['W2'][:len(pts)]
        if len(ref) != len(pts) or (len(pts) == 2 and abs(pts[0] - pts[1]) < 5):
            raise ValueError('unmatched budget or overlapping reviews')
        now, row = reviews(pts)
        before, costs = reviews(ref)
        row.update({'ref_' + k: v for k, v in costs.items()})
        row.update(files=1, active=int(bool(pts)), long_slots=len(longs),
                   short_slots=len(shorts), D_sent=len(fixed), merged_sent=len(fixed) + len(pts))
        merged = hits(fixed + pts)
        for name, mask in groups.items():
            for key, events in [('', now), ('ref_', before), ('gain_', now - before),
                                ('lost_', before - now), ('D_', old), ('merged_', merged),
                                ('D_lost_', old - merged)]:
                row[key + name] = sum(int(mask[i]) for i in events)
            assert row['D_lost_' + name] == 0
            assert row[name] + row['lost_' + name] == row['ref_' + name] + row['gain_' + name]
        long_ids = {i for i in now if lengths[i] >= 61}
        a, b = long_ids & hits(longs), long_ids & hits(shorts)
        row.update(long_L_only=len(a - b), long_S_only=len(b - a), long_both=len(a & b))
        assert arm == 'W2' or a | b == long_ids
        assert row['sent'] == sum(row[k] for k in
                                  ('normal', 'repeat', 'D_repeat', 'extension', 'short', 'long'))
        rows[arm] = row
    return rows

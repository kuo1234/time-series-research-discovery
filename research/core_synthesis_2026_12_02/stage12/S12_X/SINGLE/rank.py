"""S60 NMS120: only immediately adjacent indices conflict."""
import numpy as np


def windows(points, starts, maximum=False):
    x = np.asarray(points, dtype=np.float64)
    return np.array([(v.max() if maximum else v.mean()) if np.isfinite(v).all() else np.nan
                     for s in starts for v in [x[s:s+240]]])


def rank(scores, event, late=False):
    ix = np.flatnonzero(np.isfinite(scores))
    order = ix[np.lexsort((-ix if late else ix, -scores[ix]))]
    pre, post = np.zeros((2, len(scores)), int)
    pre[order] = np.arange(1, len(order)+1)
    kept = []
    for i in order:
        if not post[max(0, i-1):i+2].any():
            kept.append(i)
            post[i] = len(kept)
    return pre, post, np.array(kept), next((post[i] for i in kept if event[i]), 0)


def worst(scores, event):
    """Exact adversarial rank, 0 if every event can be suppressed.

    A feasible kept set is independent and dominates every skipped valid vertex
    with a kept neighbour scoring >= it. Within ties, placing kept vertices
    first realises that set. Minimise best kept event score, then put all
    kept normal ties first and maximise their count plus higher normal scores.
    """
    x = np.where(np.isfinite(scores), scores, -np.inf).tolist()

    def count(limit):
        # DP over whether the previous two candidates survived.
        states = {(False, False): 0}
        for i, value in enumerate(x + [-np.inf]):
            nxt = {}
            for (left, mid), n in states.items():
                for right in (False, True):
                    if right and (mid or value == -np.inf or (event[i] and value > limit)):
                        continue
                    if i and not mid and x[i-1] > -np.inf:
                        if not ((left and x[i-2] >= x[i-1]) or (right and value >= x[i-1])):
                            continue
                    key = mid, right
                    gain = int(right and not event[i] and value >= limit)
                    nxt[key] = max(nxt.get(key, -1), n+gain)
            states = nxt
        return max(states.values(), default=-1)

    for limit in [-np.inf, *np.unique(scores[event & np.isfinite(scores)])]:
        n = count(limit)
        if n >= 0:
            return 0 if limit == -np.inf else n+1
    raise AssertionError('no feasible NMS')


if __name__ == '__main__':
    from itertools import permutations, product

    a = np.full(1200, .38)
    a[5] = np.nan
    scores = windows(a, np.arange(0, 961, 60))
    assert np.isnan(scores[0]) and np.ptp(scores[1:]) == 0
    for values in product([0., 1.], repeat=5):
        s = np.array(values)
        for begin in range(5):
            e = (np.arange(5) >= begin) & (np.arange(5) < begin+2)
            ranks = []
            for order in permutations(range(5)):
                if list(s[list(order)]) != sorted(values, reverse=True):
                    continue
                kept = []
                for i in order:
                    if all(abs(i-j) > 1 for j in kept):
                        kept.append(i)
                ranks.append(next((j for j, i in enumerate(kept, 1) if e[i]), 0))
            assert worst(s, e) == (0 if 0 in ranks else max(ranks))
    print('PASS')

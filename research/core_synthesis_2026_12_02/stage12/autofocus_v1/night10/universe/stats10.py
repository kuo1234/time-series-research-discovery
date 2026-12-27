"""Paired source bootstrap. Only aggregate outputs leave the score host."""
import numpy as np


def edges(y, mask):
    def runs(v):
        z = np.flatnonzero(np.diff(v.astype(bool), prepend=False, append=False))
        return z[::2], z[1::2]

    a, b = runs(y)
    l, r = runs(mask)
    hits = l.searchsorted(b) - r.searchsorted(a, side='right')
    empty = a.searchsorted(r) == b.searchsorted(l, side='right')
    i = matched = 0
    for t, u in zip(a, b):
        while i < len(r) and r[i] <= t:
            i += 1
        if i < len(l) and l[i] < u:
            i += 1
            matched += 1
    return [int(hits.sum()), int(empty.sum()), int((hits == 0).sum()),
            matched, len(l)-matched, len(a)-matched]


def paired(rows):
    names, ids = np.unique([r['source'] for r in rows], return_inverse=True)
    n = len(names)
    assert n > 1
    counts = np.bincount(ids)
    sample = np.random.default_rng(10).integers(n, size=(10000, n))
    w = np.zeros((10000, n))
    np.add.at(w, (np.arange(len(w))[:, None], sample), 1)
    w = np.vstack((np.ones(n), w, 1.-np.eye(n)))
    out, stats = {}, {}
    for arm in rows[0]['rank']:
        series = {}
        for metric in rows[0]['rank'][arm]:
            values = np.array([r['rank'][arm][metric] for r in rows])
            series[metric] = (w @ np.bincount(ids, weights=values)) / (w @ counts)
        by_source = np.zeros((n, 3, 6))
        np.add.at(by_source, ids, np.array([r['events'][arm] for r in rows]))
        for j, label in [(0, 'author'), (3, 'one')]:
            tp, fp, fn = np.moveaxis(by_source[:, :, j:j+3], 2, 0)
            denom = 2*tp + fp + fn
            assert np.all(denom > 0)
            ratio = 2*tp/denom
            for name, col in [('fixed', ratio[:, 0]), ('max', ratio.max(axis=1))]:
                series[label+'_'+name] = (w @ col) / w.sum(axis=1)
        stats[arm] = series
    for arm, series in stats.items():
        out[arm] = {}
        for metric, v in series.items():
            entry = dict(mean=float(v[0]))
            for ref in ('R0','R1'):
                d = v - stats[ref][metric]
                entry[ref] = dict(delta=float(d[0]), ci=np.quantile(d[1:10001], [.025,.975]).tolist(),
                                  loo=[float(d[10001:].min()), float(d[10001:].max())])
                if metric in rows[0]['rank'][arm]:
                    diff = [r['rank'][arm][metric] - r['rank'][ref][metric] for r in rows]
                    entry[ref].update(won=sum(int(x > 1e-12) for x in diff),
                                      lost=sum(int(x < -1e-12) for x in diff))
            out[arm][metric] = entry
    return out

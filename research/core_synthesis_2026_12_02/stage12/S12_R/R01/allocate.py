"""Run only after R0 succeeds. Per-fold selection is in tables.py."""
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from base import load, signals, read, write, r


def choose(order, k, q):
    blocked, picks = set(), []
    it = [iter(a) for a in order]
    for j in range(1, k+1):
        first = int(j*q//4 > (j-1)*q//4)
        for branch in (first, 1-first):
            i = next((int(i) for i in it[branch] if i not in blocked), None)
            if i is not None:
                blocked.update((i-1, i, i+1))
                picks.append((i, branch))
                break
        else:
            raise ValueError('budget not filled')
    return picks


def one(a):
    sid, c = a['id'], int(a['train_end'])
    _, y, sha, meta, scores = load(sid, int(a['E']))
    assert sha == a['input_sha'] and meta['scores_npz_sha256'] == a['point_sha']
    assert r.sha256(a['path']) == a['windows_sha']
    with np.load(a['path']) as f:
        starts, events = f['starts'], f['events']
        k = (len(starts)+99)//100
        left, right = events.T
        overlaps = np.searchsorted(left, starts+240)-np.searchsorted(right, starts, side='right')
        orders, masks = {}, {}
        for name, z in signals(scores, c).items():
            if name not in ('B0', 'W6', 'B0_max', 'L6B0', 'L12OM'):
                continue
            prefix = z[:c][np.isfinite(z[:c])]
            masks[name] = (y == 0) & np.isfinite(z) & (z > np.quantile(prefix, .99))
            values = f[name]
            valid = ~f[name+'_bad']
            assert np.array_equal(valid, np.isfinite(values))
            orders[name] = []
            for keys in [(starts,), (-starts,), (starts, overlaps)]:
                idx = np.lexsort((*keys, -values))
                orders[name].append(idx[valid[idx]])
    rows = []
    for q in (0, 1, 2):
        for expert in ('W6', 'L6B0', 'L12OM', 'B0_max'):
            picks = [choose(pair, k, q) for pair in zip(orders['B0'], orders[expert])]
            hits = [int(r.window_event_hits([starts[i] for i, _ in p], 0, events).sum())
                    for p in picks]
            union = np.zeros(len(y), bool)
            chosen = []
            for i, b in picks[0]:
                s = int(starts[i])
                chosen.append(s)
                union[s:s+240] |= masks[expert if b else 'B0'][s:s+240]
            assert sum(b for i, b in picks[0]) == k*q//4
            if not q:
                assert chosen == reference[sid]
            rows.append(dict(id=sid, arm=f'{q}/4:{expert}', events=len(events),
                             early=hits[0], late=hits[1], adverse=hits[2], minimum=min(hits),
                             K=k, normal=sum(int(not overlaps[i]) for i, b in picks[0]),
                             points=int(union.sum()), segments=int((union & ~np.r_[False, union[:-1]]).sum()),
                             starts=json.dumps(chosen, separators=(',', ':'))))
    return rows


if __name__ == '__main__':
    assert Path('base.status').read_text().strip() == '0'
    items = read('index.csv')
    reference = {a['id']: json.loads(a['starts']) for a in read('series.csv') if a['system'] == 'B0'}
    assert len(items) == len(reference) == 559
    with Pool(5) as pool:
        write('arms.csv', [a for rows in pool.map(one, items) for a in rows])

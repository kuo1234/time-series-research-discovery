"""Independently recompute all exact event sets using runs of positive indices."""
from pathlib import Path as P
import json, hashlib, numpy as np
from collections import Counter, defaultdict
here = P('../ink01')
v = P('../vit_parallel2')
load = lambda p: json.loads(p.read_bytes())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
r = load(here / 'aggregate.json')
reg = load(here / 'sealed.json')
assert r['sealed'] == sha(here / 'sealed.json') and r['code'] == sha(here / 'score.py')
rows = defaultdict(Counter)
totals = Counter()
checks = 0
for s, h in reg['files'].items():
    f = here / (s + '_slots.json')
    assert sha(f) == h
    data = load(f)
    stage = s if s.endswith('2') else 'REAL'
    panel = [s] if stage == s else [s, 'U350'] + (['U279'] if s != 'OVER' else [])
    labs = load(v / 'out' / (stage + '_opened.json'))['truth']
    image = load(here / (s + '.json'))
    maps = load(v / 'out' / (s + '_maps.json'))
    assert data['records'].keys() == maps['files'].keys() == image['records'].keys()
    for k, d in data['records'].items():
        assert image['records'][k]['image'] == maps['files'][k]['image']
        totals['images'] += image['records'][k]['views']
        totals['files'] += 1
        q = v / 'private' / stage / 'labels' / (k + '.npz')
        assert sha(q) == labs[k]
        with np.load(q) as z:
            y = z['y'].astype(bool)
        z = np.flatnonzero(y)
        runs = np.split(z, np.flatnonzero(np.diff(z) > 1) + 1) if len(z) else []
        event = {int(j): i for i, run in enumerate(runs) for j in run}
        sizes = [len(run) for run in runs]
        for method, ss in d.items():
            c = Counter()
            hits = {}
            c['N'] = len(ss)
            c['add'] = sum((row[0] != 0 for row in ss))
            c['free'] = sum((row[0] != 0 and row[-1] - row[-2] > 1 for row in ss))
            for j, n in enumerate(['RAW', 'DUAL', 'PIX', 'GAUSS', 'MID'], 1):
                ts = [row[j] for row in ss]
                assert len(ts) == len(set(ts))
                assert all((row[-2] <= row[j] < row[-1] and abs(row[j] - row[1]) <= 2 and (row[0] or row[j] == row[1]) for row in ss))
                H = {event[t] for t in ts if t in event}
                hits[n] = H
                c[n + '_short'] = sum((sizes[i] <= 60 for i in H))
                c[n + '_single'] = sum((sizes[i] == 1 for i in H))
                c[n + '_long'] = sum((sizes[i] > 60 for i in H))
                c[n + '_lost_long'] = sum((sizes[i] > 60 for i in hits['RAW'] - H))
                c[n + '_normal'] = sum((t not in event for t in ts))
                c[n + '_dup'] = len(ts) - len(H) - c[n + '_normal']
                c[n + '_mismatch'] = sum((t != row[2] for t, row in zip(ts, ss)))
                c[n + '_event_diff'] = len(hits.get('DUAL', H) ^ H) if j != 1 else len({event[row[2]] for row in ss if row[2] in event} ^ H)
            for a in panel:
                rows[a + '_' + method].update(c)
assert rows.keys() == r['results'].keys()
for k, c in rows.items():
    for key, x in c.items():
        assert x == r['results'][k][key], (k, key, x, r['results'][k][key])
        checks += 1
print('Independent event and position audit', checks, dict(totals))
assert totals == dict(images=426001, files=2270)

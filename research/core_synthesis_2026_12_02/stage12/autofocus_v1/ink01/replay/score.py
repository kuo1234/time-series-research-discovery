"""Label-side event comparison from a closed set of INK01 coordinates."""
from common import *
from collections import Counter, defaultdict
parent = P('../vit_parallel2')
here = P('../ink01')
q = load(here / 'sealed.json')
assert q['code'] == sha(here / 'predict.py') == '81d55bfec1673f4ffdbdb3b6d949212deb9a81176b1e9ef0d00321a3a0e80e9a'
assert set(q['files']) == {'OLD', 'OVER', 'REST', 'CHECK2', 'SHIFT2'}
opins = {'REAL': '15cdf548382ecf008968ac162689c44120fff9e3d5fb89be1ab0debad59b0887', 'CHECK2': '6a4e5845f22a5d3918b63aaf87c9836ed4f0e97748d444ee9c0c4f93cbc333d7', 'SHIFT2': 'f281f7190a31486770948ab093952f062fa3a5f666f74621fbf276a1cab8f61e'}
results = defaultdict(Counter)
counts = Counter()
perfile = {}
arms = ['RAW', 'DUAL', 'PIX', 'GAUSS', 'MID']
for s, h in q['files'].items():
    f = here / (s + '_slots.json')
    assert sha(f) == h
    obj = load(f)
    stage = s if s.endswith('2') else 'REAL'
    op = parent / 'out' / (stage + '_opened.json')
    assert sha(op) == opins[stage] and load(op)['seal'] == obj['parent']
    truth = load(op)['truth']
    panel = [s] if s.endswith('2') else [s, 'U350'] + (['U279'] if s != 'OVER' else [])
    for k, rows in obj['records'].items():
        path = parent / 'private' / stage / 'labels' / (k + '.npz')
        assert sha(path) == truth[k]
        y = readz(path)['y']
        assert np.isin(y, [0, 1]).all()
        ev = intervals(y)
        ids = np.full(len(y), -1, int)
        short = set()
        single = set()
        long = set()
        for i, (a, b) in enumerate(ev):
            ids[a:b] = i
            (short if b - a <= 60 else long).add(i)
            if b - a == 1:
                single.add(i)
        for p in panel:
            counts[p] += 1
        for mode, slots in rows.items():
            x = Counter()
            x['N'] = len(slots)
            x['add'] = sum((o[0] > 0 for o in slots))
            x['free'] = sum((o[0] > 0 and o[7] - o[6] > 1 for o in slots))
            hit = {}
            for j, name in enumerate(arms, 1):
                ps = [v[j] for v in slots]
                H = set(ids[ps]) - {-1}
                hit[name] = H
                norm = sum((not y[t] for t in ps))
                x[name + '_normal'] = norm
                x[name + '_dup'] = len(ps) - norm - len(H)
                assert x[name + '_dup'] >= 0
                for tag, mask in [('short', short), ('single', single), ('long', long)]:
                    x[name + '_' + tag] = len(H & mask)
                    x[name + '_lost_' + tag] = len(hit['RAW'] - H & mask)
                    x[name + '_gain_' + tag] = len(H - hit['RAW'] & mask)
                x[name + '_moved'] = sum((v[1] != v[j] for v in slots))
                x[name + '_mismatch'] = sum((v[2] != v[j] for v in slots))
                x[name + '_event_diff'] = len(set(ids[[v[2] for v in slots]]) - {-1} ^ H)
            x['DUAL_vs_PIX_moved_union'] = sum((v[2] != v[1] or v[3] != v[1] for v in slots))
            for pair in [(2, 3), (2, 4), (3, 4)]:
                a, b = pair
                x[arms[a - 1] + '_vs_' + arms[b - 1] + '_diff'] = sum((v[a] != v[b] for v in slots))
            for rep in range(20):
                rs = rng(k, rep)
                jj = [v[1] if not v[0] else int(rs.integers(v[6], v[7])) for v in slots]
                x['jitter%02d' % rep] = len(set(ids[jj]) - {-1} & short)
            for p in panel:
                results[p + '_' + mode].update(x)
            perfile[s + '_' + k + '_' + mode] = x
assert counts == dict(U350=350, U279=279, OLD=129, REST=150, OVER=71, CHECK2=1280, SHIFT2=640)
for key, r in sorted(results.items()):
    print(key, 'N/add/free', r['N'], r['add'], r['free'], 'diff D:P D:G P:G', r['PIX_mismatch'], r['GAUSS_mismatch'], r['PIX_vs_GAUSS_diff'], 'jitter', np.mean([r['jitter%02d' % j] for j in range(20)]), 'S,1,L,lostL,diffEvents', [(n, *[r[n + '_' + t] for t in ['short', 'single', 'long', 'lost_long', 'event_diff']]) for n in arms])
assert [(results['U350_' + mode][n + '_short'], results['U350_' + mode][n + '_single']) for mode in ['DONLY', 'L4'] for n in ['RAW', 'DUAL']] == [(380, 38), (416, 62), (396, 38), (449, 72)]
dump(here / 'private_counts.json', perfile)
dump(here / 'aggregate.json', dict(code=sha(__file__), sealed=sha(here / 'sealed.json'), time=stamp(), counts=counts, results=results))

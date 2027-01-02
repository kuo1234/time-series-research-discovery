"""Read only already frozen proposals and blind image summaries. Bi alpha .1, K."""
from common import *
from pathlib import Path as P
import io
parent = P('../vit_parallel2')
here = P('../ink01')
pins = {'OLD': '59c25eb00067a3d84ed29a05e369c6dce6adb98547967f45b461c650ff9d4145', 'OVER': 'f32821b3f6bd25a930aa94a242c9776360ac04717c0a2242bfcd3617d58a882d', 'REST': '22d68183e666162ff9f0d1e50482dd55c2bfbcbf91beeda86d022e7c5693b581', 'CHECK2': '2ae04fa81299f099d0490a04f3d8a0f67b3d114a25923e7e64bbd5d17f6a0fc7', 'SHIFT2': '784994ccc1cf46203f5629de7e62eee701d798c0089402c21c229df30bb8a6ff'}
parents_sha = {'REAL': 'a0d75e2940354e9b711d78ea2828ac7b6742214e289f6afa9bd6046824aa6519', 'CHECK2': '52ddc520761b151ecfdf170662b36fca13aedae57be5fc20e96930a14bc9a640', 'SHIFT2': '99e19cc637813ff0e63b58521454abd5cbb6df24848f906053eaadffc5d1f81a'}

def one(k):
    info = registry[k]
    d = parent / 'private' / stage / 'pred' / k
    p = d / 'seal.json'
    assert sha(p) == seals[k]
    v = load(p)
    assert v['key'] == k and v['cache'] == info['sha'] and (v['T'] == info['T'])
    assert sha(d / 'views.pkl.gz') == v['files']['views.pkl.gz']
    a = pickle.loads(gzip.decompress((d / 'views.pkl.gz').read_bytes()))['detail']['Bi', '0.1', 'K']
    m = parent / 'private' / s / 'maps' / (k + '.npz')
    assert sha(m) == info['sha']
    with np.load(m, allow_pickle=False) as z:
        dual = z['dual']
        st = z['s60']
    with np.load(here / (s + '.npz'), allow_pickle=False) as z:
        ctrl = z[k]
    assert ctrl.shape == (len(st), 2, 60) and dual.shape == (len(st), 60) and np.isfinite(ctrl).all() and np.isfinite(dual).all()
    results = {}
    for mode in ('DONLY', 'L4'):
        raw = a[mode + '_RAW']
        lock = a[mode + '_LOCK2']
        assert len(raw) == len(lock)
        res = []
        for (i, slots), (j, ref) in zip(raw, lock):
            assert i == j and len(slots) == len(ref) > 0
            for old, cur in zip(slots, ref):
                o, t, x, ix, start, col, phase, l, r, lo, hi, why, wl, wr = old
                assert t == x and old[:2] == cur[:2] and (old[3:11] == cur[3:11]) and (start == st[ix]) and (l <= lo <= t < hi <= r) and (start + col * 4 <= lo < hi <= start + col * 4 + 4) and (t - 2 <= lo) and (hi <= t + 3)

                def best(vec):
                    val = vec[lo - start:hi - start]
                    if not o or np.ptp(val) == 0:
                        return t
                    return min(range(lo, hi), key=lambda h: (-val[h - lo], abs(h - t), h))
                actual = best(dual[ix])
                assert actual == cur[2]
                pix = best(ctrl[ix, 0])
                rnd = best(ctrl[ix, 1])
                mid = min(range(lo, hi), key=lambda h: (abs(h - (start + 4 * col + 1.5)), abs(h - t), h)) if o else t
                res.append([o, t, actual, pix, rnd, mid, lo, hi])
        for idx in range(1, 6):
            assert len({row[idx] for row in res}) == len(res)
        results[mode] = res
    return (k, results)
if __name__ == '__main__':
    files = {}
    for s in pins:
        stage = s if s.endswith('2') else 'REAL'
        mf = parent / 'out' / (s + '_maps.json')
        pf = parent / 'out' / (stage + '_pred.json')
        assert sha(mf) == pins[s] and sha(pf) == parents_sha[stage]
        seals = load(pf)['files']
        registry = load(mf)['files']
        r = load(here / (s + '.json'))
        assert r['code'] == sha(here / 'render.py') == 'cb8faac0ff9c5c441e339b90ab07a14c4ab694c20b723aa0d2a2ca6894b94db4' and r['sha'] == sha(here / (s + '.npz')) and (r['records'].keys() == registry.keys())
        for k, c in r['records'].items():
            assert c['image'] == registry[k]['image'] and c['views'] == registry[k]['views'] and (c['input'] == registry[k]['cost']['input']), (s, k)
        f = here / (s + '_slots.json')
        if not f.exists():
            with get_context('fork').Pool(3, maxtasksperchild=40) as pool:
                records = dict(pool.imap_unordered(one, registry))
            assert records.keys() == registry.keys()
            dump(f, dict(code=sha(__file__), parent=parents_sha[stage], maps=pins[s], render=sha(here / (s + '.json')), records=records))
        assert load(f)['code'] == sha(__file__)
        files[s] = sha(f)
        print('VERIFIED', s, len(registry), sum((c['views'] for c in registry.values())), stamp(), flush=True)
    dump(here / 'sealed.json', dict(files=files, code=sha(__file__), time=stamp()))

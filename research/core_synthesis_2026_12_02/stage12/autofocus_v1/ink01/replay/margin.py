"""Post hoc: how close are the pixel choices at each disagreement? No truth needed."""
from common import *
here = P('../ink01')
reg = load(here / 'sealed.json')
data = {}
for s, h in reg['files'].items():
    f = here / (s + '_slots.json')
    assert sha(f) == h
    slots = load(f)
    mp = P('../vit_parallel2/out') / (s + '_maps.json')
    assert sha(mp) == slots['maps']
    maps = load(mp)['files']
    zfile = here / (s + '.npz')
    assert sha(zfile) == load(here / (s + '.json'))['sha']
    with np.load(zfile) as z:
        for key, d in slots['records'].items():
            p = P('../vit_parallel2/private') / s / 'maps' / (key + '.npz')
            assert sha(p) == maps[key]['sha']
            a = z[key][:, 0]
            with np.load(p) as zz:
                st = zz['s60']
                u = zz['dual']
            for tag, seq in d.items():
                name = (s if s.endswith('2') else 'U350') + '_' + tag
                dest = data.setdefault(name, [])
                for o, t, dual, pix, rnd, mid, lo, hi in seq:
                    if not o or hi - lo < 2:
                        continue
                    j = np.searchsorted(st + 60, t, 'right')
                    start = st[j]
                    v = a[j, lo - start:hi - start]
                    x = u[j, lo - start:hi - start]
                    margin = np.diff(np.sort(v)[-2:])[0]
                    err = np.max(abs(v - x))
                    assert dual == pix or margin <= 2 * err + 1e-10
                    dest.append((dual != pix, margin, err, abs(dual - pix), pix != rnd, abs(pix - rnd)))
summary = {}
for k, d in sorted(data.items()):
    m = np.asarray(d)
    bad = m[:, 0] > 0
    summary[k] = dict(free=len(d), mismatch=int(bad.sum()), max_shift=int(m[:, 3].max()), max_shift_random=int(m[:, 5].max()), median_pixel_margin=np.median(m[:, 1]), mismatch_median_margin=np.median(m[bad, 1]) if bad.any() else None, max_abs_err=m[:, 2].max(), winner_certified=int((m[:, 1] > 2 * m[:, 2]).sum()))
    print(k, summary[k])
dump(here / 'margins.json', summary)

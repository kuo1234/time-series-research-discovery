"""kuo, CPU: pack compact, label-carrying inputs for eval2.py (which needs only NumPy/sklearn).

artifacts/<id>.npz: e_<anchor>, <arm>_<anchor> cycle scores, y (+ label variants), B0 / B0PREF point scores
on the common region [lo, hi). artifacts/<id>.json: cut, p, r_<anchor>, lo, hi, VUS window, legal stats.
"""
import csv, hashlib, json, sys
from pathlib import Path
import numpy as np
from TSB_AD.utils.slidingWindows import find_length_rank

here = Path(__file__).resolve().parent
scores, out = here/'scores', here/'artifacts'
TA1 = here.parent.parent.parent/'S12_TAXONOMY/ta1/pilot'


def support(d, j):
    arms = [k for k in d.files if k[0] in 'CL']
    valid = np.logical_and.reduce([np.isfinite(d[k]) for k in arms])
    valid[:j['r']] = False
    a, b = np.flatnonzero(valid)[[0, -1]]
    return max(j['cut'], int(d['e'][a])), int(d['e'][b+1]), arms


def pack(name, anchors, extra):
    data, meta, lo, hi = {}, {}, 0, 1 << 60
    for tag, stem in anchors.items():
        d, j = np.load(scores/f'{stem}.npz'), json.loads((scores/f'{stem}.json').read_text())
        a, b, arms = support(d, j)
        lo, hi = max(lo, a), min(hi, b)
        data['e_'+tag] = d['e']
        data.update({f'{k}_{tag}': d[k] for k in arms})
        meta['r_'+tag], meta['legal_'+tag] = j['r'], j['legal']
        meta.update(cut=j['cut'], p=j['p'])
        for k in d.files:
            if k.startswith('y'):
                data[k] = d[k]
    meta.update(lo=lo, hi=hi, T=len(data['y']), **extra)
    return data, meta


def synthetic():
    from synth import samples
    for name, x, y, cut, p, e, kind, labels, ev in samples():
        data, meta = pack(name, {'a0': name}, dict(kind=kind, event_cycle=ev,
                          window=int(find_length_rank(x[cut:, None], rank=1))))
        np.savez_compressed(out/f'{name}.npz', **data)
        (out/f'{name}.json').write_text(json.dumps(meta))


def real():
    rows = list(csv.DictReader(open(here.parent/'selected.csv')))
    v1 = here.parent/'artifacts'
    for r in rows:
        name, key = r['id'].split('::')[1][:3], hashlib.sha256(r['id'].encode()).hexdigest()[:24]
        js = json.loads((scores/f'{name}.json').read_text())
        data, meta = pack(name, {'a0': name, 'sh': name+'_shift'}, dict(group=r['group_id'],
                          window=js['window'], id=r['id'], prior_hit=int(r['hit'])))
        lo, hi, cut = meta['lo'], meta['hi'], meta['cut']
        old = json.loads((v1/f'{name}.json').read_text())
        meta['v1_region'] = [old['lo'], old['hi']]
        with np.load(TA1/f'{key}.npz') as f:
            data['B0'] = f['B0'][lo:hi].astype(np.float32)
        pref = np.load(here/f'b0pref/{key}.npy')
        if len(pref):
            assert len(pref) == meta['T']-cut and np.isfinite(pref).all()
            data['B0PREF'] = pref[lo-cut:hi-cut].astype(np.float32)
        y = data['y']
        assert y[cut:].sum() == y[lo:hi].sum() > 0
        np.savez_compressed(out/f'{name}.npz', **data)
        (out/f'{name}.json').write_text(json.dumps(meta))
        print(name, lo, hi, meta['v1_region'], 'B0PREF' in data)


if __name__ == '__main__':
    out.mkdir(exist_ok=True)
    {'synth': synthetic, 'real': real}[sys.argv[1]]()

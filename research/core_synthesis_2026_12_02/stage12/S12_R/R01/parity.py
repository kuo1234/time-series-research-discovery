"""Label-free audit of lab vs the frozen P0 cache, before releasing R0."""
import json
import numpy as np
from base import ROOT, read, r, v, xkey, write

diffs = []
for a in read('src/pr123_review6_aliases.csv'):
    sid = a['id']
    key = xkey(sid)+'.npz'
    lab = ROOT/'S12_R01/e1'/key
    prior = ROOT/'S12_P0/in/layer_cache'/key
    if not lab.with_suffix('.json').exists():
        continue
    assert r.sha256(prior) == a['score_cache_sha256']
    new = r.load_score_file(lab, sid)
    c = int(a['train_end'])
    sig = v.systems(new, c)[0]
    grid = v.grid(len(sig['B0']), c)
    with np.load(prior) as p:
        for name, arm, mode in [('B0','L12_B0','mean'), ('B0_max','L12_B0','max'), ('W6','L6_OM-PERM','mean')]:
            old = p['W6' if name == 'W6' else 'B0'].astype(float)
            z = r.robust_prefix(old, c) if name == 'W6' else old
            if z is None:
                z = old
            selected = [v.select(s, grid, mode)[0] for s in (old, z, new[arm], sig[name])]
            assert selected[0] == selected[1] and selected[2] == selected[3], (sid, name)
            for j, (i, k) in enumerate(zip(selected[0], selected[3]), 1):
                if i == k:
                    continue
                row = dict(id=sid, system=name, rank=j, P0=i, lab=k,
                           max_point_diff=float(np.max(np.abs(old-new[arm]))))
                for label, values in [('P0', old), ('lab', new[arm]), ('P0z', z), ('labz', sig[name])]:
                    for col, t in [('i',i), ('k',k)]:
                        window = values[t:t+240]
                        row[label+'_'+col] = window.mean() if mode == 'mean' else window.max()
                diffs.append(row)
                print(json.dumps(row))
if diffs:
    write('parity.csv', diffs)

"""Public totals only. Usage: python replay.py DIR_WITH_BOTH_ZIPS
No model, raw series, per-file IDs or labels needed. Python 3.12, NumPy 1.26.4.
"""
import csv
import hashlib
import io
import sys
import zipfile
from pathlib import Path

import numpy as np


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def archive(folder, stem, digest):
    data = (folder / (stem + '.zip')).read_bytes()
    require(hashlib.sha256(data).hexdigest() == digest, stem)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        require(z.testzip() is None and len(z.namelist()) == len(set(z.namelist())), 'crc')
        parts = {p.split('/', 1)[1].removeprefix('./'): z.read(p) for p in z.namelist()}
    seen = set()
    for line in parts['SHA256SUMS'].decode().splitlines():
        h, key = line.split()
        key = key.removeprefix('./')
        require(key not in seen and hashlib.sha256(parts[key]).hexdigest() == h, key)
        seen.add(key)
    require(seen == set(parts) - {'SHA256SUMS'}, 'manifest')
    return {p[:-4]: list(csv.DictReader(io.StringIO(body.decode('utf-8-sig'))))
            for p, body in parts.items() if p.endswith('.csv')}


def rows(t, **kwargs):
    return [v for v in t if all(v[k] == value for k, value in kwargs.items())]


def one(t, **kwargs):
    records = rows(t, **kwargs)
    require(len(records) == 1, kwargs)
    return records[0]


def close(a, b):
    require(abs(float(a) - float(b)) < 1e-10, (a, b))


def sums(t, panel, arm, nkey='files', vkey='vus_sum'):
    r = sorted(rows(t, panel=panel, arm=arm), key=lambda z: int(z['group']))
    require(r and [int(v['group']) for v in r] == list(range(len(r))), 'source index')
    return np.array([int(x[nkey]) for x in r]), np.array([float(x[vkey]) for x in r])


def stats(n, s):
    m = len(n)
    require(m >= 2 and (n > 0).all() and np.isfinite(s).all(), 'blocks')
    wt = np.random.Generator(np.random.PCG64(16)).multinomial(m, [1/m]*m, 10000)
    boot = (wt*s).sum(1)/(wt@n)
    macro = (wt*(s/n)).sum(1)/m
    mean = s.sum()/n.sum()
    lo, hi = np.quantile(boot, [.025, .975])
    elo, ehi = np.quantile(macro, [.025, .975])
    omit = (s.sum()-s)/(n.sum()-n)
    both = np.nan
    if m > 2:
        i, j = np.triu_indices(m, 1)
        both = min((s.sum()-s[i]-s[j])/(n.sum()-n[i]-n[j]))
    return dict(mean=mean, lo=lo, hi=hi, equal=np.mean(s/n), equal_lo=elo, equal_hi=ehi,
                leave_min=min(omit), leave_max=max(omit), worst_two=both,
                p=(1+(abs(boot-mean) >= abs(mean)).sum())/10001)


def check(folder):
    a = archive(folder, 'night23_preview_v1',
                'c2aaa7c90d7172cb5d78670bffe75f4366de0e86e35391ee9650134f6847596c')
    b = archive(folder, 'l4x870_results_v1',
                '0d5e019bbacbb0a4aab0725fb7d52ef586bd00f1f2b31f12543e79529ef8696c')
    t = a['night23_source_totals_v1']
    require(len(a['ranking']) == len({(r['panel'], r['arm']) for r in a['ranking']}) == 264, 'rank')
    for r in a['ranking']:
        panel, arm = r['panel'], r['arm']
        n, v = sums(t, panel, arm)
        n0, v0 = sums(t, panel, 'J14')
        _, d = sums(t, panel, arm, vkey='delta_sum')
        require(np.array_equal(n, n0) and n.sum() == int(r['files'])
                and len(n) == int(r['sources']), 'support')
        close(max(abs(v-v0-d)), 0)
        close(v.sum()/n.sum(), r['VUS-PR'])
        close(d.sum()/n.sum(), r['delta_J14'])
        for k in ('wins', 'losses'):
            close(sum(int(z[k]) for z in rows(t, panel=panel, arm=arm)), r[k])
        close(int(r['wins'])+int(r['ties'])+int(r['losses']), n.sum())
    print('NIGHT23 checked 264 panel/arm VUS totals, file counts, wins and losses')
    for panel in ['All870', 'Full822', 'New472', 'U350']:
        for arm in ['X23', 'B23', 'X_240', 'X_960']:
            n, s = sums(t, panel, arm, vkey='delta_sum')
            q = stats(n, s)
            ref = one(a['intervals'], panel=panel, arm=arm, reference='J14')
            for key in q:
                if key in ref:
                    close(q[key], ref[key])
            if arm == 'X_960':
                print(panel, arm, 'delta,lo,hi,p,equal_lo,worst_two,top2/net',
                      *(round(q[k], 9) for k in ['mean','lo','hi','p','equal_lo','worst_two']),
                      round(np.sort(s)[-2:].sum()/s.sum(), 6))
    for panel in ('All870','Full822'):
        def diff(x, y):
            n, sx = sums(t, panel, x)
            n1, sy = sums(t, panel, y)
            require(np.array_equal(n,n1), 'pair')
            return stats(n, sx-sy)
        for x, y in [('X23','X_SHUFFLE'), ('B23','B_SHUFFLE'), ('X_960','X_240')]:
            q = diff(x, y)
            r = one(a['intervals'], panel=panel, arm=x, reference=y)
            for key in ['mean','lo','hi']:
                close(q[key], r[key])
            print(panel, x, '-', y, *(round(q[k],9) for k in ['mean','lo','hi']))
        net = []
        for name in ('normal','long','short'):
            r = one(a['reference'], panel=panel, arm='X_960', scope=name)
            change = int(r['entries'])-int(r['exits'])
            close(change, int(r['after'])-int(r['before']))
            net.append(change)
        close(sum(net),0)
        print(panel,'floor 1% changed population normal,long,short',net)
    for r in b['totals']+b['effects']:
        panel, arm = r['panel'], r['arm']
        n, s = sums(b['sources'], panel, arm, 'n', 'total')
        close(n.sum(),r['units'])
        close(s.sum()/n.sum(),r['mean'])
        if arm in ('XA-CA','XA-X32'):
            n1,x = sums(b['sources'],panel,'XA','n','total')
            n2,y = sums(b['sources'],panel,arm[3:],'n','total')
            require(np.array_equal(n,n1) and np.array_equal(n,n2), 'l4x')
            close(max(abs(s-(x-y))),0)
            q = stats(n,s)
            for k in q:
                close(q[k],r[k])
            if panel=='All870':
                print('L4X870',arm,*(round(q[k],9) for k in ['mean','lo','hi','p','worst_two']))
    print('L4X870 checked 60 means, both principal contrasts across six panels')
    v = one(a['ranking'], panel='All870', arm='X_960')
    print('All870 X_960 shortfall to .70, sum of file deltas required',
          .7-float(v['VUS-PR']),(.7-float(v['VUS-PR']))*870)


if __name__ == '__main__':
    check(Path(sys.argv[1]))

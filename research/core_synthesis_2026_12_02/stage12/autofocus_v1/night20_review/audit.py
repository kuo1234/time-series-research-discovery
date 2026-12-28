"""Independent public-archive audit. Python 3.10+ and NumPy. No archive code runs."""
import csv
from collections import Counter
from hashlib import sha256
import io
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

PIN = '3a52dccba42a932fa6ab81f8dcd133f93cc2e1ce00b74ba833aa3e564de6ab2c'
MAIN = ('R20', 'C20')
PANEL = 'Full822'


def near(x, y):
    np.testing.assert_allclose(x, np.asarray(y, float), atol=1e-11, rtol=0)


def audit(path):
    assert __debug__ and sha256(path.read_bytes()).hexdigest() == PIN
    z = ZipFile(path)
    root, = [p[:-len('SHA256SUMS')] for p in z.namelist() if p.endswith('/SHA256SUMS')]
    assert not z.testzip() and len(z.namelist()) == len(set(z.namelist()))
    members = set()
    for line in z.read(root+'SHA256SUMS').decode().splitlines():
        h, f = line.split('  ')
        assert sha256(z.read(root+f)).hexdigest() == h and f not in members
        members.add(f)
    assert {root+f for f in members | {'SHA256SUMS'}} == {p for p in z.namelist() if not p.endswith('/')}
    print('Internal digests', len(members))

    def rows(table, panel=PANEL):
        with z.open(root+table+'.csv') as f:
            for r in csv.DictReader(io.TextIOWrapper(f, encoding='utf-8')):
                if r['panel'] == panel:
                    yield r

    def cells(table, keys='arm', **filters):
        result = {}
        for r in rows(table):
            if all(r[k] == v for k, v in filters.items()):
                key = tuple(r[k] for k in keys.split())
                assert key not in result
                result[key] = r
        return result

    nat = list(rows('native', 'All870'))
    count = [sum(int(r[k]) for r in nat) for k in ['legacy','fresh','shared']]
    assert len(nat) == 46 and sum(count) == 870*46
    print('Native legacy, fresh, shared', count)
    for panel in ('All870','U350','New472',PANEL,'NoYAHOO','New248','NoUCR'):
        scores = {r['arm']:float(r['VUS-PR']) for r in rows('ranking', panel)}
        print(panel, ' '.join(f'{a} {scores[a]:.8f}' for a in ('M2','J14',*MAIN)),
              'vs J14', *(f'{scores[a]-scores["J14"]:+.8f}' for a in MAIN))

    paired = cells('paired','arm reference metric mode policy')
    totals = {}
    sizes = np.zeros(23, int)
    for r in rows('cluster'):
        if r['reference'] != 'absolute' or r['metric'] != 'VUS-PR':
            continue
        g, n = int(r['group']), int(r['n'])
        assert sizes[g] in (0,n)
        sizes[g] = n
        x = totals.setdefault(r['arm'], np.full(23, np.nan))
        assert np.isnan(x[g])
        x[g] = float(r['total'])
    assert sizes.sum() == 822 and len(totals) == 46
    for a, x in totals.items():
        near(x.sum()/822, paired[a,'absolute','VUS-PR','NONE','native']['estimate'])
    w = np.random.default_rng(16).multinomial(23, [1/23]*23, 10000)
    probs = {}
    for a in MAIN:
        for b in ['J14',a[0]+'_BREAK',a[0]+'_SHIFT']:
            r = paired[a,b,'VUS-PR','NONE','native']
            dx = totals[a]-totals[b]
            estimate = dx.sum()/822
            boot = (w@dx)/(w@sizes)
            lo,hi = np.quantile(boot,[.025,.975])
            p = (1+np.count_nonzero(abs(boot-estimate) >= abs(estimate)))/10001
            loo = (dx.sum()-dx)/(822-sizes)
            near([estimate,lo,hi,p,loo.min(),loo.max()],
                 [r[k] for k in ['estimate','lo','hi','p','leave_low','leave_high']])
            if b == 'J14':
                probs[a] = p
            print(a,b,'delta CI p LOO',*(f'{t:+.8f}' for t in (estimate,lo,hi,p,loo.min(),loo.max())),
                  'sources +/-', int(sum(dx>1e-12)), int(sum(dx < -1e-12)))
    for a in MAIN:
        near(min(1,max(probs[a],2*min(probs.values()))), paired[a,'J14','VUS-PR','NONE','native']['holm2'])

    # Diagnostic only. One arm must handle ALL files within a source.
    for names in [('J14',*MAIN),('J14','R_BREAK','C_BREAK'),('J14','R_SHIFT','C_SHIFT'),tuple(totals)]:
        x = np.vstack([totals[a] for a in names])
        best = np.max(x,axis=0)
        held = np.argmax(x.sum(axis=1, keepdims=True)-x,axis=0)
        out = x[held,np.arange(23)]
        uplift = best-totals['J14']
        print('source choice',len(names),names[:3],f'oracle {best.sum()/822:.8f}',
              f'delta {uplift.sum()/822:.8f}',f'top2 share {sum(sorted(uplift)[-2:])/uplift.sum():.4f}',
              f'other-22 selection {out.sum()/822:.8f}',dict(Counter(names[j] for j in held)))

    for r in rows('trigger'):
        if r['policy']=='60' and r['quintile']=='4' and r['kind'] in ('normal','single','short','long'):
            print('W60',r['arm'],r['kind'],r['triggered'],r['trusted'],
                  f"{int(r['triggered'])/int(r['trusted']):.4%}")
    top = cells('top',policy='early')
    for r in rows('edits'):
        a = r['arm']
        q = top[a,]
        enter,exit_ = [int(float(q['positive_'+k])) for k in ('entry','exit')]
        assert int(r['positive_changed'])+int(r['normal_changed']) == int(r['changed'])
        print(a,'positive fraction in edits',f"{int(r['positive_changed'])/int(r['changed']):.5%}",
              'positive entry/exit/net',enter,exit_,enter-exit_)
    oracle = cells('oracle','policy arm')
    for policy in ('free','coverage','edges','events','budget'):
        print('file oracle',policy,*(f"{k} {float(oracle[policy,k]['upper']):.7f}"
              for k in ('old20','add_six','controls','main','broken','shift')))

    al = cells('alarm','arm mode policy')
    gl, pe, de = [cells(name,'arm mode policy reference') for name in ['gain_loss','parent_edges','dense']]
    fs = cells('f1_source','arm mode policy group')

    def macro(k):
        data = [fs[k+(str(j),)] for j in range(23)]
        for num, bad, miss, metric in [('edges','empty','missed','author'),('tp11','fp11','fn11','one'),
                                       ('tp_points','normal','fn_points','point')]:
            s,b,c = np.array([[int(r[col]) for col in (num,bad,miss)] for r in data]).T
            d = 2*s+b+c
            x = 2*s/np.maximum(d,1)
            near(x.mean(),al[k][metric+'_macro'])
            if metric == 'author':
                result = x
        return result

    print('Alarm: mode policy arm author delta CI normal empty TPdelta | vs ref lost contact/peak/raw',
          'single raw +/- long edges lost less-long dense contact lost')
    fail = 0
    for k,r in al.items():
        a,m,p = k
        if p not in ('0.1','points') or a == 'M2':
            continue
        base = ('M2',m,'0.1')
        b = al[base]
        diff = macro(k)-macro(base)
        ci = np.quantile((w@diff)/23,[.025,.975])
        f = paired[a,'M2','author',m,p]
        near([diff.mean(),*ci],[f['estimate'],f['lo'],f['hi']])
        normal,empty,tp = [int(r[j])-int(b[j]) for j in ('normal','empty','tp_points')]
        if p == 'points':
            assert normal+tp == 0
        lost = False
        for ref in ('M2','J14'):
            t = k+(ref,)
            g = gl[t]
            loss = [sum(int(g['lost_'+j+'_'+s]) for s in ('single','short2','long'))
                    for j in ('contact','peak','raw')]
            if ref == 'M2':
                lost = any(loss)
            if a in MAIN:
                print(m,p,a,*(f'{v:.6f}' for v in (float(r['author_macro']),diff.mean(),*ci)),
                      normal,empty,tp,'|',ref,*loss,g['gain_raw_single'],g['lost_raw_single'],
                      pe[t]['lost_long'],g['less_long'],de[t]['contact_lost'])
        fail += int(lost or ci[0]<=0 or normal>=0 or empty>0)
    assert fail == 52
    print('Necessary conditions failed',fail,'of 52')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Do not disable assertions')
    audit(Path(sys.argv[1]))

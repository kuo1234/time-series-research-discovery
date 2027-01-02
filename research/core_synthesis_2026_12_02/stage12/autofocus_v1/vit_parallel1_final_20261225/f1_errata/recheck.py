"""Audit 96 REAL F1 contrasts. Phase 1 CPU only; run from the trusted archive root."""
import csv, hashlib, json, sys, runpy
from pathlib import Path
import numpy as np
import pandas as pd

if not __debug__: raise SystemExit('assertions required')
out = Path(sys.argv[1])
main = Path('post/REAL_alarm')
source = Path('export1/summary/source.csv')
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(source)=='22ae63e5a0efe9a55339fe389d7abd70ebf0e6f55fc2d1014c7b6138f4b6fef5'
receipt = json.loads((main/'receipt.json').read_bytes())
for name,h in receipt['files'].items(): assert sha(main/name)==h
assert sha(out/'real_f1.py')=='3bcef702ea48bdb82e20dc076d25bddfb99df5927cc7623bc013076c5bebd738'
key = lambda row: tuple(row[c] for c in ('panel','smooth','right','metric'))
read = lambda p: list(csv.DictReader(p.open()))
external = {key(r):r for r in read(out/'external48.csv')}
original = read(main/'paired.csv')
old = {key(r):r for r in original if r['metric'].startswith('F1')}
assert len(old)==96 and len(external)==48 and external.keys()<=old.keys()
loo = {(key(r),r['omitted']):float(r['delta']) for r in read(main/'leave_one.csv') if r['metric'].startswith('F1')}
rows = pd.read_csv(main/'main.csv.gz',dtype={'alpha':str})
readers = [runpy.run_path(str(out/name)) for name in ('paired.py','paired_rank.py')]
panels = readers[0]['panels'](readers[0]['sources']('REAL'))
assert len(panels)==8
# Independent route: source.csv counts, explicit sampled indices, no matrix algebra.
counts = {}
with source.open() as f:
    for r in csv.DictReader(f):
        if r['panel'] not in panels or r['arm'] not in ('V6_FULL','M2_P0','N0_P0') or r['alpha'] not in readers[0]['ALPHA']: continue
        ix = tuple(r[c] for c in ('panel','smooth','arm','alpha','source'))
        assert ix not in counts
        counts[ix] = r

def close(a,b): np.testing.assert_allclose(a,b,atol=1e-12,rtol=0)
changes=[]
for panel,s in panels.items():
    names=sorted(set(s.source));n=len(names)
    draws=np.random.Generator(np.random.PCG64(4218402)).choice(n,(10000,n))
    samplers=[m['Sampling'](s) for m in readers]
    subset=rows[rows.key.isin(s.index)]
    groups={(arm,sm):{alpha:q.set_index('key').loc[s.index] for alpha,q in group.groupby('alpha') if alpha in readers[0]['ALPHA'] and len(q)==len(s)} for (arm,sm),group in subset.groupby(['arm','smooth'])}
    for k,r in old.items():
        if k[0]!=panel: continue
        _,sm,ref,metric=k
        suffix='11' if metric.startswith('F111') else ''
        def score(arm):
            def f1(src,alpha):
                c=counts[panel,sm,arm,alpha,src]
                a,b,d=[int(c[col+suffix]) for col in ('tp','fp','fn')]
                return 2*a/max(1,2*a+b+d)
            alphas=readers[0]['ALPHA'] if metric.endswith('max') else ['0.1']
            result=np.array([max(f1(src,a) for a in alphas) for src in names])
            expected=np.r_[result.mean(),result[draws].mean(axis=1),(result.sum()-result)/(n-1)]
            for sampler in samplers: close(sampler.values(groups[arm,sm],metric),expected)
            return result
        a,b=score('V6_FULL'),score(ref)
        d=a-b;boot=d[draws].mean(axis=1);leave=(d.sum()-d)/(n-1)
        close([a.mean(),b.mean(),d.mean(),min(leave),max(leave)],[float(r[c]) for c in ('left_value','right_value','delta','loo_min','loo_max')]);close(leave,[loo.pop((k,src)) for src in names])
        lower,upper=np.percentile(boot,[2.5,97.5]);stable=min(d.mean(),lower,min(leave))>0
        assert np.isfinite(boot).all() and r['valid']=='10000' and r['rule'] in ('stable','protect')
        if k in external:
            close([lower,upper],[float(external[k][c]) for c in ('lower','upper')]);assert str(stable)==external[k]['stable']
        passed=stable if r['rule']=='stable' else float(r['delta'])>=0
        new=dict(lower=repr(float(lower)),upper=repr(float(upper)),stable=str(stable),verdict='PASS' if passed else 'FAIL',risk='RISK_UNCERTAIN' if lower<0 else '')
        changes.append(dict(panel=panel,smooth=sm,left=r['left'],right=ref,metric=metric,sources=n,delta=r['delta'],**{'old_'+c:r[c] for c in new},**new))
        r.update(new)
assert not loo and len(changes)==96
for name,records in [('paired_corrected.csv',original),('f1_changes.csv',changes)]:
    with (out/name).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[0],lineterminator='\n');w.writeheader();w.writerows(records)
print('PASS',len(original),len(changes),len(external),{c:sum(x[c]!=x['old_'+c] for x in changes) for c in new})

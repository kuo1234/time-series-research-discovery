"""Optional development parity check. Run in night31_plan beside night30_plan."""
import csv,sys,re,graphlib
from pathlib import Path
import numpy as np
sys.path.append(str(Path("../night30_plan").resolve()))
import visual30 as v
from fusion31 import nominate, stack, runs, rank
from contract31 import ARMS,CORE
from view31 import axis_images
for path in Path('.').glob('*.md'):
    txt=path.read_text()
    assert txt.count('```')%2==0
    for link in re.findall(r'\]\(([^)]+)\)',txt):
        assert link.startswith("https://github.com/kuo1234/") or Path(link).is_file(),link
with open('jobs.csv') as f:
    j=list(csv.DictReader(f))
    assert all(None not in r and None not in r.values() for r in j)
    jobs={r['id']:r['depends'].split('|') if r['depends'] else [] for r in j}
    assert len(jobs)==len(j)==len(list(graphlib.TopologicalSorter(jobs).static_order()))
print('docs, job dependencies',len(j),len(ARMS),len(CORE))
rng=np.random.default_rng(318)
count=0
for i in range(60):
    n=int(rng.integers(2,400))
    u=rng.integers(0,9,n)
    q=rng.integers(0,5,(2,n))/4
    q[rng.random(q.shape)<.05]=np.nan
    e=rng.integers(0,5,(3,2,n))/4
    e[:,:,rng.random(n)<.07]=np.nan
    for veto in [True,False]:
        pools=v.pools(e,q,u,veto=veto)
        for name in ['SPLIT','MEAN','L4','NO12']:
            layout=v.SLOTS[name]
            np.testing.assert_equal(nominate(e,q,u,layout=layout,veto=veto),v.seats(pools,layout)[0][:,2])
            count+=1
print('NIGHT30 nomination parity',count)
count=0
for w in (60,90,120):
    for i in range(100):
        n=int(rng.integers(1,500))
        assert axis_images(n,w)==n//w+max(0,(n-w//2)//w)
        old=rng.random(n)>.7
        must=np.zeros(n,bool)
        for a,b in runs(old):
            must[rng.integers(a,b)]=True
        u=rng.integers(0,5,n)
        q=rng.integers(0,5,(2,n))/4
        e=rng.integers(0,5,(3,2,n))/4
        a=dict(res=rng.random(n),short=rng.random(n),point=u,q=q,freq=rng.random((2,n)),lock=must)
        z=stack(w,a,e,lambda x:x>.8,old,must)
        assert np.array_equal(z['score'],rank(w,**a)['score'])
        assert np.all(z['mask'][must])
        assert len(runs(z['mask'])) in (len(runs(old)),len(runs(old))+1)
        for (start,end),t,s in zip(z['boxes'],z['primary'],z['secondary']):
            assert start<=t<end and (s<0 or start<=s<end and abs(s-t)>=2)
        count+=1
print('stack outputs, synthetic arrays',count)

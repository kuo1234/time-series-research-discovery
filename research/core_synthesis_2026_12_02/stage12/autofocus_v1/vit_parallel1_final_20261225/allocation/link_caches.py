"""Reuse already computed first-helper curves in long files started by both processes."""
import os,sys,json,re
from pathlib import Path as P
sys.path.insert(0,str(P.cwd()/'code'))
import rank_eval as e
assert e.sig=='5ba37657d680be9450a38167eef35e797e9c3747e92330a6ff314aa2d65d7a47'
assert e.load('assist1/launch.json')['eval']==e.sig
for k in e.jobs['truth']:
    src=P('assist1/rank')/k;dst=P('rank')/k
    if not dst.is_dir() or not src.is_dir() or (dst/'result.json.gz').exists():continue
    y,w,_=e.read(k,e.jobs);n=0;matches=0;take=[]
    for p in src.glob('*.json'):
        assert re.fullmatch('[0-9a-f]{64}.json',p.name) and not p.is_symlink()
        d=e.load(p);q=dst/p.name
        assert d['code']==e.sig and d['y']==e.jobs['truth'][k]
        if d['status']!='OK' or d['metrics']['check']>1e-9:continue
        if q.exists():
            a=e.load(q);assert all(a[f]==d[f] for f in ('code','y','status','metrics'));matches+=1
        else:take.append(p)
    assert matches>0
    for p in take:
        try:os.link(p,dst/p.name);n+=1
        except FileExistsError:pass
    print(k,'identical',matches,'reused',n)

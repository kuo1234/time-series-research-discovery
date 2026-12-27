from base import *
from model import extract,choose
r=P('../night04');s=get(r/'seal.json','30b5f51387052ba259a2264766d3860a51f9a7d80b07a50771f0ccbefb3f9f9d');cfg=get(r/'freeze.json',s['config']);manifest=get(r/'manifest.json',cfg['manifest']);links=get(r/'links.json',cfg['links']);assert len(manifest)==52
fr=put('freeze.json',dict(time=time.time(),code={p:file(p) for p in ('base.py','geom.py','PLAN.md','model.py','predict.py','score.py')}))
records={}
for k,h in manifest.items():
    rows=extract(array(r/'in'/(k+'.npz'),h));p=get(r/'pred'/(k+'.json'),s['files'][k]);assert [t['pair'] for t in rows[:2]]==list(map(list,zip(*p['EDGE/ALL/2'])))
    records[k]=rows
panels={g:sorted(k for k,v in links.items() if v[0]==g) for g in ('MIX10-C','SINGLE10-B','CLEAN','PULSE')}
real=sorted(panels['MIX10-C']+panels['SINGLE10-B']);assert len(real)==20
batches=[(p,[ks],len(ks)) for p,ks in panels.items()]+[('REAL',[real],20),('MIX36',[sorted(real+panels['CLEAN'])],20)]
for j in range(1,101):batches.append(('R'+str(j),np.random.default_rng([427322,j]).permutation(real).reshape(2,10).tolist(),10))
plans={}
for tag,parts,n in batches:
    for b in [1,2]:plans[tag+':'+str(b)]=[(ks,choose(ks,records,n*b//5)) for ks in parts]
h=put('pred.json',dict(records=records,plans=plans));print(put('seal.json',dict(data=h,config=fr,time=time.time())))

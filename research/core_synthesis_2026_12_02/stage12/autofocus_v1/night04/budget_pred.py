from base import *
from method import midrank
import secrets
seal=get('seal.json','30b5f51387052ba259a2264766d3860a51f9a7d80b07a50771f0ccbefb3f9f9d');cfg=get('freeze.json',seal['config']);manifest=get('manifest.json',cfg['manifest']);links=get('links.json',cfg['links']);fr=put('budget_freeze.json',dict(start=time.time(),code=file(__file__),plan=file('BUDGET.md'),parent=file('seal.json')))

def candidates(x,e,m):
    n=len(x['d']);t=np.arange(n);ok=(t>=2)&(t<n-2)&(t%60>=2)&(t%60<=57);outside=np.ones(n,bool)
    for a,b in x['boxes']:ok[max(0,a-2):b+2]=False;outside[a:b]=False
    st=x['starts'];idx=np.searchsorted(st+60,t,side='right');j=t-st[idx];dual=x['dual'].astype(float);ink=dual[idx,j];vals=np.empty(n)
    for col in range(60):
        local=np.flatnonzero(j==col);neighbors=abs(np.arange(60)-col);flank=np.flatnonzero((neighbors>=3)&(neighbors<=8));vals[local]=ink[local]-np.median(dual[idx[local,None],flank],axis=1)
    def scale(v):
        md=np.median(v[outside]);mad=1.4826*np.median(abs(v[outside]-md));return (v-md)/mad if np.isfinite(mad) and mad>1e-8 else np.zeros_like(v)
    signed=scale(vals);strength=np.median([scale(x[k].astype(float)) for k in ('d','fine','local')],axis=0);ag=np.minimum(midrank(x['fine']),midrank(x['local']));refs=np.sort(np.maximum(0.,vals[ok]));both=set(p//60 for p,c in e)&set(p//60 for p,c in m)
    r=[]
    for p,c in dict.fromkeys(e+m):
        assert ok[p] and abs(p-c)<=2
        peak=max(0.,vals[c]);w=(np.searchsorted(refs,peak,'left')+np.searchsorted(refs,peak,'right'))/(2.*len(refs))
        r.append(dict(p=p,c=c,GEO=float(np.sqrt(ag[p]*w)),BRUSH=float(w),ROBUST=float(min(signed[p-2:p+3].max(),strength[p-2:p+3].max())),VOTE=float((p//60 in both)+.5*(ag[p]+w))))
    return r

def allocate(batch,rule):
    floor=rule=='FLOOR';cap=2 if rule=='FIX' else 4;name='GEO' if floor or cap==2 else rule
    allrows=sorted([(-x[name],j,i,x['p'],x['c']) for i,q in enumerate(batch) for j,x in enumerate(q)]);chosen=[[] for _ in batch];seen=set();budget=2*len(batch)
    for limit in ([1,cap] if floor else [cap]):
        for _,_,i,p,c in allrows:
            if budget==0:break
            if len(chosen[i])<limit and (i,p//60) not in seen:
                chosen[i].append((p,c));budget-=1;seen.add((i,p//60))
    assert budget==0
    return chosen

pred={};pool={}
for k,h in manifest.items():
    z=get(P('pred')/(k+'.json'),seal['files'][k]);e,m=[list(zip(*z[name+'/ALL/2'])) for name in ('EDGE','MEM')];pool[k]=candidates(array(P('in')/(k+'.npz'),h),e,m)
for name in sorted({z[0] for z in links.values()}):
    keys=sorted(k for k,z in links.items() if z[0]==name);batch=[pool[k] for k in keys]
    for mode in ('GEO','FIX','FLOOR','BRUSH','VOTE','ROBUST'):
        for k,pairs in zip(keys,allocate(batch,mode),strict=True):pred.setdefault(k,{})[mode]=pairs
    for j in range(20):
        rng=np.random.default_rng([427321,j,len(keys)]);cells=[(i,c) for i,rows in enumerate(batch) for c in sorted({z['p']//60 for z in rows})];keep=[[] for _ in keys]
        for u in rng.permutation(len(cells))[:2*len(keys)]:
            i,c=cells[u];q=[z for z in batch[i] if z['p']//60==c];x=q[rng.integers(len(q))];keep[i].append([x['p'],x['c']])
        for k,w in zip(keys,keep,strict=True):pred[k]['R'+str(j)]=w
assert len(pred)==52 and all(len(z)==26 for z in pred.values());print('SEALED',put('budget_seal.json',dict(pred=put('allocations.json',pred),freeze=fr,time=time.time())))

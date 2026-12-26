from base import *
from method import midrank
seal=get('seal.json','30b5f51387052ba259a2264766d3860a51f9a7d80b07a50771f0ccbefb3f9f9d');cfg=get('freeze.json',seal['config']);m=get('manifest.json',cfg['manifest']);links=get('links.json',cfg['links']);stage=P('../night03');idx=get(stage/'side_seal.json','4b38e6138efdcddb00047b0d825f9e30ea82c330699c443ff4c31f1d4f103f44');lookup={v:k for k,v in get(stage/'side_links.json','a8a7d9f316ac70e9b9d514578dc38c8ab97988883bc561ce7cffdb8f1585ee0a').items()};source=get('budget_seal.json','4aa472388c6d4c3782108c52a93b7988f9c8e62cc061e7ae9b9685c54b828263');prior=get('allocations.json',source['pred']);fr=put('batch_freeze.json',dict(code=file(__file__),plan=file('BATCH.md'),time=time.time()))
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

records={};ready={}
for k,(group,j,pair) in links.items():
    if pair is not None:continue
    x=array(P('in')/(k+'.npz'),m[k]);base=get(P('pred')/(k+'.json'),seal['files'][k]);q=lookup[j];all4=list(zip(*get(stage/'side_pred'/(q+'.json'),idx['files'][q])['EDGE/EDGE']));e=all4[:2];assert e==list(zip(*base['EDGE/ALL/2'])) and len(all4)==4
    mem,half,raw=[list(zip(*base[s+'/ALL/2'])) for s in ('MEM','HALF','RAW')];num=len({p//60 for p,u in e+mem});ready[k]={}
    for name,pairs in [('NEURAL',e+mem),('FOUR',all4),('COUNT',all4[:num]),('HALF',e+half),('RAW',e+raw)]:
        ready[k][name]=candidates(x,pairs,[])
    records[k]=dict(BASE=e,FIX_QUOTA=all4[:len(prior[k]['ROBUST'])])
# This point on knows anonymous keys of the 20 real cases, but not the panels.
keys=sorted(ready);assert len(keys)==20
for j in range(101):
    parts=[keys] if not j else np.random.default_rng([427322,j]).permutation(keys).reshape(2,10).tolist()
    for batch in parts:
        for mode in ('NEURAL','FOUR','RAW'):
            ordered=sorted((-v['ROBUST'],rank,k,v['p'],v['c']) for k in batch for rank,v in enumerate(ready[k][mode]));out={k:[] for k in batch};left=2*len(batch)
            for _,_,k,p,c in ordered:
                if not left:break
                if all(t//60!=p//60 for t,u in out[k]):out[k].append((p,c));left-=1
            assert left==0
            for k,pts in out.items():records[k][mode+str(j)]=pts
assert all(len(d)==305 for d in records.values());print('SEALED',put('batch_seal.json',dict(freeze=fr,data=put('batch_pred.json',records),time=time.time())))

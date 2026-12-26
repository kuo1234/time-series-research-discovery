from base import *
from method import midrank,peaks
import gate

def edge(x,points):
    out={};st=x['starts']
    for p in points:
        i=np.searchsorted(st+60,p,side='right');u=p-st[i];a=x['dual'][i].astype(float);dist=abs(np.arange(60)-u);out[p]=max(0.,a[u]-np.median(a[(dist>=3)&(dist<=8)]))
    return out

def propose(x,neural):
    d,f,l=x['d'],x['fine'],x['local'];n=len(d);assert all(np.isfinite(v).all() for v in x.values());a=np.minimum(midrank(f),midrank(l));t=np.arange(n);ok=(t>=2)&(t<n-2)&(t%60>=2)&(t%60<=57)
    for lo,hi in x['boxes']:ok[max(0,lo-2):hi+2]=False
    q=np.unique(np.concatenate([peaks(y) for y in (d,f,l)]));q=q[ok[q]]
    def top(s):
        ix=q[np.argsort(-s[q],kind='stable')];return ix[np.sort(np.unique(ix//60,return_index=True)[1])[:12]].tolist()
    raw,agree=top(d),top(a);c=sorted(set(raw+agree));signals=edge(x,{p+j for p in c for j in range(-2,3)})
    if c:
        h=midrank(a[c])+midrank(np.array([max(signals[p+j] for j in range(-2,3)) for p in c]));r=np.asarray(c)[np.argsort(-h,kind='stable')];best=r[np.sort(np.unique(r//60,return_index=True)[1])[:2]].tolist()
    else:best=[]
    src=dict(neural,EDGE=best,AGREE=agree[:2],RAW=raw[:2]);result={}
    for name,v in src.items():
        assert len(v)<=2 and len({p//60 for p in v})==len(v) and all(ok[p] for p in v)
        val=edge(x,{p+j for p in v for j in range(-2,3)});centers=[min(range(p-2,p+3),key=lambda u:(-val[u],abs(p-u),u)) for p in v]
        for key,mask in dict(gate.decide(x,v,centers),ALL=[True]*len(v)).items():
            for lim in (1,2):result[f'{name}/{key}/{lim}']=[[p for p,keep in zip(z[:lim],mask[:lim],strict=True) if keep] for z in (v,centers)]
        result[name+'/CENTER/2']=[v,v]
    assert len(result)==72
    return result
if __name__=='__main__':
    cfg=get('freeze.json',sys.argv[1]);assert all(file(p)==h for p,h in cfg['code'].items());m=get('manifest.json',cfg['manifest']);net=get('neural.json',sys.argv[2]);assert net['config']==sys.argv[1] and m.keys()==net['files'].keys() and len(m)==52
    dest=P('pred');dest.mkdir();files={}
    for k,h in m.items():files[k]=put(dest/(k+'.json'),propose(array(P('in')/(k+'.npz'),h),net['files'][k]))
    assert all(file(p)==h for p,h in cfg['code'].items());print('SEALED',put('seal.json',dict(config=sys.argv[1],net=sys.argv[2],files=files,at=time.time())))

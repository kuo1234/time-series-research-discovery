from method import peaks,midrank,check
from selective import compress
import numpy as np
import cheap

def proposals(x,drops,centers):
    d,f,l=(x[k] for k in ('d','fine','local'));n=len(d);D=set(x['pts'].tolist());P=set(x['p0'].tolist());extra=sorted(D-P)
    ok=np.ones(n,bool);ok[:2]=ok[-2:]=False
    for a,b in x['boxes']:ok[max(0,a-2):b+2]=False
    raw=np.unique(np.concatenate([peaks(v) for v in (d,f,l)]));q=raw[ok[raw]&(raw%60>=2)&(raw%60<=57)]
    h,u,v=map(midrank,(d,f,l));a=np.minimum(u,v);w=np.sqrt(h*a);floor=np.median(w[extra]) if extra else 1.
    order=q[np.argsort(-w[q],kind='stable')];pool=order[np.sort(np.unique(order//60,return_index=True)[1])].tolist()
    cap=len(compress(D,P,n,w));arms={}
    def build(broad,relax):
        active=set(D);ds=[];ts=[]
        for p in (pool if broad else pool[:4]):
            if w[p]<=floor or len(ds)==4:break
            opts=[z for z in extra if z in active and (w[p]>w[z] if relax else (h[p]>h[z] and a[p]>a[z])) and check(n,D,active-{z})]
            if not opts:continue
            z=min(opts,key=lambda j:(w[j],j));active.remove(z);ds.append(z);ts.append(p)
        return [ds,ts]
    assert build(False,False)==[drops,centers]
    for key,b,r in [('BROAD',1,0),('RELAX',1,1),('RELAX4',0,1)]:
        ds,ts=build(b,r);arms[key]=[ds,ts];ids=cheap.select(x,ds,ts)['HYBRID'];arms[key+'_H']=[[y[j] for j in ids] for y in [ds,ts]]
    return arms,dict(capacity=cap,capped=min(4,cap),budget=min(4,len(pool),cap),active=int(cap>0),cells=len(pool))

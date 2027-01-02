from itertools import combinations
import numpy as np
from method import midrank,peaks,check
from selective import compress,run

def best(old,lock,n,s,offers,allow=True,length=61):
    # For fixed new points, requiring (old union new) coverage is equivalent:
    # each interval containing a new point is already hit by a mandatory point.
    for k in range(len(offers),-1,-1):
        for sub in combinations(offers,k):
            new=set(sub) if allow else set()
            donors=compress(old|new,lock|new,n,s,length)
            if len(donors)>=k:
                drop=donors[:k];assert check(n,old,(old-set(drop))|new,length)
                return [drop,list(sub)]
    raise AssertionError

def local(x,q):
    # Chunk to limit temporary memory; include the central sample, use real edges.
    z=np.empty(len(q)); offsets=np.arange(-120,121)
    for i in range(0,len(q),1024):
        pos=q[i:i+1024];ind=pos[:,None]+offsets;valid=(ind>=0)&(ind<len(x));v=x[ind.clip(0,len(x)-1)];p=x[pos,None]
        z[i:i+len(pos)]=(((v<p)&valid).sum(1)+.5*((v==p)&valid).sum(1))/valid.sum(1)
    return z

def trial(x,ordinal):
    prior=run(x,ordinal);arms={a:v for a,v in prior['arms'].items() if a.split(':')[0] in ('GAIN','TWO')}
    d,f,l=[x[k] for k in ('d','fine','local')];n=len(d);old=set(x['pts'].tolist());lock=set(x['p0'].tolist());extra=old-lock
    h,u,v=map(midrank,[d,f,l]);weight=np.sqrt(h*np.minimum(u,v));m=np.median([h,u,v],axis=0)
    ok=np.ones(n,bool);ok[:2]=ok[-2:]=False
    for a,b in x['boxes']:ok[max(0,a-2):b+2]=False
    q=np.unique(np.concatenate([peaks(z) for z in (d,f,l)]));q=q[ok[q]&(q%60>=2)&(q%60<=57)]
    cells,first,cnt=np.unique(q//60,return_index=True,return_counts=True)
    loc=np.median([local(z,q) for z in (d,f,l)],axis=0)
    def order(values,mask):
        s=q[mask][np.argsort(-values[mask],kind='stable')];return s[np.sort(np.unique(s//60,return_index=True)[1])[:4]].tolist()
    allq=np.ones(len(q),bool);two=order(m[q],m[q]>=.99);raw=order(d[q],allq);ag=order(np.minimum(u[q],v[q]),allq)
    lo=order(loc,(loc>=.99)&(m[q]>=.90));rr=order(loc,m[q]>=.99);mix=[]
    for i in range(len(raw)):
        mix.append(next(p for p in (raw,ag)[i%2] if p//60 not in {t//60 for t in mix}))
    for name,opts in [('TWO',two),('LOCAL',lo),('RERANK',rr)]:
        rem=old.copy();take=[];drop=[]
        for p in opts:
            choices=[t for t in extra&rem if check(n,old,rem-{t})]
            if not choices:break
            t=min(choices,key=lambda t:(weight[t],t));drop.append(t);rem.remove(t);take.append(p)
        if name=='TWO':assert arms[name]==[drop,take]
        arms[name]=[drop,take]
        arms['ANCHOR_'+name]=best(old,lock,n,weight,opts,False)
        arms['PLUS_'+name]=best(old,lock,n,weight,opts)
    for name,opts in [('RAW',raw),('AGREE',ag),('TWO',two),('LOCAL',lo),('MIX',mix)]:arms['ADD_'+name]=[[],opts]
    for name,(drop,take) in list(arms.items()):
        if ':' in name or name.startswith('PLUS_') or name in ('TWO','GAIN'):continue
        for j in range(10):
            rng=np.random.default_rng([4218429,j,ordinal]);idx=rng.permutation(len(cells))[:len(take)]
            arms[name+':'+str(j)]=[drop,[int(q[first[c]+rng.integers(cnt[c])]) for c in idx]]
    for name,(drop,take) in arms.items():
        anchor=old-set(drop);final=anchor|set(take)
        assert set(drop)<=extra and lock<=anchor and len(take)<=4 and len(take)==len({p//60 for p in take})
        assert len(final)==len(old)+(len(take) if name.startswith('ADD_') else 0) and check(n,old,final)
        assert name.startswith('PLUS_') or check(n,old,anchor)
    return dict(arms=arms,capacity=prior['max_drop'])

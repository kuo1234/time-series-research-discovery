import numpy as np
from method import midrank,peaks,check
from selective import run,compress

def trial(x,ordinal):
    old=run(x,ordinal);d,f,l=x['d'],x['fine'],x['local'];n=len(d);D=set(x['pts'].tolist());P=set(x['p0'].tolist());st=x['starts'];ink=x['dual']
    h,u,v=map(midrank,[d,f,l]);a=np.minimum(u,v);w=np.sqrt(a*h);med=np.median([h,u,v],axis=0);free=sorted(D-P);floor=np.median(w[free]) if free else 1.
    ok=np.ones(n,bool);ok[:2]=False;ok[-2:]=False
    for lo,hi in x['boxes']:ok[max(0,lo-2):hi+2]=False
    ok&=(np.arange(n)%60>=2)&(np.arange(n)%60<=57)
    q=np.unique(np.concatenate([peaks(z) for z in (d,f,l)]));q=q[ok[q]]
    def take(z):
        t=q[np.argsort(-z[q],kind='stable')];return t[np.sort(np.unique(t//60,return_index=True)[1])[:4]].tolist()
    rank=midrank(ink.ravel()).reshape(ink.shape)
    def feature(p):
        i=int(np.searchsorted(st+60,p,side='right'));j=p-int(st[i]);assert 0<=j<60
        row=ink[i];near=np.abs(np.arange(60)-j);base=np.median(row[(near>=3)&(near<=8)])
        return dict(STROKE=row[j],EDGE=max(0.,row[j]-base),VOTE=rank[i,j]+med[p],unique=bool(row[j]>np.max(row[(near>0)&(near<=2)])))
    unique={p:feature(p)['unique'] for p in free};arms={};seeds={}
    for rule in ('BASE','VOTE','INK','PAIR','TIGHT','LOCK','ADD_AGREE'):
        drop=[];centers=[];alive=D.copy();length={'LOCK':2,'TIGHT':31}.get(rule,61)
        if rule=='ADD_AGREE':centers=take(a)
        else:
            for p in take(w):
                if w[p]<=floor:continue
                donors=[j for j in free if j in alive and h[p]>h[j] and a[p]>a[j] and check(n,D,alive-{j},length)]
                if rule in ('VOTE','PAIR'):donors=[j for j in donors if med[j]<.90]
                if rule in ('INK','PAIR'):donors=[j for j in donors if not unique[j]]
                if not donors:continue
                j=min(donors,key=lambda j:(w[j],j));alive.remove(j);drop.append(j);centers.append(p)
        if rule=='BASE':assert [drop,centers]==old['arms']['GAIN']
        assert P<=alive and check(n,D,alive,length)
        options=[[j for j in range(p-2,p+3) if ok[j] and j//60==p//60] for p in centers]
        seeds[rule]=options
        for policy in ('CENTER','STROKE','EDGE','VOTE'):
            pts=[min(opt,key=lambda j:(-feature(j)[policy],abs(j-p),j)) for p,opt in zip(centers,options)] if policy!='CENTER' else centers
            arms[rule+'_'+policy]=[drop,pts]
        for b in range(10):
            rng=np.random.default_rng([4218430,b,ordinal]);arms[rule+'_CENTER:'+str(b)]=[drop,[int(rng.choice(opt)) for opt in options]]
    return dict(arms=arms,capacity=old['max_drop'],options=seeds)

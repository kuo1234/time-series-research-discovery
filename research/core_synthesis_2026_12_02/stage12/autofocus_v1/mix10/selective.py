import numpy as np
from method import peaks,midrank,check,predict

def compress(old,locked,n,score,length=61):
    # Minimize anchors lexicographically: count first, then maximize retained strength.
    # A gap > length is allowed only between consecutive old vertices.
    pts=sorted(old);v=[-1]+pts+[n];dp=[(0,0.)];prev=[];last=0
    for i,x in enumerate(v[1:],1):
        j=i-1;opts=[j]
        while j>last and x-v[j-1]<=length:j-=1;opts.append(j)
        w=min(opts,key=lambda y:dp[y]);prev.append(w);dp.append((dp[w][0]+1,dp[w][1]-(float(score[x]) if x<n else 0.)))
        if x in locked:last=i
    anchors=set();j=prev[-1]
    while j:anchors.add(v[j]);j=prev[j-1]
    assert locked<=anchors and check(n,old,anchors,length)
    return sorted(set(old)-anchors,key=lambda x:(score[x],x))

def run(data,ordinal):
    d,f,l,pts,p0,boxes,st,ink=(data[k] for k in ('d','fine','local','pts','p0','boxes','starts','dual'))
    n=len(d);D=set(pts.tolist());P=set(p0.tolist());extra=sorted(D-P);H,F,L=map(midrank,[d,f,l]);A=np.minimum(F,L);score=np.sqrt(A*H)
    anchors=compress(D,P,n,score);floor=np.median(score[extra]) if extra else 1.
    prev=predict(**data,ordinal=ordinal)['Q'];agree={p//60 for p in prev['AGREE']}&{p//60 for p in prev['RAW']}
    q=np.unique(np.concatenate([peaks(x) for x in (d,f,l)]));ok=np.ones(n,bool);ok[:2]=False;ok[-2:]=False
    for a,b in boxes:ok[max(a-2,0):b+2]=False
    q=q[ok[q]&(q%60>=2)&(q%60<=57)];cells,first,cnt=np.unique(q//60,return_index=True,return_counts=True)
    m=np.maximum(np.minimum(F,H),np.minimum(L,np.maximum(F,H)))
    # rank salience relative to nearby visual evidence only
    x=np.arange(n);a=np.maximum(0,x-30);b=np.minimum(x+31,n);u=np.r_[0.,score.cumsum()];contrast=score-(u[b]-u[a])/(b-a)
    methods=['GAIN','BOTH','MEAN','TOP','CONFIRM','EXTREME','TWO','FLANK','HALF','INK99','COMPRESS','DECK']
    orders={}
    for key,value in [('base',score),('contrast',contrast),('min',np.minimum(A,H)),('two',m)]:
        ix=q[np.argsort(-value[q],kind='stable')];orders[key]=ix[np.sort(np.unique(ix//60,return_index=True)[1])[:4]].tolist()
    def snap(p):
        i=int(np.searchsorted(st+60,p,side='right'));s=int(st[i]);c=s+(p-s)//4*4
        return min((u for u in range(c,c+4) if ok[u] and abs(u-p)<=2 and u//60==p//60),key=lambda u:(-ink[i,u-s],abs(u-p),u))
    r={}
    for name in methods:
        alive=D.copy();take=[];drop=[]
        cand=orders[{'FLANK':'contrast','EXTREME':'min','TWO':'two','INK99':'two'}.get(name,'base')]
        if name=='DECK':cand=prev['BRAID']
        for p in cand:
            donors=anchors if name in ['COMPRESS','DECK'] else extra
            choices=[v for v in donors if v in alive and check(n,D,alive-{v})]
            if not choices:break
            if name in ('GAIN','COMPRESS','BOTH','TOP'):
                if name!='BOTH' and score[p]<=floor:continue
                choices=[v for v in choices if H[p]>H[v] and A[p]>A[v]]
            if name=='HALF':choices=[v for v in choices if score[v]<floor and score[p]>score[v]]
            if name=='MEAN':choices=[v for v in choices if score[p]>max(score[v],floor)]
            if name=='CONFIRM' and p//60 not in agree:continue
            if name=='EXTREME' and min(H[p],A[p])<.99:continue
            if name in ['TWO','INK99'] and m[p]<.99:continue
            if name=='FLANK':choices=[v for v in choices if contrast[p]>contrast[v] and score[p]>score[v]]
            if not choices:continue
            old=min(choices,key=lambda v:(score[v],v));drop.append(old);alive.remove(old);take.append(snap(p) if name=='INK99' else p)
            if name=='TOP':break
        assert len(take)==len(drop)==len(set(p//60 for p in take)) and P<=alive and check(n,D,alive)
        r[name]=[drop,take]
        for j in range(10):
            rng=np.random.default_rng([4218429,j,ordinal]);idx=rng.permutation(len(cells))[:len(take)];rand=[int(q[first[c]+rng.integers(cnt[c])]) for c in idx];r[name+':'+str(j)]=[drop,rand]
    return dict(max_drop=len(anchors),arms=r)

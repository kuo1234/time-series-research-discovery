import numpy as np
from geom import check,midrank

MODES=('BASE','RAW','SHORT','DUAL','L_RAW','CACHE','SHIFT','LONG','SAFE','EXTRA','MORE_RAW')

def backproject(n,w,a):
    st=np.arange(0,n-w+1,w//4)
    if st[-1]!=n-w:st=np.r_[st,n-w]
    v=np.asarray(a);assert v.shape==(len(st),15) and np.isfinite(v).all()
    cols=np.minimum(14,np.arange(w)*15//(w-1));s=np.zeros(n);count=np.zeros(n)
    for pos,row in zip(st,v):s[pos:pos+w]+=row[cols];count[pos:pos+w]+=1
    assert count.min()>0
    return s/count

def proposals(score,boxes,base):
    n=len(score);valid=np.ones(n,int)
    for a,b in boxes:valid[a:b]=0
    sums=np.r_[0.,score.cumsum()];avg=(sums[15:]-sums[:-15])/15
    strength=np.lib.stride_tricks.sliding_window_view(avg,47).min(1)
    cnt=np.r_[0,valid.cumsum()];p=np.flatnonzero(cnt[61:]-cnt[:-61]==61)+30
    p=p[(p%60>=2)&(p%60<=57)];p=p[np.argsort(-strength[p-30],kind='stable')]
    used={w//60 for w,c in base};out=[]
    for c in p:
        if c//60 not in used:
            out.append((float(strength[c-30]),int(c)));used.add(c//60)
        if len(out)==4:break
    return out

def build(x,record,net):
    n=len(x['c']);base=[v['pair'] for v in record[:2]];assert len(record)==4 and len(net['short'])==2 and np.isfinite(net['short']).all()
    maps=net['maps'];assert set(maps)==({'240','480'} if n>=2640 else {'240'})
    long=np.minimum.reduce([backproject(n,int(w),arr) for w,arr in maps.items()])
    cache=np.minimum(midrank(x['c']),midrank(x['c2']));assert np.isfinite(cache).all()
    return dict(n=n,base=base,short=[(v['RAW'],score,v['pair']) for v,score in zip(record[2:],net['short'],strict=True)],pools={kind:proposals(s,x['boxes'],base) for kind,s in [('deep',long),('cache',cache),('shift',np.roll(long,n//2))]})

def assign(keys,cases):
    B=2*len(keys)//5;L=B//4
    rows=[(k,j,r,s,p) for k in keys for j,(r,s,p) in enumerate(cases[k]['short'])]
    fusion=midrank(np.array([t[2] for t in rows]))+midrank(np.array([t[3] for t in rows]))
    raw=sorted(rows,key=lambda t:(-t[2],t[1],t[0]));short=[rows[i] for i in sorted(range(len(rows)),key=lambda i:(-fusion[i],-rows[i][2],rows[i][1],rows[i][0]))]
    pools={m:sorted((-v,k,c) for k in keys for v,c in cases[k]['pools'][m]) for m in ['deep','cache','shift']}
    def fill(order,count=0,src='deep',extra=False):
        picked={k:[] for k in keys};used=set()
        def add(k,pair,limit):
            tag=(k,pair[0]//60)
            if len(picked[k])>=limit or tag in used:return False
            used.add(tag);picked[k].append(pair);return True
        if extra:
            for k,j,r,s,p in raw[:B]:assert add(k,p,2)
        seen=set();sent=0
        for _,k,c in pools[src]:
            if sent>=count:break
            if extra and k in seen:continue
            if add(k,[c,c],3 if extra else 2):sent+=1;seen.add(k)
        if not extra:
            for k,j,r,s,p in order:
                if len(used)>=B:break
                add(k,p,2)
            assert len(used)==B
        return picked
    out={'BASE':{k:[] for k in keys},'RAW':fill(raw),'SHORT':fill(short),'DUAL':fill(short,L),'L_RAW':fill(raw,L),'CACHE':fill(short,L,'cache'),'SHIFT':fill(short,L,'shift'),'LONG':fill(raw,B),'EXTRA':fill(raw,L,extra=True)}
    safe=True
    for k in keys:
        old=[c for _,c in out['RAW'][k]];new=[c for _,c in cases[k]['base']+out['DUAL'][k]]
        if not check(cases[k]['n'],old,new):safe=False
    out['SAFE']=out['DUAL' if safe else 'RAW'];more={k:list(q) for k,q in out['RAW'].items()};seen=set()
    for k,j,r,s,p in raw[B:]:
        if len(seen)==L:break
        if k not in seen:more[k].append(p);seen.add(k)
    out['MORE_RAW']=more
    return out,safe

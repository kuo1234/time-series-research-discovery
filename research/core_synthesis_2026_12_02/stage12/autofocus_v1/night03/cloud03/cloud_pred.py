from base import *
from method import check,peaks,midrank
from selective import run
import random,secrets
roots=['mix10','night01','night03'];pins=['3ce0b6ae1fb4088c0709316b2b4fc96954ea7cccdffc86cdd1dd2083a0f733a5','92ec7de1b8d42c3b6bfc8f84d7d00a9926e475205d9edf0830b1be04eca3e24e','839474ac5d04da7b6eb44e28bf04d60e5eb1c1da00fa396adca77e740040689b']
def predict(x,i):
    n=len(x['d']);old=set(x['pts'].tolist());locks=set(x['p0'].tolist());lanes=np.stack([x[y] for y in ['d','fine','local']]);h,f,l=map(midrank,lanes);g=np.sqrt(h*np.minimum(f,l));m=np.median([h,f,l],axis=0);t=np.arange(n);lo=np.maximum(t-30,0);a=np.maximum(t-4,0);b=np.minimum(t+5,n);hi=np.minimum(t+31,n)
    def prom(r):
        z=np.r_[0.,np.cumsum(r)];c=r-(z[a]-z[lo]+z[hi]-z[b])/(a-lo+hi-b)
        return np.lib.stride_tricks.sliding_window_view(np.pad(c,2,mode='edge'),5).max(1)
    local=np.median([prom(r) for r in (h,f,l)],axis=0);raw=lanes[0];ok=(t>=2)&(t<n-2)&(t%60>=2)&(t%60<=57)
    for start,end in x['boxes']:ok[max(0,start-2):end+2]=False
    q=np.unique(np.concatenate([peaks(r) for r in lanes]));q=q[ok[q]];cells,first,counts=np.unique(q//60,return_index=True,return_counts=True)
    def top(w):
        z=q[np.argsort(-w[q],kind='stable')];return z[np.sort(np.unique(z//60,return_index=True)[1])[:4]].tolist()
    arms=run(x,i)['arms'];d=[p for p in arms['GAIN'][0] if local[p]<.25];new=top(l)[:len(d)];cs=np.r_[0,(m>=.9).cumsum()]
    for v in arms['TWO'][0]:
        if len(d)>=min(4,len(cells)):break
        if local[v]>=.25 or v in d or not check(n,old,old-set(d)-{v}):continue
        anchor=next(p for (left,right),p in zip(x['boxes'],x['p0']) if left<=v<right);u,w=sorted((v,int(anchor)))
        if any(cs[j+61]-cs[j]==61 for j in range(max(w-60,0),min(u,n-61)+1)):d.append(v)
    if len(new)<len(d):
        for v in top(g):
            if v//60 not in {j//60 for j in new}:new.append(v)
            if len(new)==len(d):break
    assert locks<=old-set(d) and check(n,old,old-set(d)) and len(new)==len(d)
    rng=random.Random(4218431+i);draw=[[int(q[first[j]+rng.randrange(int(counts[j]))]) for j in rng.sample(range(len(cells)),len(d))] for _ in range(200)]
    for points in [new,top(raw)[:len(d)],*draw]:assert len({int(p)//60 for p in points})==len(d) and all(ok[p] for p in points)
    return dict(D=[[],[]],RUN=[d,new],RAW=[d,top(raw)[:len(d)]],GAIN=arms['GAIN'],random=draw)
if __name__=='__main__':
    code={k:file(k) for k in ('cloud_pred.py','CLOUD.md','selective.py','base.py','method.py')};freeze=put('cloud_freeze.json',dict(code=code,pins=pins,start=time.time()));idx={};out={};dest=P('cloud');dest.mkdir()
    for folder,h in zip(roots,pins):
        r=P('..')/folder
        for k,m in sorted(get(r/'inputs.json',h)['files'].items()):
            key=secrets.token_hex(16);idx[key]=[folder,k];x=array(r/'in'/(k+'.npz'),m);out[key]=put(dest/(key+'.json'),predict(x,len(idx)))
    assert len(out)==50 and all(file(k)==v for k,v in code.items());print('CLOUD_SEAL',put('cloud_seal.json',dict(freeze=freeze,files=out,mapping=put('cloud_links.json',idx),time=time.time())))

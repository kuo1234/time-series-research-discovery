from base import *
from collections import Counter,defaultdict
from bisect import bisect_right
pin=sys.argv[1];sealed=get('sealed.json',pin);cfg=get('freeze.json',sealed['freeze']);assert all(file(p)==h for p,h in cfg['code'].items()) and sealed['time']<=time.time()
input=get('inputs.json',cfg['inputs']);mp=get('private.json',input['roster']);assert mp.keys()==input['files'].keys()==sealed['files'].keys() and len(mp)==10
Q={k:get(P('output')/(k+'.json'),h) for k,h in sealed['files'].items()};assert all(set(x['Q'])==set(cfg['arms']) for x in Q.values())
print('OPENED',put('opened.json',dict(seal=pin,code=file(__file__),time=time.time())))
truth=get('../vit_parallel4/out/REAL_opened.json','a85fa51a8ecf68db08580ee58bcee8fdc5d1b0c9a5c7bd73b47d0033b28ffc11')['truth'];old=get('../outside01/seal.json','5574c8d2b05190158a5de276bce4ab5ffe2bfb7ff11707b1765a199537d7b551')
meta={r['key']:r for r in csv.DictReader(io.StringIO(read('../vec870/private/list.csv','438ecd9882273a2f7ea1946d029cd2f546dbe59bd05b26958f588384e8084cbe').decode('utf-8-sig')))}
results=defaultdict(Counter);total=Counter();rows={};groups=defaultdict(Counter)
def maximum(w):
    matched={}
    def aug(j,vis):
        for e in w[j]-vis:
            if e in vis:continue
            vis.add(e)
            if e not in matched or aug(matched[e],vis):matched[e]=j;return True
        return False
    return sum(aug(j,set()) for j in range(len(w)))
for k,(a,b,c,v) in mp.items():
    z=Q[k];x=array(P('in')/(k+'.npz'),input['files'][k]);r=get(P('../outside01/pred')/(a+'.json'),old['files'][a]);src=meta[v]['source']
    for key in ['RAW','AGREE']:assert z['Q'][key]==r['out'][key][:4]
    y=array(P('../vit_parallel4/private/REAL/labels')/(b+'.npz'),truth[b])['y'];n=len(y);assert np.isin(y,[0,1]).all() and y.shape==x['d'].shape
    l,h=np.flatnonzero(np.diff(np.r_[0,y,0])).reshape(-1,2).T;S=set(np.where(h-l<=60)[0]);G=set(range(len(l)))-S;single=set(np.where(h-l==1)[0]);assert G and S
    ids=np.full(n,-1);mask=np.zeros(n,bool)
    for i,(u,w) in enumerate(zip(l,h)):ids[u:w]=i
    for u,w in x['boxes']:mask[u:w]=True
    D=set(x['pts'].tolist());P0=set(x['p0'].tolist());drop=set(z['drop']);assert P0<=D and drop<=D-P0 and D and len(D)==len(x['pts'])
    cov=set(ids[mask])-{-1};before=set(ids[sorted(D)])-{-1};assert before<=cov
    def windows(p):
        t=np.zeros(n,int);t[sorted(p)]=1;w=np.r_[0,t.cumsum()];return (w[61:]-w[:-61])>0
    W=windows(D);assert not (W&~windows(D-drop)).any()
    def hits(points):
        got=set(ids[sorted(points)])-{-1};assert got=={i for i,(u,w) in enumerate(zip(l,h)) if any(u<=p<w for p in points)};return got
    normal=lambda p:sum(ids[t]<0 for t in p)
    assert hits(D)==before
    base=Counter(files=1,T=n,K=len(D),short=len(S),single=len(single),long=len(G),covered_s=len(S&cov),covered_l=len(G&cov),exact_s=len(S&before),exact_l=len(G&before),exact1=len(single&before),normal=normal(D),dup=len(D)-normal(D)-len(before),budget=len(drop),eligible=int(bool(drop)),lost_drop=len(before-hits(D-drop)))
    total.update(base);rows[k]={'base':base}
    for name,points in z['Q'].items():
        assert len(points)==len(set(p//60 for p in points))==len(z['Q']['RAW']) and all(2<=p<n-2 and (p-2)//60==(p+2)//60 and not mask[p-2:p+3].any() for p in points)
        for budget in ['swap','plus']:
            take=points[:len(drop)] if budget=='swap' else points
            final=(D-drop if budget=='swap' else D)|set(take);assert P0<=final and len(final)==len(D)+(len(take) if budget=='plus' else 0)
            assert not (W&~windows(final)).any();H=hits(final);gain=H-before;lost=before-H;assert not lost&G
            windows5=[set(ids[p-2:p+3])-{-1} for p in take];see=set().union(*windows5)-cov;one=maximum([(e-cov)&S for e in windows5]);normal5=sum(5-int(y[p-2:p+3].sum()) for p in take)
            assert len((H-cov)&S)<=one<=min(len(S&see),len(take));m=normal(final);dup=len(final)-m-len(H);assert dup>=0
            val=Counter(K=len(final),proposed=len(take),hit_s=len(H&S),hit1=len(H&single),hit_l=len(H&G),new_s=len(gain&S),lost_s=len(lost&S),new_l=len(gain&G),lost_l=len(lost&G),new1=len(gain&single),miss_s_recovered=len((H-cov)&S),miss_l_recovered=len((H-cov)&G),window_s=len(see&S),window_l=len(see&G),one_s=one,empty=sum(not w for w in windows5),normal=m,dup=dup,normal5=normal5,normal_extra=normal(take),net_s=len(gain&S)-len(lost&S),win=int(len(gain&S)>len(lost&S)),lose=int(len(lost&S)>len(gain&S)),new_both=int(bool(gain&S) and bool(gain&G)))
            arm=budget+'_'+name;rows[k][arm]=val;results[arm].update(val);groups[arm][src]+=val['net_s']
for arm,c in results.items():
    assert not c['lost_l'] and len(groups[arm])==8
    c['src_plus']=sum(v>0 for v in groups[arm].values());c['loo_min']=c['net_s']-max(groups[arm].values());c['loo_max']=c['net_s']-min(groups[arm].values())
assert (total['short'],total['long'],len(results))==(138,41,34)
private=put('rows.json',rows);summary=put('summary.json',dict(base=total,arms=results));print('SCORED',summary);put('receipt.json',dict(opened=file('opened.json'),rows=private,summary=summary,elapsed=time.time()-sealed['time']))

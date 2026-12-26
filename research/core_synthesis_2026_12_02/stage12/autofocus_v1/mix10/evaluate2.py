from base import *
from collections import Counter,defaultdict
pin=sys.argv[1];s=get('sealed2.json',pin);cfg=get('freeze2.json',s['freeze']);assert all(file(f)==h for f,h in cfg['code'].items()) and cfg['time']<=s['time']<=time.time();inputs=get('inputs.json',cfg['inputs']);mp=get('private.json',inputs['roster']);assert mp.keys()==s['files'].keys()==inputs['files'].keys() and len(mp)==10
out={k:get(P('output2')/(k+'.json'),h) for k,h in s['files'].items()};assert all(len(z['arms'])==132 for z in out.values());op=put('opened2.json',dict(seal=pin,time=time.time(),script=file(__file__)))
truth=get('../vit_parallel4/out/REAL_opened.json','a85fa51a8ecf68db08580ee58bcee8fdc5d1b0c9a5c7bd73b47d0033b28ffc11')['truth'];meta={r['key']:r for r in csv.DictReader(io.StringIO(read('../vec870/private/list.csv','438ecd9882273a2f7ea1946d029cd2f546dbe59bd05b26958f588384e8084cbe').decode('utf-8-sig')))}
prev=get('receipt.json','f1d2b8b2c0a716862a8683c3428d5050b2fdcb9da5efce45ab97c52ba5cfe3ff');prior=get('summary.json',prev['summary']);old=get('rows.json',prev['rows']);total=Counter();r=defaultdict(Counter);groups=defaultdict(Counter);rows={};num=Counter();timing=time.time()
for key,(a,b,c,v) in mp.items():
    z=out[key];x=array(P('in')/(key+'.npz'),inputs['files'][key]);source=meta[v]['source'];y=array(P('../vit_parallel4/private/REAL/labels')/(b+'.npz'),truth[b])['y'];n=len(y);assert np.isin(y,[0,1]).all() and y.shape==x['d'].shape
    starts=np.where((y>0)&np.r_[True,y[:-1]==0])[0];ends=1+np.where((y>0)&np.r_[y[1:]==0,True])[0];eid=np.where(y>0,(np.r_[True,y[:-1]==0]&(y>0)).cumsum()-1,-1)
    S=set(np.where(ends-starts<=60)[0]);G=set(np.where(ends-starts>60)[0]);mask=np.zeros(n,bool)
    for lo,hi in x['boxes']:mask[lo:hi]=True
    covered=set(eid[mask])-{-1};D=set(x['pts'].tolist());p0=set(x['p0'].tolist());cache={}
    def hits(q):
        ids=set(eid[sorted(q)])-{-1};replay={j for j,(l,h) in enumerate(zip(starts,ends)) if any(l<=p<h for p in q)};assert ids==replay;return ids
    def cert(q):
        # Mark every window-start whose 61 points contain a point from q.
        if tuple(sorted(q)) not in cache:
            buf=np.zeros(n-60,bool)
            for t in q:buf[max(0,t-60):min(n-60,t+1)]=True
            cache[tuple(sorted(q))]=buf
        return cache[tuple(sorted(q))]
    B=hits(D);assert old[key]['base']['exact_l']==len(B&G) and len(B&S)==old[key]['base']['exact_s']
    def normal(q):return int(sum(y[p]==0 for p in q))
    total.update(dict(files=1,K=len(D),max_drop=z['max_drop'],cap4=min(z['max_drop'],4),hit_s=len(B&S),hit_l=len(B&G),normal=normal(D),duplicate=len(D)-normal(D)-len(B),windows=n-60))
    rows[key]={}
    for name,(drop,new) in z['arms'].items():
        anchor=D-set(drop);q=anchor|set(new);assert len(q)==len(D) and len(drop)==len(new)<=4 and len(new)==len({p//60 for p in new}) and p0<=anchor and len(drop)<=z['max_drop'];assert drop==z['arms'][name.split(':')[0]][0];assert all(2<=p<n-2 and (p-2)//60==(p+2)//60 and not mask[p-2:p+3].any() for p in new)
        assert not (cert(D)&~cert(anchor)).any() and not(cert(D)&~cert(q)).any();H=hits(q);lost=B-H;gain=H-B;assert not(lost&G);net=len(H&S)-len(B&S);dn=normal(q)-normal(D);dup=len(q)-normal(q)-len(H)
        seen=set().union(*(set(eid[p-2:p+3]) for p in new))-covered-{-1}
        row=Counter(moves=len(new),files_moved=int(bool(new)),gain_s=len(gain&S),gain_l=len(gain&G),lost_s=len(lost&S),lost_l=len(lost&G),hit_s=len(H&S),hit_l=len(H&G),normal=normal(q),dn=dn,norm_up=int(dn>0),dup=dup,net=net,win=int(net>0),lose=int(net<0),short_missed_now_hit=len((H-covered)&S),window_s=len(seen&S),window_l=len(seen&G),empty=sum(not y[p-2:p+3].any() for p in new),normal5=sum(5-int(y[p-2:p+3].sum()) for p in new))
        r[name].update(row);groups[name][source]+=net;rows[key][name]=row
for name,t in r.items():
    assert len(groups[name])==8;t.update(dict(src_up=sum(j>0 for j in groups[name].values()),loo_min=t['net']-max(groups[name].values()),loo_max=t['net']-min(groups[name].values())))
    assert t['hit_s']+t['hit_l']+t['normal']+t['dup']==total['K'] and t['dn']==t['normal']-total['normal']
assert (total['hit_s'],total['hit_l'],total['normal'],total['K'])==(37,28,63,184)
private=put('rows2.json',rows);summary=put('summary2.json',dict(base=total,arms=r));print('SCORED',summary,total);put('receipt2.json',dict(opened=op,rows=private,summary=summary,elapsed=time.time()-timing))

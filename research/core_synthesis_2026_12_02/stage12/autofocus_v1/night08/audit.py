from base import *
from collections import Counter,defaultdict
from routes import build
s=get('sealed.json',sys.argv[1]);fr=get('decision_freeze.json',s['freeze']);assert all(file(p)==v for p,v in fr['code'].items());cfg=get('freeze.json',fr['config']);net=get('neural.json',fr['neural']);m=get('manifest.json',cfg['manifest']);links=get('mapping.json',m['mapping']);plans=get('plans.json',s['data']);main=get('summary.json',sys.argv[2]);v=P('../vit_parallel4');truth=get(v/'out/REAL_opened.json','a85fa51a8ecf68db08580ee58bcee8fdc5d1b0c9a5c7bd73b47d0033b28ffc11')['truth'];res=defaultdict(Counter)
for k,(panel,u) in links.items():
    if panel=='CLEAN':continue
    y=array(v/'private/REAL/labels'/(u+'.npz'),truth[u])['y'];n=len(y);x=array(P('in')/(k+'.npz'),m['files'][k]);case=build(x,m['records'][k],net['files'][k]);alarm=np.zeros(n,bool)
    for a,b in x['boxes']:alarm[a:b]=True
    slot=np.arange(n);legal=(slot%60>=2)&(slot%60<=57)&(slot>=30)&(slot<n-30)&(np.convolve(alarm.astype(int),np.ones(61,int),'same')==0)
    base={c for p,c in case['base']}
    for p,c in case['base']:legal[slot//60==p//60]=False
    pools={t:{c for _,c in q} for t,q in case['pools'].items()};assert all(legal[c] for vs in pools.values() for c in vs)
    pools['edge']={p[1] for r,h,p in case['short']};pools['both']=pools['deep']|pools['edge'];pools['union']=set.union(*pools.values())
    for g in ('REAL30',panel):
        raw={c for p,c in plans[g][0][1]['RAW'][k]};t=res[g];t.update(files=1,raw_slots=len(raw),isolated=sum(any(not any(j<=other<j+61 for other in (raw|base)-{c}) for j in range(max(c-60,0),min(n-61,c)+1)) for c in raw))
        for lo,hi in np.flatnonzero(np.diff(np.r_[0,y.astype(int),0])).reshape(-1,2):
            if hi-lo<=60 or alarm[lo:hi].any():continue
            def has(vs):return int(any(lo<=c<hi for c in vs))
            t['uncovered']+=1;t['base']+=has(base)
            if has(base):continue
            t['legal']+=int(legal[lo:hi].any())
            for tag,vs in pools.items():t[tag]+=has(vs)
for g,t in res.items():
    q=main['tables'][g];assert t['base']==q['arms']['BASE']['long'] and t['uncovered']==q['den']['uncovered_long'] and t['deep']<=t['legal']
print(dict(res));print(put('audit.json',res))

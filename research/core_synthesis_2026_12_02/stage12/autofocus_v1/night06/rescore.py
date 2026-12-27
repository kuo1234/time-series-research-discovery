from base import *
from collections import Counter
s=get('reserve_seal.json',sys.argv[1]);fr=get('reserve_freeze.json',s['freeze']);assert fr['time']<=s['time']<=time.time() and all(file(k)==h for k,h in fr['code'].items());plans=get('reserve_pred.json',s['data']);q=get('seal.json',fr['parent']);z=get('pred.json',q['data']);records=z['records'];op=put('reserve_open.json',dict(time=time.time(),pin=sys.argv[1]))
r=P('../night04');a=P('../night03');v=P('../vit_parallel4');parent=get(r/'seal.json','30b5f51387052ba259a2264766d3860a51f9a7d80b07a50771f0ccbefb3f9f9d');cfg=get(r/'freeze.json',parent['config']);links=get(r/'links.json',cfg['links']);idx=get(a/'inputs.json','839474ac5d04da7b6eb44e28bf04d60e5eb1c1da00fa396adca77e740040689b');mp=get(a/'private.json',idx['roster']);truth=get(v/'out/REAL_opened.json','a85fa51a8ecf68db08580ee58bcee8fdc5d1b0c9a5c7bd73b47d0033b28ffc11')['truth'];units={}
for k in z['plans']['REAL:2'][0][0]:
    j=links[k][1];u=mp[j][1];y=array(v/'private/REAL/labels'/(u+'.npz'),truth[u])['y'];boxes=array(a/'in'/(j+'.npz'),idx['files'][j])['boxes'];bounds=np.flatnonzero(np.diff(np.r_[0,y.astype(int),0])).reshape(-1,2)
    for i,t in enumerate(records[k]):
        p,c=t['pair'];e=None
        if y[c]:
            (lo,hi),=bounds[(bounds[:,0]<=c)&(bounds[:,1]>c)]
            if not ((boxes[:,0]<hi)&(boxes[:,1]>lo)).any():e=(k,int(lo),int(hi-lo))
        units[k,i]=e,int(not y[c]),int((y[p-2:p+3]==0).sum())
rows={}
for tag,chosen in plans.items():
    parts=z['plans'][tag+':2'];base={(k,i) for batch,_ in parts for k in batch for i in (0,1)};raw={tuple(x) for _,t in parts for x in t['RAW']};new=set(map(tuple,chosen));assert len(new)==len(chosen)==len(raw) and not new&base
    for batch,sel in parts:
        assert set(map(tuple,sel['RAW'][:-1]))<=new and sum(k in batch for k,i in new)==len(sel['RAW'])
    def hits(q):return {units[key][0] for key in q|base}-{None}
    before=hits(raw);after=hits(new);out=dict(swaps=len(new-raw),normal=sum(units[t][1] for t in new|base),normal5=sum(units[t][2] for t in new|base))
    for field,fn in [('short',lambda n:n<=60),('single',lambda n:n==1),('long',lambda n:n>60)]:
        for prefix,ev in [('',after),('lost_',before-after),('gain_',after-before)]:out[prefix+field]=sum(fn(e[2]) for e in ev)
    rows[tag]=out
out={k:rows[k] for k in ('REAL','MIX10-C','SINGLE10-B')};out['stress']={k:dict(Counter(rows['R'+str(i)][k] for i in range(1,101))) for k in rows['REAL']};print(out);print(put('reserve.json',out))

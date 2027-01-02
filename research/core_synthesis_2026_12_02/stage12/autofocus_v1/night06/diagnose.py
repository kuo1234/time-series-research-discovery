from base import *
from itertools import combinations
from collections import Counter
r=P('../night04');a=P('../night03');v=P('../vit_parallel4')
s=get('seal.json','fc92e57a7ff2442e5d3d62dd8fbeb65d5d2bc412843add7c6a2b90de6df499ec');z=get('pred.json',s['data']);records=z['records'];(keys,arms),=z['plans']['REAL:2'];assert len(keys)==20
report=get('summary.json','c42cea67a3b3b1017cf372a7fac1eee71f5075de5097263765908a1e3874efc4');parent=get(r/'seal.json','30b5f51387052ba259a2264766d3860a51f9a7d80b07a50771f0ccbefb3f9f9d');cfg=get(r/'freeze.json',parent['config']);links=get(r/'links.json',cfg['links']);idx=get(a/'inputs.json','839474ac5d04da7b6eb44e28bf04d60e5eb1c1da00fa396adca77e740040689b');mp=get(a/'private.json',idx['roster']);truth=get(v/'out/REAL_opened.json','a85fa51a8ecf68db08580ee58bcee8fdc5d1b0c9a5c7bd73b47d0033b28ffc11')['truth']
base=set();events={};ranked=[]
for bit,k in enumerate(keys):
    _,j,_=links[k];u=mp[j][1];x=array(a/'in'/(j+'.npz'),idx['files'][j]);y=array(v/'private/REAL/labels'/(u+'.npz'),truth[u])['y'];boxes=x['boxes'];bounds=np.flatnonzero(np.diff(np.r_[0,y.astype(int),0])).reshape(-1,2)
    for i,row in enumerate(records[k]):
        p,c=row['pair'];event=None
        if y[c]:
            h=np.searchsorted(bounds[:,0],c,side='right')-1;lo,hi=bounds[h];assert lo<=c<hi
            if not ((boxes[:,0]<hi)&(boxes[:,1]>lo)).any():event=(bit,int(lo),int(hi-lo))
        events[k,i]=event
        if i<2:
            if event:base.add(event)
        else:ranked.append((-row['RAW'],i,k,1<<bit))
ranked.sort();assert [[k,i] for _,i,k,b in ranked[:8]]==arms['RAW']
def shorts(events):return {e for e in events if e[2]<=60}
assert len(base)==len(shorts(base))==21
sets={}
for name,q in arms.items():
    items=base|({events[k,i] for k,i in q}-{None});t=report['tables']['REAL:2'][name];assert len(shorts(items))==t['short'] and len(items)-len(shorts(items))==t['long'] and sum(e[2]==1 for e in items)==t['single'];sets[name]=items
pool=set(events.values())-{None};both=sets['RAW']|sets['CAL'];longs=pool-shorts(pool);assert longs
out=dict(pool_short=len(shorts(pool)),pool_single=sum(e[2]==1 for e in pool),pool_long=len(longs),min_extras_union=len(both-base),union_short=len(shorts(both)),union_long=len(both-shorts(both)),union_single=sum(e[2]==1 for e in both),ceiling_short_with_long=min(len(shorts(pool)),len(base)+7))
order=[(b,events[k,i]) for _,i,k,b in ranked];hist=Counter();longhist=Counter()
for subset in combinations(range(1,20),9):
    mask=1+sum(1<<i for i in subset);counts=[0,0];added=set()
    for b,e in order:
        side=bool(mask&b)
        if counts[side]==4:continue
        counts[side]+=1
        if e:added.add(e)
        if counts==[4,4]:break
    hist[len(shorts(base|added))]+=1;longhist[len(added&longs)]+=1
assert sum(hist.values())==92378;out.update(short_hist=dict(hist),long_hist=dict(longhist));print(out);print(put('diagnostic.json',out))

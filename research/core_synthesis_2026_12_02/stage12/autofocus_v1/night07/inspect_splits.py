from base import *
from itertools import combinations
from collections import Counter
r=P('../night04');a=P('../night03');v=P('../vit_parallel4')
ss=get('split_seal.json',sys.argv[1]);fr=get('splits_freeze.json',ss['freeze']);assert all(file(p)==h for p,h in fr['code'].items()) and fr['time']<=ss['time']<=time.time();sel=array('split_ids.npz',ss['data']);op=put('split_open.json',dict(pin=sys.argv[1],time=time.time()))
s=get('seal.json',fr['parent']);z=get('pred.json',s['data']);records=z['records'];(keys,arms),=z['plans']['REAL:2'];assert len(keys)==20
parent=get(r/'seal.json','30b5f51387052ba259a2264766d3860a51f9a7d80b07a50771f0ccbefb3f9f9d');cfg=get(r/'freeze.json',parent['config']);links=get(r/'links.json',cfg['links']);idx=get(a/'inputs.json','839474ac5d04da7b6eb44e28bf04d60e5eb1c1da00fa396adca77e740040689b');mp=get(a/'private.json',idx['roster']);truth=get(v/'out/REAL_opened.json','a85fa51a8ecf68db08580ee58bcee8fdc5d1b0c9a5c7bd73b47d0033b28ffc11')['truth']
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
items=[events[k,i] for _,i,k,b in ranked];ids=sorted(set(items)-base-{None});assert len(ids)==17
bits=np.array([1<<ids.index(e) if e in ids else 0 for e in items],dtype=np.int64)
lookup=np.array([i.bit_count() for i in range(1<<len(ids))]);hits={}
for m,u in sel.items():
    assert u.shape==(92378,8) and u.max()<40 and (np.diff(np.sort(u.astype(int)),axis=1)>0).all()
    hits[m]=np.bitwise_or.reduce(bits[u],axis=1)
ref=hits['RAW'];summary={}
for mode,h in hits.items():
    row={}
    for col,test in [('short',lambda n:n<=60),('long',lambda n:n>60),('single',lambda n:n==1)]:
        mask=sum(1<<i for i,e in enumerate(ids) if test(e[2]));off=sum(test(e[2]) for e in base);c=off+lookup[h&mask];d=off+lookup[ref&mask];lost=lookup[ref&~h&mask];gain=lookup[h&~ref&mask];assert (c-d==gain-lost).all()
        row[col]=dict(total=int(c.sum()),hist=dict(Counter(c.tolist())),wins=int((c>d).sum()),losses=int((c<d).sum()),dropped=int((lost>0).sum()),gained=int((gain>0).sum()))
    row['clean_wins']=int(((lookup[h]>lookup[ref])&((ref&~h)==0)).sum());summary[mode]=row
    print(mode,round(row['short']['total']/92378,4),round(row['single']['total']/92378,4),row['long']['total'],row['long']['dropped'],row['short']['wins'],row['short']['losses'],row['single']['dropped'],row['clean_wins'])
assert summary['RAW']['short']['hist']=={26:58887,27:28060,28:934,25:4380,29:117} and summary['RAW']['long']['total']==13585
print(put('splits.json',summary))

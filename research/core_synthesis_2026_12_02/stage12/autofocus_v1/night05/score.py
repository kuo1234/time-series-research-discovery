from base import *
from collections import Counter
from policy import MODES
from functools import lru_cache
pin=sys.argv[1];s=get('sealed.json',pin);fr=get('freeze.json',s['freeze']);assert fr['time']<=s['at']<=time.time() and all(file(k)==h for k,h in fr['code'].items())
z=get('pred.json',s['data']);assert len(z['res'])==len(z['parts'])==102
op=put('opened.json',dict(pin=pin,at=time.time()))
r=P('../night04');a=P('../night03');v=P('../vit_parallel4');idx=get(a/'inputs.json','839474ac5d04da7b6eb44e28bf04d60e5eb1c1da00fa396adca77e740040689b');mp=get(a/'private.json',idx['roster']);truth=get(v/'out/REAL_opened.json','a85fa51a8ecf68db08580ee58bcee8fdc5d1b0c9a5c7bd73b47d0033b28ffc11')['truth']
parent=get(r/'seal.json','30b5f51387052ba259a2264766d3860a51f9a7d80b07a50771f0ccbefb3f9f9d');cfg=get(r/'freeze.json',parent['config']);links=get(r/'links.json',cfg['links']);side=get(a/'side_seal.json','4b38e6138efdcddb00047b0d825f9e30ea82c330699c443ff4c31f1d4f103f44');lookup={v:k for k,v in get(a/'side_links.json','a8a7d9f316ac70e9b9d514578dc38c8ab97988883bc561ce7cffdb8f1585ee0a').items()}
bp=get(r/'batch_seal.json','a22f3b87584c8265c5894e153f48cf5d2fa2da28a9c0f0a771eecdc29a70da4c');past=get(r/'batch_pred.json',bp['data']);n4=get(r/'budget_seal.json','4aa472388c6d4c3782108c52a93b7988f9c8e62cc061e7ae9b9685c54b828263');prev=get(r/'allocations.json',n4['pred']);cases={}
for k in past:
    g,j,_=links[k];u=mp[j][1];x=array(a/'in'/(j+'.npz'),idx['files'][j]);y=array(v/'private/REAL/labels'/(u+'.npz'),truth[u])['y'].astype(int);n=len(y);assert len(x['d'])==n and set(np.unique(y))=={0,1}
    ids=np.where(y>0,((y>0)&np.r_[True,y[:-1]==0]).cumsum()-1,-1);length=np.bincount(ids[y>0]);old=set(x['pts'].tolist());box={i for lo,hi in x['boxes'] for i in range(lo,hi)};assert old<=box
    p=get(r/'pred'/(k+'.json'),parent['files'][k]);e,m=[list(zip(*p[name+'/ALL/2'])) for name in ('EDGE','MEM')];q=lookup[j];four=list(zip(*get(a/'side_pred'/(q+'.json'),side['files'][q])['EDGE/EDGE']));assert e==four[:2]
    cases[k]=(ids,length,old,box,set(ids[list(box)])-{-1},set(e),set(e+m),set(four))
@lru_cache(None)
def check(k,mode,pairs):
    ids,length,old,box,touched,e,pool,four=cases[k];n=len(ids);q=set(pairs);t={c for p,c in q};b={c for p,c in e}
    assert len(pairs)==len(t)==len({p//60 for p,c in q})<=4 and q<=(four if mode=='FOUR' else pool)
    assert all(abs(p-c)<=2 and 2<=p%60<=57 and 2<=p<n-2 and not box.intersection(range(p-2,p+3)) for p,c in q)
    if mode=='EDGE2':assert q==e
    if mode not in ('FREE','LONG'):assert not ({p//60 for p,c in q-e}&{p//60 for p,c in e})
    if mode=='FLOOR':assert q
    def hits(points):return {int(ids[c]) for c in points if ids[c]>=0}
    h=hits(t);new=h-touched;before=hits(b)-touched;gained=new-before;lost=before-new;ext=h&touched;lost_all=hits(b)-hits(old|t)
    normal=sum(int(ids[c]<0) for c in t);base=sum(int(ids[c]<0) for c in b);windows=[ids[p-2:p+3] for p,c in q]
    row=Counter(sent=len(q),removed=len(b-t),short=0,single=0,long=0,normal=normal,up=int(normal>base),normal5=sum(int((w<0).sum()) for w in windows),empty=sum(int((w<0).all()) for w in windows),repeat=len(q)-normal-len(h),extension=len(ext),extension_only=len(ext-hits(old)),lost_ext=len(lost_all&touched),lost_all=len(lost_all),lost_all_long=sum(int(length[i]>60) for i in lost_all),donated=max(0,2-len(q)),zero=int(not q))
    for label,fn in [('short',lambda i:length[i]<=60),('single',lambda i:length[i]==1),('long',lambda i:length[i]>60)]:
        for prefix,items in [('',new),('gain_',gained),('lost_',lost)]:row[prefix+label]=sum(int(fn(i)) for i in items)
    assert row['short']+row['long']+row['repeat']+normal+len(ext)==len(q)
    for L in [61,16]:
        gaps={j for c in b-t for j in range(max(0,c-L+1),min(c,n-L)+1) if not any(j<=a<j+L for a in old|t)}
        if L==61:
            row['exposed_files']=int(bool(gaps));row['outside_exposed']=int(any(not box.intersection(range(j,j+L)) for j in gaps))
            if mode=='OUT':assert not row['outside_exposed'] and not row['lost_long']
        if mode=='STRICT' or (L==61 and mode in ('SAFE','LONG','FLOOR','FOUR')):assert not gaps and not row['lost_all_long']
    return row
panels={};stress={m:[] for m in MODES};matches=0
for j,(groups,res) in enumerate(zip(z['parts'],z['res'],strict=True)):
    assert set(res)==set(MODES) and sorted(sum(groups,[]))==sorted(cases)
    totals={m:Counter() for m in MODES}
    for keys in groups:
        sub={}
        for m in MODES:
            assert set(res[m])==set(cases);agg=Counter()
            for k in keys:
                pairs=tuple(map(tuple,res[m][k]));agg.update(check(k,m,pairs));agg['capacity']+=z['donate'][m][k]
                if m=='FREE':
                    expected=past[k]['NEURAL'+str(j-1)] if j else prev[k]['ROBUST'];matches+=int(set(pairs)==set(map(tuple,expected)))
            assert agg['sent']==2*len(keys);sub[m]=dict(agg);totals[m].update(agg)
        if not j:
            names={links[k][0] for k in keys};assert len(names)==1;panels[names.pop()]=sub
    if j==1:panels['MIXED20']={m:dict(t) for m,t in totals.items()}
    if j>1:
        for m in MODES:stress[m].append(totals[m])
assert panels['SINGLE10-B']['EDGE2']['short']==10 and panels['MIX10-C']['EDGE2']['short']==11
summary={m:dict(mean_short=sum(t['short'] for t in ts)/100,retain=sum(not t['lost_all'] for t in ts),retain_up=sum(not t['lost_all'] and not t['up'] for t in ts),exposed=sum(t['exposed_files']>0 for t in ts),worst_loss=max(t['lost_all'] for t in ts)) for m,ts in stress.items()}
passed=all(x['SAFE']['short']>x['EDGE2']['short'] and not x['SAFE']['lost_all'] and not x['SAFE']['up'] for x in panels.values()) and summary['SAFE']['retain']==100
out=dict(panels=panels,stress=summary,matched=matches,passed=passed)
h=put('summary.json',out);print('SUMMARY',h,'PASS',passed,'matched',matches);print('DONE',put('receipt.json',dict(report=h,opened=op,time=time.time())))

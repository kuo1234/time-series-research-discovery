from base import *
from routes import MODES
from collections import Counter
from functools import lru_cache
pin=sys.argv[1];s=get('sealed.json',pin);fr=get('decision_freeze.json',s['freeze']);cfg=get('freeze.json',fr['config']);assert cfg['at']<=fr['time']<=s['time']<=time.time() and all(file(p)==h for p,h in fr['code'].items());plans=get('plans.json',s['data']);assert len(plans)==106
op=put('opened.json',dict(pin=pin,time=time.time()));m=get('manifest.json',cfg['manifest']);links=get('mapping.json',m['mapping']);net=get('neural.json',fr['neural']);v=P('../vit_parallel4')
truth={t:get(v/'out'/(t+'_opened.json'),h)['truth'] for t,h in [('REAL','a85fa51a8ecf68db08580ee58bcee8fdc5d1b0c9a5c7bd73b47d0033b28ffc11'),('NORMAL4','7f405978467e340d276cf2a2e11fde5a6d29c0ef1a2a40fac4d57479bfb47269')]}
cases={};counts={};assert len(set(u for g,u in links.values() if g!='CLEAN'))==30
for k,(g,u) in links.items():
    t='NORMAL4' if g=='CLEAN' else 'REAL';y=array(v/'private'/t/'labels'/(u+'.npz'),truth[t][u])['y'].astype(int);x=array(P('in')/(k+'.npz'),m['files'][k]);n=len(y);assert len(x['c'])==n and set(np.unique(y))<={0,1}
    ids=np.where(y>0,((y>0)&np.r_[True,y[:-1]==0]).cumsum()-1,-1);lens=np.bincount(ids[y>0]);hit=set().union(*(set(ids[l:h]) for l,h in x['boxes']))-{-1}
    if t=='NORMAL4':assert not y.any()
    pairs=[tuple(row['pair']) for row in m['records'][k]];cases[k]=(ids,lens,hit,pairs,x['boxes'])
    counts[k]=Counter(files=1,uncovered_short=sum(int(i not in hit and z<=60) for i,z in enumerate(lens)),uncovered_long=sum(int(i not in hit and z>60) for i,z in enumerate(lens)))
@lru_cache(None)
def measure(k,added):
    ids,lens,hit,pairs,boxes=cases[k];q=pairs[:2]+list(added);assert len(q)==len({p//60 for p,c in q})<=5
    assert all(abs(c-p)<=2 and 2<=p%60<=57 and p+2<len(ids) and all(p+2<l or p-2>=h for l,h in boxes) for p,c in q)
    for p,c in added:
        if (p,c) not in pairs[2:]:assert p==c and 30<=p<len(ids)-30 and all(p+30<l or p-30>=h for l,h in boxes)
    centers=[ids[c] for p,c in q];allids=set(centers)-{-1};windows=[ids[p-2:p+3] for p,c in q]
    row=Counter(sent=len(q),extra=len(added),normal=centers.count(-1),empty=sum(int((w<0).all()) for w in windows),normal5=sum(int((w<0).sum()) for w in windows),repeat=len(q)-len(allids)-centers.count(-1),extension=len(allids&hit))
    return row,allids-hit,allids,{c for p,c in q}

def evaluate(parts):
    totals={name:Counter() for name in MODES};used=set();den=Counter();accepted=0
    for keys,pred,safe in parts:
        assert set(pred)==set(MODES) and not used.intersection(keys);used.update(keys);accepted+=int(safe);B=2*len(keys)//5
        assert pred['SAFE']==pred['DUAL' if safe else 'RAW']
        for mode in MODES:
            assert set(pred[mode])==set(keys);cnt=sum(map(len,pred[mode].values()));assert cnt==(0 if mode=='BASE' else B+B//4 if mode in ('EXTRA','MORE_RAW') else B)
        for k in keys:
            den.update(counts[k]);ids,lens,hit,pairs,boxes=cases[k];ms={name:measure(k,tuple(map(tuple,pred[name][k]))) for name in MODES};raw=ms['RAW'];anchor=ms['BASE'];
            for name,(cost,ev,allids,pts) in ms.items():
                assert anchor[3]<=pts and anchor[2]<=allids
                if name in ('EXTRA','MORE_RAW'):assert raw[3]<=pts
                else:assert cost['extra']<=2
                if name=='SAFE':
                    assert all(any(j<=p<j+61 for p in pts) for c in raw[3]-pts for j in range(max(0,c-60),min(c,len(ids)-61)+1))
                agg=totals[name];agg.update(cost);agg['up']+=int(cost['normal']>raw[0]['normal']);agg['lost_touched_long']+=sum(int(lens[i]>60) for i in (raw[2]-allids)&hit)
                for label,test in [('short',lambda x:x<=60),('long',lambda x:x>60),('single',lambda x:x==1)]:
                    for prefix,items in [('',ev),('gain_',ev-raw[1]),('lost_',raw[1]-ev)]:agg[prefix+label]+=sum(int(test(lens[i])) for i in items)
    for mode,row in totals.items():
        assert row['sent']==sum(row[f] for f in ('short','long','normal','extension','repeat'))
        if mode in ('EXTRA','MORE_RAW','SAFE'):assert not row['lost_long'] and not row['lost_touched_long']
    return dict(arms=totals,den=den,safe_accepted=accepted)
tables={name:evaluate(parts) for name,parts in plans.items() if not name.startswith('S') or name=='SINGLE10-B'};trials=[evaluate(plans['S'+str(i)]) for i in range(100)];assert len(tables)==6 and tables['LONG10']['den']['uncovered_long']==17
assert [tables['OLD20']['arms']['RAW'][k] for k in ('short','single','long','normal','normal5')]==[26,14,0,22,182]
stress={}
for mode in MODES:
    rows=[t['arms'][mode] for t in trials];stats={f:sum(t[f] for t in rows)/100 for f in rows[0]};stats['short_wins']=sum(t['gain_short']>t['lost_short'] for t in rows);stats['short_losses']=sum(t['gain_short']<t['lost_short'] for t in rows);stats['dropped_long']=sum(t['lost_long']+t['lost_touched_long']>0 for t in rows);stats['dropped_single']=sum(t['lost_single']>0 for t in rows);stress[mode]=stats
r=tables['REAL30']['arms'];x=r['DUAL'];y=r['RAW'];ls=tables['LONG10']['arms'];passed=x['short']>y['short'] and not(x['lost_long'] or x['lost_touched_long'] or x['lost_single']) and all(x[k]<=y[k] for k in ('normal','normal5')) and stress['DUAL']['short']>stress['RAW']['short'] and not stress['DUAL']['dropped_long'] and ls['DUAL']['long']>ls['RAW']['long']
h=put('summary.json',dict(tables=tables,stress=stress,accepted=sum(t['safe_accepted'] for t in trials),decision=passed,cost=net['bill'],fallback=sum(f['fallback'] for f in net['files'].values())));print('SUMMARY',h,passed);print(put('receipt.json',dict(report=h,opened=op,time=time.time())))

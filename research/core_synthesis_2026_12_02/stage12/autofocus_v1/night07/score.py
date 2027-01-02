from base import *
MODES=('RAW','NN','PIX','MID','NARROW','WIDE','INK','CONTEXT','FUSE','F_PIX','F_MID')
from collections import Counter,defaultdict
from functools import lru_cache
pin=sys.argv[1];seal=get('seal.json',pin);fr=get('freeze.json',seal['config']);assert fr['time']<=seal['time']<=time.time() and all(file(k)==h for k,h in fr['cpu_code'].items());data=get('pred.json',seal['data']);records=data['records'];assert len(data['plans'])==212
op=put('opened.json',dict(pin=pin,time=time.time()))
r=P('../night04');a=P('../night03');v=P('../vit_parallel4');s=get(r/'seal.json','30b5f51387052ba259a2264766d3860a51f9a7d80b07a50771f0ccbefb3f9f9d');cfg=get(r/'freeze.json',s['config']);links=get(r/'links.json',cfg['links']);m=get(r/'manifest.json',cfg['manifest']);assert m.keys()==records.keys()==links.keys()
idx=get(a/'inputs.json','839474ac5d04da7b6eb44e28bf04d60e5eb1c1da00fa396adca77e740040689b');mp=get(a/'private.json',idx['roster']);truth={t:get(v/'out'/(t+'_opened.json'),h)['truth'] for t,h in [('REAL','a85fa51a8ecf68db08580ee58bcee8fdc5d1b0c9a5c7bd73b47d0033b28ffc11'),('NORMAL4','7f405978467e340d276cf2a2e11fde5a6d29c0ef1a2a40fac4d57479bfb47269')]}
prev=P('../night05');old=get(prev/'ext_seal.json','fab3af9aececde83774bf8c54d3acbf628aa3969b4f64ebe43870e05de80e5ee');earlier=get(prev/'ext_pred.json',old['data'])['plans'];cases={}
for k,items in records.items():
    g,j,pair=links[k];t,u=('REAL',mp[j][1]) if pair is None else ('NORMAL4',j);y=array(v/'private'/t/'labels'/(u+'.npz'),truth[t][u])['y'].astype(int);x=array(r/'in'/(k+'.npz'),m[k]);n=len(y);assert n==len(x['d']) and set(np.unique(y))<={0,1}
    ids=np.where(y>0,((y>0)&np.r_[True,y[:-1]==0]).cumsum()-1,-1);lens=np.bincount(ids[y>0]);hit=set().union(*(set(ids[l:h]) for l,h in x['boxes']))-{-1}
    pairs=[w['pair'] for w in items];assert len(pairs)==len({p//60 for p,c in pairs})==4
    assert all(abs(c-p)<=2 and 2<=p%60<=57 and p+2<n and all(p+2<l or p-2>=h for l,h in x['boxes']) for p,c in pairs)
    if t=='REAL':
        d=array(a/'in'/(j+'.npz'),idx['files'][j])['pts'];assert all(any(l<=c<h for l,h in x['boxes']) for c in d)
    if g=='CLEAN':assert not y.any()
    cases[k]=(g,ids,lens,hit,pairs)
@lru_cache(None)
def measure(k,added):
    g,ids,lens,hit,pairs=cases[k];q=pairs[:2]+[pairs[i] for i in added];assert set(added)<={2,3} and len(set(added))==len(added)
    centers=[ids[c] for p,c in q];all_ids=set(centers)-{-1};outside=all_ids-hit;wins=[ids[p-2:p+3] for p,c in q]
    row=Counter(sent=len(q),extra=len(added),active=int(bool(added)),normal=centers.count(-1),normal5=sum(int((w<0).sum()) for w in wins),empty=sum(int((w<0).all()) for w in wins),extension=len(all_ids&hit),repeat=len(q)-len(all_ids)-centers.count(-1),clean_extra=len(added)*int(g=='CLEAN'))
    return row,outside,all_ids

def run(parts,b):
    agg={mode:Counter() for mode in ('BASE',*MODES)};seen=set()
    for ks,choices in parts:
        assert not seen.intersection(ks) and len(set(ks))==len(ks) and set(choices)==set(MODES);seen.update(ks);budget=min(20,len(ks))*b//5
        groups={}
        for name,chosen in dict(choices,BASE=[]).items():
            assert len(chosen)<=budget and all(k in ks and i in (2,3) for k,i in chosen)
            if name!='BASE':assert len(chosen)==budget
            groups[name]=defaultdict(list)
            for k,i in chosen:groups[name][k].append(i)
        for k in ks:
            lens=cases[k][2];meas={name:measure(k,tuple(sorted(d[k]))) for name,d in groups.items()}
            for name,(row,ev,all_ev) in meas.items():
                assert meas['BASE'][2]<=all_ev;tot=agg[name];tot.update(row)
                for col,fn in [('short',lambda l:l<=60),('single',lambda l:l==1),('long',lambda l:l>60)]:
                    def count(x):return sum(int(fn(lens[i])) for i in x)
                    tot[col]+=count(ev)
                    for ref in ('RAW','FUSE'):
                        prev_ev=meas[ref][1];tot['lost_'+col+'_'+ref]+=count(prev_ev-ev);tot['gain_'+col+'_'+ref]+=count(ev-prev_ev)
                tot['up_RAW']+=int(row['normal']>meas['RAW'][0]['normal'])
                if name=='RAW' and len(ks) in (10,20) and len(ks)*b//5==budget and tag in ('MIX10-C','SINGLE10-B','REAL'):
                    match,=[p for p in earlier if p['EDGE2'].keys()==set(ks)]
                    assert set(map(tuple,match['FOUR'+str(budget)][k]))==set(map(tuple,cases[k][4][:2]+[cases[k][4][i] for i in groups[name][k]]))
    return agg
summary={};stress={}
for b in [1,2]:
    trials=[]
    for tag in ['MIX10-C','SINGLE10-B','CLEAN','PULSE','REAL','MIX36']+['R'+str(i) for i in range(1,101)]:
        key=tag+':'+str(b);res=run(data['plans'][key],b)
        if tag[0]=='R' and tag!='REAL':trials.append(res)
        else:summary[key]=res
    stress[str(b)]={}
    for mode in trials[0]:
        sh=[t[mode]['short'] for t in trials];delta=[t[mode]['short']-t['RAW']['short'] for t in trials]
        stress[str(b)][mode]=dict(avg=sum(sh)/100,low=min(sh),high=max(sh),wins=sum(x>0 for x in delta),ties=delta.count(0),losses=sum(x<0 for x in delta),avg_extra=sum(t[mode]['extra'] for t in trials)/100)
q=summary['REAL:2'];x=q['FUSE'];y=q['RAW'];st=stress['2']
passed=all(x['short']>q[m]['short'] for m in ('RAW','F_PIX','F_MID')) and st['FUSE']['avg']>st['RAW']['avg'] and not(x['lost_long_RAW'] or x['lost_single_RAW']) and all(x[k]<=y[k] for k in ('normal','normal5'))
nn=get('neural.json',seal['features']);real=data['plans']['REAL:2'][0][0];assert len(real)==20
quality={}
for name,keys in [('real',real),('clean',data['plans']['CLEAN:2'][0][0]),('pulse',data['plans']['PULSE:2'][0][0])]:
    items=[v for k in keys for v in nn['files'][k]];row=dict(queries=len(items),fallback=sum(t['fallback'] for t in items))
    for width in ('small','wide'):
        part={}
        for method in ('NN','PIX','MID'):
            vals={f:float(np.mean([v[width]['stats'][method][f] for v in items])) for f in ('bank','target','residual')}
            vals['same_nn']=sum(v[width]['pick'][method]==v[width]['pick']['NN'] for v in items)
            part[method]=vals
        row[width]=part
    quality[name]=row
ok=all(quality['real'][w]['NN']['bank']<quality['real'][w][m]['bank'] for w in ('small','wide') for m in ('PIX','MID'))
h=put('summary.json',dict(tables=summary,stress=stress,quality=quality,decision=dict(selector=passed,bank=ok),cost=nn['bill']));print('SUMMARY',h,passed,ok);print(put('receipt.json',dict(report=h,opened=op,time=time.time())))

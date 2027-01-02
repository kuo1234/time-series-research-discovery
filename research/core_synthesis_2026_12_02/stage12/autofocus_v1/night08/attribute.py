from base import *
from collections import Counter
s=get('trace_seal.json',sys.argv[1]);fr=get('trace_freeze.json',s['config']);assert all(file(k)==v for k,v in fr['code'].items()) and fr['time']<=s['time']<=time.time();res=get('trace_rows.json',s['data']);op=put('trace_open.json',dict(pin=sys.argv[1],time=time.time()));ss=get('sealed.json',fr['parent']);plans=get('plans.json',ss['data']);cfg=get('freeze.json',get('decision_freeze.json',ss['freeze'])['config']);m=get('manifest.json',cfg['manifest']);links=get('mapping.json',m['mapping']);v=P('../vit_parallel4');truth=get(v/'out/REAL_opened.json','a85fa51a8ecf68db08580ee58bcee8fdc5d1b0c9a5c7bd73b47d0033b28ffc11')['truth'];labels={}
for k,(panel,u) in links.items():
    if panel=='CLEAN':continue
    y=array(v/'private/REAL/labels'/(u+'.npz'),truth[u])['y'];x=array(P('in')/(k+'.npz'),m['files'][k]);ids=np.where(y>0,((y>0)&np.r_[True,y[:-1]==0]).cumsum()-1,-1);lens=np.bincount(ids[y>0]);skip=set().union(*(set(ids[l:h]) for l,h in x['boxes']))|{-1};labels[k]=(ids,lens,skip)
rows={}
for group,batches in plans.items():
    if group=='CLEAN':continue
    total=Counter()
    for keys,policies,_ in batches:
        for k in keys:
            ids,lens,skip=labels[k]
            def hit(q):return {ids[c] for p,c in q}-skip
            base=hit([t['pair'] for t in m['records'][k][:2]]);raw=hit(policies['RAW'][k])|base;more=hit(policies['MORE_RAW'][k])|base;extra=hit(policies['EXTRA'][k])|base
            pool={mode:hit(a[k][0]+a[k][1])|base for mode,a in res[group].items()};d=pool['deep'];branch,fill=res[group]['deep'][k];b=hit(branch);f=hit(fill);total['reserved']+=len(branch);assert f<=raw and d==hit(policies['L_RAW'][k])|base
            for name,events in [('added_branch',b-raw),('added_filler',f-raw),('displaced',raw-d),('extra_gain',extra-more),('extra_loss',more-extra),*pool.items()]:
                for col,fn in [('long',lambda v:v>60),('short',lambda v:v<=60),('single',lambda v:v==1)]:total[name+'_'+col]+=sum(int(fn(lens[i])) for i in events)
    rows[group]=total
trials=[rows.pop('S'+str(i)) for i in range(100)];avg={k:sum(t[k] for t in trials)/100 for k in trials[0]};out=dict(rows=rows,stress=avg)
print(rows['REAL30']);print(avg);print(put('attribution.json',out))

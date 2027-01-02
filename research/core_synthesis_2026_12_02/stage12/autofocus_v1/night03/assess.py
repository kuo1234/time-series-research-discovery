from base import *
from collections import Counter,defaultdict
from itertools import combinations
from test_cert import bound
from exact import verify
from method import check
import finite,oracle
pin='e839462bb5f08ca82730858a8efc6ea67d75ed74cc8dead86a5c6577d839af75';s=get('pred_seal.json',pin);cfg=get('freeze.json',s['config']);assert all(file(p)==h for p,h in cfg['code'].items());inp=get('inputs.json',cfg['inputs']);mp=get('private.json',inp['roster']);panels=get('groups.json',cfg['groups'])['panels'];pred={k:get(P('pred')/(k+'.json'),h) for k,h in s['files'].items()};offers=get('offers.json',cfg['offers']);bill=get('features.json',s['features'])['bill'];assert pred.keys()==mp.keys()==offers.keys()==inp['files'].keys()==set(sum(panels.values(),[])) and len(mp)==20 and all(len(v['arms'])==24 for v in pred.values());assert s['time']<=time.time()
opened=put('opened.json',dict(pred=pin,at=time.time(),code={p:file(p) for p in ('assess.py','exact.py','oracle.py','finite.py','test_cert.py')}))
truth=get('../vit_parallel4/out/REAL_opened.json','a85fa51a8ecf68db08580ee58bcee8fdc5d1b0c9a5c7bd73b47d0033b28ffc11')['truth'];meta={r['key']:r['source'] for r in csv.DictReader(io.StringIO(read('../vec870/private/list.csv','438ecd9882273a2f7ea1946d029cd2f546dbe59bd05b26958f588384e8084cbe').decode('utf-8-sig')))}
report={};records={};result={}
for panel,keys in panels.items():
    totals=defaultdict(Counter);base=Counter();src=defaultdict(Counter);supp=[];obs=[];contrast=defaultdict(Counter)
    for k in keys:
        x=array(P('in')/(k+'.npz'),inp['files'][k]);u,v=mp[k][-2:];lbl=mp[k][1];y=array(P('../vit_parallel4/private/REAL/labels')/(lbl+'.npz'),truth[lbl])['y'];n=len(y);assert n==len(x['d']) and np.isin(y,[0,1]).all()
        old=x['pts'].tolist();p0=x['p0'].tolist();a,b=np.flatnonzero(np.diff(np.r_[0,y.astype(int),0])).reshape(-1,2).T;events=list(zip(a.tolist(),b.tolist()));ids=np.where(y>0,((y>0)&np.r_[True,y[:-1]==0]).cumsum()-1,-1);hits=lambda q:set(ids[sorted(q)])-{-1};orig=hits(old);count=Counter(ids[old].tolist());types={'s':set(np.flatnonzero(b-a<=60)),'l':set(np.flatnonzero(b-a>60)),'i':set(np.flatnonzero(b-a==1)),'small':set(np.flatnonzero((b-a>=2)&(b-a<=5))),'mid':set(np.flatnonzero((b-a>=6)&(b-a<=60)))}
        assert types['i'] if panel=='SINGLE10-B' else types['s'] and types['l']
        arms=pred[k]['arms'];rows={};sets={};witness={};base.update(pred[k]['diag']);base.update(dict(files=1,n=n,K=len(old),p0=len(p0),short=len(types['s']),long=len(types['l']),single=len(types['i']),windows=n-60))
        def mask(q):
            z=np.zeros(n,int);z[sorted(q)]=1;cs=np.r_[0,z.cumsum()];return cs[61:]>cs[:-61]
        initial=mask(old)
        for name,(drop,take) in arms.items():
            anchor=set(old)-set(drop);final=anchor|set(take);assert not(initial&~mask(anchor)).any() and check(n,old,anchor);row=verify(y,old,p0,drop,take,False);now=hits(final);sets[name]=now
            for t in ('i','s','l'):
                g=types[t];assert (row['gain_'+t],row['lost_'+t],row['hit_'+t])==(len((now-orig)&g),len((orig-now)&g),len(now&g))
            for t in ('small','mid'):
                row['lost_'+t]=len((orig-now)&types[t]);row['gain_'+t]=len((now-orig)&types[t])
            row.update(moves=len(drop),active=int(bool(drop)),unique_short=sum(ids[j] in types['s'] and count[ids[j]]==1 for j in drop),removed_normal=sum(int(y[j]==0) for j in drop),added_normal=sum(int(y[j]==0) for j in take),D1=bound(n,old,final,1),D61=bound(n,old,final,61))
            assert row['D61']==row['lost_l']==0 and row['D1']>=row['lost_s']
            sol=oracle.bounds(n,old,p0,take,events);assert sol['min_loss']<=row['lost_s'] and check(n,old,set(old)-set(sol['drop'])) and verify(y,old,p0,sol['drop'],take,False)['lost_s']==sol['min_loss']
            if name=='D':base['safe_short_capacity']+=sol['capacity']
            row['min_loss']=sol['min_loss'];witness[name]=sol;rows[name]=row;totals[name].update(row);src[name][meta[v]]+=row['gain_s']-row['lost_s']
        assert all(arms[name]==arms['CONSENSUS'] for name in ['MATCH_NET']);assert all(rows['CONSENSUS']['moves']==rows[name]['moves'] for name in ['MATCH_PIX','MATCH_FIRST'])
        for name in ('PIX','MATCH_PIX','MATCH_FIRST','CACHE','HYBRID','STROKE','GAIN','D'):
            for j in 'sil':
                contrast[name]['plus_'+j]+=len((sets['CONSENSUS']-sets[name])&types[j]);contrast[name]['minus_'+j]+=len((sets[name]-sets['CONSENSUS'])&types[j])
            contrast[name]['different_files']+=int(arms['CONSENSUS']!=arms[name]);contrast[name]['different_slots']+=len(set(arms[name][0])^set(arms['CONSENSUS'][0]))
        d,t=arms['GAIN'];assert (d,t)==(offers[k]['drop'],offers[k]['take']);subsets=[]
        for subset in combinations(range(len(d)),rows['CONSENSUS']['moves']):subsets.append(verify(y,old,p0,[d[j] for j in subset],[t[j] for j in subset],False))
        supp.append(subsets);obs.append(rows['CONSENSUS']);records[k]=dict(rows=rows,witness=witness)
    for name,row in totals.items():
        row['loo_min']=sum(src[name].values())-max(src[name].values());assert row['K']==base['K']==sum(row[j] for j in ['hit_s','hit_l','normal','dup'])
    base['sources']=len(src['D']);target=totals['CONSENSUS'];comp=totals['MATCH_PIX']
    safe=not (target['lost_s'] or target['lost_l'] or target['normal_up']) and target['gain_s']>0 and (panel!='SINGLE10-B' or target['gain_i']>0)
    better=target['hit_s']>comp['hit_s'] and target['hit_l']>=comp['hit_l'] and target['hit_i']>=comp['hit_i'] and target['normal']<=comp['normal']
    report[panel]=dict(base=base,arms=totals,paired=contrast,support=finite.compare(supp,obs),safety=bool(safe),matched=bool(better));result[panel]=safe and better
summary=put('report.json',dict(panels=report,decision='ELIGIBLE_FOR_REVIEW' if all(result.values()) else 'STOP',bill=bill,counts=s['cost']));print('REPORT',summary);print('DONE',put('result.json',dict(opened=opened,records=put('records.json',records),report=summary,time=time.time())))

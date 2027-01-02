from base import *
from exact import verify
from collections import Counter,defaultdict
from method import check
pin='86d52d97019229bffa982e884a9628bd03dad2fcaa17e433ed347de203d07481';s=get('cloud_seal.json',pin);fr=get('cloud_freeze.json',s['freeze']);assert all(file(p)==h for p,h in fr['code'].items());links=get('cloud_links.json',s['mapping']);pred={k:get(P('cloud')/(k+'.json'),h) for k,h in s['files'].items()};assert links.keys()==pred.keys() and len(links)==50 and s['time']<=time.time()
opened=put('cloud_opened.json',dict(pin=pin,at=time.time(),script=file(__file__)));truth=get('../vit_parallel4/out/REAL_opened.json','a85fa51a8ecf68db08580ee58bcee8fdc5d1b0c9a5c7bd73b47d0033b28ffc11')['truth'];meta={r['key']:r['source'] for r in csv.DictReader(io.StringIO(read('../vec870/private/list.csv','438ecd9882273a2f7ea1946d029cd2f546dbe59bd05b26958f588384e8084cbe').decode('utf-8-sig')))}
panels={};sources={};ids={};rosters={};reps={};seen=set()
for folder,h,g in zip(['mix10','night01','night03'],fr['pins'],[None,'3c6d602a690d86ea63c8bb95b894847fe9f808748fc7881983189e9e5d240fb8','7318671547280cedae6035b02aea2ec1008438ac95104c8d0f5e379ebc35c118']):
    root=P('..')/folder;idx=get(root/'inputs.json',h);mp=get(root/'private.json',idx['roster']);groups=get(root/'groups.json',g)['panels'] if g else {'MIX10':list(mp)}
    for name,keys in groups.items():
        assert len(keys)==10;rows={};src=defaultdict(Counter);totals=defaultdict(Counter);rnd=np.zeros(200,dtype=int);diff=Counter()
        for key,(par,k) in links.items():
            if par!=folder or k not in keys:continue
            z=pred[key];u,v=mp[k][1],mp[k][3];assert v not in seen;seen.add(v);source=meta[v];y=array(P('../vit_parallel4/private/REAL/labels')/(u+'.npz'),truth[u])['y'];x=array(root/'in'/(k+'.npz'),idx['files'][k]);old=x['pts'].tolist();p0=x['p0'].tolist();n=len(y);a,b=np.flatnonzero(np.diff(np.r_[0,y.astype(int),0])).reshape(-1,2).T;ev=np.where(y>0,((y>0)&np.r_[True,y[:-1]==0]).cumsum()-1,-1);S=set(np.flatnonzero(b-a<=60));L=set(np.flatnonzero(b-a>60));sets={};rows[key]={}
            def hits(pts):return set(ev[sorted(pts)])-{-1}
            def mask(pts):
                buf=np.zeros(n-60,bool)
                for p in pts:buf[max(0,p-60):p+1]=True
                return buf
            for arm in ('D','GAIN','RUN','RAW'):
                d,t=z[arm];r=verify(y,old,p0,d,t,False);keep=set(old)-set(d);pts=keep|set(t);assert check(n,set(old),keep) and not (mask(old)&~mask(pts)).any() and r['lost_l']==0
                H=hits(pts);sets[arm]=H;assert len(H&S)==r['hit_s'] and len(H&L)==r['hit_l'];r.update(moves=len(d),active=int(bool(d)));totals[arm].update(r);rows[key][arm]=r
            assert z['RAW'][0]==z['RUN'][0];d=z['RUN'][0];keep=set(old)-set(d);assert len(z['random'])==200
            for j,t in enumerate(z['random']):rnd[j]+=len(hits(keep|set(t))&S)-len(sets['D']&S)
            for control in ('D','RAW'):
                src[control][source]+=len(sets['RUN']&S)-len(sets[control]&S)
            diff.update(only_run=len((sets['RUN']-sets['RAW'])&S),only_raw=len((sets['RAW']-sets['RUN'])&S))
        assert len(rows)==10;reps[name]=rows;run=totals['RUN'];net=run['gain_s']-run['lost_s'];mins={k:sum(v.values())-max(v.values()) for k,v in src.items()}
        decision=not(run['lost_s'] or run['lost_l'] or run['normal_up']) and net>0 and net>float(rnd.mean()) and run['hit_s']>totals['RAW']['hit_s'] and min(mins.values())>0
        panels[name]=dict(arms=totals,loo_min=mins,paired=diff,sources=len(src['D']),random_net=float(rnd.mean()),ge=int(sum(rnd>=net)),passed=decision)
assert len(seen)==50;summary=put('cloud_report.json',panels);print('REPORT',summary);print('DONE',put('cloud_receipt.json',dict(summary=summary,opened=opened,records=put('cloud_records.json',reps),time=time.time())))

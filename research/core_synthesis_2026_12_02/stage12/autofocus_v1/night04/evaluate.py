from base import *
import accounting,matched,itertools
from collections import Counter,defaultdict
pin=sys.argv[1];s=get('seal.json',pin);cfg=get('freeze.json',s['config']);assert all(file(f)==h for f,h in cfg['code'].items());m=get('manifest.json',cfg['manifest']);links=get('links.json',cfg['links']);net=get('neural.json',s['net']);pred={k:get(P('pred')/(k+'.json'),h) for k,h in s['files'].items()};assert pred.keys()==m.keys()==links.keys()==net['files'].keys() and all(len(v)==72 for v in pred.values()) and len(m)==52 and s['at']<=time.time()
opened=put('opened.json',dict(seal=pin,at=time.time(),code={f:file(f) for f in ('evaluate.py','accounting.py','matched.py')}))
root=P('../vit_parallel4');r=P('../night03');idx=get(r/'inputs.json','839474ac5d04da7b6eb44e28bf04d60e5eb1c1da00fa396adca77e740040689b');roster=get(r/'private.json',idx['roster']);truth={stage:get(root/'out'/(stage+'_opened.json'),h)['truth'] for stage,h in [('REAL','a85fa51a8ecf68db08580ee58bcee8fdc5d1b0c9a5c7bd73b47d0033b28ffc11'),('NORMAL4','7f405978467e340d276cf2a2e11fde5a6d29c0ef1a2a40fac4d57479bfb47269')]}
prev=get(r/'side_seal.json','4b38e6138efdcddb00047b0d825f9e30ea82c330699c443ff4c31f1d4f103f44');back={v:k for k,v in get(r/'side_links.json','a8a7d9f316ac70e9b9d514578dc38c8ab97988883bc561ce7cffdb8f1585ee0a').items()}
summary={};rows={};pairing=defaultdict(dict);synth={};main=cfg['control'];real=['MIX10-C','SINGLE10-B']
for panel in real+['CLEAN','PULSE']:
    agg=defaultdict(Counter);comp=defaultdict(Counter);paired=defaultdict(list);base=Counter();nfiles=0
    for k,(p,j,pair) in links.items():
        if p!=panel:continue
        nfiles+=1;x=array(P('in')/(k+'.npz'),m[k]);boxes=x['boxes'];code=roster[j][1] if p in real else j;stage='REAL' if p in real else 'NORMAL4';y=array(root/'private'/stage/'labels'/(code+'.npz'),truth[stage][code])['y'];n=len(y);assert n==len(x['d'])
        if p in real:
            key=back[j];prior=get(r/'side_pred'/(key+'.json'),prev['files'][key]);assert pred[k][main]==[v[:2] for v in prior['EDGE/EDGE']]
        else:
            assert n==4800 and (int(y.sum())==0 if p=='CLEAN' else int(y.sum())==1 and y[2400]==1);pairing[tuple(pair)][p]=k
        a,b=np.flatnonzero(np.diff(np.r_[0,y.astype(int),0])).reshape(-1,2).T;ids=np.where(y>0,((y>0)&np.r_[True,y[:-1]==0]).cumsum()-1,-1);mask=np.zeros(n,bool)
        for lo,hi in boxes:mask[lo:hi]=True
        covered=set(ids[mask])-{-1};types={name:set(np.flatnonzero(test))-covered for name,test in [('short',b-a<=60),('single',b-a==1),('long',b-a>=61)]};base.update(files=1,n=n,events=len(a),covered=len(covered),**{name:len(v) for name,v in types.items()});rows[k]={};sets={}
        for name,(w,t) in pred[k].items():
            selector,rule,cap=name.split('/');assert len(w)<=int(cap);parent=pred[k][selector+'/ALL/'+cap];assert rule=='CENTER' or set(zip(w,t))<=set(zip(*parent))
            if rule=='CENTER':assert w==parent[0] and w==t
            row=accounting.score(y,boxes,w,t);H=set(ids[t])-{-1}-covered;sets[name]=H
            assert all(len(H&T)==row[target] for target,T in types.items());assert row['normal']==sum(int(y[u]==0) for u in t)
            assert row['normal5']==sum(int(y[u]==0) for v in w for u in range(v-2,v+3))
            if p in real and rule in ('BOTH','SUPPORT','STROKE') and cap=='2':
                choices=[accounting.score(y,boxes,*[[z[i] for i in c] for z in parent]) for c in itertools.combinations(range(len(parent[0])),len(w))];paired[name].append((choices,row))
            rows[k][name]=row;agg[name].update(row)
        for name,H in sets.items():
            for other in [main,'HALF/ALL/2']:
                z=comp[name+' vs '+other];g=sets[other]
                for target,T in types.items():z['plus_'+target]+=len((H-g)&T);z['minus_'+target]+=len((g-H)&T)
                z['normal_up']+=int(rows[k][name]['normal']>rows[k][other]['normal'])
    assert nfiles==(10 if panel in real else 16) and len(agg)==72
    summary[panel]=dict(base=base,arms=agg,contrasts=comp,matched={key:{f:t for f,t in matched.summarize(v).items() if f!='distribution'} for key,v in paired.items()})
assert len(pairing)==16
for method in summary['CLEAN']['arms']:
    pair=Counter()
    for u in pairing.values():
        c=rows[u['CLEAN']][method];z=rows[u['PULSE']][method];pair['only_clean']+=int(c['active'] and not z['active']);pair['only_pulse']+=int(z['active'] and not c['active']);pair['both']+=int(z['active'] and c['active']);pair['neither']+=int(not z['active'] and not c['active'])
    synth[method]=pair
verdict={'proposal':True,'veto':summary['CLEAN']['arms'][cfg['veto']]['active']<=2}
for name in real:
    z=summary[name];arms=z['arms'];raw=arms[main];v=arms[cfg['veto']];p=arms[cfg['proposal']];loss=z['contrasts'][cfg['proposal']+' vs '+main]
    verdict['proposal'] &= p['short']>raw['short'] and not loss['minus_long'] and p['normal']<=raw['normal'] and p['short']>arms['HALF/ALL/2']['short'] and (name!='SINGLE10-B' or p['single']>raw['single'])
    verdict['veto'] &= v['short']==raw['short'] and v['long']==raw['long'] and v['normal']<raw['normal']
report=put('report.json',dict(panels=summary,paired=synth,decision=verdict,cost=net['bill']));print('REPORT',report);print('DONE',put('receipt.json',dict(report=report,rows=put('rows.json',rows),opened=opened,at=time.time())))

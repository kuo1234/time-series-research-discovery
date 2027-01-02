"""Post-open accounting of sealed prefixes; never rerank or filter a file."""
from base import *
from exact import verify
from collections import Counter,defaultdict
s=get('side_seal.json','4b38e6138efdcddb00047b0d825f9e30ea82c330699c443ff4c31f1d4f103f44');cfg=get('side_freeze.json',s['pin']);primary=get('freeze.json',cfg['previous']);mp=get('side_links.json',cfg['links']);idx=get('inputs.json',primary['inputs']);roster=get('private.json',idx['roster']);panels=get('groups.json',primary['groups'])['panels'];report=get('side_report.json','fd394721f53fe0dbc0a1b95383753c08e3ab75cd0eff588bf5a80b3dc0160dc3')['panels'];truth=get('../vit_parallel4/out/REAL_opened.json','a85fa51a8ecf68db08580ee58bcee8fdc5d1b0c9a5c7bd73b47d0033b28ffc11')['truth'];data={}
for name,keys in panels.items():
    totals={str(j):defaultdict(Counter) for j in range(1,5)};pair=defaultdict(Counter)
    for k,v in mp.items():
        if v not in keys:continue
        x=array(P('in')/(v+'.npz'),idx['files'][v]);lbl=roster[v][1];y=array(P('../vit_parallel4/private/REAL/labels')/(lbl+'.npz'),truth[lbl])['y'];old=x['pts'].tolist();p0=x['p0'].tolist();z=get(P('side_pred')/(k+'.json'),s['files'][k]);a,b=np.flatnonzero(np.diff(np.r_[0,y.astype(int),0])).reshape(-1,2).T;ids=np.where(y>0,((y>0)&np.r_[True,y[:-1]==0]).cumsum()-1,-1);orig=set(ids[old])-{-1};types={'i':set(np.where(b-a==1)[0]),'s':set(np.where(b-a<=60)[0]),'l':set(np.where(b-a>60)[0])};by={}
        for mode,(windows,pts) in z.items():
            for j in range(1,5):
                r=verify(y,old,p0,[],pts[:j],True);assert r['lost_s']==r['lost_l']==0
                totals[str(j)][mode].update(windows=len(windows[:j]),short=r['gain_s'],single=r['gain_i'],long=r['gain_l'],normal=sum(int(y[p]==0) for p in pts[:j]),empty=sum(not y[p-2:p+3].any() for p in windows[:j]),normal5=sum(int((y[p-2:p+3]==0).sum()) for p in windows[:j]))
            by[mode]=set(ids[pts])-orig-{-1}
        for mode,H in by.items():
            ref=by['EDGE/EDGE'];c=pair[mode];c['same_windows']+=len(set(z[mode][0])&set(z['EDGE/EDGE'][0]));c['same_centers']+=len(set(z[mode][1])&set(z['EDGE/EDGE'][1]))
            for g,t in types.items():c['plus_'+g]+=len((H-ref)&t);c['minus_'+g]+=len((ref-H)&t)
    for mode,t in totals['4'].items():
        r=report[name]['arms'][mode];assert [r[k] for k in ('gain_s','gain_i','gain_l','cost','empty','normal5')]==[t[k] for k in ('short','single','long','normal','empty','normal5')]
    data[name]=dict(prefix=totals,vs_edge=pair)
print('POST',put('prefix.json',data))

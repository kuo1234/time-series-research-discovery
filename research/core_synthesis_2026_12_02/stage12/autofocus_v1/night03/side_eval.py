from base import *
from collections import Counter,defaultdict
from exact import verify

def capacity(windows):
    owner={}
    def add(i,seen):
        for j in sorted(windows[i]-seen):
            seen.add(j)
            if j not in owner or add(owner[j],seen):owner[j]=i;return True
        return False
    return sum(add(i,set()) for i in range(len(windows)))

pin=sys.argv[1];s=get('side_seal.json',pin);cfg=get('side_freeze.json',s['pin']);assert all(file(p)==h for p,h in cfg['code'].items());primary=get('freeze.json',cfg['previous']);f=get('side_features.json',s['features']);mp=get('side_links.json',cfg['links']);pool=get('side_pool.json',cfg['pool']);pred={k:get(P('side_pred')/(k+'.json'),v) for k,v in s['files'].items()};idx=get('inputs.json',primary['inputs']);roster=get('private.json',idx['roster']);pp=get('groups.json',primary['groups'])['panels'];assert set(mp.values())==roster.keys() and mp.keys()==pred.keys()==pool.keys() and len(mp)==20 and all(len(x)==35 for x in pred.values()) and s['time']<=time.time()
opened=put('side_open.json',dict(pin=pin,time=time.time(),script=file(__file__)));truth=get('../vit_parallel4/out/REAL_opened.json','a85fa51a8ecf68db08580ee58bcee8fdc5d1b0c9a5c7bd73b47d0033b28ffc11')['truth'];meta={r['key']:r['source'] for r in csv.DictReader(io.StringIO(read('../vec870/private/list.csv','438ecd9882273a2f7ea1946d029cd2f546dbe59bd05b26958f588384e8084cbe').decode('utf-8-sig')))}
panels={};priv={}
for panel,keys in pp.items():
    tots=defaultdict(Counter);pairs=defaultdict(Counter);src=defaultdict(Counter);base=Counter()
    for k,v in mp.items():
        if v not in keys:continue
        x=array(P('in')/(v+'.npz'),idx['files'][v]);lbl=roster[v][1];y=array(P('../vit_parallel4/private/REAL/labels')/(lbl+'.npz'),truth[lbl])['y'];old=x['pts'].tolist();p0=x['p0'].tolist();n=len(y);a,b=np.flatnonzero(np.diff(np.r_[0,y.astype(int),0])).reshape(-1,2).T;ids=np.where(y>0,((y>0)&np.r_[True,y[:-1]==0]).cumsum()-1,-1);orig=set(ids[old])-{-1};S=set(np.flatnonzero(b-a<=60));L=set(np.flatnonzero(b-a>60));I=set(np.flatnonzero(b-a==1));cover=np.zeros(n,bool)
        for l,r in x['boxes']:cover[l:r]=True
        outside=set(ids[cover])-{-1};base.update(files=1,K=len(old),hit_s=len(orig&S),hit_l=len(orig&L),hit_i=len(orig&I),normal=sum(int(y[i]==0) for i in old),pool=len(set(pool[k]['raw']+pool[k]['agree'])))
        rows={};sets={}
        for mode,(windows,pts) in pred[k].items():
            if mode.startswith('AGREE/'):assert windows==pool[k]['agree'][:4]
            assert set(windows)<=set(pool[k]['raw']+pool[k]['agree']) and len(windows)==len(pts)==len({p//60 for p in windows})==min(4,len(pool[k]['raw']))
            assert all(2<=w<n-2 and (w-2)//60==(w+2)//60 and not cover[w-2:w+3].any() and abs(p-w)<=2 for w,p in zip(windows,pts))
            row=verify(y,old,p0,[],pts,True);assert not row['lost_s'] and not row['lost_l'];H=set(ids[pts])-{-1}-orig;sets[mode]=H;assert row['gain_s']==len(H&S)
            W=[set(ids[p-2:p+3])-{-1}-orig for p in windows];seen=set().union(*W);row.update(extra=len(windows),cost=sum(int(y[p]==0) for p in pts),normal5=sum(int((y[p-2:p+3]==0).sum()) for p in windows),empty=sum(not y[p-2:p+3].any() for p in windows),files_s=int(bool(H&S)),outside_s=len((H-outside)&S),touch_s=len(seen&S),touch_i=len(seen&I),cap_s=capacity([h&S for h in W]),cap_i=capacity([h&I for h in W]))
            assert row['gain_i']<=row['cap_i']<=row['cap_s'] and row['gain_s']<=row['cap_s']<=len(windows)
            rows[mode]=row;tots[mode].update(row);src[mode][meta[roster[v][3]]]+=row['gain_s']
        priv[k]=rows
        for mode,H in sets.items():
            for comparator in ['AGREE/EDGE','PIX/EDGE']:
                other=sets[comparator];z=pairs[mode+' vs '+comparator]
                for g,typ in [('s',S),('i',I),('l',L)]:z['only_left_'+g]+=len((H-other)&typ);z['only_right_'+g]+=len((other-H)&typ)
                z['cost_up']+=int(rows[mode]['cost']>rows[comparator]['cost']);z['point5_up']+=int(rows[mode]['normal5']>rows[comparator]['normal5'])
    assert base['files']==10
    for name,r in tots.items():r['gain_s_loo_min']=r['gain_s']-max(src[name].values())
    target=tots['NET/EDGE'];gates={}
    for comp in ['AGREE/EDGE','PIX/EDGE']:
        ctrl=tots[comp];paired=pairs['NET/EDGE vs '+comp];gates[comp]=bool(target['gain_s']>ctrl['gain_s'] and not paired['only_right_l'] and target['cost']<=ctrl['cost'] and target['normal5']<=ctrl['normal5'] and (panel!='SINGLE10-B' or target['gain_i']>ctrl['gain_i']))
    panels[panel]=dict(base=base,arms=tots,paired=pairs,gate=gates,random_mean={k:sum(tots['R'+str(j)+'/EDGE'][k] for j in range(20))/20 for k in target})
summary=put('side_report.json',dict(panels=panels,bill=f['bill']));print('REPORT',summary);print('DONE',put('side_receipt.json',dict(opened=opened,priv=put('side_records.json',priv),summary=summary,end=time.time())))

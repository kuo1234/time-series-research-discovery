from base import *
from exact import verify
from test_cert import bound
from score_synth import evaluate
from collections import Counter,defaultdict
pin=sys.argv[1];s=get('pred_seal.json',pin);conf=get('freeze.json',s['pin']);assert all(file(p)==h for p,h in conf['code'].items());f=get('features.json',s['features']);assert f['pin']==s['pin']
mp=get('mapping.json',conf['mapping']);blind=get('blind.json',conf['blind']);root=P('../night01');idx=get(root/'inputs.json',conf['inputs']);roster=get(root/'private.json',idx['roster']);pp=get(root/'groups.json','3c6d602a690d86ea63c8bb95b894847fe9f808748fc7881983189e9e5d240fb8')['panels'];assert set(mp.values())==roster.keys() and len(mp)==20 and s['files'].keys()==mp.keys()
out={k:get(P('pred')/(k+'.json'),h) for k,h in s['files'].items()};assert all(len(a)==49 for a in out.values());synthetic=get('syn_pred.json',s['synthetic']);assert len(synthetic)==20
opened=put('opened.json',dict(seal=pin,script=file(__file__),time=time.time()));assert time.time()>=s['time']
truth=get('../vit_parallel4/out/REAL_opened.json','a85fa51a8ecf68db08580ee58bcee8fdc5d1b0c9a5c7bd73b47d0033b28ffc11')['truth'];meta=get('key.json','8049aacf8c0eaae7323040c52ee6374f671b0a7d92e72a0bcd6da45f67146427');syn=evaluate(meta,synthetic)
prev=get(root/'seal.json','f417b51fc10ff6e417ccc57f212a2c20c69424abb42e6e154291b1ac3f0df72e')['files'];agg={};raw={};comp={};moved=0
for panel,keys in pp.items():
    totals=defaultdict(Counter);comparisons=defaultdict(Counter);raw[panel]={}
    for k,v in mp.items():
        if v not in keys:continue
        data=array(root/'in'/(v+'.npz'),idx['files'][v]);u=roster[v][1];y=array(P('../vit_parallel4/private/REAL/labels')/(u+'.npz'),truth[u])['y'];n=len(y);old=data['pts'].tolist();p0=data['p0'].tolist();assert len(y)==blind[k]['n']
        before=get(root/'output'/(v+'.json'),prev[v])['arms'];arms=out[k];raw[panel][k]={};sets={}
        for name in ('GAIN','ADD_AGREE'):assert arms[name+'_CENTER']==before[name]
        starts,ends=np.flatnonzero(np.diff(np.r_[0,y.astype(int),0])).reshape(-1,2).T;ids=np.where(y>0,((y>0)&np.r_[True,y[:-1]==0]).cumsum()-1,-1);original=set(ids[old])-{-1};types={'s':set(np.where(ends-starts<=60)[0]),'l':set(np.where(ends-starts>=61)[0]),'i':set(np.where(ends-starts==1)[0])}
        def cover(pts):
            z=np.zeros(n,dtype=int);z[list(pts)]=1;v=np.r_[0,z.cumsum()];return v[61:]>v[:-61]
        oldmask=cover(old)
        for name,(drop,take) in dict(arms,D=[[],[]]).items():
            add=name.startswith('ADD_');row=verify(y,old,p0,drop,take,add);final=(set(old)-set(drop))|set(take);now=set(ids[sorted(final)])-{-1};sets[name]=now
            if name.startswith('KEEP_'):
                assert set(zip(drop,take))<=set(zip(*before['GAIN']))
            elif name!='D':
                d,c,windows=blind[k]['options']['ADD_AGREE' if add else 'GAIN'];assert drop==d and all(p in w for p,w in zip(take,windows,strict=True))
            assert not (oldmask&~cover(final)).any() and not row['lost_l'];row.update(moves=len(take),active=int(bool(take)))
            for j in (1,5,15,31,61):
                worst=bound(n,old,final,j);row['D'+str(j)]=worst
                assert worst>=sum(ends[i]-starts[i]>=j for i in original-now)
            assert not row['D61'] and row['D1']>=row['lost_s']
            for t,g in types.items():assert (row['hit_'+t],row['lost_'+t],row['gain_'+t])==(len(now&g),len((original-now)&g),len((now-original)&g))
            assert row['K']==len(old)+add*len(take)==row['normal']+row['dup']+len(now)
            totals[name].update(row);raw[panel][k][name]=row
        for prefix in ('GAIN_','ADD_AGREE_'):
            for l,r in [('QQKK','QK'),('QQKK','V'),('QQKK','EDGE'),('VV','V'),('L12','QK'),('MULTI','EDGE'),('CTX8','NULL8'),('CTX8','EDGE'),('L8','EDGE')]:
                a,b=sets[prefix+l],sets[prefix+r];z=comparisons[prefix+l+'-vs-'+r]
                for t,g in types.items():z['plus_'+t]+=len((a-b)&g);z['minus_'+t]+=len((b-a)&g)
        moved+=1
    assert len(raw[panel])==10 and len(totals)==50;agg[panel]=totals;comp[panel]=comparisons
assert moved==20
summary=put('report.json',dict(real=agg,paired=comp,synth=syn,cost=f['bill']));print('REPORT',summary);print('RECEIPT',put('result.json',dict(summary=summary,rows=put('records.json',raw),opened=opened,time=time.time())))

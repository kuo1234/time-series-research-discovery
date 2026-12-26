from base import *
original='30b5f51387052ba259a2264766d3860a51f9a7d80b07a50771f0ccbefb3f9f9d'
seal=get('seal.json',original);cfg=get('freeze.json',seal['config']);m=get('manifest.json',cfg['manifest']);pin=put('follow_freeze.json',dict(code=file(__file__),plan=file('FOLLOW.md'),original=original,start=time.time()));folder=P('follow');folder.mkdir();records={}
for k,h in m.items():
    first=get(P('pred')/(k+'.json'),seal['files'][k]);x=array(P('in')/(k+'.npz'),h);starts=x['starts'];dual=x['dual']
    def ink(t):
        i=int(np.searchsorted(starts+60,t,side='right'));return dual[i,t-starts[i]]
    out={};seeds,pts=first['EDGE/ALL/2'];assert len(seeds)==2
    for name in ('EDGE','RAW','AGREE','MEM','HALF','L4','DENSE','SHIFT'):
        w,t=first[name+'/ALL/2'];assert len(w)==len(t)==2
        out[name+'/FIVE']=[w,[min(range(s-2,s+3),key=lambda p:(-ink(p),abs(s-p),p)) for s in w]]
        if name in ('EDGE','DENSE'):continue
        flags=dict(CELL=[any(a//60==b//60 for b in w) for a in seeds],OVERLAP=[any(abs(a-b)<=4 for b in w) for a in seeds],NEAR=[any(abs(a-b)<=2 for b in t) for a in pts])
        for key,mask in flags.items():out[name+'/'+key]=[[p for p,keep in zip(row,mask) if keep] for row in [seeds,pts]]
    assert len(out)==26;records[k]=put(folder/(k+'.json'),out)
assert len(records)==52;print('SEALED',put('follow_seal.json',dict(freeze=pin,files=records,time=time.time())))

from base import *
from routes import build
s=get('sealed.json',sys.argv[1]);fr=get('decision_freeze.json',s['freeze']);assert all(file(p)==h for p,h in fr['code'].items());cfg=get('freeze.json',fr['config']);net=get('neural.json',fr['neural']);m=get('manifest.json',cfg['manifest']);plans=get('plans.json',s['data']);cases={k:build(array(P('in')/(k+'.npz'),m['files'][k]),r,net['files'][k]) for k,r in m['records'].items()}
pin=put('trace_freeze.json',dict(parent=sys.argv[1],code={k:file(k) for k in ('trace.py','attribute.py','ATTRIBUTION.md')},time=time.time()))
def replay(keys,mode):
    budget=len(keys)*2//5;reserved=budget//4;long={k:[] for k in keys};tail={k:[] for k in keys};taken=set();pool=sorted((-v,k,c) for k in keys for v,c in cases[k]['pools'][mode])
    for _,k,c in pool:
        if len(taken)==reserved:break
        if len(long[k])<2:long[k].append([c,c]);taken.add((k,c//60))
    for _,j,k,p in sorted((-v,j,k,p) for k in keys for j,(v,_,p) in enumerate(cases[k]['short'])):
        if len(taken)==budget:break
        if len(long[k])+len(tail[k])<2 and (k,p[0]//60) not in taken:tail[k].append(p);taken.add((k,p[0]//60))
    assert len(taken)==budget
    return {k:[long[k],tail[k]] for k in keys}
results={}
for group,batches in plans.items():
    results[group]={}
    for keys,policies,_ in batches:
        for mode in ['deep','shift','cache']:
            picked=replay(keys,mode)
            if mode=='deep':assert {k:x+y for k,(x,y) in picked.items()}==policies['L_RAW']
            results[group].setdefault(mode,{}).update(picked)
print(put('trace_seal.json',dict(config=pin,data=put('trace_rows.json',results),time=time.time())))

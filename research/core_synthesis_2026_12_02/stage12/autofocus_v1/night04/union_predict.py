from base import *
from method import midrank
from decide import edge
s=get('seal.json','30b5f51387052ba259a2264766d3860a51f9a7d80b07a50771f0ccbefb3f9f9d');cfg=get('freeze.json',s['config']);assert cfg['code']['decide.py']==file('decide.py') and cfg['code']['method.py']==file('method.py');m=get('manifest.json',cfg['manifest']);fr=put('union_freeze.json',dict(code=file(__file__),parent=file('seal.json'),plan=file('UNION.md'),time=time.time()));files={};root=P('union');root.mkdir()
for j,k in enumerate(sorted(m)):
    x=array(P('in')/(k+'.npz'),m[k]);orig=get(P('pred')/(k+'.json'),s['files'][k]);e,t=[list(zip(*orig[a+'/ALL/2'])) for a in ('EDGE','MEM')];pool=sorted(set(e+t));cells=sorted({v//60 for v,u in pool});assert len(e)==len(t)==2
    def first(queue):
        a=queue[0];b=next(q for q in queue if q[0]//60!=a[0]//60);return [list(z) for z in zip(a,b)]
    r=dict(E_ONLY=first(e),M_ONLY=first(t),E_FIRST=first([e[0]]+t+e),M_FIRST=first([t[0]]+e+t));a=np.minimum(midrank(x['fine']),midrank(x['local']));ink=edge(x,{p for s0,p in pool});v=np.asarray([a[s0] for s0,p in pool]);b=np.asarray([ink[p] for s0,p in pool])
    for key,signal in [('CROSS',v),('BRUSH',b),('FUSE',midrank(v)+midrank(b))]:r[key]=first([pool[i] for i in np.argsort(-signal,kind='stable')])
    for rep in range(20):
        rng=np.random.default_rng([441273,rep,j]);queue=[]
        for c in rng.permutation(cells)[:2]:
            eligible=[a for a in pool if a[0]//60==c];queue.append(eligible[rng.integers(len(eligible))])
        r['R'+str(rep)]=first(queue)
    assert len(r)==27;files[k]=put(root/(k+'.json'),r)
print('SEALED',put('union_seal.json',dict(freeze=fr,files=files,time=time.time())))

from base import *
from method import midrank,check
pin=sys.argv[1];conf=get('config4.json',pin);assert all(file(p)==h for p,h in conf['code'].items());fr=get('freeze.json','ef70f42aa7e7ca7ac78421426c1ef779aa36d7f080dacb982a72e82e4ad285c4');idx=get('inputs.json',fr['inputs'])['files'];opt=get('options.json',conf['pins']['options']);link=get('link.json',conf['pins']['link']);z=get('zoom.json',conf['pins']['vectors']);assert z['tasks']==conf['pins']['tasks'] and z['code']==conf['probe']
assert set(z['features'])==set(opt)==set(link) and set(link.values())==idx.keys();root=P('output4');root.mkdir();archive={};t0=time.time()
for key,q in opt.items():
    k=link[key];x=array(P('in')/(k+'.npz'),idx[k]);st=x['starts'];ink=x['dual'];n=len(x['d']);D=set(x['pts'].tolist());P0=set(x['p0'].tolist())
    query=sorted(set(j for _,_,opts in q.values() for row in opts for j in row));vec={}
    for j,r in zip(query,z['features'][key],strict=True):
        i=int(np.searchsorted(st+60,j,side='right'));c=j-st[i];near=abs(np.arange(60)-c);y=ink[i];a=y[c];v=max(0.,a-np.median(y[(near>=3)&(near<=8)]));vec[j]=[*r,a,v];assert len(r)==10 and np.isfinite(vec[j]).all()
    arms={}
    for mode,(drop,centers,options) in q.items():
        names=['EARLY','DEEP','CONTEXT','OFF','PIX','UP-EARLY','UP-DEEP','UP-CONTEXT','UP-OFF','UP-PIX','STROKE','EDGE','FUSE','UP-FUSE','CENTER'];res={b:[] for b in names}
        for p,row in zip(centers,options,strict=True):
            assert p in row and all(abs(j-p)<=2 for j in row);m=np.array([vec[j] for j in row]);m=np.column_stack([m,midrank(m[:,1])+midrank(m[:,11]),midrank(m[:,6])+midrank(m[:,11]),np.zeros(len(row))])
            for i,b in enumerate(names):res[b].append(row[min(range(len(row)),key=lambda j:(-m[j,i],abs(row[j]-p),row[j]))])
        for b in names:
            new=res[b];anchor=D-set(drop);assert P0<=anchor and check(n,D,anchor) and len(anchor|set(new))==len(D)+(len(new) if mode.startswith('ADD') else 0)
            arms[mode+'_'+b]=[drop,new]
    archive[k]=put(root/(k+'.json'),dict(arms=arms))
assert all(file(p)==h for p,h in conf['code'].items());print(put('seal4.json',dict(config=pin,start=t0,end=time.time(),files=archive,bill=z['bill'])))

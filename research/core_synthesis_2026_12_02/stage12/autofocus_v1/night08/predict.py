from base import *
from routes import build,assign
fp,h=sys.argv[1:];cfg=get('freeze.json',fp);assert file('PLAN.md')==cfg['plan'] and file('run.py')==cfg['gpu_code']['run.py'];net=get('neural.json',h);assert net['config']==fp
m=get('manifest.json',cfg['manifest']);links=get('mapping.json',m['mapping']);assert links.keys()==m['records'].keys()==net['files'].keys() and len(links)==46
fr=put('decision_freeze.json',dict(config=fp,neural=h,time=time.time(),code={p:file(p) for p in ('predict.py','score.py','routes.py','base.py','geom.py','edge.py','prep.py')}))
cases={k:build(array(P('in')/(k+'.npz'),m['files'][k]),r,net['files'][k]) for k,r in m['records'].items()}
groups={g:sorted(k for k,v in links.items() if v[0]==g) for g in ('MIX10-C','SINGLE10-B','CLEAN','LONG10')};groups['OLD20']=sorted(groups['MIX10-C']+groups['SINGLE10-B']);groups['REAL30']=sorted(groups['OLD20']+groups['LONG10']);assert len(groups['REAL30'])==30
plans={g:[(keys,*assign(keys,cases))] for g,keys in groups.items()}
for i in range(100):
    parts=np.random.default_rng([827430,i]).permutation(groups['REAL30']).reshape(3,10).tolist()
    plans['S'+str(i)]=[(ks,*assign(ks,cases)) for ks in parts]
print(put('sealed.json',dict(freeze=fr,time=time.time(),data=put('plans.json',plans))))

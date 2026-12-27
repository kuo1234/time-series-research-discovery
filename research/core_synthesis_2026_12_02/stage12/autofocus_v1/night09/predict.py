from base import *
from allocation import allocate
from ranking import predict
manifest='134eeeded6702dc009ad18c39674f57485eb03a380c12804437ff8c6153cb114';m=get('manifest.json',manifest)
code={p.name:file(p) for p in sorted(P().glob('*.py'))};spec={p.name:file(p) for p in sorted(P().glob('*.md'))};assert len(m['files'])==46
fr=put('freeze.json',dict(code=code,spec=spec,manifest=manifest,time=time.time()))
P('pred').mkdir();summary={}
for replay in (False,True):
    for k in sorted(m['files'],reverse=replay):
        x=array(P('blind')/(k+'.npz'),m['files'][k]);n=len(x['d']);x['boxes']=np.empty((0,2),dtype=int)
        for y in x.values():y.setflags(write=False)
        loc=allocate(x);rank=predict(x);assert set(rank)=={'C1','C2','C3'}
        assert all(y.shape==(n,) and np.isfinite(y).all() for y in rank.values())
        p=P('pred')/k
        if replay:
            obj=summary[k];assert all([list(a),list(b)]==get(p/'loc.json',obj['loc'])[mode] for mode,(a,b) in loc.items());saved=array(p/'rank.npz',obj['rank']);assert all(np.array_equal(saved[t],y) for t,y in rank.items())
        else:
            p.mkdir();np.savez(p/'rank.npz',**rank);summary[k]=dict(loc=put(p/'loc.json',loc),rank=file(p/'rank.npz'))
assert all(file(f)==h for f,h in {**code,**spec}.items());print(put('sealed.json',dict(config=fr,files=summary,time=time.time(),reverse=len(summary))))

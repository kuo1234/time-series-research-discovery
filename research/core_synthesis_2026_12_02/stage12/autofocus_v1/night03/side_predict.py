from base import *
from method import midrank
import motif
pin=sys.argv[1];cfg=get('side_freeze.json',pin);assert all(file(p)==h for p,h in cfg['code'].items());pool=get('side_pool.json',cfg['pool']);feat=get('side_features.json',sys.argv[2]);assert feat['pin']==pin and feat['fast'].keys()==pool.keys()
root=P('side_pred');root.mkdir();records={}
for j,key in enumerate(sorted(pool)):
    row=pool[key];raw,ag=row['raw'],row['agree'];q=sorted(set(raw+ag));ask=row['ask'];ix={p:i for i,p in enumerate(ask)};v=array(P('side')/(key+'.npz'),row['hash']);scores=motif.scores(v['dual'],v['ref4'],v['ref12'],v['s60'],ask)
    z=feat['fast'][key];scores['PIX']=np.array([r['PIX'] for r in z]);scores['NET']=np.median([midrank(np.array([r[k] for r in z])) for k in ('L4','L8','L12')],axis=0) if z else np.array([])
    scores['FUSE']=midrank(scores['EDGE'])+midrank(scores['NET']) if z else np.array([]);assert all(len(t)==len(ask) and np.isfinite(t).all() for t in scores.values())
    K=min(4,len(raw));mix=[]
    for i in range(K):mix.append(next(p for p in (raw,ag)[i%2] if p//60 not in {v//60 for v in mix}))
    selectors={'RAW':raw[:K],'AGREE':ag[:K],'MIX':mix}
    for k,y in scores.items():
        peak=np.array([max(y[ix[p+a]] for a in range(-2,3)) for p in q]);val=midrank(peak)+midrank(np.array(row['weights'])) if q else []
        seq=[]
        for a in np.argsort(-np.asarray(val),kind='stable'):
            if q[a]//60 not in {v//60 for v in seq}:seq.append(q[a])
            if len(seq)==K:break
        selectors[k]=seq
    cells=sorted(set(p//60 for p in q))
    for b in range(20):
        rng=np.random.default_rng([4303301,j,b]);selectors['R'+str(b)]=[int(rng.choice([p for p in q if p//60==c])) for c in rng.permutation(cells)[:K]]
    out={}
    for mode,w in selectors.items():
        assert len(w)==len(set(p//60 for p in w))==K
        for loc in ['CENTER',*scores] if mode=='AGREE' else ['EDGE']:
            take=w if loc=='CENTER' else [min(range(p-2,p+3),key=lambda u:(-scores[loc][ix[u]],abs(p-u),u)) for p in w]
            out[mode+'/'+loc]=[w,take]
    assert len(out)==35;records[key]=put(root/(key+'.json'),out)
assert all(file(p)==h for p,h in cfg['code'].items());print('SEALED',put('side_seal.json',dict(pin=pin,features=sys.argv[2],files=records,time=time.time())))

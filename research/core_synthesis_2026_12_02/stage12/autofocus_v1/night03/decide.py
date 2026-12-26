from base import *
from method import check
import donor,cheap,quota,cost_model,extra
from collections import Counter
cfg=get('freeze.json',sys.argv[1]);assert all(file(f)==h for f,h in cfg['code'].items());features=get('features.json',sys.argv[2]);assert features['pin']==sys.argv[1]
inputs=get('inputs.json',cfg['inputs'])['files'];offers=get('offers.json',cfg['offers']);assert len(inputs)==20 and inputs.keys()==offers.keys()==features['ref'].keys()==features['fast'].keys()
paths=P('pred');paths.mkdir();outputs={};counter=Counter()
for k,o in offers.items():
    x=array(P('in')/(k+'.npz'),inputs[k]);n=len(x['d']);old=set(x['pts'].tolist());P0=set(x['p0'].tolist());d=o['drop'];t=o['take'];order=list(range(len(d)))
    def choices(z):
        rep=dict(zip(o['ask'],z,strict=True))
        def view(p):return {name:np.array([rep[min(n-1,max(0,u))][name] for u in range(p-2,p+3)]) for name in ('L4','L8','L12','PIX')}
        pairs=[(view(a),view(b)) for a,b in zip(d,t,strict=True)];votes=[donor.decide(a,b) for a,b in pairs];selected={name:[i for i,v in enumerate(votes) if v[name]] for name in ['PIX','CONSENSUS','INK']}
        for method,rank in quota.rank_pairs(pairs).items():
            for label,r in [('MATCH',len(selected['CONSENSUS'])),('ONE',1),('TWO',2)]:selected[label+'_'+method]=sorted(rank[:r])
        assert selected['MATCH_NET']==selected['CONSENSUS'];return selected
    primary=choices(features['ref'][k]);assert primary==choices(features['fast'][k]);counter.update(cost_model.estimate(n,d,t));keep=[]
    for j,p in enumerate(d):
        if check(n,old,old-{d[i] for i in keep+[j]},31):keep.append(j)
    rules=dict(primary,**cheap.select(x,d,t),D=[],GAIN=order,TIGHT=keep)
    arms={a:[[v[i] for i in idx] for v in [d,t]] for a,idx in rules.items()};explore,diag=extra.proposals(x,d,t);arms.update(explore)
    assert len(arms)==24
    for a,(ds,ts) in arms.items():
        anchor=old-set(ds);final=anchor|set(ts);assert len(set(ds))==len(ds)==len(ts)==len({j//60 for j in ts})<=4 and P0<=anchor and set(ds)<=old and len(final)==len(old) and check(n,old,anchor)
        assert all(2<=p<n-2 and (p-2)//60==(p+2)//60 and all(p+2<l or p-2>=h for l,h in x['boxes']) for p in ts)
    outputs[k]=put(paths/(k+'.json'),dict(arms=arms,diag=diag))
assert features['bill']['views']==counter['chunk_views'] and features['bill']['masked']==counter['queries'] and all(file(f)==h for f,h in cfg['code'].items())
print('SEALED',put('pred_seal.json',dict(config=sys.argv[1],features=sys.argv[2],time=time.time(),files=outputs,cost=counter)))

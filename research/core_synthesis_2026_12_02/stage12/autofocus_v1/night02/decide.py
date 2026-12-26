from base import *
from method import midrank,check
from donor import decide
from test_cert import bound

pin=sys.argv[1];config=get('freeze.json',pin);assert all(file(f)==h for f,h in config['code'].items());inp=get('blind.json',config['blind']);z=get('features.json',sys.argv[2]);assert set(inp)==set(z['real']) and z['pin']==pin
names=sorted(z['synthetic'][0]);assert len(names)==20
assert all(sorted(v)==names for v in z['synthetic'])
assert len(z['synthetic'])==600
synth={a:np.array([v[a] for v in z['synthetic']]).reshape(120,5) for a in names}
assert all(np.isfinite(v).all() for v in synth.values())
# MULTI is a relative within-window rank; no comparisons of its magnitude across images.
def rank3(table):return sum(midrank(table[a]) for a in ['L4','L8','L12'])
records={};mp=get('mapping.json',config['mapping']);idx=get('../night01/inputs.json',config['inputs'])['files'];paths=P('pred');paths.mkdir()
for k,m in inp.items():
    v=mp[k];x=array(P('../night01/in')/(v+'.npz'),idx[v]);n=m['n'];old=set(x['pts'].tolist());locked=set(x['p0'].tolist());assert n==len(x['d'])
    rep=dict(zip(m['ask'],z['real'][k],strict=True));assert all(sorted(b)==names and all(np.isfinite(y) for y in b.values()) for b in rep.values());arms={}
    for mode,(drops,centers,options) in m['options'].items():
        chosen={a:[] for a in names+['MULTI','CENTER']}
        for c,w in zip(centers,options,strict=True):
            val={a:np.array([rep[p][a] for p in w]) for a in names};val.update(MULTI=rank3(val),CENTER=np.zeros(len(w)))
            for a,s in val.items():chosen[a].append(min(zip(w,s),key=lambda pair:(-pair[1],abs(pair[0]-c),pair[0]))[0])
        for a,t in chosen.items():arms[mode+'_'+a]=[drops,t]
    def window(p):return {a:np.array([rep[min(max(j,0),n-1)][a] for j in range(p-2,p+3)]) for a in ('PIX','L4','L8','L12')}
    drops,centers,_=m['options']['GAIN'];pairs=list(zip(drops,centers,strict=True));votes=[decide(window(p),window(q)) for p,q in pairs]
    for rule in ('INK','CONSENSUS','PIX','RISK1','RISK5'):
        d=[];t=[]
        for (p,q),vote in zip(pairs,votes,strict=True):
            if rule.startswith('RISK'):
                now=(old-set(d)-{p})|set(t)|{q};ok=bound(n,old,now,int(rule[-1]))<=1
            else:ok=vote[rule]
            if ok:d.append(p);t.append(q)
        arms['KEEP_'+rule]=[d,t]
    for name,(d,t) in arms.items():
        anchor=old-set(d);final=anchor|set(t);assert locked<=anchor and check(n,old,anchor) and check(n,old,final)
        assert len(final)==len(old)+len(t)*name.startswith('ADD_') and len(t)==len({j//60 for j in t})<=4
    records[k]=put(paths/(k+'.json'),arms)
assert len(records)==20 and all(file(f)==h for f,h in config['code'].items())
print('PRED',put('pred_seal.json',dict(pin=pin,features=sys.argv[2],files=records,synthetic=put('syn_pred.json',synth),time=time.time())))

from base import *
from feature import candidates
from policy import MODES,menu,assign
r=P('../night04');a=P('../night03')
fr=put('freeze.json',dict(time=time.time(),code={p:file(p) for p in ['base.py','feature.py','geometry.py','policy.py','predict.py','score.py','PLAN.md']}))
s=get(r/'seal.json','30b5f51387052ba259a2264766d3860a51f9a7d80b07a50771f0ccbefb3f9f9d');cfg=get(r/'freeze.json',s['config']);m=get(r/'manifest.json',cfg['manifest']);links=get(r/'links.json',cfg['links'])
idx=get(a/'inputs.json','839474ac5d04da7b6eb44e28bf04d60e5eb1c1da00fa396adca77e740040689b');side=get(a/'side_seal.json','4b38e6138efdcddb00047b0d825f9e30ea82c330699c443ff4c31f1d4f103f44');lookup={v:k for k,v in get(a/'side_links.json','a8a7d9f316ac70e9b9d514578dc38c8ab97988883bc561ce7cffdb8f1585ee0a').items()}
keys=sorted(k for k,z in links.items() if z[2] is None);assert len(keys)==20
menus={mode:{} for mode in MODES}
for k in keys:
    j=links[k][1];u=lookup[j];x=array(r/'in'/(k+'.npz'),m[k]);old=array(a/'in'/(j+'.npz'),idx['files'][j])['pts'].tolist()
    z=get(r/'pred'/(k+'.json'),s['files'][k]);e,mem=[list(zip(*z[b+'/ALL/2'])) for b in ('EDGE','MEM')]
    four=list(zip(*get(a/'side_pred'/(u+'.json'),side['files'][u])['EDGE/EDGE']));assert e==four[:2]
    def scores(pairs):return {(t['p'],t['c']):t['ROBUST'] for t in candidates(x,pairs,[])}
    info=(len(x['d']),old,x['boxes'].tolist(),e,scores(e+mem),scores(four))
    for mode in MODES:menus[mode][k]=menu(info,mode)
parts=[[sorted(k for k in keys if links[k][0]==g) for g in sorted({links[k][0] for k in keys})],[keys]]
assert list(map(len,parts[0]))==[10,10]
parts.extend(np.random.default_rng([427322,j]).permutation(keys).reshape(2,10).tolist() for j in range(1,101))
res=[]
for groups in parts:
    res.append({mode:{k:q for batch in groups for k,q in assign(batch,tab).items()} for mode,tab in menus.items()})
print('SEALED',put('sealed.json',dict(freeze=fr,at=time.time(),data=put('pred.json',dict(parts=parts,res=res,donate={mode:{k:2-min(t) for k,t in tab.items()} for mode,tab in menus.items()})))))

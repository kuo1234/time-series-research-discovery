from base import *
from feature import candidates
from collections import Counter

def cover(n,e,anchors,width):
    starts=sorted({j for p,c in e for j in range(max(0,c-60),min(c,n-61)+1) if not any(j<=v<=j+60 for v in anchors)})
    keep=[]
    for j in starts:
        if not keep or j>keep[-1]+width-1:keep.append(min(j+60,n-width))
    assert all(any(t<=j+60 and t+width>j for t in keep) for j in starts)
    if width==1:
        exact=0 if not starts else 1 if starts[-1]<=starts[0]+60 else 2
        assert exact==len(keep)
    return len(keep)

if __name__=='__main__':
    fr=put('extra_freeze.json',dict(start=time.time(),code={p:file(p) for p in ['EXTRA.md','extend.py','extra_score.py','feature.py','geometry.py','base.py']}))
    a=P('../night03');r=P('../night04');s=get('sealed.json','39c3f24f09a1a830b81911db986a72c6446bfe35d3e8e2c54cfc419d2c4e74e9');parts=get('pred.json',s['data'])['parts']
    parent=get(r/'seal.json','30b5f51387052ba259a2264766d3860a51f9a7d80b07a50771f0ccbefb3f9f9d');cfg=get(r/'freeze.json',parent['config']);links=get(r/'links.json',cfg['links']);idx=get(a/'inputs.json','839474ac5d04da7b6eb44e28bf04d60e5eb1c1da00fa396adca77e740040689b');side=get(a/'side_seal.json','4b38e6138efdcddb00047b0d825f9e30ea82c330699c443ff4c31f1d4f103f44');lookup={v:k for k,v in get(a/'side_links.json','a8a7d9f316ac70e9b9d514578dc38c8ab97988883bc561ce7cffdb8f1585ee0a').items()}
    records={};geom={};scores={}
    for k in parts[1][0]:
        j=links[k][1];u=lookup[j];x=array(a/'in'/(j+'.npz'),idx['files'][j]);n=len(x['d']);old=x['pts'].tolist();edges=[v for lo,hi in x['boxes'].tolist() for v in (lo,hi-1)]
        p=get(r/'pred'/(k+'.json'),parent['files'][k]);e,m=[list(zip(*p[name+'/ALL/2'])) for name in ('EDGE','MEM')];four=list(zip(*get(a/'side_pred'/(u+'.json'),side['files'][u])['EDGE/EDGE']));assert four[:2]==e
        records[k]=e;geom[k]=[cover(n,e,t,w) for t in [old,edges] for w in (1,5)]
        scores[k]={}
        for name,pairs in [('MEM',e+m),('FOUR',four)]:
            scores[k][name]=[(-v['ROBUST'],i,k,v['p'],v['c']) for i,v in enumerate(candidates(x,pairs,[])) if v['p']//60 not in {p//60 for p,c in e}]
    plans=[]
    for keys in parts[0]+parts[1]:
        out={'EDGE2':{k:records[k] for k in keys}}
        for mode in ('MEM','FOUR'):
            order=sorted(t for k in keys for t in scores[k][mode]);assert len(order)>=8
            for b in (1,2,4,8):
                q={k:list(records[k]) for k in keys}
                for _,_,k,w,c in order[:b]:q[k].append((w,c))
                out[mode+str(b)]=q
        plans.append(out)
    print(put('ext_seal.json',dict(freeze=fr,data=put('ext_pred.json',dict(plans=plans,geom=geom)),at=time.time())))

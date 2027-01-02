from itertools import combinations
from geometry import check
from math import isfinite

MODES=('EDGE2','FREE','LOCK','LONG','SAFE','FLOOR','FOUR','OUT','STRICT')

def menu(info, mode):
    n,old,boxes,base,memory,four=info
    e=set(base); fixed={p//60 for p,c in e}
    pool=four if mode=='FOUR' else memory
    assert e<=pool.keys() and all(isfinite(v) for v in pool.values())
    if mode=='EDGE2':return {2:(0.,0,tuple(base))}
    keys=[x for x in pool if mode in ('FREE','LONG') or x in e or x[0]//60 not in fixed]
    anchors=old if mode!='OUT' else [v for a,b in boxes for v in (a,b-1)]
    table={}
    for count in range(int(mode=='FLOOR'),5):
        for q in combinations(keys,count):
            if len({p//60 for p,c in q})!=count:continue
            if mode not in ('FREE','LOCK') and not check(n,[c for p,c in e],anchors+[c for p,c in q],16 if mode=='STRICT' else 61):continue
            val=(sum(pool[x] for x in q),-len(e-set(q)),q)
            if count not in table or val[:2]>table[count][:2]:table[count]=val
    assert 2 in table
    return table

def assign(keys,menus):
    cap=2*len(keys);states={0:(0.,0,())}
    for k in keys:
        nxt={}
        for used,(s,d,path) in states.items():
            for count,(v,w,q) in menus[k].items():
                total=used+count
                if total>cap:continue
                cand=(s+v,d+w,path+(q,))
                if total not in nxt or cand[:2]>nxt[total][:2]:nxt[total]=cand
        states=nxt
    return dict(zip(keys,states[cap][2],strict=True))

import numpy as np

def make(st,w,j):
    n=len(st);all_ids=np.arange(n);bad=np.abs(st[:,None]-st[None,:])<w
    assert np.all(np.diff(st)>0) and np.all(bad.diagonal())
    groups={}
    def add(tag,qs,omit):
        omit=tuple(sorted(map(int,omit)))
        assert len(omit)<n-1
        groups.setdefault(omit,[]).extend((tag,int(q)) for q in qs)
    add('W0',all_ids,[])
    for i,row in enumerate(bad):
        near=all_ids[row];other=all_ids[~row];assert len(other)>=len(near),'insufficient W4 controls'
        r=np.random.Generator(np.random.PCG64([419027,j,w,i]))
        add('W2',[i],[i]);add('W3',[i],near);add('W4',[i],r.choice(other,len(near),replace=False))
    for qs in np.array_split(all_ids,4):add('W5',qs,all_ids[bad[qs].any(axis=0)])
    return groups,bad

def audit(st,w,j):
    groups,bad=make(st,w,j);n=len(st);m={}
    for key,pairs in groups.items():
        assert tuple(sorted(set(key)))==key
        for arm,i in pairs:
            assert (arm,i) not in m;m[arm,i]=key
    assert len(m)==5*n and m=={pair:key for key,pairs in make(st,w,j)[0].items() for pair in pairs}
    for block in np.array_split(np.arange(n),4):
        overlap=lambda a,b:st[a]<st[b]+w and st[b]<st[a]+w
        block_mask=tuple(t for t in range(n) if any(overlap(q,t) for q in block))
        for i in block:
            near=tuple(t for t in range(n) if overlap(i,t))
            assert m['W0',i]==() and m['W2',i]==(i,) and m['W3',i]==near and m['W5',i]==block_mask
            assert len(m['W4',i])==len(near) and not set(m['W4',i]).intersection(near)
    return len(groups)

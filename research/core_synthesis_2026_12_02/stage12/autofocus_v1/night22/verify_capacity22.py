"""Re-evaluate every persisted solution without the optimizer or its legality functions."""
from itertools import combinations

def inspect(f,e,pool,limit,rows):
    assert set(rows)=={'free','long','all','cost','strict'} and limit in (1,2)
    def hit(points):
        return {int(e.ids[p]) for p in points}-{0}
    def groups(points):
        return {a:{p for p in points if a<=p<a+61} for a in f.starts}
    def metrics(points):
        parts=groups(points)
        assert len(points)==sum(map(len,parts.values()))==25
        assert all(abs(p-q)>=3 for p,q in combinations(points,2))
        seen=hit(points)
        edges={(a,j) for a,pts in parts.items() for j in hit(pts) if e.size[j]>=61}
        n=sum(not e.ids[p] for p in points)
        cost=[n,*(25-n-len(seen-v) for v in (e.seen,set(),e.initial)),
              25-n-sum(len(hit(v)) for v in parts.values())]
        return seen,edges,cost
    orig=set(f.original)
    old=groups(orig)
    before,edges,baseline=metrics(orig)
    def legal(a,p,d,r):
        assert all(type(i) is int for i in (a,p,d)) and (r is None or type(r) is int)
        assert any((v.p,v.d,v.r)==(p,d,r) for v in pool[a])
        assert d in old[a] and d not in f.fixed and a<=p<a+61 and min(abs(p-q) for q in orig)>=3
        assert r==min(old[a]-{d},key=lambda q:(abs(q-p),q),default=None)
    def covered(d,part):
        keep=set(f.fixed)|part
        return all(any(t<=q<t+61 for q in keep)
                   for t in range(max(0,d-60),min(f.length-61,d)+1))
    checked=0
    for label,row in rows.items():
        assert row['gap']==0 and row['status']=='OPTIMAL' and row['combinations']>=1
        assert row['witness'] and row['upper']==row['value']
        reached=set()
        for index,edits in enumerate(row['witness']):
            inserted={p for _,p,_,_ in edits}
            dropped={d for _,_,d,_ in edits}
            assert len(inserted)==len(dropped)==len(edits)
            points=orig-dropped|inserted
            parts=groups(points)
            for a,p,d,r in edits:
                legal(a,p,d,r)
                assert r not in dropped and covered(d,old[a]-{d}|{p}) and covered(d,parts[a])
            for a,pts in parts.items():
                assert len(pts)==len(old[a]) and len(pts-old[a])<=limit
            seen,now,cost=metrics(points)
            if label!='free':
                assert edges<=now
            if label not in ('free','long'):
                assert before<=seen
            if label in ('cost','strict'):
                assert all(v<=b for v,b in zip(cost,baseline[:4 if label=='cost' else 5]))
            exact=e.targets.intersection(points)
            if not index:
                assert len(exact)==row['value'] and cost==row['cost']
            assert (-len(exact),cost)>=(-row['value'],row['cost'])
            reached.update(exact)
            checked+=1
        assert len(reached)==row['forced'] and e.targets.intersection(orig)<=reached
    for field in ('value','forced','combinations'):
        seq=[rows[level][field] for level in ('free','long','all','cost','strict')]
        assert seq==sorted(seq,reverse=True)
    return checked

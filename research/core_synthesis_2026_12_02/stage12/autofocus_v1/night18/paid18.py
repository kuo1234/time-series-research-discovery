"""H18 fixed-payment sensitivity: freeze eligible files and require one payment on each."""
import os
import sys
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report18 import head, totals
from host18 import H, Batch, np, s, save


def verify(y, meta, loc):
    h = meta["h"]
    case = h["case"]
    k = case["k"]
    ids = np.cumsum(np.diff(y, prepend=0)>0)*y
    size = np.bincount(ids)
    keep = set(case["keep"])
    old = set(ids[list(keep)])-{0}
    blocked = {q+j for q in keep for j in range(-2,3)}
    candidates = {t for peaks in h["peaks"].values() for t in peaks} - blocked
    first = case["options"][:1]
    stay = [v["stay"] for v in first]
    two = stay + [v["other"] for v in first]
    def points(rows):
        return [t for v in rows for t,_ in v["pool"]]
    pools = dict(all=sorted(candidates), double=points(case["options"]), first=points(first), two=two, stay=stay)
    assert len(stay)==k and set(two)<=set(pools["first"])<=set(pools["double"])<=candidates
    def describe(p):
        if p is None:
            return set(),set(),False
        event = int(ids[p])
        parent, = [j for j,(l,r) in enumerate(case["boxes"]) if l<=p<r]
        l,r = case["boxes"][parent]
        new = {event}-old-{0}
        edge = {(parent,event)} if event and size[event]>=61 and not any(
            l<=q<r and ids[q]==event for q in keep) else set()
        return new,edge,bool(y[case["anchors"][parent]])
    ref,edges,_ = describe(stay[0] if k else None)
    results = {}
    for a,positions in pools.items():
        options = [(p,*describe(p)) for p in (positions if k else [None])]
        for guard in ("free","long","all"):
            usable = []
            for p,new,edge,anchor in options:
                if guard!="free" and (edges-edge or any(size[t]>=61 for t in ref-new)):
                    continue
                if guard=="all" and ref-new:
                    continue
                length = size[next(iter(new))] if new else 0
                second = bool(anchor and 0<length<=60)
                usable.append(dict(new=len(new),single=int(length==1),short2=int(2<=length<=60),
                                   short=int(0<length<=60),long=int(length>60),
                                   second_short=int(second),switch_second=int(second and bool(new-ref)),
                                   normal=int(p is not None and not y[p])))
            assert usable
            best = max(usable, key=lambda v:(v["new"],v["single"],v["short2"],-v["normal"]))
            maxima = {f:max(v[f] for v in usable) for f in best if f!="normal"}
            if a=="two":
                assert maxima["new"]==loc["ceiling"]["offered/"+guard]["max_new"]
            if a=="stay":
                assert all(maxima[f]==loc["handoff"]["stay"][f] for f in ("new","single","short2","long"))
            results[a,guard] = dict(paid=k,feasible_options=len(usable),min_normal=min(v["normal"] for v in usable),
                                    **maxima,**{"joint_"+f:v for f,v in best.items()})
    return results


def run(pin):
    batch = Batch(pin)
    data = [verify(batch.labels(k)[0],batch.meta(k),batch.get("loc",k)["data"]) for k in batch.keys]
    table = []
    for panel,ix in batch.panels.items():
        for a,guard in data[0]:
            results = [data[i][a,guard] for i in ix]
            by_source = defaultdict(int)
            for i,z in zip(ix,results):
                by_source[batch.src[i]]+=z["switch_second"]
            table.append(dict(head(panel,a,len(ix),"stay","Bi",guard),**totals(results),
                              opportunity_sources=sum(v>0 for v in by_source.values()),
                              without_largest=sum(by_source.values())-max(by_source.values())))
    out = H/"fixed_payment"
    save(out,{"h18_paid":table})
    print("PAID",len(table),s.digest(out/"h18_paid.csv"))


if __name__=="__main__":
    assert __debug__
    os.umask(0o077)
    run(sys.argv[1])

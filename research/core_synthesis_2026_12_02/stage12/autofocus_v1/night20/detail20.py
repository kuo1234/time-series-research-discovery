"""Post-S2 descriptive checks: combined point-pair cost, opportunities and actual threshold crossings."""
import sys,time
from pathlib import Path
from collections import Counter,defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from report20 import Batch,H,read,sha,env,head,avg,totals,compact,save,PANEL,NEW,np
from blind20 import p
import blind19


def opportunities(n,w):
    m=n//w
    if m<48:
        return dict(queries=0,candidates=0,anchors=0,active=0)
    sec,anchors=p.geometry(m)
    sizes=np.array(list(map(len,anchors)))
    eligible=np.abs(np.arange(8)[:,None]-np.arange(8))>=2
    counts=np.bincount(sec[1:-1],minlength=8)
    return dict(queries=m-2,candidates=int(counts@eligible.astype(int)@sizes),
                anchors=int(sizes.sum()),active=1)


def crossing(y,j,v):
    def passes(x):
        z=(x-x.min())/np.ptp(x) if np.ptp(x) else np.zeros_like(x)
        descending=np.sort(z)[::-1]
        cuts=descending[np.linspace(0,len(z)-1,250).astype(int)]
        return np.searchsorted(cuts[::-1],z,side="right")
    prev,now=passes(j),passes(v)
    delta=now-prev
    gain,loss=np.maximum(0,delta),np.maximum(0,-delta)
    return dict(positive_in=gain[y].sum(),positive_out=loss[y].sum(),
                normal_in=gain[~y].sum(),normal_out=loss[~y].sum(),
                before=prev.sum(),after=now.sum(),crossed=np.count_nonzero(delta),
                lifted=np.count_nonzero((delta>0)&y),lowered=np.count_nonzero((delta<0)&y),
                low_lifted=np.count_nonzero((delta>0)&y&(prev<=125)),
                low_positive=np.count_nonzero(y&(prev<=125)))


def tests():
    assert opportunities(2879,60)["queries"]==0 and opportunities(2880,60)["anchors"]==16
    assert opportunities(2880,60)["candidates"]==2*(10*6+36*5)
    y=np.array([True,False,False,True,False])
    j=np.array([.1,.3,.1,.5,.9])
    v=np.array([.4,.3,.1,.5,.1])
    def slow(x):
        t=np.sort(x)[::-1][np.linspace(0,len(x)-1,250).astype(int)]
        return x[:,None]>=t
    a,b=slow(j),slow(v)
    z=crossing(y,j,v)
    assert z["positive_in"]==int((~a&b)[y].sum()) and z["normal_out"]==int((a&~b)[~y].sum())
    assert crossing(y,j,j)["crossed"]==0
    print("PASS remote opportunities and 250 threshold memberships vs explicit enumeration")


def run(s2,old,new):
    b=Batch(s2)
    books={name:read(H/(name+".json"),h) for name,h in (("d_old",old),("d_new",new))}
    assert books["d_old"]["pin"]==b.audit["s2"] and books["d_new"]["pin"]==b.pin
    panels={PANEL.get(k,k):ix for k,ix in b.panels.items()}
    full=panels["Full822"]
    panels["NoYAHOO"]=full[b.src[full]!="YAHOO"]
    panels["NoUCR"]=full[b.src[full]!="UCR"]
    panels["Unique"]=full[np.sort(np.unique([b.cfg["inputs"][b.keys[i]]["x"] for i in full],return_index=True)[1])]
    data=[]
    start=time.process_time()
    for k in b.keys:
        y=b.labels(k)[0].astype(bool)
        j=blind19.inputs(k,b.cfg["inputs"][k])
        previous=b.predictions(k)
        curves={a:previous[a] for a in ("O19","S19","J_RANK")}
        curves.update(b.fresh(k)[0])
        rows={}
        for name,book in books.items():
            rows.update(read(H/name/(k+".json"),book["files"][k])["data"]["pairs"])
        costs={}
        for a,v in curves.items():
            c=totals({f:x for f,x in r.items() if f not in ("group","zone")} for r in rows[a])
            assert c["pairs"]==int(y.sum())*int((~y).sum())>0
            costs[a]=dict(c,**crossing(y,j,v))
        data.append((costs,{w:opportunities(len(j),w) for w in p.WIDTHS}))
    tables=defaultdict(list)
    for panel,ix in panels.items():
        for w in p.WIDTHS:
            tables["anchors"].append(dict(head(panel,"L8",len(ix),"remote",policy=str(w)),
                                          **totals(data[i][1][w] for i in ix)))
        for a in data[0][0]:
            rows=[data[i][0][a] for i in ix]
            sums=totals(rows)
            for f in ("old_cost2","new_cost2","tie_delta2","strict_delta2"):
                sums["mean_"+f]=avg([z[f]/(2*z["pairs"]) for z in rows])
                sums["rate_"+f]=sums[f]/(2*sums["pairs"])
            tables["mechanism"].append(dict(head(panel,a,len(ix),policy="all_pairs"),**sums))
    dest=H/"detail"
    save(dest,{k:[compact(r) for r in rows] for k,rows in tables.items()})
    print("DETAIL",blind19.seal(H/"detail.json",dict(s2=s2,d_old=old,d_new=new,code=sha(__file__),
          cpu=time.process_time()-start,utc=time.time(),tables={f.name:sha(f) for f in dest.iterdir()})))


if __name__=="__main__":
    env()
    tests()
    if len(sys.argv)>1:
        run(*sys.argv[1:])

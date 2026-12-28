"""Post-S2 attribution: repeated long events among references, including events outside the query."""
import sys,math,time,resource
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
from d20 import grid,Batch,read,sha,H,env,np,seal,NEW,p
from report20 import PANEL,head,totals,compact,save


def overlap(y,w,log):
    ids,_,cross=grid(y,w)
    rows={}
    for field,start in (("ref",0),("rewired",2)):
        refs=log[field]
        assert refs.shape==(len(ids)-2,4)
        repeated=np.zeros(len(refs),bool)
        for event in cross:
            membership=np.array([event in cell for cell in ids])
            repeated|=membership[refs].sum(axis=1)>=2
        for j in (start,start+1):
            hit=log["flags"][1:-1,j]
            collisions=int((repeated&hit).sum())
            rows[NEW[j]]=dict(queries=len(refs),triggered=int(hit.sum()),repeated=int(repeated.sum()),
                repeated_files=int(repeated.any()),repeated_trusted=int((repeated&log["trust"]).sum()),
                repeated_hits=collisions,hit_files=int(collisions>0))
    return rows


def test():
    # Query is at grid cell 1. A different event covers the last anchor of sector 3
    # and the first of sector 4. Only the original references collide.
    y=np.zeros(48*60,bool)
    y[22*60:26*60]=True
    log=dict(ref=np.tile([22,25,31,37],(46,1)),rewired=np.tile([19,28,34,40],(46,1)),
             trust=np.ones(46,bool),flags=np.zeros((48,4),bool))
    log["flags"][1,0]=True
    z=overlap(y,60,log)
    assert z["R20"]["repeated_hits"]==1 and z["C20"]["repeated"]==46
    assert z["R_BREAK"]["repeated"]==0 and z["C_BREAK"]["repeated"]==0
    print("PASS two reference sectors repeat a long event unrelated to the query")


def trace(pin):
    start,cpu=time.time(),time.process_time()
    b=Batch(pin)
    records={}
    for k in b.keys:
        y=b.labels(k)[0].astype(bool)
        logs=b.fresh(k)[2]
        records[k]={str(w):overlap(y,w,log) for w,log in logs.items()}
    print("SUPPORT",seal(H/"support.json",dict(s2=pin,code=sha(__file__),files=records,start=start,
          utc=time.time(),cpu=time.process_time()-cpu,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))


def aggregate(audit,pin):
    b=Batch(audit["s2"])
    book=read(H/"support.json",pin)
    ledger=read(H/"ledger.json",audit["ledger"])
    assert book["s2"]==ledger["pin"]==b.pin and book["code"]==sha(__file__)
    assert set(book["files"])==set(ledger["files"])==set(b.keys)
    values=[read(H/"rank"/(k+".json"),ledger["files"][k])["data"]["values"] for k in b.keys]
    panels={PANEL.get(k,k):ix for k,ix in b.panels.items()}
    full=panels["Full822"]
    panels["NoYAHOO"]=full[b.src[full]!="YAHOO"]
    panels["NoUCR"]=full[b.src[full]!="UCR"]
    panels["Unique"]=full[np.sort(np.unique([b.cfg["inputs"][b.keys[i]]["x"] for i in full],return_index=True)[1])]
    rows=[]
    for panel,ix in panels.items():
        for arm in NEW[:4]:
            delta=np.array([values[i][arm]["VUS-PR"]-values[i]["J14"]["VUS-PR"] for i in ix])
            worst=ix[np.argsort(delta,kind="stable")[:math.ceil(.05*len(ix))]]
            for sample,subset in (("all",ix),("worst5",worst)):
                for w in p.WIDTHS:
                    logs=[book["files"][b.keys[i]][str(w)][arm] for i in subset if str(w) in book["files"][b.keys[i]]]
                    hide=0<len(logs)<5 and sample!="all"
                    sums=totals(logs)
                    fields="queries triggered repeated repeated_files repeated_trusted repeated_hits hit_files".split()
                    rows.append(dict(head(panel,arm,len(logs),"remote",policy=str(w),
                        status="SUPPRESSED" if hide else "OK" if logs else "EMPTY"),
                        sample=sample,subset=len(subset),**{k:"NA" if hide else sums.get(k,0) for k in fields}))
    save(H/"support",dict(reference_overlap=list(map(compact,rows))))
    audit.update(support=pin,support_cpu=book["cpu"],support_wall=book["utc"]-book["start"],support_rss=book["rss"])


if __name__=="__main__":
    env()
    test()
    if len(sys.argv)>1:
        trace(sys.argv[1])

"""Open the synthetic predictions only after both stages and the threshold lock."""
import sys,json,csv
from pathlib import Path
from collections import Counter,defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from gpu18 import G,g,np,save,now

def load(name,pin):
    path=G/(name+".json")
    assert g.digest(path)==pin
    return json.loads(path.read_bytes())

def score(pin):
    receipt=load("receipt",pin)
    design=load("design",receipt["freeze"])
    lock=load("lock",receipt["lock"])
    assert lock["dev"]==receipt["dev"] and len(design["manifest"])==960
    rows=defaultdict(Counter)
    for panel in ("dev","holdout"):
        pred=load(panel,receipt[panel])
        assert pred["freeze"]==receipt["freeze"] and len(pred["outputs"])==480
        assert (pred["utc"]<lock["utc"])==(panel=="dev")
        for j,r in pred["outputs"].items():
            bg,i,kind,_,sites,singles,long=design["manifest"][int(j)]
            assert (i<8)==(panel=="dev") and r.keys()==lock["thresholds"].keys()
            visible={p for p in singles if p//16 in sites}
            for arm,z in r.items():
                assert len(set(z["marks"]))==2 and set(z["cells"])<=set(sites)
                for policy in ("fixed","refuse"):
                    send=policy=="fixed" or z["score"]>lock["thresholds"][arm]
                    pts=set(z["marks"]) if send else set()
                    cells=set(z["cells"]) if send else set()
                    hit=pts.intersection(singles)
                    c=rows[panel,bg,kind,arm,policy]
                    c.update(n=1,sent=int(send),paid=len(pts),visible=len(visible),
                        visible_both=int(len(visible)==2),selected=sum(p//16 in cells for p in singles),
                        exact=len(hit),any_hit=int(bool(hit)),both=int(len(hit)==2),
                        long=int(bool(pts.intersection(long))),normal=len(pts-set(singles)-set(long)),
                        within3=sum(any(abs(t-p)<=3 for t in pts) for p in singles),
                        distance_blocked=int(kind=="pair2"))
    with (G/"synthetic.csv").open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["panel","family","kind","arm","reference","policy",
            "missing","status","threshold",*next(iter(rows.values()))])
        writer.writeheader()
        for (panel,bg,kind,a,policy),c in sorted(rows.items()):
            assert c["n"]==8
            writer.writerow(dict(panel=panel,family=bg,kind=kind,arm=a,reference="L4_original/ink",
                policy=policy,missing=0,status="OK",threshold=lock["thresholds"][a],**c))
    print("GPU audit",save(G/"gpu_receipt.json",dict(receipt,source=pin,rows=len(rows),
          synthetic=g.digest(G/"synthetic.csv"),scorer=g.digest(Path(__file__)),opened=now())))

if __name__=="__main__":
    assert __debug__
    score(sys.argv[1])

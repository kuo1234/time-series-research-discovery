"""Post-opening sensitivity analysis on the original synthetic arrays only."""
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import rankdata

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"night16/gpu"))
from export_gpu import SEEDS,g,checked,measures,write

LOCK = "ce58621eb553e7f416e13c7ddad0db490f5fdf2001b033e239608a215c5914b4"
DONE = "ead8cb5085d14a797afb91aaf0ef98920b13811e6dd2f7f37193b573a3baa4ab"


def choose(median,mean,legal,rule):
    equal = legal[median[legal]==median[legal].max()]
    if rule=="mean_tie":
        return equal[mean[equal].argmax()]
    stop = np.flatnonzero(np.diff(equal)>1)
    first = equal[:stop[0]+1] if len(stop) else equal
    return first[{"early":0,"middle":(len(first)-1)//2,"late":-1}[rule]]


def decide(raw,baseline,rule):
    values = rankdata(raw[0,:,0],axis=-1)/raw.shape[-1]
    med,mean = np.median(values,axis=0),values.mean(0)
    start = baseline["start"]-3
    legal = start+np.arange(61)
    pos = choose(med,mean,legal,rule)
    out = dict(baseline,point=int(pos+3))
    assert med[pos]==baseline["strength"]
    for gap in (1,3):
        out[f"extra{gap}"] = int(choose(med,mean,legal[abs(legal-pos)>=gap],rule)+3)
    if rule=="early":
        assert out==baseline
    return out


def run(work,path):
    assert __debug__ and g.digest(work/"lock.json")==LOCK and g.digest(work/"holdout.json")==DONE
    lock,done = [json.loads((work/f"{n}.json").read_bytes()) for n in ("lock","holdout")]
    assert done["lock"]==LOCK
    totals = defaultdict(Counter)
    for panel,seeds in SEEDS.items():
        records = checked(work,panel,(done if panel=="holdout" else lock)[panel])
        items = [(str(k),p,gap,k[-1]) for seed in seeds for k,_,p,gap in g.fixtures(seed)]
        sealed = {}
        for reverse in (False,True):
            for k,p,gap,kind in reversed(items) if reverse else items:
                raw = np.load(work/panel/(hashlib.sha256(k.encode()).hexdigest()+".npy"),allow_pickle=False)
                assert hashlib.sha256(raw.tobytes()).hexdigest()==records[k]["raw"]
                base = records[k]["full"]["G16"]
                pred = {r:decide(raw,base,r) for r in ("early","middle","late","mean_tie")}
                if reverse:
                    assert pred==sealed[k]
                    continue
                sealed[k] = pred
                for policy in ("fixed","two1","two3","refuse"):
                    paid = policy!="refuse" or base["strength"]>lock["dev"]["thresholds"]["G16"]
                    ref = measures(base,p,gap,kind,policy,paid)
                    for arm,q in pred.items():
                        v = measures(q,p,gap,kind,policy,paid)
                        assert all(v[f]==ref[f] for f in ("sent","marks","visible","coverage"))
                        c = totals[panel,kind,policy,arm]
                        c.update(n=1,moved=int(paid and q["point"]!=base["point"]))
                        c["both_visible"] += int(kind=="pair" and paid and
                            q["start"]<=p and p+gap<q["start"]+61)
                        for f in ("sent","marks","visible","coverage","exact","long_peak","both"):
                            c[f]+=v[f]
                        for f in ("exact","long_peak","both"):
                            c["gain_"+f]+=max(0,v[f]-ref[f])
                            c["lost_"+f]+=max(0,ref[f]-v[f])
        assert len(items)==len(sealed)==len(records)
    rows = [dict(version="16.1-post",panel=p,kind=k,mode="synthetic",arm=a,reference="early",
                 policy=b,status="EXPLORE",missing=0,**v) for (p,k,b,a),v in sorted(totals.items())]
    assert len(rows)==288
    write(path,rows)
    print(g.digest(path))


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))

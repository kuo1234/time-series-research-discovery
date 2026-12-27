"""Synthetic-only, post-seal diagnostics. No changes to sealed positions or scores."""
from collections import Counter
from pathlib import Path
import csv
import hashlib
import json
import sys
import numpy as np
from scipy.stats import rankdata
from run_gpu import SEEDS,g
from lock_gpu import checked


def diagnose(work,lockpin,donepin):
    rows = []
    for panel,seeds in SEEDS.items():
        final = panel=="holdout"
        path = work/("holdout.json" if final else "lock.json")
        assert g.digest(path)==(donepin if final else lockpin)
        records = checked(work,panel,json.loads(path.read_bytes())[panel])
        counts = {a:Counter() for a in ("G16","phase_mean","zero","wrong_offset")}
        for seed in seeds:
            for k,_,target,_ in g.fixtures(seed):
                if k[-1]!="single":
                    continue
                rec = records[str(k)]
                raw = np.load(work/panel/(hashlib.sha256(str(k).encode()).hexdigest()+".npy"))
                assert hashlib.sha256(raw.tobytes()).hexdigest()==rec["raw"]
                v = rankdata(raw[0,:,0],axis=-1)/raw.shape[-1]
                curves = dict(G16=np.median(v,axis=0),phase_mean=v.mean(0),zero=v[0],
                              wrong_offset=np.median([np.roll(x,i) for i,x in enumerate(v)],axis=0))
                for arm,z in curves.items():
                    pred = rec["full"][arm]
                    left = pred["start"]-3
                    p = pred["point"]-3
                    t = target-3
                    assert p==left+z[left:left+61].argmax()
                    visible = left<=t<left+61
                    equal = z[p]==z[t]
                    counts[arm].update(n=1,exact=int(p==t),outside=int(not visible),
                        lower=int(visible and not equal),tie_lost=int(visible and equal and p!=t),
                        top_tied=int(equal and pred["width"]>1),early1=int(p==t-1),
                        early2=int(p==t-2),late1=int(p==t+1),late2=int(p==t+2))
        for arm,c in counts.items():
            assert c["n"]==sum(c[k] for k in ("exact","outside","lower","tie_lost"))
            rows.append(dict(version="16.1",panel=panel,arm=arm,reference="G16",mode="synthetic",
                policy="single_fixed",missing=0,status="EXPLORE",**c))
    with (work/"gpu_plateau.csv").open("x",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(g.digest(work/"gpu_plateau.csv"))


if __name__=="__main__":
    diagnose(Path(sys.argv[1]),*sys.argv[2:])

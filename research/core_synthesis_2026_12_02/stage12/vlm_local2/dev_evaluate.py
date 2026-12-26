"""DEV2 exploratory readout, separate process after every selected profile has a seal."""
import csv
from collections import Counter,defaultdict
import os
import numpy as np
from dev_views import DATA,F,PROFILES,read,U
from score import Scorer


def main():
    seals = {}
    for st in PROFILES:
        p = F.ROOT/st/"seal.json"
        info = read(p)
        assert info["profile"]==st and info["n"]==224
        assert all(U.digest(p.parent/k)==v for k,v in info["files"].items())
        seals[st] = U.digest(p)
    U.save(DATA/"opened.json",profiles=seals)
    for k,h in read(DATA/"inputs.json")["hashes"].items():
        assert U.digest(DATA/k)==h
    sizes = {r["key"]:int(r["T"]) for r in csv.DictReader((DATA/"truth/roster.csv").open())}
    truth = defaultdict(list)
    for r in csv.DictReader((DATA/"truth/events.csv").open()):
        truth[r["key"]].append((int(r["start"]),int(r["end"])))
    summary,rows = defaultdict(Counter),[]
    for st in PROFILES:
        data = F.K.lines(F.ROOT/st/"predictions.jsonl")
        assert {v["key"] for v in data}==set(sizes) and len(data)==224
        for record in data:
            key = record["key"]
            y = np.zeros(sizes[key],int)
            for l,r in truth[key]:
                y[l:r] = 1
            s = Scorer(key,y)
            with np.load(DATA/st.split("_")[0]/(key+".npz")) as z:
                d = z["d"]
            for direction in U.SMOOTH:
                for alpha,bs in U.readout(U.smooth(d,direction),d,(),direction,{}).items():
                    group = record["readouts"][direction+"_"+alpha]
                    assert [b for b,_,_,_ in group]==[list(b) for b in bs]
                    assert all(len(a)==len(h)<=1 for _,_,a,h in group)
                    old = [b[2] for b in bs]
                    for arm in ("KEEP","M4","ADD1","HEIGHT"):
                        pts = [v[1] for v in group] if arm=="M4" else old
                        extra = [p for v in group for p in v[2 if arm=="ADD1" else 3]] if arm in ("ADD1","HEIGHT") else []
                        result = s.stats(old,pts,extra)
                        if arm!="M4":
                            assert not result["long_lost"] and not result["short_lost"]
                        rows.append(dict(profile=st,key=key,smooth=direction,alpha=alpha,arm=arm,**result))
                        if direction=="Bi" and alpha=="0.1":
                            summary[st+"_"+arm].update(result)
    p = DATA/"dev_results.csv"
    with p.open("x") as f:
        w = csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    U.save(DATA/"complete.json",scores=U.digest(p),summary=summary)
    for k,row in summary.items():
        print(k,*(row[x] for x in ("short_P","long_lost","n_extra","extra_normal")))


if __name__=="__main__":
    assert __debug__ and os.nice(0)==19 and os.environ["CUDA_VISIBLE_DEVICES"]==""
    main()

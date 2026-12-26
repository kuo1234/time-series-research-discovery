"""Score only the separately sealed M2 extension, never the original DEV2."""
from collections import Counter, defaultdict
import csv
import numpy as np
from second import D,F,U,ROOT
from score import Scorer


def main():
    base = D.DATA/"v0/M2"
    seal = D.read(ROOT/"seal.json")
    assert seal["base"]==U.digest(base/"seal.json")
    assert D.read(D.DATA/"inputs.json")["root"]==7622611
    for folder in (ROOT,base):
        manifest = D.read(folder/"seal.json")
        assert all(U.digest(folder/k)==v for k,v in manifest["files"].items())
    pred = F.K.lines(ROOT/"predictions.jsonl")
    old = {r["key"]:r["readouts"]["Bi_0.1"] for r in F.K.lines(base/"predictions.jsonl")}
    assert len(pred)==len(old)==224 and {r["key"] for r in pred}==set(old)
    for row in pred:
        k = row["key"]
        assert [(b["box"],b["ADD1"]) for b in row["parents"]]==[(b,a) for b,_,a,h in old[k]]
        for b in row["parents"]:
            l,r,p = b["box"]
            assert b["SEARCH1"]==(b["NEW"] or b["ADD1"])
            assert len(b["SEARCH1"])==len(b["HEIGHT"])<=1
            assert all(l<=x<r and x!=p for x in b["SEARCH1"]+b["HEIGHT"])
    U.save(D.DATA/"opened.json",seal=U.digest(ROOT/"seal.json"))
    for k,v in D.read(D.DATA/"inputs.json")["hashes"].items():
        assert U.digest(D.DATA/k)==v
    truth = defaultdict(list)
    with (D.DATA/"truth/events.csv").open() as f:
        for e in csv.DictReader(f):
            truth[e["key"]].append((int(e["start"]),int(e["end"])))
    stats = defaultdict(Counter)
    rows = []
    for row in pred:
        k,group = row["key"],row["parents"]
        y = np.zeros(len(np.load(D.DATA/"inputs"/(k+".npy"))),int)
        for l,r in truth[k]:
            y[l:r]=1
        sc = Scorer(k,y)
        pts = [b["box"][2] for b in group]
        for subset,selected in [("all",group),("matched",[b for b in group if b["ADD1"]]),
                                ("both_available",[b for b in group if b["ADD1"] and b["NEW"]])]:
            for arm in ("KEEP","ADD1","SEARCH1","HEIGHT","OLD_FIRST","HIGH","NEW"):
                extra = [x for b in selected for x in b.get(arm,[])]
                result = sc.stats(pts,pts,extra)
                assert not result["short_lost"] and not result["long_lost"]
                stats[subset+"/"+arm].update(result)
                rows.append(dict(key=k,subset=subset,arm=arm,**result))
    p = D.DATA/"scores.csv"
    with p.open("x") as f:
        w = csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    U.save(D.DATA/"complete.json",scores=U.digest(p),metrics=stats)
    for k,t in stats.items():
        print(k,*(t[x] for x in ["n_extra","short_P","extra_normal","both"]))


if __name__=="__main__":
    main()

"""Isolate M2 diagnostics after the four-profile run. Never rewrite receipts."""
from collections import Counter, defaultdict
import csv
import numpy as np
from dev_views import DATA, F, PROFILES, U, inspect, read, setup, series
from dev_audit import check_box, check_receipts
from score import Scorer


def main():
    opened = read(DATA/"opened.json")
    done = read(DATA/"complete.json")
    assert U.digest(DATA/"dev_results.csv")==done["scores"]
    history = defaultdict(dict)
    conflicts = defaultdict(set)
    totals = defaultdict(Counter)
    for st in PROFILES:
        root = F.ROOT/st
        seal = read(root/"seal.json")
        assert U.digest(root/"seal.json")==opened["profiles"][st]
        assert seal["utc"]<opened["utc"]<done["utc"]
        assert all(U.digest(root/k)==v for k,v in seal["files"].items())
        setup(st)
        used = Counter()
        for stage in U.STAGES:
            rows = F.K.lines(root/stage/"answers.jsonl")
            grouped = defaultdict(list)
            for r in rows:
                grouped[r["body"]].append(r)
            if st=="N0":
                conflicts[stage]={k for k,g in grouped.items() if len({x["answer"] for x in g})>1}
            totals[st]["duplicates"]+=len(rows)-len(grouped)
            totals[st]["affected"]+=len(conflicts[stage].intersection(grouped))
            if st.startswith("M2"):
                used.update(inspect(st,stage,True))
                _,ans = F.load(st,stage)
                sent,cached,attempts = check_receipts(ans,rows,history[stage])
                totals[st].update(sent=sent,cached=cached,attempts=attempts)
                assert not conflicts[stage].intersection(grouped)
            # Cache lookup in dev_views.send uses setdefault, i.e. first valid receipt.
            history[stage][st]={k:g[0] for k,g in grouped.items()}
        if st.startswith("M2"):
            assert used==seal["views"]
    for k,v in read(DATA/"inputs.json")["hashes"].items():
        assert U.digest(DATA/k)==v
    events = defaultdict(list)
    with (DATA/"truth/events.csv").open() as f:
        for row in csv.DictReader(f):
            events[row["key"]].append((int(row["start"]),int(row["end"])))
    metrics = defaultdict(Counter)
    for st in ("M2","M2_legacy"):
        records = F.K.lines(F.ROOT/st/"predictions.jsonl")
        by = {r["key"]:r["readouts"] for r in records}
        assert len(records)==len(by)==224
        for src in series(st):
            key = src[0]
            _,d,_ = F.K.load(src)
            y = np.zeros(len(d),int)
            for a,b in events[key]:
                y[a:b]=1
            sc = Scorer(key,y)
            for sm in U.SMOOTH:
                boxes = U.readout(U.smooth(d,sm),d,(),sm,{})["0.1"]
                group = by[key][sm+"_0.1"]
                assert [r[0] for r in group]==[list(b) for b in boxes]
                for r in group:
                    check_box(r)
                old = [b[2] for b in boxes]
                covered = {i for i,(a,b) in enumerate(sc.events) if any(l<b and a<r for l,r,p in boxes)}
                for name,col in (("KEEP",None),("ADD1",2),("HEIGHT",3)):
                    extra = [x for row in group for x in row[col]] if col else []
                    result = sc.stats(old,old,extra)
                    assert not result["long_lost"] and not result["short_lost"]
                    t = metrics[f"{st}/{sm}/{name}"]
                    t.update(result)
                    t.update(uncovered=len(sc.events)-len(covered),
                             uncovered_short=len(sc.groups["short"]-covered),
                             empty=sum(not y[l:r].any() for l,r,p in boxes))
    for k,t in metrics.items():
        st,sm,name = k.split("/")
        if sm=="Bi":
            assert all(t[x]==v for x,v in done["summary"][st+"_"+name].items())
        print(k,*(t[x] for x in ("short_N","short_P","single_P","two60_P","long_P","n_extra","extra_normal","both","uncovered","uncovered_short","empty")))
    print(dict(totals))
    out = DATA/"m2_review.json"
    assert not out.exists()
    counts = {k:{x:int(v) for x,v in t.items()} for k,t in metrics.items()}
    U.save(out,profiles=totals,metrics=counts,complete=U.digest(DATA/"complete.json"),
           excluded=["N0","N0_legacy"],status="DEV_ONLY")


if __name__=="__main__":
    main()

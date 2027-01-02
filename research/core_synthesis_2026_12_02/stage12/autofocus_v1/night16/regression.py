"""Reconcile original D0 windows, official inputs, parent frames and CTX events."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from native16 import HERE,io,opened,prev,require
from rel16 import handoff


def run(pin):
    lanes = opened(pin)
    import opening14 as op
    import score14, marks13
    book = op.load(prev.BOOK)
    pred = op.get(op.VP/"out/REAL_pred.json","a0d75e2940354e9b711d78ea2828ac7b6742214e289f6afa9bd6046824aa6519")["files"]
    origin = io.read(Path("../night10u/links.json"),prev.ORIGIN)
    links = io.read(Path("../night11/links.json"),prev.LINKS)
    files = io.read(HERE/"outside/sealed.json",lanes["outside"])["files"]
    counts,paid,hits = Counter(),Counter(),Counter()
    peak = 0
    for k,_,y,meta,d0,_ in op.cases(book):
        row = book["rows"][k]
        x = op.blind(book,k)
        detail = io.read(HERE/f"outside/{k}.json",files[k]["meta"])
        require(handoff(x)==detail["handoff"] and x["boxes"].tolist()==meta["boxes"],"parent")
        if row["clean"]:
            require(not y.any(),"clean")
            continue
        lab = op.array(op.VP/"private/REAL/labels"/(row["key"]+".npz"),row["truth"])
        require(np.array_equal(y,lab["y"]) and int(lab["w"])==lab["w"]>0,"official inputs")
        require(origin[links[k][1]]["D"]==d0,"centers")
        windows,status = marks13.old_windows(row["key"],x,d0,pred)
        require(status=="ok" and io.encode(windows)==io.encode(row["windows"]),"D0 replay")
        counts.update(op.baseline(y,meta["boxes"],d0))
        counts["windows_checked"] += 1
        prev.supplement(y,detail,meta)
        start = detail["first"]
        peak += int(y[start:start+61].any())
        single = y & ~np.r_[False,y[:-1]] & ~np.r_[y[1:],False]
        for n in (1,3,5):
            marks = detail["output"][f"CTX/{n}"]["marks"]
            paid[n] += len(marks)
            hits[n] += int(single[marks].sum())
    require(counts==op.EXPECTED and peak==296 and paid=={1:1750,3:5250,5:8750}
            and hits=={1:52,3:168,5:268},"historical counts")
    print("BASELINE",dict(counts),peak,dict(paid),dict(hits))


if __name__=="__main__":
    run(sys.argv[1])

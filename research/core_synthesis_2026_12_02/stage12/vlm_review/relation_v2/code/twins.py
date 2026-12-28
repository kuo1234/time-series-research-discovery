"""Counterfactual image-only challenge. Never count forced frames as detector results."""
from pathlib import Path
import os
import sys
from hashlib import sha256

import numpy as np
from legacy import load, require, write
from visual import enqueue


def groups(seed, repeats):
    # Different parents for different group IDs. Time reversal is a group-level coin.
    rng = np.random.default_rng(seed)
    for rep in range(repeats):
        for family in range(6):
            for g,(lo,hi) in enumerate([(1,1),(2,4),(5,59),(60,239)]):
                gap = int(rng.integers(lo,hi+1))
                w1,w2 = ((1,1),(3,9),(21,60),(60,1))[(family+g+rep)%4]
                p = 120
                b = p+1+gap
                t = np.arange(b+w2+112)
                phase = rng.uniform(0,2*np.pi)
                period = rng.uniform(15,48)
                noise = rng.normal(0,.09,len(t))
                base = [np.zeros(len(t)),.6*np.sin(2*np.pi*t/period+phase),
                        .8*t/len(t),.5*(t>p-gap//2),
                        .4*np.sin(.03*t+phase)+.2*np.sin(.49*t),
                        noise*(.5+2*t/len(t))][family]+noise
                sign = int(rng.choice([-1,1]))
                first = base.copy()
                first[p-w1+1:p+1] += sign*.9
                first[p] += sign*.7
                new = first.copy()
                new[b:b+w2] += sign*.9
                new[b] += sign*.7
                same = new.copy()
                same[p+1:b] += sign*.88
                fix = base+(new-first)
                require(np.array_equal(new[:p+1],same[:p+1]) and
                        np.array_equal(new[b:],same[b:]),"peak mismatch")
                # First candidate contains the second peak. Distractor is on the opposite side.
                starts = [b-int(rng.integers(0,min(gap,4)+1)),p-w1-18]
                flip = bool(rng.integers(2))
                swap = bool(rng.integers(2))
                i = int(swap)
                starts = starts[::-1] if swap else starts
                if flip:
                    starts = [len(t)-s-5 for s in starts]
                group = f"{seed}-{rep}-{family}-{g}"
                meta = dict(group=group,family=family,gap=gap,widths=[w1,w2],target=i,
                            span=w1+gap+w2,flip=flip)
                plan = dict(n=len(t),parents=[[0,len(t),len(t)-1-p if flip else p]],
                            pool=[dict(i=0,starts=starts)],k=1)
                for name,x in (("NEW",new),("SAME",same),("FIX",fix),("BG",first)):
                    key = sha256(f"REL2|{group}|{name}".encode()).hexdigest()[:24]
                    yield key,x[::-1] if flip else x,plan,dict(meta,kind=name)


def prepare(seed,repeats,out,truth):
    require(repeats>=1 and not truth.resolve().is_relative_to(out.resolve()),"separate labels")
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    queue,labels = [],{}
    for k,x,plan,meta in groups(seed,repeats):
        require(k not in labels,"collision")
        labels[k] = meta
        enqueue(x,plan,k,"pair",out,queue)
    queue.sort(key=lambda r:(r["key"],r["arm"],r["view"]))
    print("PRIVATE TRUTH",write(truth,labels))
    print("PRIVATE QUEUE",write(out/"queue.json",dict(kind="pair",queue=queue)))


def evaluate(pred,pin,truth,truth_pin,out):
    decisions = load(pred,pin)["readings"]
    labels = load(truth,truth_pin)
    seen = set()
    rows,pairs = [],{}
    for t in decisions:
        key,a = t["key"],t["arm"]
        require((key,a) not in seen and t["i"]==0 and key in labels,"wrong item")
        seen.add((key,a))
        r = labels[key]
        j = r["target"]
        expected = [r["kind"] if v==j else "BG" for v in (0,1)]
        views = t["reading"]["pairs"]
        q = t["reading"]["agreed"]
        rows.append(dict(**r,arm=a,views=views,answer=q,exact=q==expected,
                         label_only=int(views[0]==views[2] and views[1]==views[3]),
                         panel_only=int(views[0]==views[1] and views[2]==views[3])))
        if a=="true":
            pairs.setdefault(r["group"],{})[r["kind"]] = dict(
                exact=q==expected, false_new=bool(q and "NEW" in q),
                target=q[j] if q else "SPLIT")
    require(seen=={(k,a) for k in labels for a in ("true","plain","sham")},"missing view")
    for v in pairs.values():
        require(set(v)=={"NEW","SAME","FIX","BG"},"missing sibling")
        v["both"] = v["NEW"]["exact"] and v["SAME"]["exact"]
    print("PRIVATE PAIR SCORE",write(out,dict(prediction=pin,truth=truth_pin,rows=rows,pairs=pairs)))


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1]=="prepare":
        seed,reps,out,truth = sys.argv[2:]
        prepare(int(seed),int(reps),Path(out),Path(truth))
    elif sys.argv[1]=="score":
        p,h,t,g,o = sys.argv[2:]
        evaluate(Path(p),h,Path(t),g,Path(o))
    else:
        raise SystemExit("prepare SEED REPS DIR TRUTH | score PRED PIN TRUTH PIN OUT")

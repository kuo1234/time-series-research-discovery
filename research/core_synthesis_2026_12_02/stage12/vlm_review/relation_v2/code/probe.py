"""Balanced five-position positive and refusal controls, independent of M2 selection."""
import os
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
from legacy import load, require, write
from visual import enqueue


def prepare(seed,repeats,out,truth):
    require(repeats>=1 and not truth.resolve().is_relative_to(out.resolve()),"separate labels")
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    rng = np.random.default_rng(seed)
    queue, labels = [], {}
    t = np.arange(13)
    for family in range(6):
        for k in range(4*repeats):
            noise = rng.normal(0,.09,len(t))
            phase = rng.uniform(0,2*np.pi)
            x = [np.zeros(13),.55*np.sin(.8*t+phase),.08*t,.6*(t>=6),
                 .6*np.sin(.35*t+phase)+.15*np.sin(1.3*t),noise*t/6][family]+noise
            delta = (1 if k%2 else -1)*(.55 if k%4<2 else 1.25)
            group = f"{seed}-{family}-{k}"
            for name,indices in [(str(i),[4+i]) for i in range(5)]+[
                    ("none",[]),("before",[3]),("after",[9]),("multiple",[4,8])]:
                y = x.copy()
                for i in indices:
                    y[i] += delta
                key = sha256(f"probe|{group}|{name}".encode()).hexdigest()[:24]
                require(key not in labels, "duplicate item")
                labels[key] = dict(group=group,family=family,variant=name,delta=delta)
                # One diagnostic grid. Never use this artificial plan for allocation.
                plan = dict(n=13,parents=[[0,13,0]],pool=[dict(i=0,starts=[4])],k=1)
                enqueue(y,plan,key,"point",out,queue)
    queue.sort(key=lambda q:(q["key"],q["view"]))
    print("PRIVATE TRUTH",write(truth,labels))
    print("PRIVATE QUEUE",write(out/"queue.json",dict(kind="probe",queue=queue)))


def evaluate(pred,pin,truth,truth_pin,out):
    readings = load(pred,pin)["readings"]
    labels = load(truth,truth_pin)
    require(len(readings)==len(labels) and {t["key"] for t in readings}==labels.keys(),"roster")
    rows = []
    for item in readings:
        r = labels[item["key"]]
        name = r["variant"]
        for mode in ("two","four"):
            offset,reason = item["reading"][mode]
            rows.append(dict(**r,mode=mode,offset=offset,reason=reason,
                             exact=(offset==int(name)) if name.isdigit() else None,
                             false_pick=(offset is not None) if not name.isdigit() else None))
    print("PRIVATE PROBE SCORE",write(out,dict(prediction=pin,truth=truth_pin,rows=rows)))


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

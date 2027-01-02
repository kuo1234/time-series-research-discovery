"""Separate, non-deployable, fixed-cost batch inspection. Never feeds a score curve."""
import argparse
import hashlib
import heapq
from pathlib import Path
import time
from seal14 import get, preflight, io13

LINKS = "595afcedf47e733aa2629e98f4a9ae72a25b664996508cd45a13938c265ed3b1"


def allocate(capacity, demand, limit, reserve=0):
    """Capped highest averages, equal priorities broken by a frozen opaque-key permutation."""
    if (capacity.keys()!=demand.keys() or min(limit,reserve)<0
            or any(c<0 for c in capacity.values()) or any(w<0 for w in demand.values())):
        raise ValueError("invalid budget")
    slots = {k:min(reserve,c) for k,c in capacity.items()}
    remain = min(sum(capacity.values()),limit)-sum(slots.values())
    if remain<0:
        raise ValueError("reserve exceeds budget")
    queue = []
    def enqueue(k):
        if slots[k]<capacity[k]:
            ratio = max(1,demand[k])/(1+slots[k]-reserve)
            tie = hashlib.sha256(("14/"+k).encode()).digest()
            heapq.heappush(queue,(-ratio,tie,k))
    for k in slots:
        enqueue(k)
    for _ in range(remain):
        _,_,key = heapq.heappop(queue)
        slots[key] += 1
        enqueue(key)
    return slots


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("seal")
    p.add_argument("roster",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--stage",action="store_true",
                   help="trusted staging only: roster is NIGHT11 links.json, out is a new anonymous list")
    p.add_argument("--roster-sha")
    a = p.parse_args()
    files = preflight(a.root,a.seal)
    if a.stage:
        pairs = get(a.roster,LINKS)
        if set(pairs)!=set(files):
            raise ValueError("roster mismatch")
        ids = sorted(k for k,(folder,_) in pairs.items() if folder=="night10u")
        if len(ids)!=350 or len({pairs[k][1] for k in ids})!=350:
            raise ValueError("need exactly 350 unique cases")
        print("ROSTER",io13.write(a.out,ids))
        return
    keys = get(a.roster,a.roster_sha)
    if len(keys)!=350 or len(set(keys))!=350 or not set(keys)<=set(files):
        raise ValueError("roster")
    rows = {}
    for k in keys:
        meta = get(a.root/"meta"/f"{k}.json",files[k]["meta"])["short"]
        rows[k] = dict(n=meta["n"],peaks=meta["supply"],strict=meta["dynamic_n"],
                       capacity=len(meta["batch_prefix"]))
    cap = {k:v["capacity"] for k,v in rows.items()}
    fixed = {k:min(25,n) for k,n in cap.items()}
    budget = sum(fixed.values())
    plans = {"fixed":fixed}
    for rule,floor in [("n",0),("peaks",0),("peaks",3),("strict",3)]:
        demand = {k:v[rule] for k,v in rows.items()}
        plans[f"{rule}_{floor}"] = allocate(cap,demand,budget,floor)
    if any(sum(q.values())!=budget for q in plans.values()):
        raise ValueError("unequal batch spend")
    print("BATCH",io13.write(a.out,dict(cpu=a.seal,roster=a.roster_sha,limit=8750,
          spend=budget,counts=plans,rows=rows,at=time.time())))


if __name__=="__main__":
    main()

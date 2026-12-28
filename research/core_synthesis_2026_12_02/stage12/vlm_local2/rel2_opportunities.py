"""Exposed series only. Distinct opportunities before and after frame selection."""
import csv,json,sys,os
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from legacy import load,events

assert __debug__ and os.nice(0)==19
old,truth=map(Path,sys.argv[1:])
roster=sorted(r["key"] for r in csv.DictReader((old/"private/cpu/roster.csv").open()) if r["split"]=="u")
real=load(old/"private/h.json","02551b5b29312ebbaf6002222fb73293042a710fec0eeef42f8c7c0751c64300")
dev=old/"dev/private"
rows=[]
for stage,name,pin in [("H","h","169831fa449a30b2b98d0ebf31f6408c312186938bc05023db62b865735e63fa"),
                       ("DEV1","dev1","5b76777792cb476f0f551f7563fd58315f1ad52866c225f5dedcad504920963c")]:
    for case in load(Path("private")/(name+".pred"),pin)["cases"]:
        k=case["key"]
        y=np.load((truth if stage=="H" else dev)/(k+".npy"))
        ids,lens=events(y)
        parents=case["parents"]
        primary={ids[p] for l,r,p in parents}-{0}
        short={e for e,n in lens.items() if n<=60}
        covered=[set(ids[l:r])-{0} for l,r,p in parents]
        union=set().union(*covered)
        starts=np.flatnonzero(np.diff(np.r_[0,y.astype(int)])==1)
        pairs=Counter()
        for i in range(1,len(starts)):
            gap=starts[i]-starts[i-1]-lens[i]
            if i in short and i+1 in short and gap<240:
                pairs["gap1" if gap==1 else "gap2_4" if gap<=4 else "gap5_59" if gap<60 else "gap60_239"]+=1
                pairs["same" if any({i,i+1}<=v for v in covered) else "cross" if {i,i+1}<=union else "outside"]+=1
        groups={}
        if stage=="DEV1":
            plan=case["plan"]
            groups["pool"]=plan["pool"]
            groups["fixed"]=plan["pool"][:plan["k"]]
        else:
            groups["F"]=[dict(i=int(i),points={a[i] for a in case["arms"].values() if i in a}) for i in case["arms"]["HEIGHT"]]
            if k in real and case["mode"]=="Bi":
                groups["REAL3_pool"]=real[k]["fresh"]["pool"]
        for arm,group in groups.items():
            available=set()
            counts=Counter()
            for t in group:
                i=t["i"]
                p=ids[parents[i][2]]
                options=[{ids[x] for x in t["points"]}] if "points" in t else [set(ids[x:x+5]) for x in t["starts"]]
                choices=set.union(*options)-{0}
                available.update(choices)
                counts["long_and_short"]+=bool(choices&short and choices-short)
                counts["same_long"]+=int(lens[p]>60 and p in choices)
                counts["repair"]+=int(not p and bool((choices&short)-primary))
                if p and (covered[i]&short)-primary:
                    counts["second_"+str(sum(bool((s&short)-primary) for s in options))]+=1
            rows.append(dict(stage=stage,panel=case["mode"]+"_0.1",file_id=k if stage=="DEV1" else f"F{roster.index(k):03}",arm=arm,
                short=len(short),covered_short=len(union&short),unhit_short=len((union&short)-primary),
                available_short=len((available&short)-primary),frames=len(group),
                **{a:counts[a] for a in "long_and_short same_long repair second_0 second_1 second_2".split()},
                **{a:pairs[a] for a in "gap1 gap2_4 gap5_59 gap60_239 same cross outside".split()}))
f=pd.DataFrame(rows)
f.to_csv("public/opportunities.csv",index=False)
print(f.groupby(["stage","panel","arm"]).sum(numeric_only=True).to_string())

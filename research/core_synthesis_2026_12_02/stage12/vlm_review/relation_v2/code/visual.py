"""Prepare/collect private image tasks offline. This module never sends a request."""
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import os
import sys

import numpy as np
from blind import factorial, protected, valid
from legacy import digest, load, require, supply, write
from prepare import fingerprint as digest_array, verify
from protocol import point, relation
from views import POINT_PROMPT, marker, render

BRIDGE = ("The vertical dashed line, when present, marks a suggestion which can be wrong. "
          "Locate X and Y by their labels. For each shaded region judge whether there is "
          "a distinct departure separated by a return toward background (NEW), a correction "
          "to a missed departure (FIX), continuation of the suggested event (SAME), "
          "background (BG), or insufficient evidence (UNCLEAR). Without a marker use NEW "
          "for a distinct departure. Return exactly two codes in X then Y order.")
LETTERS = [[0,1,2,3,4],[2,3,4,0,1]]
AB = list(product((0,1),repeat=2))


def point_status(values):
    require(len(values) in (2,4), "point views")
    coords = [point(text,order) for text,order in values]
    if None not in coords and len(set(coords))==1:
        return coords[0],"agree"
    if all(x is None for x in coords):
        names = {text.strip() for text,_ in values}
        return None, "abstain_"+next(iter(names)) if len(names)==1 else "abstain_mixed"
    return None,"mixed" if None in coords else "disagree"


def draw_pair(x, plan, row, arm, label_swap, panel_swap, path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    l,r,p = plan["parents"][row["i"]]
    l,r = max(0,l-6),min(len(x),r+6)
    starts = row["starts"]
    fig = plt.figure(figsize=(12,6),dpi=120)
    top = fig.add_subplot(211)
    line, = top.plot(range(l,r),x[l:r],color="#213b55",lw=1.1)
    line.get_path().should_simplify = False
    top.set_xlim(l-.5,r-.5)
    anchor = p if arm=="true" else marker(plan,row) if arm=="sham" else None
    if anchor is not None:
        top.axvline(anchor,ls="--",color="#ce4d21",lw=1.5)
    top.set_axis_off()
    for slot,s in enumerate(starts):
        glyph = "XY"[slot ^ label_swap]
        top.axvspan(s-.5,s+4.5,alpha=.18,color="#047d80")
        top.text(s+2,1.01+.08*slot,glyph,ha="center",transform=top.get_xaxis_transform())
        ax = fig.add_subplot(223+(slot ^ panel_swap))
        ax.plot(range(13),x[s-4:s+9],"o-",color="#213b55",lw=2)
        ax.axvspan(3.5,8.5,alpha=.18,color="#047d80")
        ax.set_ylim(*top.get_ylim())
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(glyph)
    fig.subplots_adjust(top=.89,bottom=.13,hspace=.32)
    fig.savefig(path)
    plt.close(fig)


def enqueue(x,plan,key,kind,out,queue):
    """kind = point, pair, both. Only opaque keys are used in metadata."""
    def add(row,arm,view,order,prompt,draw):
        path = out/f"{len(queue):08d}.png"
        draw(path)
        pin = digest(path)
        request = sha256((prompt+"\n"+pin).encode()).hexdigest()
        queue.append(dict(key=key,i=row["i"],arm=arm,view=view,order=order,
                          image=path.name,png_sha=pin,prompt=prompt,request=request))
    for row in plan["pool"]:
        row["sham_ok"] = marker(plan,row) is not None
        if kind in ("both","point"):
            for j,s in enumerate(row["starts"]):
                for rev,shift in AB:
                    # Reverse time, holding displayed letter positions fixed.
                    order = LETTERS[shift]
                    physical = [4-v if rev else v for v in order]
                    shown = x[s-4:s+9]
                    require(len(shown)==13,"crop")
                    def draw(path):
                        render(shown[::-1] if rev else shown,
                               {"parents":[[0,13,0]]},{"i":0,"starts":[4]},
                               "micro0",order,path)
                    add(row,"micro"+str(j),2*rev+shift,physical,POINT_PROMPT,draw)
        if kind in ("both","pair"):
            for arm in ("true","plain","sham"):
                if arm=="sham" and not row["sham_ok"]:
                    continue
                for tag,panel in AB:
                    def draw(path):
                        draw_pair(x,plan,row,arm,tag,panel,path)
                    add(row,arm,2*tag+panel,[tag,1-tag],BRIDGE,draw)


def prepare(index,pin,kind,out):
    require(kind in ("both","point","pair"),"kind")
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    queue,plans = [],{}
    shared = {}
    for t in load(index,pin):
        require(set(t)=={"file","sha256","key","mode"} and t["mode"] in ("Bi","CAP240"),"index")
        k = t["key"]
        require(k and "/" not in k and ":" not in k,"key")
        key = t["mode"]+":"+k
        require(key not in plans,"duplicate")
        path = index.parent/t["file"]
        require(digest(path)==t["sha256"],"npz")
        with np.load(path,allow_pickle=False) as z:
            require(set(z.files)=={"trace","d","parents"},"blind arrays")
            require(z["parents"].ndim==2 and z["parents"].shape[1]==3 and
                    z["parents"].dtype.kind in "iu","parent shape")
            x,d,parents = z["trace"],z["d"],z["parents"].tolist()
        require(x.shape==d.shape and np.isfinite(x).all(),"trace")
        pair = (digest_array(x,"<f8"),digest_array(d,"<f8"))
        require(shared.setdefault(k,pair)==pair,"direction changed trace or raw M2")
        hashes = verify(d,t["mode"],parents)
        plan = supply(d,parents)
        plans[key]=dict(plan=plan,hashes=hashes)
        enqueue(x,plan,key,kind,out,queue)
    require(plans and {k.split(":")[1] for k in plans if k.startswith("Bi:")} ==
            {k.split(":")[1] for k in plans if k.startswith("CAP240:")},"paired roster")
    print("PRIVATE QUEUE",write(out/"queue.json",dict(index=pin,kind=kind,plans=plans,queue=queue)))


def decode(path,pin,answers,answer_pin):
    data = load(path,pin)
    lookup = {}
    for a in load(answers,answer_pin):
        require(a["request"] not in lookup and a["status"]==200 and a["finish"]=="stop","receipt")
        lookup[a["request"]] = a["answer"]
    require(lookup.keys()=={q["request"] for q in data["queue"]},"answer coverage")
    groups = {}
    for q in data["queue"]:
        h = digest(path.parent/q["image"])
        require(q["png_sha"]==h and
                sha256((q["prompt"]+"\n"+h).encode()).hexdigest()==q["request"],"view seal")
        values = groups.setdefault((q["key"],q["i"],q["arm"]),[])
        require(len(values)==q["view"],"order")
        values.append((lookup[q["request"]],q["order"]))
    decoded = {}
    for k,values in groups.items():
        require(len(values)==4,"incomplete group")
        if k[2].startswith("micro"):
            decoded[k] = dict(two=point_status(values[:2]),four=point_status(values),
                              offsets=[point(t,o) for t,o in values])
        else:
            pairs = [relation(t,o) for t,o in values]
            decoded[k] = dict(pairs=pairs, agreed=pairs[0] if len(set(pairs))==1 else None)
    return data,decoded


def collect(path,pin,answers,answer_pin,stage,out):
    data,readings = decode(path,pin,answers,answer_pin)
    require((stage in ("PAIR","PROBE") and data["kind"]==stage.lower()) or
            (stage in ("DEV2","CONF","SYN_PIPE") and data["kind"] in ("point","both")), "stage")
    if stage in ("PAIR","PROBE"):
        result = [dict(key=k,i=i,arm=a,reading=v) for (k,i,a),v in readings.items()]
        print("PRIVATE",stage,write(out,dict(queue=pin,answers=answer_pin,readings=result)))
        return
    cases = []
    for key,rec in data["plans"].items():
        mode,k = key.split(":")
        plan = rec["plan"]
        votes,detail = {},{}
        for row in plan["pool"]:
            i = row["i"]
            rel = {a:readings.get((key,i,a)) for a in ("true","plain","sham")}
            pts = [readings[key,i,"micro"+str(j)] for j in range(2)]
            votes[i] = {a:v["agreed"] if v else None for a,v in rel.items()}
            votes[i]["offset"] = [v["four"][0] for v in pts]
            detail[i] = dict(rel=rel,points=pts)
        arms,orders = factorial(plan,votes)
        if data["kind"]=="point":
            arms = {k:v for k,v in arms.items() if k in ("true_000","true_001","CENTER","HASH")}
            orders = {}
        else:
            arms.pop("MICRO2_L61")
        two = {}
        for row in plan["pool"][:plan["k"]]:
            i,j = row["i"],row["base"]
            offset = detail[i]["points"][j]["two"][0]
            two[i] = row["hi"][j] if offset is None else row["starts"][j]+offset
        arms["MICRO2"] = two
        arms["MICRO4"] = arms["true_001"]
        for name in ("MICRO2","MICRO4"):
            arms[name+"_L61"] = protected(plan["n"],plan["parents"],arms["true_000"],arms[name])
        for xs in arms.values():
            valid(plan["n"],plan["parents"],xs,plan["k"])
        cases.append(dict(key=k,mode=mode,arms=arms,detail=detail,orders=orders,
                          parents=plan["parents"],n=plan["n"],plan=plan,hashes=rec["hashes"]))
    print("PRIVATE PRED",write(out,dict(stage=stage,queue=pin,answers=answer_pin,cases=cases)))


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1]=="prepare":
        index,pin,kind,out = sys.argv[2:]
        prepare(Path(index),pin,kind,Path(out))
    elif sys.argv[1]=="collect":
        q,pin,a,ap,stage,out = sys.argv[2:]
        collect(Path(q),pin,Path(a),ap,stage,Path(out))
    else:
        raise SystemExit("prepare INDEX PIN point|both|pair DIR or collect QUEUE PIN ANSWERS PIN STAGE OUT")

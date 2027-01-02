"""Single-file blind adapter. NPZ inputs and returned arrays/logs are private.
Scientific scoring, cache validation, seals and publication belong to the host runner.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from core27 import score, route, projection, SIX
from patches27 import Grid, WIDTHS, scan, pick, match, discover, interior
from swap27 import regions, zoom_votes, zoom_replay, factorial

TASKS = ("P27_P","P27_Z","AB","R27","D27_R","D27_Z")


def execute(task,data):
    x = score(data["W_RX"])
    n = len(x)
    log,out = {},{}
    if task=="P27_P":
        return projection(data["HALF_WIDE"],data["HALF_SET"],data["CROSS"],data["J14"])
    if task=="P27_Z":
        offers = {(w,k):data[f"z{w}_{k}"] for w in (15,30,60) for k in ("image","old","shift")}
        replay = zoom_replay(data["J14"],x,data["historical_lock"],offers)
        for group,d in replay.items():
            for (w,k),(changed,paid,steps) in d.items():
                name = f"{group}_{w}_{k}"
                out[name],log[name] = changed,dict(paid=paid,steps=steps)
    elif task=="R27":
        views = [(data[f"q{w}"],data[f"key{w}"]) for w in (240,960)]
        for m in ("main","binary","shift"):
            name = "R27" if m=="main" else "R27_"+m
            choice,out[name],peaks = route(data,*views,mode=m)
            log[name] = dict(choice=choice,peaks=peaks)
    elif task in ("D27_R","D27_Z"):
        base = x if task=="D27_R" else score(data["J14"],n)
        for code in SIX:
            if task=="D27_R":
                offers,agree = regions([data[k] for k in ("J14","RX","RMS","MORPH")],x,code)
            else:
                offers,agree = zoom_votes(data["z30_image"],data["z15_image"],n)
            log[code] = dict(offers=offers,agree=agree)
            parts = factorial(base,x,data["fixed"],data["parents"],offers,agree,code)
            for tag,d in zip(("natural","matched","random"),parts):
                for key,(m,paid,steps) in d.items():
                    name = code+"_"+tag+"_"+("_".join(key) if isinstance(key,tuple) else key)
                    out[name],log[name] = m,dict(paid=paid,steps=steps)
    elif task=="AB":
        grids = {(w,a):Grid(n,w,data[f"start{w}_{a}"],data[f"l4_{w}_{a}"])
                 for w in (60,240,960) for a in (0,1)}
        pool = {}
        for length in WIDTHS:
            rows,meta = scan(grids,length)
            log[str(length)] = dict(meta=meta,scorable={m:len(q) for m,q in rows.items()},
                                    eligible={m:sum(s.strength>=.95 for s in q) for m,q in rows.items()})
            for mode,items in rows.items():
                pool.setdefault(mode,[]).extend(items)
        selected = {mode:pick(q) for mode,q in pool.items()}
        for mode in ("random","baseline"):
            selected[mode],ok = match(pool["joint"],selected["joint"],x,mode)
            log["matched_"+mode] = ok
        for mode,items in selected.items():
            suffix = "" if mode=="joint" else "_"+mode
            out["A27"+suffix],payments = discover(x,data["S"],data["fixed"],data["parents"],items)
            z,lead,back = interior(x,items)
            out["B27"+suffix] = z
            log["ab_"+mode] = dict(segments=[vars(u) for u in items],payments=payments,
                                   nominated=lead,fallback=back)
        for control in ("whole","peak"):
            _,other,_ = interior(x,selected["joint"],control)
            main = log["ab_joint"]["nominated"]
            sizes = [min(len(a),len(b)) for a,b in zip(main,other)]
            for mode in ("quarters",control):
                name = f"B27_{control}_{mode}"
                out[name],lead,back = interior(x,selected["joint"],mode,caps=sizes)
                log[name] = dict(nominated=lead,fallback=back)
        accepted = [i for i,_,tag in log["ab_joint"]["payments"] if tag=="paid"]
        added = [q for q in selected["joint"] if any(q.start<=i<q.start+q.width for i in accepted)]
        out["A27_then_B"],lead,back = interior(out["A27"],added,external_only=True)
        log["A27_then_B"] = dict(nominated=lead,fallback=back)
    else:
        raise ValueError("unknown task")
    return out,log


def encode(value):
    if isinstance(value,np.ndarray):
        return value.tolist()
    if isinstance(value,np.generic):
        return value.item()
    raise TypeError(type(value))


def inputs(task):
    keys = {"W_RX"}
    if task=="P27_P":
        return keys | {"J14","HALF_WIDE","HALF_SET","CROSS"}
    if task=="P27_Z":
        return keys | {"J14","historical_lock"} | {
            f"z{w}_{k}" for w in (15,30,60) for k in ("image","old","shift")}
    if task=="R27":
        return keys | set("q240 q960 key240 key960 S RES RX RMS MORPH".split())
    keys.update(("fixed","parents","J14"))
    if task=="AB":
        keys.remove("J14")
        return keys | {"S"} | {f"{p}{w}_{a}" for p in ("start","l4_")
                               for w in (60,240,960) for a in (0,1)}
    if task=="D27_R":
        return keys | {"RX","RMS","MORPH"}
    if task=="D27_Z":
        return keys | {"z30_image","z15_image"}
    raise ValueError("task")


def run(task,src,dst):
    # One local checkpoint, no recursive discovery, no pickle or data-dependent filenames.
    with np.load(src,allow_pickle=False) as inp:
        allowed = inputs(task)
        if len(inp.files)!=len(allowed) or set(inp.files)!=allowed:
            raise ValueError("one blind task per NPZ, exact allowlist required")
        data = {k:inp[k] for k in inp.files}
    n = len(score(data["W_RX"]))
    for k in ("S","J14","HALF_WIDE","HALF_SET","CROSS","RES","RX","RMS","MORPH"):
        if k in data:
            score(data[k],n)
    out,log = execute(task,data)
    raw = json.dumps(log,default=encode,sort_keys=True,allow_nan=False).encode()
    with Path(dst).open("xb") as f:
        np.savez(f,**out,private_log=np.frombuffer(raw,dtype=np.uint8))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task",choices=TASKS)
    cli.add_argument("input",type=Path)
    cli.add_argument("output",type=Path)
    args = cli.parse_args()
    run(args.task,args.input,args.output)

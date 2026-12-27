"""Score-side lab adapter. All outputs are private until separately aggregated."""
import argparse
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
from curves14 import RANK, alarm_views, threshold, r
from deps14 import HERE, digest, io13
from seal14 import preflight, manifest, get
from batch14 import LINKS

ROOT = HERE.parent
sys.path[:0] = [str(ROOT/p) for p in ("night13","night12","night11","scorecache02")]
import alarm13
import score12
from judge13 import native
from score13 import ORIGIN, TRUTH, UPSTREAM


def alarms(y,curves,meta,d0):
    truth = alarm13.Truth(y,d0)
    result = {}
    for mode in ("Bi","CAP240"):
        views = alarm_views(curves,mode)
        base = views["M2"]
        original = base>threshold(base)
        if mode=="Bi" and r.runs(original).tolist()!=meta["boxes"]:
            raise ValueError("M2 regression")
        k,count = int(original.sum()),len(r.runs(original))
        refs = {a:truth.measure(base,base>threshold(base,a)) for a in (.1,.01,.001)}
        rows = {}
        for arm,v in views.items():
            for alpha in (.1,.01,.001):
                row = truth.measure(v,v>threshold(v,alpha))
                rows[f"{arm}/alpha{alpha}"] = truth.compare(refs[alpha],row)
            m = alarm13.top(v,k)
            rows[arm+"/points"] = truth.compare(refs[.1],truth.measure(v,m))
            blend,keep,w = alarm13.equal_boxes(base,v,m,k,count)
            if keep.sum()!=k or len(r.runs(keep))!=count:
                raise ValueError("budget")
            rows[arm+"/boxes_points"] = dict(truth.compare(refs[.1],truth.measure(blend,keep)),weight=w)
        for parent,child,alias in [("C_LONG","C_JOINT","P0"),("P1_CORE","J14","J14")]:
            before = views[parent]
            cut = threshold(before)
            ref = truth.measure(before,before>cut)
            for key in (child,alias+"_KEEP",alias+"_ROLL"):
                v = views[key]
                rows[key+"/parent_cut"] = truth.compare(ref,truth.measure(v,v>cut))
                rows[key+"/parent_mask"] = truth.compare(ref,truth.measure(v,before>cut))
            # Evaluate exactly the same issued positions under each readout.
            which = "strong" if alias=="P0" else "mix"
            pts = meta["short"]["ranked"][which]
            flows = {}
            for key in (parent,child,alias+"_KEEP",alias+"_ROLL"):
                v = views[key]
                t = threshold(v)
                m = v>t
                pp = set(int(i+v[i:j].argmax()) for i,j in r.runs(m))
                flows[key] = [[int(p),float(v[p]-cut),float(v[p]-t),bool(m[p]),p in pp] for p in pts]
            rows[alias+"/private_flow"] = flows
        for key,drops in meta["veto"][mode].items():
            mask = original.copy()
            for l,h in drops:
                if h-l>60 or not mask[l:h].all() or (l and mask[l-1]) or (h<len(mask) and mask[h]):
                    raise ValueError("veto geometry")
                mask[l:h] = False
            rows[key+"/veto"] = truth.compare(refs[.1],truth.measure(base,mask))
        result[mode] = rows
    return result


def localization(y,meta,d0,quota):
    y = np.asarray(y,dtype=bool)
    edges = r.runs(y)
    ids = np.cumsum(np.diff(y.astype(int),prepend=0)>0)*y
    lengths = np.r_[0,edges[:,1]-edges[:,0]]
    boxes = np.zeros(len(y),bool)
    for a,b in meta["boxes"]:
        boxes[a:b] = True
    seen = set(ids[boxes])-{0}
    original = set(ids[d0])-{0}
    if any(not 0<=p<len(y) or not boxes[p] for p in d0):
        raise ValueError("D0 mismatch")
    first = meta["short"]["first"]
    visible = seen | (set(ids[first:first+61])-{0})
    missing = set(np.flatnonzero(lengths==1))-seen
    def one(pts):
        p = np.asarray(pts,int)
        if len(set(pts))!=len(pts) or np.any(p<0) or np.any(p>=len(y)):
            raise ValueError("illegal mark")
        hit = set(ids[p])-{0}
        normal = int((~y[p]).sum())
        def count(s):
            ll = lengths[list(s)]
            return [int((ll==1).sum()),int(((ll>1)&(ll<=60)).sum()),int((ll>=61).sum())]
        return dict(sent=len(pts),normal=normal,repeats=len(pts)-normal-len(hit),
                    old_events=len(hit&visible),new=count(hit-visible),outside=count(hit-seen),
                    inside_fix=count((hit&seen)-original),d0_added=count(hit-original),
                    repeated_d0=len(set(pts)&set(d0)),private_hits=sorted(map(int,hit)))
    detail = meta["short"]
    rows = {"dynamic":one(detail["dynamic"])}
    for family in ("outside","ranked"):
        for arm,pts in detail[family].items():
            rows[family+"/"+arm] = one(pts)
    for arm,n in quota.items():
        pts = detail["batch_prefix"][:n]
        if len(pts)!=n:
            raise ValueError("batch spend")
        rows["batch/"+arm] = dict(one(pts),fill=max(0,n-detail["supply"]))
    windows = {}
    for name,record in meta["windows"].items():
        candidates = set()
        for l in record["starts"]:
            candidates.update(ids[l:l+61])
        cover = missing&candidates
        windows[name] = dict(visible=len(cover),pool_upper_gap2=min(len(cover),5*len(record["starts"])))
        for arm,pts in record["arms"].items():
            rows[name+"/"+arm] = one(pts)
    return dict(rows=rows,windows=windows,missing_single=len(missing),
                free_upper25=min(25,len(missing)),private_missed=sorted(map(int,missing)))


def compatible(root,files,links,origin):
    pilot = {j:k for k,(folder,j) in links.items() if folder=="night10"}
    real = {j:k for k,(folder,j) in links.items() if folder=="night10u"}
    if set(real)!=set(origin) or len(real)!=350 or len(pilot)!=46:
        raise ValueError("roster mismatch")
    for j,entry in origin.items():
        if not entry["pilot"]:
            continue
        i,k = real[j],pilot[entry["pilot"]]
        if files[i]["meta"]!=files[k]["meta"]:
            raise ValueError("alias decisions")
        with np.load(root/"pred"/f"{i}.npz",allow_pickle=False) as a, \
             np.load(root/"pred"/f"{k}.npz",allow_pickle=False) as b:
            for key in RANK:
                if a[key].tobytes()!=b[key].tobytes():
                    raise ValueError("alias curve")
    return set(real.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root",type=Path)
    ap.add_argument("seal")
    ap.add_argument("mode",choices=("alarm","marks","native"))
    ap.add_argument("out",type=Path)
    ap.add_argument("--batch",type=Path)
    ap.add_argument("--batch-sha")
    ap.add_argument("--arms",nargs="+",choices=RANK,default=RANK)
    a = ap.parse_args()
    if Path.cwd().resolve()!=HERE or not __debug__:
        raise ValueError("run from night14_plan with assertions")
    os.umask(0o077)
    files = preflight(a.root,a.seal)
    cache_root = ROOT/"night11"
    m = manifest(cache_root)
    if files.keys()!=m.keys():
        raise ValueError("key mismatch")
    for k,h in m.items():
        io13.check(cache_root/"blind"/f"{k}.npz",h)
    batch = get(a.batch,a.batch_sha) if a.batch else None
    if batch and (batch["cpu"]!=a.seal or a.mode!="marks"):
        raise ValueError("batch mismatch")
    if a.mode=="native":
        import cache
        io13.check(Path(cache.__file__),"f0c31b4201bb88f11f2fb66aa0b1d9eaf83ed770b7a0210aec60ba3a13338ca6")
        io13.check(Path(cache.basic_metrics.__file__),UPSTREAM)
    a.out.mkdir(parents=True)
    opening = io13.write(a.out/"opened.json",dict(seal=a.seal,batch=a.batch_sha,at=time.time(),
            mode=a.mode,arms=a.arms,adapters={p.__name__:digest(p.__file__) for p in (alarm13,score12)}))
    links = get(cache_root/"links.json",LINKS)
    origin = get(ROOT/"night10u/links.json",ORIGIN)
    real = compatible(a.root,files,links,origin)
    if batch:
        for slots in batch["counts"].values():
            if set(slots)!=real or sum(slots.values())!=batch["spend"] or min(slots.values())<0:
                raise ValueError("batch IDs or spend")
    vp = ROOT/"vit_parallel2"
    hashes = get(vp/"out/REAL_opened.json",TRUTH)["truth"]
    done = {}
    for k,prior,y in score12.labels({k:v["meta"] for k,v in files.items()}):
        clean = bool(prior["clean"])
        if clean==(k in real):
            raise ValueError("clean membership")
        if clean and a.mode=="native":
            continue
        ref = None if clean else origin[links[k][1]]
        d0 = [] if clean else ref["D"]
        meta = get(a.root/"meta"/f"{k}.json",files[k]["meta"])
        if y.shape!=(meta["short"]["n"],):
            raise ValueError("length")
        if a.mode=="marks":
            q = {arm:slots[k] for arm,slots in batch["counts"].items()} if batch and not clean else {}
            result = localization(y,meta,d0,q)
        else:
            with np.load(io13.check(a.root/"pred"/f"{k}.npz",files[k]["sha"]),allow_pickle=False) as z:
                if a.mode=="alarm":
                    result = alarms(y,dict(z),meta,d0)
                else:
                    key = ref["key"]
                    path = io13.check(vp/"private/REAL/labels"/f"{key}.npz",hashes[key])
                    with np.load(path,allow_pickle=False) as lab:
                        if not np.array_equal(y,lab["y"]):
                            raise ValueError("label mismatch")
                        w = lab["w"].item()
                    result = {arm:native(y,z[arm],w,cache.basic_metrics.generate_curve) for arm in a.arms}
        record = {k:prior.get(k) for k in ("source","clean","outside","pilot")}
        record["result"] = result
        data = json.loads(json.dumps(record,allow_nan=False,default=lambda v:v.tolist()))
        done[k] = io13.write(a.out/f"{k}.json",data)
        if len(done)%25==0:
            print("SCORED",len(done),flush=True)
    if len(done)!=(350 if a.mode=="native" else 366):
        raise ValueError("incomplete")
    print("RECEIPT",io13.write(a.out/"receipt.json",dict(opening=opening,files=done)))


if __name__=="__main__":
    main()

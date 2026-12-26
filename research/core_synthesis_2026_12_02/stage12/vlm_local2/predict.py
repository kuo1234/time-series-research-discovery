"""Freeze and materialize predictions without consulting truth, source or event flags."""
import gzip
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import score_u as U
import localize as L
from inventory import F, OUT, PLAN, STAGES, load

PRIVATE = Path("private")
MODES = ("old", "raw", "first", "micro", "micro_first")
RUN = "local2-cpu-1"


def digest(values, dtype="<i8"):
    a = np.ascontiguousarray(values, dtype=dtype)
    return U.sha(f"{a.shape}|{a.dtype.str}|".encode()+a.tobytes())


def candidates(d, cells):
    legacy, pool = [], {}
    for t in cells:
        a, m = L.section(t), t.get("micro")
        if a is None or type(m) is not int:
            continue
        assert a <= m < a+5 and t["seed"] == a+2 and (t["j"]+1)*60 <= len(d)
        legacy.append(m)
        if (t["how"] == "fallback" or len(set(t["ref"])) != 2 or
                any(s["sgn"] < 0 and s["W"] > 60 and m//s["W"] == s["j"] for s in cells)):
            continue
        assert t["verdict"] == t["center"] == "D"
        pool.setdefault(m, [m, a+int(np.argmax(d[a:a+5])), a+2, 2*(a+2)-m])
    return legacy, pool


def geometry(b, d, q, extras):
    l,r,p = b
    cuts, trims = {}, {}
    for name in ("ADD1","HEIGHT","UNION"):
        x = next((v for v in extras[name] if abs(v-p) >= 2),None)
        for method in ("MID","VALLEY","WIDE"):
            cuts[name+"_"+method] = L.cut(b,x,d,method)
    low = np.quantile(d[l:r],.25)
    def count(x):
        return next((i for i,v in enumerate(x[:4]) if v >= low),min(4,len(x)))
    for lock, more in [("P",[]),("PQ",extras["ADD1"])]:
        fixed = [p]+more
        trims[lock+"_CORE"] = [max(l,min(fixed)-2),min(r,max(fixed)+3)]
        for k in [1,2,4,"LOW"]:
            a,z = (k,k) if k != "LOW" else (count(d[l:r]),count(d[l:r][::-1]))
            for side,x,y in [("B",a,z),("L",a,0),("R",0,z)]:
                trims[f"{lock}_{side}{k}"] = L.trim(b,x,y,more)
    return cuts, trims


def parent(b, d, full, cells, legacy, pool, rngs, detail):
    l,r,p = b
    q = L.inside(b,pool)
    modes = {k:L.readout(l,r,d,full,cells,k) for k in MODES}
    assert p == modes["old"]
    m = L.move(b,q,4)
    modes.update(LEGACY_MICRO=L.move(b,L.inside(b,legacy),4), MOVE2=L.move(b,q,2),
                 M4=m, M12=L.move(b,q,12), NEAR4=L.move(b,q,4,True), FAR=q[0] if q else p)
    guard = False
    if q:
        c = pool[q[0]][2]
        guard = len(q)==1 and r-l<=60 and l<=c-2 and c+2<r and abs(p-c)<=2
    modes["GUARD4"] = m if guard else p
    modes["OPPOSITE"] = 2*p-m if l<=2*p-m<r else p
    names = ["MICRO","SEC_MAX","CENTER","MIRROR"]
    for i,name in enumerate(names[1:],1):
        modes[name] = next((pool[x][i] for x in q if l<=pool[x][i]<r and abs(pool[x][i]-p)<=4),p)
    extras = L.add(b,q,d)
    for tag in ("COMMON","MOVED","EXTRA"):
        group = next((pool[x] for x in q if (tag!="EXTRA" or extras["ADD1"]==[x]) and
                      all(l<=v<r and (tag=="EXTRA" or abs(v-p)<=4) and
                          (tag=="COMMON" or v!=p) for v in pool[x])),None)
        for i,name in enumerate(names):
            if tag=="EXTRA":
                extras[tag+"_"+name] = [group[i]] if group else []
            else:
                modes[tag+"_"+name] = group[i] if group else p
    viable = [x for x in q if x != p]
    extras["Q_SCORE"] = [max(viable,key=lambda x:d[x])] if len(viable)>=2 else []
    extras["Q_ORDER"] = viable[:1] if len(viable)>=2 else []
    for i, rng in enumerate(rngs):
        pts = []
        if extras["ADD1"]:
            x = int(rng.integers(l,r-1))
            pts = [x+int(x>=p)]
        extras["RAND"+str(i)] = pts
    assert len(extras["ADD1"]) == len(extras["HEIGHT"]) <= 1
    assert all(l<=v<r for v in modes.values())
    assert all(l<=v<r and v!=p for arr in extras.values() for v in arr)
    cuts,trims = geometry(b,d,q,extras) if detail else ({},{})
    return dict(b=b,pool=q,modes=modes,extras=extras,cuts=cuts,trims=trims)


def diagnostic(d, full, signs):
    curves = dict(M2=d,FULL=full,UP_EFFECTIVE=np.maximum(d,full),DOWN_EFFECTIVE=np.minimum(d,full))
    for name, sign in [("UP",1),("DOWN",-1)]:
        curves[name] = F.C1.curve(d,{k:v if v==sign else 0 for k,v in signs.items()})
    np.testing.assert_allclose(curves["UP_EFFECTIVE"]-d+curves["DOWN_EFFECTIVE"]-d, full-d, atol=1e-12)
    result = []
    for direction in ("Bi","CAP240"):
        base = U.smooth(d,direction)
        for name,x in curves.items():
            h = U.smooth(x,direction)
            masks = L.masks(base,h)
            if name.startswith("UP"):
                assert np.all(x>=d) and not (masks["base"] & ~masks["fixed"]).any()
            k = int(masks["base"].sum())
            ties = int((h==h[masks["equal"]].min()).sum()) if k else 0
            effective = curves.get(name+"_EFFECTIVE",x)
            result.append(dict(smooth=direction,arm=name,K=k,ties=ties,mean=float(h.mean()),sd=float(h.std()),
                               tau=float(base.mean()+U.J.D1.Z*base.std()),tau_new=float(h.mean()+U.J.D1.Z*h.std()),
                               H_up=int((h>base).sum()),H_down=int((h<base).sum()),
                               scale_diff=int((x!=effective).sum()),only_up=1 in signs.values() and -1 not in signs.values(),
                               boxes={k:U.boxes(v,d) for k,v in masks.items()}))
    return result


def predict(job):
    st, src, cells, h = job
    key,_,path,field,_ = src
    assert U.digest(path) == h
    with np.load(path) as z:
        d = z[field]
        prior = z[src[-1]] if st=="u" else np.c_[z["seg__Bi__0.1"],z["peak__Bi__0.1"]]
    signs = {}
    for t in cells:
        signs[t["W"],t["j"]] = t["sgn"] = F.sign(t)
    full = F.C1.curve(d,signs)
    loc = U.J.positions(d,cells,"micro_first")
    if st=="u":
        with np.load(U.PRIVATE/(key+".npz")) as z:
            np.testing.assert_array_equal(z["FULL"],full)
            np.testing.assert_array_equal(z["loc"],loc)
    legacy,pool = candidates(d,cells)
    assert legacy == U.J.positions(d,cells,"micro")
    records = []
    for smooth in U.SMOOTH if st=="u" else ("Bi",):
        H = U.smooth(d,smooth)
        for alpha, boxes in U.readout(H,d,(),smooth,{}).items():
            detail = alpha=="0.1" and smooth!="NONE"
            if smooth=="Bi" and detail:
                np.testing.assert_array_equal(np.asarray(boxes).reshape(-1,3),prior.reshape(-1,3))
            rngs = [np.random.default_rng([4218402,int(U.sha(key)[:8],16),i]) for i in range(20)]
            parents = [parent(b,d,full,cells,legacy,pool,rngs,detail) for b in boxes]
            p0 = [b[2] for b in boxes]
            m4 = [v["modes"]["M4"] for v in parents]
            safe,joint,windows = L.cert(len(d),p0,m4)
            for v,a,b in zip(parents,safe,joint):
                v["modes"].update(CERT61_PARENT=a,CERT61_SET=b)
            mask = np.zeros(len(d),bool)
            for l,r,_ in boxes:
                mask[l:r] = True
            hashes = dict(d_hash=digest(d,"<f8"),H_hash=digest(H,"<f8"),mask_hash=digest(mask,"?"),
                          interval_hash=digest(np.asarray(boxes).reshape(-1,3)[:,:2]),p0_hash=digest(p0),
                          box_sha256=U.sha(np.asarray(boxes,"<i8").tobytes()),
                          extras_hash=digest([x for v in parents for x in v["extras"]["ADD1"]]),
                          proposed_hash=digest(m4),children_hash=digest([]))
            records.append(dict(smooth=smooth,alpha=alpha,parents=parents,windows=windows,hashes=hashes))
    changed = []
    for name in (("Bi","CAP240") if st=="u" else ("Bi",)):
        boxes = U.readout(U.smooth(full,name),d,loc,name,{})["0.1"]
        extra, high = U.extras(d,boxes,loc)
        modes = {k:[L.readout(a,b,d,full,cells,k) for a,b,_ in boxes] for k in MODES}
        assert modes["micro_first"] == [p for _,_,p in boxes]
        changed.append(dict(smooth=name,boxes=boxes,extra=extra,high=high,modes=modes))
    evidence = [dict(j=t["j"],W=t["W"],asked=bool(t["views"]),sign=t["sgn"],start=L.section(t),
                     micro=t.get("micro"),valid=t.get("micro") in pool) for t in cells]
    dest = PRIVATE/(key+".json.gz")
    with gzip.open(dest,"xt",compresslevel=2) as f:
        json.dump(dict(records=records,changed=changed,evidence=evidence,
                       thresholds=diagnostic(d,full,signs) if st=="u" else []),f,allow_nan=False)
    return key,U.digest(dest)


def freeze(commit):
    spec = load(PLAN/"freeze.template.json")
    files = {str(p):U.digest(p) for p in sorted(Path("code").glob("*")) if p.is_file()}
    files.update({"plan/"+p.name:U.digest(p) for p in PLAN.iterdir() if p.suffix!=".py"})
    spec.update(status="LOCKED_CPU_EXPLORATORY",run_id=RUN,implementation_commit=commit,mode="cpu",
                plan_commit="64f6a9234e487d09c92300c8027efddb85ed46f6",files_sha256=files,
                model="NOT_APPLICABLE: historical answers only",secondary_specs_sha256=U.digest(PLAN/"CPU.md"),
                freeze_utc=U.datetime.now(U.timezone.utc).isoformat())
    spec["upstream"].update(m2_manifest_sha256=U.digest(U.BASE/"pred_seal.json"),
        n0_manifest_sha256={s:U.digest(U.W/f"private/n0/{s}/SEAL.json") for s in STAGES if s!="u"})
    spec["enabled_jobs"] = "I0 T0 C0 C1 C2 C2S C3 C4 C5 C6 R0 Z0".split()
    spec["excluded_with_reason"] = {k:"new synthetic phase, outside CPU replay" for k in
                                     pd.read_csv(PLAN/"jobs.csv").job if k not in spec["enabled_jobs"]}
    assert "null" not in json.dumps(spec)
    U.save(OUT/"freeze.json",**spec)
    U.save(OUT/"input_seal.json",freeze=U.digest(OUT/"freeze.json"),inventory=U.digest(OUT/"inventory.csv"),
           receipts=U.digest(OUT/"views.csv.gz"),legacy=U.digest(U.OUT/"pred_seal.json"))


def jobs():
    inventory = pd.read_csv(OUT/"inventory.csv").set_index("key")
    for st in STAGES:
        by = defaultdict(list)
        for t in F.route(st).values():
            by[t["key"]].append(t)
        for src in F.series(st):
            yield st,src,by[src[0]],inventory.at[src[0],"score_file"]


if __name__ == "__main__":
    assert __debug__ and os.nice(0)==19 and os.environ["CUDA_VISIBLE_DEVICES"]==""
    if sys.argv[1]=="freeze":
        freeze(sys.argv[2])
    else:
        assert not (OUT/"pred_seal.json").exists()
        for k,h in load(OUT/"freeze.json")["files_sha256"].items():
            assert U.digest(Path(k.replace("plan/","local2/"))) == h
        with ProcessPoolExecutor(6) as pool:
            out = dict(pool.map(predict,jobs()))
        assert len(out)==sum(STAGES.values())
        U.save(OUT/"pred_seal.json",inputs=U.digest(OUT/"input_seal.json"),files=out)
        print("SEALED",len(out))

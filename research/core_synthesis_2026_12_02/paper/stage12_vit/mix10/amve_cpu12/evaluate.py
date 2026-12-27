"""Event identities, false positives, causal stages of attrition and paired effects."""
from pathlib import Path
import sys
import csv
import io
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0,str(Path(__file__).resolve().parent))
from seal import (code, fixture, PANELS, data, RATES, decisions, MAIN, BASE)
from islands import np, rules, ten, digest, pack, atomic, prev, OUT, POS, CUT
from panels import DENSE, gen
from allocate import propose, NEG
import events as ev

FOCUS = (BASE, MAIN, "coarse.dynamic","split.old","split.strict","split.mild",
         "split.guarded","split.add","split.local","extent.dynamic","extent.guarded",
         "coarse.full","split.full","coarse.matched","release.matched","seven.matched",
         "parent.matched","guard.matched","no_veto.matched")
ORIGINAL_TRUTH = ev.truth


def labels(panel,r,v):
    if panel != "joined":
        return ORIGINAL_TRUTH(panel,r,v)
    n,a,b,s = gen.pair_layout(r,v//4)
    return n, ([] if v%4==0 else ([s] if v%4>1 else [])+[(a[0],b[1])])


def save(name,rows):
    f = io.StringIO()
    w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    atomic(OUT/(name+".csv"),f.getvalue().encode())


def intervals(prefix, h, out, base, mask):
    # Paired root resampling conditional on the realized batch allocations.
    roots,ix = np.unique(h[:,0],return_inverse=True)
    rng = np.random.default_rng(120029)
    counts = rng.multinomial(len(roots),np.full(len(roots),1/len(roots)),4000)
    rows = []
    for key in ("long","normal","repeat","short"):
        d = (out[key].astype(int)-base[key])*mask
        delta = np.bincount(ix,d)
        family = np.bincount(roots%8,delta)
        q = np.quantile(counts@delta,[.025,.975])
        rows.append(dict(**prefix,metric=key,diff=int(delta.sum()),lo=round(q[0],2),
                         hi=round(q[1],2),root_up=int((delta>0).sum()),root_down=int((delta<0).sum()),
                         leave_family_min=int(delta.sum()-family.max()),
                         leave_family_max=int(delta.sum()-family.min())))
    return rows


def dense(name,rate,h,z,actions,flags,labels,base,stats,rows):
    l,u,seen,remain = labels
    large = (u-l)>60
    eligible = ((remain & large).sum(1)==1) & ((seen & large).sum(1)==1)
    idx = (remain&large).argmax(1)
    arr = np.arange(len(h))
    lo,hi = l[arr,idx],u[arr,idx]
    ok = np.zeros(len(h),bool)
    gaps = np.zeros(len(h),int)
    for i in np.flatnonzero(eligible):
        n,_,k,m,*p = h[i,2:].tolist()
        legal = ten.allowed(n,(p[:m],k))[1]
        ok[i] = ((lo[i]<=legal)&(legal<hi[i])).any()
        sides = np.flatnonzero(large[i])
        gaps[i] = l[i,sides[1]]-u[i,sides[0]]
    for key in FOCUS:
        mode = key.split(".")[0]
        loc,passed = flags[key]
        _,_,v,start = propose(z,mode)
        centres = z[:,start:start+5,POS]
        touch = (lo[:,None]<=centres)&(centres<hi[:,None])
        pool = touch.any(1)
        kept = (touch&(v>NEG/2)).any(1)
        first = kept & touch[arr,loc-start]
        paid = (actions[key]>=0) & first
        # Matched/full are forced ranking diagnostics, not abstaining methods.
        gated = first if key.endswith((".matched",".full")) else first&passed
        actual = ev.read(stats,actions[key])
        assert np.all(~(pool&eligible)|ok)
        if not key.endswith(".full"):
            assert np.array_equal(eligible&paid,eligible&(actual["long"]>0))
        for gap in (4,15,60,240):
            mask = eligible & (gaps==gap)
            def n(test):
                return int((test & mask).sum())
            rows.append(dict(scene=name,rate=rate,policy=key,gap=gap,eligible=int(mask.sum()),
                  legal=n(ok),pool=n(pool),dedup=n(kept),first=n(first),gate=n(gated),paid=n(paid),
                  actual=n(actual["long"]>0),gain=n((actual["long"]>0)&(base["long"]==0)),
                  loss=n((actual["long"]==0)&(base["long"]>0)),repeat=n(actual["repeat"]>0),
                  fp=n(actual["normal"]>0)))


def one(work,name,pin,blind):
    ev.truth = labels
    h,z = data(work,name,pin)
    tables = {k:[] for k in ("totals","legacy","intervals","gaps","peers","batches","cases","split_check")}
    for rate in RATES:
        x,w,cap,actions,flags,peers,sig = decisions(h,z,rate,blind["cal"])
        assert sig==blind["tokens"][f"{name}.{rate}"]
        old,stats,events = ev.open_panel(name,x,w)
        l,u,seen,remain = events
        prefix = dict(scene=name,rate=rate)
        tables["legacy"].append(dict(**prefix,**old,batches=len(cap),cap=int(cap.sum())))
        base = ev.read(stats,actions[BASE])
        if name.startswith("twins"):
            dense(name,rate,x,w,actions,flags,events,base,stats,tables["gaps"])
        for key,ix in actions.items():
            actual = ev.read(stats,ix)
            info = dict(**prefix,policy=key)
            compare = ev.compare(actual,base)
            sends = actual["sent"].reshape(-1,128).sum(1)
            normal = actual["normal"].reshape(-1,128).sum(1)
            row = dict(**info,**compare,free=int((cap-sends).sum()),
                       refusals=int((sends==0).sum()),fp_batches=int((normal>0).sum()),
                       extra_clean_union=old["old_clean"]+compare["silent"])
            assert (sends<=cap).all() and (sends>=0).all()
            assert compare["long"]<=old["miss_l"] and compare["short"]<=old["miss_s"]
            tables["totals"].append(row)
            if key in peers:
                q = ev.read(stats,peers[key])
                tables["peers"].append(dict(**info,changed=int((actual["position"]!=q["position"]).sum()),
                                                   **ev.compare(q,actual)))
            if key not in FOCUS:
                continue
            if name in DENSE:
                chosen = w[np.arange(len(w)),ix,CUT]>0
                group = ((u-l)>60).any(1)
                tables["split_check"].append(dict(**info,positive=int(group.sum()),
                    cut_pool=int((group&(w[:,5:10,CUT]>0).any(1)).sum()),
                    cut_sent=int((group&chosen&(ix>=0)).sum()),
                    repeat=int((group&(actual["repeat"]>0)).sum()),
                    cut_repeat=int((chosen&group&(actual["repeat"]>0)).sum())))
            if key in (MAIN,"split.guarded","extent.dynamic","coarse.dynamic") and rate in (0,1,16,64,128):
                tables["intervals"].extend(intervals(info,x,actual,base,np.ones(len(x),bool)))
                if name=="twins" and rate==128:
                    two = ((u-l)>60).sum(1)==2
                    gap4 = two & (np.where((u-l)>60,l,-1).max(1)-np.where((u-l)>60,u,50000).min(1)==4)
                    tables["intervals"].extend(intervals(dict(info,scene="twins4"),x,actual,base,gap4))
            if key in (BASE,MAIN,"coarse.dynamic","split.strict","split.guarded","extent.dynamic"):
                by = {k:a.reshape(-1,128).sum(1) for k,a in actual.items() if k in
                      ("long","short","normal","repeat","silent","clean_active")}
                score = propose(w,key.split(".")[0])[0]
                strict = blind["cal"][key.split(".")[0]]["worst"]["high"]
                votes = (score.reshape(-1,128)>strict).sum(1)
                for j,c in enumerate(cap):
                    tables["batches"].append(dict(**info,batch=j,cap=c,sent=sends[j],votes=votes[j],
                             **{k:a[j] for k,a in by.items()}))
            if key==MAIN and rate in (0,1,64,128):
                for tag,cond in (("rescue",(actual["long"]>0)&(base["long"]==0)),
                                 ("drop",(actual["long"]==0)&(base["long"]>0)),
                                 ("normal",actual["normal"]>0),("repeat",actual["repeat"]>0)):
                    for j in np.flatnonzero(cond)[:2]:
                        loc,passed = flags[key]
                        tables["cases"].append(dict(**prefix,tag=tag,root=x[j,0],version=x[j,1],
                            old0=x[j,6],old1=x[j,7],events=" ".join(f"[{a},{b})" for a,b in zip(l[j],u[j]) if b>a),
                            ref=base["position"][j],first=int(w[j,loc[j],POS]),
                            cut=int(w[j,loc[j],CUT]),gate=int(passed[j]),sent=actual["position"][j]))
    print("scored",name,flush=True)
    return tables


def main(work):
    pin,cal = fixture(work)
    blind = prev.load((OUT/"blind.json").read_bytes())
    assert blind["code"]==code() and blind["cal"]==cal
    with ProcessPoolExecutor(4) as pool:
        jobs = [pool.submit(one,work,s,pin,blind) for s in PANELS]
        tables = [j.result() for j in jobs]
    for name in tables[0]:
        save(name,[row for q in tables for row in q[name]])


if __name__=="__main__":
    main(Path(sys.argv[1]))

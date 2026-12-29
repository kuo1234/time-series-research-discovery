"""Blind file choice, normal-only calibration and group-level abstention."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from islands import (np, POS, B, E, WIDTH, BLOCK, RELEASE, AREA, PARENT, CLEAN,
                     OLD, prev)
import policy as pol

NEG = pol.NEG
BASE = "coarse.old"
MAIN = "split.dynamic"
RATES = (0,1,4,8,16,64,128)
MODES = ("coarse","no_veto","release","split","seven","parent","texture","extent",
         "contrast","level","edge","pair","guard")
PREV = prev.load((OLD/"results/extra_cuts.json").read_bytes())["region.area.5"][0]


def propose(z, mode):
    start = 0 if mode in ("coarse","no_veto","release") else 10 if mode=="seven" else 5
    a = z[:,start:start+5]
    ok = a[:,:,POS]>=0
    if mode != "no_veto":
        ok &= a[:,:,RELEASE if mode=="release" else BLOCK]==0
    merit = a[:,:,AREA]
    if mode == "parent":
        merit = a[:,:,PARENT]
    if mode == "texture":
        merit = a[:,:,CLEAN]
    if mode == "extent":
        merit = merit+.8*np.log2(np.maximum(1.,a[:,:,WIDTH]/976))
    if mode == "level":
        merit = a[:,:,B]
    if mode == "edge":
        merit = .45*a[:,:,B]+.55*a[:,:,E]
    if mode == "contrast":
        merit = merit-.4*np.maximum(0,a[:,:,B]-a[:,:,E]-1)
    if mode == "pair":
        other = np.sort(a[:,:,AREA],axis=1)[:,-2]
        merit = merit+.6*np.clip(other[:,None]-4.,0.,4.)
    if mode == "guard":
        # Allow a split only if both the broad and narrow valleys agree on that centre.
        agreement = ((a[:,:,POS,None]==z[:,None,10:,POS]) &
                     (z[:,None,10:,BLOCK]==0)).any(2)
        ok &= agreement
    v = np.where(ok,np.round(merit,8),NEG)
    best = start+v.argmax(1)
    return v.max(1),best,v,start


def fit(z):
    assert len(z)==8192
    table = {}
    for mode in MODES:
        values = propose(z,mode)[0].reshape(4,2048)
        profile = [dict(high=float(x.max()),mid=pol.threshold(x,1),
                        low=pol.threshold(x,5),loose=pol.threshold(x,20)) for x in values]
        table[mode] = dict(groups=profile, worst={k:max(g[k] for g in profile) for k in profile[0]},
                           pool=pol.threshold(values.ravel(),5))
    return table


def trial(z, counts, cal, alternate=False):
    """No ID, generator state, block, file length, truth or injection rate input."""
    batch = np.arange(len(z)).reshape(-1,128)
    cap = counts[batch].sum(1)//20
    areas = np.sort(z[:,5:10,AREA],axis=1)
    centre = np.median(areas[:,-1][batch],axis=1)
    second = np.median(areas[:,-2][batch],axis=1)
    low_bg = np.quantile(areas[:,-1][batch],.75,axis=1)<3.8
    surcharge = np.maximum.reduce([np.zeros(len(cap)),centre-5.8,second-3.5])
    choices = {}
    details = {}

    def run(key, score, loc, threshold, quota):
        decision = score[batch]>np.broadcast_to(np.asarray(threshold),(len(batch),))[:,None]
        order = pol.top(score,batch,quota)
        chosen = np.where(order & decision.ravel(),loc,-1).astype(np.int8)
        assert (score[chosen>=0]>NEG/2).all()
        assert ((chosen[batch]>=0).sum(1)<=cap).all()
        choices[key] = chosen
        details[key] = (loc,decision.ravel())

    store = {}
    for mode in MODES:
        if alternate and mode not in ("split","coarse","extent"):
            continue
        score,loc,v,start = propose(z,mode)
        store[mode] = score,loc
        g = cal[mode]
        high,mid,low,loose = (g["worst"][k] for k in ("high","mid","low","loose"))
        strong = (score[batch]>high).sum(1)
        soft = (score[batch]>low).sum(1)
        dynamic = np.where(strong>=4,low,high)
        thresholds = dict(old=PREV,dynamic=dynamic,strict=high,mild=low)
        if mode in ("coarse","split","extent"):
            # Shift penalty, low-background recognition and two different adaptive votes.
            nominal = g["groups"][0]["high"]
            guarded = np.where(low_bg,nominal,dynamic+surcharge)
            thresholds.update(pool=g["pool"], one=mid, flexible=np.where(soft>=6,loose,high),
                              local=np.where(low_bg,nominal,dynamic), guarded=guarded,
                              add=dynamic+surcharge, quorum=np.where(strong>=4,low,np.inf),
                              escalate=np.where(soft>=8,loose,np.where(soft>=4,low,high)),
                              loose=loose, robust=np.where(surcharge>.5,np.inf,dynamic),
                              guardlocal=np.where(low_bg,nominal,high+surcharge))
        if mode not in ("coarse","split","release","seven","no_veto","parent"):
            thresholds.pop("old")
        for rule,cut in thresholds.items():
            run(mode+"."+rule,score,loc,cut,cap)
        if not alternate:
            # A forced seat falls back to the original bank when all five are vetoed.
            paid = pol.allocate(v,batch,cap,True)
            choices[mode+".full"] = np.where(paid>=0,start+paid,-1).astype(np.int8)
            details[mode+".full"] = (loc,np.ones(len(z),bool))
    if not alternate:
        run("off",*store["coarse"],np.inf,cap)
        # Spending determined on the same batch by the primary policy.
        budget = (choices[MAIN][batch]>=0).sum(1)
        for mode,(score,loc) in store.items():
            order = pol.top(score,batch,budget)
            chosen = np.where(order,loc,-1).astype(np.int8)
            choices[mode+".matched"] = chosen
            details[mode+".matched"] = loc,order
            assert (score[order]>NEG/2).all()
        assert np.array_equal(choices["split.matched"],choices[MAIN])
        # Fixed original geometry, no veto. Bank score minus the frozen noise cut
        # is intentionally absent; all ranking variants use only the long map.
        assert np.array_equal(choices[BASE],pol.allocate(propose(z,"coarse")[2]-PREV,batch,cap))
    return cap,choices,details

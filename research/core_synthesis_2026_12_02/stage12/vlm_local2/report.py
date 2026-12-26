"""Public verification, including cluster resampling, from anonymized counts."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import test_local

ROOT = Path(sys.argv[1])
WRITE = "--write" in sys.argv


def sha(p):
    return hashlib.sha256((ROOT/p).read_bytes()).hexdigest()


def read(p):
    return json.loads((ROOT/p).read_text())


def table(p):
    return pd.read_csv(ROOT/(p+".csv.gz"),dtype={"alpha":str})


def emit(name,rows):
    frame = pd.DataFrame(rows).reset_index(drop=True)
    p = ROOT/(name+".csv")
    if WRITE:
        frame.to_csv(p,index=False)
    else:
        pd.testing.assert_frame_equal(frame,pd.read_csv(p,dtype={"alpha":str}),check_dtype=False,
                                      atol=1e-12,rtol=1e-12)


def verify():
    assert __debug__
    if not WRITE:
        for line in (ROOT/"SHA256SUMS").read_text().splitlines():
            h,p = line.split("  ")
            assert sha(p)==h,p
    for n,h in read("freeze.json")["files_sha256"].items():
        assert sha("code/score_frozen.py" if n=="code/score.py" else n)==h,n
    assert test_local.run(ROOT/"plan/fixtures.json")==read("tests.json")["passed"]
    prev = "freeze.json"
    for n,k in [("input_seal","freeze"),("pred_seal","inputs"),("truth_opened","predictions"),("score_seal","truth")]:
        f = n+".json"
        assert read(f)[k]==sha(prev) and read(f)["utc"]>read(prev)["utc"]
        prev = f
    for f,h in read(prev)["files"].items():
        assert sha("roster_raw.csv" if f=="roster.csv" else f)==h
    assert len(read("pred_seal.json")["files"])==1918
    v = table("views").query("split=='u'")
    assert (v.logical.sum(),v.requests.sum())==(40466,39415)


def paired(panel,sm,x):
    real = panel.startswith("U")
    # The short and extended versions have different hashes but share one base.
    by = ["group"] if real else ["group","base"]
    if not real:
        assert x.groupby(by).size().eq(14).all()
    x = x.copy()
    x["diff"] = x.ADD1-x.HEIGHT
    t = x.groupby(by,sort=True)[["diff","N"]].sum()
    rng = np.random.Generator(np.random.PCG64(4218402))
    def sample(g):
        return g.to_numpy()[rng.integers(0,len(g),(10000,len(g)))].sum(axis=1)
    boot = sample(t) if real else sum(sample(g) for _,g in t.groupby(level=0))
    n = int(x.N.sum())
    valid = int((boot[:,1]>0).sum())
    lo,hi = np.quantile(boot[:,0]/boot[:,1],[.025,.975]) if valid==10000 else (np.nan,np.nan)
    leave = []
    for group,g in x.groupby("group"):
        den = n-g.N.sum()
        leave.append(dict(panel=panel,smooth=sm,excluded=str(group),
                          delta=(x["diff"].sum()-g["diff"].sum())/den if den else np.nan))
    low = min(r["delta"] for r in leave)
    ok = valid==10000 and len(leave)>1 and all(np.isfinite(r["delta"]) for r in leave) and x.slots.sum()>0
    status = "INSUFFICIENT" if not ok else "STABLE_EXPLORATORY" if lo>0 and low>0 and x["diff"].sum()>0 else "NO_STABLE_GAIN"
    def sensitivity(remove):
        z = x.loc[~remove]
        return z["diff"].sum()/z.N.sum() if z.N.sum() else np.nan
    total = x.groupby("group")[["diff","N"]].sum()
    return dict(panel=panel,smooth=sm,N=n,P0=x.P0.sum(),ADD1=x.ADD1.sum(),HEIGHT=x.HEIGHT.sum(),
                slots=x.slots.sum(),normal_ADD1=x.normal_ADD1.sum(),normal_HEIGHT=x.normal_HEIGHT.sum(),
                delta=x["diff"].sum()/n,lo=lo,hi=hi,valid=valid,leave_min=low,status=status,
                equal_groups=(total["diff"]/total.N.replace(0,np.nan)).mean(),
                drop_top2=sensitivity(x.index.isin(x.nlargest(2,"diff").index)),
                drop_yahoo=sensitivity(x.group=="YAHOO"),drop_three=sensitivity(x.group.isin(["Stock","TAO","TODS"])),
                drop_four=sensitivity(x.group.isin(["YAHOO","Stock","TAO","TODS"]))),leave


def f1(roster,base):
    source = roster[["key","split","group"]]
    regular = base.reset_index().assign(arm="BASE")
    shadow = table("boundary")
    cols = ["key","smooth","alpha","arm","TP","FP","FN","match","boxes","events"]
    shadow = shadow.merge(regular[["key","smooth","alpha","events"]],on=["key","smooth","alpha"])
    data = pd.concat([regular[cols],shadow[cols]]).merge(source)
    totals = data.groupby(["split","smooth","group","arm","alpha"]).sum(numeric_only=True).reset_index()
    totals["F1"] = (2*totals.TP/(2*totals.TP+totals.FP+totals.FN)).fillna(0)
    totals["F11"] = (2*totals["match"]/(totals.boxes+totals.events)).fillna(0)
    for name in ["F1","F11"]:
        totals[name+"_max"] = totals.groupby(["split","smooth","group","arm"])[name].transform("max").where(totals.arm=="BASE")
    emit("f1_by_source",totals)
    shadow = shadow.merge(source)
    s = shadow.groupby(["split","smooth","arm"]).sum(numeric_only=True).reset_index()
    s["MAE"] = (s.error/s.unique).where(~s.arm.str.contains("MID|VALLEY|WIDE"))
    s["mean_IoU"] = (s.iou/s.unique).where(s.MAE.notna())
    emit("shadow_summary",s)


def report():
    verify()
    roster = pd.read_csv(ROOT/"roster.csv",dtype={"family":str})
    raw = pd.read_csv(ROOT/"roster_raw.csv")
    assert raw.key.equals(roster.key) and raw.u279.eq(-1).equals(roster.u279.eq(True))
    roster["group"] = roster.source.fillna(roster.family)
    panels = {"U350":roster.split=="u","U279":roster.u279.eq(True)}
    panels.update({s:roster.split==s for s in ["p1dev","p1check","p1shift"]})
    assert [int(x.sum()) for x in panels.values()]==[350,279,224,896,448]
    ids = ["key","smooth","alpha"]
    base = table("baseline").set_index(ids)
    assert base.index.is_unique and len(base)==350*9+1568*3
    f1(roster,base)
    extra,fixed = table("extras"),table("fixed_boxes")
    assert (extra.n_total==extra.n_main+extra.n_extra).all()
    assert (extra.n_extra==extra.extra_new+extra.extra_already+extra.extra_duplicate+extra.extra_normal).all()
    assert not extra.long_lost.sum() and not extra.short_lost.sum() and not extra.moves.sum()
    def arm(t,k):
        z = t[t.arm==k].set_index(ids).reindex(base.index)
        assert z.n_main.equals(base.boxes)
        return z
    a,h,old,m4 = arm(extra,"ADD1"),arm(extra,"HEIGHT"),arm(fixed,"old"),arm(fixed,"M4")
    assert (a.n_extra==h.n_extra).all() and (a.n_extra<=base.boxes).all()
    assert old.short_P.equals(base.short_P) and old.long_P.equals(base.long_P)
    parents = table("parents")
    assert (parents.ADD1.eq("unused")==parents.HEIGHT.eq("unused")).all()
    assert not table("cert61").lost_windows.sum()
    guard = table("long_guard")
    assert guard.P.equals(guard.ADD1) and guard.P.equals(guard.HEIGHT) and not guard.lost_points.sum()
    w = base[["short_N","short_P"]].rename(columns={"short_N":"N","short_P":"P0"})
    w = w.assign(ADD1=a.short_P,HEIGHT=h.short_P,normal_ADD1=a.extra_normal,normal_HEIGHT=h.extra_normal,
                 slots=a.n_extra,M4=m4.short_P,M4_lost=m4.long_lost,ADD1_single=a.single_P,HEIGHT_single=h.single_P)
    w = w.reset_index().merge(roster,on="key",validate="many_to_one")
    events = table("transitions")
    for name,z in [("P",old),("M4",m4),("ADD1",a),("HEIGHT",h)]:
        by = events[events.width.astype(str).isin(["1","5","60"])].groupby(ids)[name].sum()
        ix = z[(z.index.get_level_values("alpha")=="0.1") & (z.index.get_level_values("smooth")!="NONE")].index
        np.testing.assert_array_equal(by.reindex(ix,fill_value=0),z.loc[ix,"short_P"])
    assert not ((events.P==1)&((events.ADD1==0)|(events.HEIGHT==0))).any()
    assert not ((events.C==0)&(events.ADD1==1)).any()
    assert not ((events.level==7)&(events.ADD1==0)).any()
    bins = events.merge(roster[["key","split"]]).groupby(["split","smooth","level"]).size().reset_index(name="stopped")
    bins = bins.sort_values(["split","smooth","level"],ascending=[True,True,False])
    bins["reached"] = bins.groupby(["split","smooth"]).stopped.cumsum()
    emit("decision_bins",bins)
    sources,contrasts,leaves = [],[],[]
    for panel,mask in panels.items():
        t = w[w.key.isin(roster.key[mask])]
        for sm,x in t[t.alpha.eq("0.1") & t.smooth.ne("NONE")].groupby("smooth"):
            c,l = paired(panel,sm,x)
            contrasts.append(c)
            leaves.extend(l)
            for group,g in x.groupby("group"):
                sources.append(dict(panel=panel,smooth=sm,group=str(group),**g[[
                    "N","P0","ADD1","HEIGHT","slots","normal_ADD1","normal_HEIGHT","M4","M4_lost",
                    "ADD1_single","HEIGHT_single"]].sum().to_dict()))
    emit("paired",contrasts)
    emit("leave_one",leaves)
    emit("source",sources)
    summary = pd.concat([fixed,extra]).merge(roster[["key","split"]]).groupby(
        ["split","smooth","alpha","arm"]).sum(numeric_only=True).reset_index()
    emit("summary",summary)
    t = table("thresholds")
    assert t[t.arm.str.startswith("UP") & (t.rule=="fixed")].lost.sum()==0
    pos = t[(t.smooth=="Bi") & (t.arm=="FULL") & (t.rule=="refit") & t.only_up]
    assert (len(pos),pos.lost.sum(),pos.gained.sum())==(155,187,84)
    safe = table("safety").merge(roster[["key","split"]]).groupby("split").sum(numeric_only=True)
    for st,vals in [("p1check",[1182,31,1566,39]),("p1shift",[472,8,627,10])]:
        assert safe.loc[st,["legacy_N","legacy_lower","length_N","length_lower"]].tolist()==vals
    u = roster.loc[panels["U350"],"key"]
    hist = table("legacy")
    totals = hist[hist.key.isin(u) & hist.smooth.eq("Bi")].groupby("arm").sum(numeric_only=True)
    assert totals.loc["extra",["n_main","n_extra","n_total","distinct_events","both"]].tolist()==[1752,393,2145,773,15]
    assert totals.loc["high","distinct_events"]==757 and totals.loc["micro_first","distinct_events"]==728
    assert contrasts[0]["panel"]=="U350" and contrasts[0]["smooth"]=="Bi"
    assert not read("decision.json")["promote"]
    assert read("decision.json")["scope"]=="EXPOSED_ONLY"
    for c in contrasts:
        print(c["panel"],c["smooth"],c["ADD1"],c["HEIGHT"],c["delta"],c["lo"],c["hi"],c["status"])
    print("Verified historical diagnostic only; no confirmation panels.")


if __name__=="__main__":
    report()

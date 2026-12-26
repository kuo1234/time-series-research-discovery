"""Audit the public VLM parallel1 release. Usage: python3 audit.py ZIP NEW_DIR"""
import argparse
from collections import defaultdict
import gzip
import hashlib
import io
import json
from pathlib import Path
import os
from zipfile import ZipFile

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd
from synthetic import audit_synthetic


DIGEST = "5a1f2d5a5ae4489c2a6551202c99fb9f3abb21cbc1ef97639ccb430a44a72044"
sha = lambda data: hashlib.sha256(data).hexdigest()


def verify(z):
    contents = dict(line.split("  ",1)[::-1] for line in z.read("SHA256SUMS").decode().splitlines())
    assert len(contents)==201 and len(z.namelist())==202 and set(z.namelist())==set(contents)|{"SHA256SUMS"}
    for name, digest in contents.items():
        assert sha(z.read(name)) == digest, name
    assert contents["freeze.json"] == "d1182e3a8865a637bd95e47a958965182259a24f7029c184d3facff78433b88f"
    assert contents["code/p1/U_SUMS"] == "d85bcd2641b02a6a31a1c5b2cbd4c4d39f778f567279b7c3a5c58a0a753f04a3"
    for line in z.read("code/p1/U_SUMS").decode().splitlines():
        h, n = line.split()
        assert contents[os.path.normpath("code/p1/"+n)] == h
    data, pred, opened, final = [json.loads(z.read(n+".json")) for n in
                                 ("input_seal","pred_seal","truth_opened","score_seal")]
    assert data["utc"] < pred["utc"] < opened["utc"] < final["utc"]
    assert pred["inputs"] == contents["input_seal.json"]
    assert contents["pred_seal.json"] == opened["predictions"] == final["predictions"]
    assert set(data["files"]) == set(pred["files"]) == set(pred["curves"])
    assert sum(pred["views"].values()) == 40466 and max(pred["views"].values()) == 160
    assert sum(v["requests"] for v in pred["receipts"].values()) == 39415
    for n, h in final["files"].items():
        assert contents[n] == h
    for gate, digest in data["gates"].items():
        name = "synthetic/"+gate+"_gate.json"
        doc = json.loads(z.read(name))
        assert contents[name] == digest and all(doc["conditions"][k]["passed"] for k in doc["deciding"])
    return pred


class Resample:
    def __init__(self, sources):
        self.sources = sources
        n = sources.nunique()
        samples = np.random.default_rng(4218402).integers(n,size=(10000,n))
        weights = np.zeros((10000,n))
        np.add.at(weights, (np.arange(10000)[:,None],samples), 1)
        self.weight = np.vstack([np.ones(n),weights,1-np.eye(n)])

    def values(self, top, bottom, by_source=False):
        v = pd.concat([top,bottom],axis=1)
        if not by_source:
            assert v.index.equals(self.sources.index)
            v = v.groupby(self.sources).sum()
        assert v.index.tolist() == sorted(self.sources.unique())
        n,d = (self.weight @ v.to_numpy(float)).T
        return np.divide(n,d,out=np.full_like(n,np.nan),where=d!=0)


def summarize(draws):
    boot, loo = draws[1:10001], draws[10001:]
    ok = np.isfinite(draws).all()
    low, high = np.quantile(boot,[.025,.975]) if ok else (np.nan,np.nan)
    return dict(delta=draws[0],lo=low,hi=high,valid=np.isfinite(boot).sum(),
                drop_min=loo.min(),drop_max=loo.max(),defined=ok)


def audit_real(table, emit, route, pred):
    f = table("files.csv.gz")
    a = table("alarms.csv.gz")
    tr = table("transitions.csv.gz")
    frozen = table("paired.csv").fillna({"alpha":""})
    key = ["key","smooth","arm"]
    assert len(f)==350*25*3 and not f.duplicated(key).any()
    assert len(a)==350*25*13 and not a.duplicated(key+["alpha"]).any()
    assert tr.event.nunique() == 16308 and len(tr) == 6*16308
    assert a.single_C.isna().equals(a.single_N.eq(0))
    a.single_C = a.single_C.fillna(0)
    assert (a.FN+a.short_C+a.long_C).equals(a.events)
    assert (a.short_P+a.long_P <= a.multi_P).all()
    assert ((a.multi_count!=a.height_count) & a.smooth.ne("NONE")).sum()==0
    assert (a.multi_count!=a.height_count).sum()==1
    for row in f[(f.smooth=="NONE") & (~f.arm.isin(["M2","N0"]))].itertuples():
        assert row.curve_sha256 == pred["curves"][row.key][row.arm]
    m = f[(f.arm=="M2") & (f.smooth=="NONE")].set_index("key").sort_index()
    assert m.index.is_unique and len(m)==350 and m.u279.sum()==279
    assert f.source.equals(f.key.map(m.source)) and a.source.equals(a.key.map(m.source))
    assert f.u279.equals(f.key.map(m.u279)) and a.u279.equals(a.key.map(m.u279))
    flags = tr.groupby(key)[["C","P","Pmulti"]].sum()
    counts = a[a.alpha=="0.1"].set_index(key).loc[flags.index]
    np.testing.assert_array_equal(flags.to_numpy(),np.stack(
        [counts.short_C+counts.long_C,counts.short_P+counts.long_P,counts.multi_P],axis=1))
    # Replicated controls are collapsed per file before source resampling.
    def collapse(data, keys):
        t = data.copy()
        t.loc[t.arm.str.startswith("PERM"),"arm"]="PERM"
        grouped = t.groupby(keys)
        reps = grouped.size()
        assert np.all(reps==np.where(reps.index.get_level_values("arm")=="PERM",20,1))
        return grouped.mean(numeric_only=True).reset_index()

    curves = collapse(f,key)
    alarms = collapse(a,key+["alpha"])
    metrics = {
        "empty_per_10k":("FP","T",10000),"normal_fpr":("outside","normal",1),
        "miss_rate":("FN","events",1),"all_miss":("all_miss",None,1),
        "long_split":("long_split","long_N",1),"multi":("multi_P","events",1),
        "height":("height_P","events",1),"pair":("pair_P","pair_N",1),
        "single":("single_P","single_N",1),"short_C":("short_C","short_N",1),
        "short_P":("short_P","short_N",1),"long_C":("long_C","long_N",1),
        "long_P":("long_P","long_N",1)}
    extra, summary, changes, checked = [], [], [], 0
    for panel, pop in [("U350",m),("U279",m[m.u279])]:
        ids = pop.index
        sampler = Resample(pop.source)
        ones = pd.Series(1., index=ids)
        for smooth in ["NONE","Bi","CAP240"]:
            def rows(t):
                return {k:v.set_index("key").loc[ids] for k,v in t.groupby("arm")}
            ranks = rows(curves[curves.smooth==smooth])
            alarms_sm = alarms[alarms.smooth==smooth]
            by_a = {alpha:rows(t) for alpha,t in alarms_sm.groupby("alpha")}
            values = {}
            for arm, curve in ranks.items():
                for metric in ["vus","ap","VUS-ROC","AUC-ROC"]:
                    values[arm,"",metric]=sampler.values(curve[metric],ones)
                f1 = defaultdict(list)
                for alpha, arms in by_a.items():
                    b = arms[arm]
                    for label,(num,den,mult) in metrics.items():
                        if arm in ("FULL","M2","N0"):
                            values[arm,alpha,label]=sampler.values(b[num]*mult,b[den] if den else ones)
                    if alpha.startswith("0."):
                        g = b.groupby(pop.source).sum(numeric_only=True)
                        f1["author"].append((2*g.TP/(2*g.TP+g.FP+g.FN)).fillna(0).rename(alpha))
                        f1["match"].append((2*g.match/(g.boxes+g.events)).fillna(0).rename(alpha))
                for kind, pieces in f1.items():
                    frame = pd.concat(pieces,axis=1)
                    for mode, top in [("0.1",frame["0.1"]),("max",frame.max(axis=1))]:
                        values[arm,"",kind+"_"+mode] = sampler.values(top,top*0+1,True)
            for row in frozen[(frozen.panel==panel)&(frozen.smooth==smooth)].itertuples():
                l = values["FULL",row.alpha,row.metric]
                r = values[row.reference,row.alpha,row.metric]
                diff = summarize(row.direction*(l-r))
                assert diff["valid"] == row.valid
                fields = ("delta","lo","hi","drop_min","drop_max")
                np.testing.assert_allclose([l[0],r[0]]+[diff[k] for k in fields],
                    [row.left,row.right]+[getattr(row,k) for k in fields],atol=1e-10,rtol=0,equal_nan=True)
                checked += 1
            for arm in ranks:
                summary.append(dict(panel=panel,smooth=smooth,arm=arm,**{
                    k:values[arm,"",k][0] for k in ["vus","ap","author_max","match_max","author_0.1","match_0.1"]}))
            if smooth=="NONE":
                continue
            for alpha, arms in by_a.items():
                x,y = arms["FULL"],arms["M2"]
                if alpha.startswith("K"):
                    assert x.points.equals(y.points)
                for arm,b in arms.items():
                    if arm=="PERM":
                        continue
                    totals = b.sum()
                    fields = "boxes points FP outside FN short_C single_C long_C short_P single_P long_P pair_P normal_peaks multi_count height_count multi_P height_P".split()
                    changes.append(dict(panel=panel,smooth=smooth,alpha=alpha,arm=arm,
                                        **{k:int(totals[k]) for k in fields}))
                for name, num, den in [
                    ("multi_minus_height",x.multi_P-x.height_P,y.events),
                    ("multi_minus_main",x.multi_P-x.short_P-x.long_P,y.events),
                    ("2_60_P",x.short_P-x.single_P-y.short_P+y.single_P,y.short_N-y.single_N),
                    ("2_60_C",x.short_C-x.single_C-y.short_C+y.single_C,y.short_N-y.single_N),
                    ("single_C",x.single_C-y.single_C,y.single_N),
                    ("all_P",x.short_P+x.long_P-y.short_P-y.long_P,y.events)]:
                    extra.append(dict(panel=panel,smooth=smooth,alpha=alpha,metric=name,
                        change=int(num.sum()),total=int(den.sum()),**summarize(sampler.values(num,den))))
    assert checked==len(frozen)==844
    emit("scores",summary)
    emit("budgets",changes)
    emit("contrasts",extra)
    diagnostics(m,curves,a,tr,route,emit)
    print("Verified",len(f),"rank rows,",len(a),"alarm rows,",len(tr),"event rows and",checked,"contrasts")

def diagnostics(m,curves,a,tr,route,emit):
    ids = m.index
    pivot = curves[curves.smooth=="NONE"].pivot(index="key",columns="arm",values="vus").loc[ids]
    d = pivot.FULL-pivot.M2
    base = a[(a.alpha=="0.1")&(a.smooth=="Bi")]
    x,y = [base[base.arm==k].set_index("key").loc[ids] for k in ["FULL","M2"]]
    h = (x.select_dtypes("number")-y.select_dtypes("number"))[
        "FP FN points outside short_C long_C single_C single_P short_P long_P pair_P".split()].copy()
    h["P_2_60"]=h.short_P-h.single_P
    h["d_height"]=x.multi_P-x.height_P
    h["adds"]=x.multi_count-x.boxes
    h["wins"]=d>1e-9
    h["losses"]=d< -1e-9
    r = route[route.split=="u"].copy()
    for name,cond in [("up",r.action==1),("down",r.action==-1),("first",r.section),
                      ("micro",r.micro),("asked",r.asked),("budget",r.reason=="budget"),
                      ("wide",(r.width>60)&(r.action==1)),("large",(r.width==960)&(r.action==1))]:
        h[name]=r[cond].groupby("key").cells.sum().reindex(ids,fill_value=0)
    assert h.asked.sum()==8939
    assert pivot.loc[h.up+h.down==0,"FULL"].equals(pivot.loc[h.up+h.down==0,"M2"])
    panels = []
    def record(group,mask):
        t = h[mask].sum()
        panels.append(dict(group=group,n=int(mask.sum()),delta=d[mask].mean(),effect_sum=d[mask].sum(),
            **pivot[mask].mean().to_dict(),**{k:int(t[k]) for k in t.index}))
    for s in sorted(m.source.unique()):
        record(s,m.source==s)
    for col, cond in [("all",m.source.notna()),("U279",m.u279),("no_UCR",m.source!="UCR"),
                      ("without_three",~m.source.isin(["Stock","TAO","TODS"])),
                      ("without_four",~m.source.isin(["Stock","TAO","TODS","YAHOO"])),
                      ("only_up",(h.up>0)&(h.down==0)),("only_down",(h.up==0)&(h.down>0)),
                      ("both",(h.up>0)&(h.down>0)),("neither",(h.up==0)&(h.down==0)),
                      ("any_960_up",h.large>0),("any_wide_up",h.wide>0),
                      ("only_60_up",(h.up>0)&(h.wide==0)),("budget",h.budget>0),
                      ("no_budget",h.budget==0),("no_section",h["first"]==0),
                      ("any_section",h["first"]>0),("no_micro",h.micro==0),
                      ("any_micro",h.micro>0),("higher_single",h.single_P>0),
                      ("higher_short",h.short_P>0),("higher_vus",d>1e-9),
                      ("higher_both",(d>1e-9)&(h.short_P>0))]:
        record(col,cond)
    emit("groups",panels)
    cells = route.groupby(["split","width","asked","action","section","micro"]).cells.sum().reset_index()
    emit("route",cells)
    trans = []
    for smooth in ["Bi","CAP240"]:
        f = tr[tr.smooth==smooth].pivot(index=["key","event"],columns="arm",values=["C","P","Pmulti"])
        for panel,index in [("U350",ids),("U279",ids[m.u279])]:
            t = f[f.index.get_level_values("key").isin(index)]
            for scope,mask in [("both",t.C.M2&t.C.FULL),("lost",t.C.M2&~t.C.FULL),
                               ("new",~t.C.M2&t.C.FULL),("neither",~t.C.M2&~t.C.FULL)]:
                z = t[mask]
                trans.append(dict(panel=panel,smooth=smooth,coverage=scope,n=len(z),
                                  retained=(z.P.M2&z.P.FULL).sum(), lost=(z.P.M2&~z.P.FULL).sum(),
                                  new=(~z.P.M2&z.P.FULL).sum(), recovered_by_extra=(z.P.M2&~z.P.FULL&z.Pmulti.FULL).sum(),
                                  new_by_extra=(~z.P.M2&~z.P.FULL&z.Pmulti.FULL).sum()))
    emit("transitions",trans)


def cross_release(path, table, read, emit, route):
    """Use the public M2 release's event width/gap classes, return totals only."""
    assert sha(path.read_bytes()) == "35b5600118e16d45c065edee7ad1db31c488f40b22e8bac0fb86a2488c2fae7d"
    with ZipFile(path) as old:
        inp = json.loads(read("input_seal.json"))
        assert json.loads(old.read("pred_seal.json"))["files"] == inp["files"]
        assert sha(old.read("roster.csv")) == inp["roster"]
        def csv(name,fields=None):
            with old.open(name) as fp:
                return pd.read_csv(fp,usecols=fields,compression="gzip" if name.endswith(".gz") else None,
                                   dtype={"alpha":str},float_precision="round_trip",low_memory=False)
        keys = ["key","arm","smooth"]
        ref = csv("direct_per_file.csv").rename(columns={"method":"arm"}).set_index(keys)
        f = table("files.csv.gz")
        f = f[f.arm.isin(["M2","N0"])].set_index(keys)
        assert len(f) == 2100 and ref.index.is_unique
        np.testing.assert_allclose(ref.loc[f.index,"vus"],f.vus,rtol=0,atol=1e-9)
        keys += ["alpha"]
        ref = csv("alarms.csv.gz",["key","method","smooth","alpha","merged","rule",
                   "TP","FP","FN","tp11","alerts","outside","points"])
        ref = ref[(ref.merged==0)&(ref.rule=="fixed")].rename(columns={
            "method":"arm","tp11":"match","alerts":"boxes"}).set_index(keys)
        a = table("alarms.csv.gz")
        a = a[a.arm.isin(["M2","N0"]) & a.alpha.str.startswith("0.")].set_index(keys)
        cols = ["TP","FP","FN","match","boxes","outside","points"]
        assert len(a)==6300 and ref.index.is_unique
        np.testing.assert_array_equal(ref.loc[a.index,cols],a[cols])
        events = csv("events.csv.gz")
    ev = events[(events.rule=="fixed") & (events.alpha=="0.1") & (events.smooth=="Bi")].copy()
    # Same forward identifier mapping as score_u.py:329 on the public ordinal.
    ev["event"] = [sha(f"{r.key}|event|{r.event_id}".encode())[:16] for r in ev.itertuples()]
    ev = ev.set_index(["key","event"],verify_integrity=True)
    tr = table("transitions.csv.gz")
    t = tr[tr.smooth=="Bi"].pivot(index=["key","event"],columns="arm",values=["C","P","Pmulti"])
    assert len(ev)==len(t)==16308
    t = t.loc[ev.index]
    for arm in ["M2","N0"]:
        for stat in ["C","P"]:
            np.testing.assert_array_equal(t[stat,arm],ev[arm+"_"+stat])
    c, p, full = t.C, t.P, t.Pmulti.FULL
    flags = pd.DataFrame(dict(old_C=c.M2,new_C=c.FULL,lost_C=c.M2&~c.FULL,gained_C=~c.M2&c.FULL,
        old_P=p.M2,new_P=p.FULL,multi=full,lost_P=p.M2&~p.FULL,gained_P=~p.M2&p.FULL,
        lost_with_box=p.M2&c.FULL&~p.FULL,gained_same_cover=~p.M2&c.M2&p.FULL,
        extra_rescued=p.M2&~p.FULL&full,extra_new=~p.M2&~p.FULL&full))
    r = route[(route.split=="u") & route.action.ne(0)]
    up = set(r.key[r.action==1])-set(r.key[r.action==-1])
    distance = pd.cut(ev.M2_distance,[-1,0,2,4,12,np.inf],labels=["hit","1_2","3_4","5_12","over12"])
    rows=[]
    for group,subset in [("all",np.ones(len(ev),bool)),
                         ("up_only",ev.index.get_level_values("key").isin(up))]:
        for width in ["one","two60","long","any"]:
            keep = subset & (True if width=="any" else ev.width.eq(width))
            for name,mask in [("all",True),("uncovered",~c.M2)] + [
                ("gap_"+k,ev.gap.eq(k)) for k in ["near","mid","isolated"]] + [
                ("distance_"+k,distance.eq(k)) for k in distance.cat.categories]:
                b = flags[keep & mask]
                rows.append(dict(group=group,width=width,subset=name,n=len(b),**b.sum().astype(int).to_dict()))
    emit("event_detail",rows)
    # A nearest gap <240 is necessary but not sufficient for a given adjacent
    # pair to qualify. Use the per-file denominator and the known main hits.
    limits = []
    ordered = ev.reset_index().sort_values(["key","event_id"])
    assert ordered.groupby("key").event_id.diff().dropna().eq(1).all()
    order = ordered.set_index(["key","event"]).index
    eligible = (ordered.width.ne("long") & ordered.gap.ne("isolated")).to_numpy()
    alarms = table("alarms.csv.gz")
    for sm in ("Bi","CAP240"):
        main = tr[(tr.arm=="FULL")&(tr.smooth==sm)].set_index(["key","event"]).loc[order].reset_index()
        possible = eligible & np.roll(eligible,1) & main.key.eq(main.key.shift())
        primary = main.P & main.P.shift(fill_value=False)
        multi = main.Pmulti & main.Pmulti.shift(fill_value=False)
        assert not (primary & ~multi).any()
        z = pd.DataFrame(dict(possible=possible,primary=possible & primary,
                              extra=possible & multi & ~primary)).groupby(main.key).sum()
        b = alarms[(alarms.arm=="FULL")&(alarms.smooth==sm)&(alarms.alpha=="0.1")].set_index("key")
        z = z.join(b[["pair_N","pair_P","source","u279"]])
        assert z.primary.ge(z.pair_P).all()
        slack = (z.possible-z.primary)-(z.pair_N-z.pair_P)
        assert slack.min()>=0
        z["lower"] = z.pair_P+(z.extra-slack).clip(lower=0)
        z["upper"] = z.pair_P+np.minimum(z.extra,z.pair_N-z.pair_P)
        for panel, subset in [("U350",z),("U279",z[z.u279])]:
            for src,part in [("ALL",subset),*subset.groupby("source")]:
                limits.append(dict(panel=panel,smooth=sm,source=src,**part.drop(columns=["source","u279"]).sum().to_dict()))
    emit("dense_bounds",limits)

    print("Reconciled M2/N0: 2100 ranks, 6300 alarm rows, 16308 Bi events")


def run(path,dest,baseline):
    if not __debug__:
        raise ValueError("Do not disable assertions")
    if sha(path.read_bytes()) != DIGEST:
        raise ValueError("Unexpected release ZIP")
    dest.mkdir(parents=True,exist_ok=False)

    def emit(name,data):
        pd.DataFrame(data).to_csv(dest/(name+".csv"),index=False,float_format="%.12g")

    with ZipFile(path) as z:
        pred = verify(z)
        def read(name):
            b = z.read(name)
            return gzip.decompress(b) if name.endswith(".gz") else b

        def table(name):
            return pd.read_csv(io.BytesIO(read(name)),float_precision="round_trip",
                               dtype={"alpha":str},low_memory=False)

        route = table("route.csv.gz")
        if baseline:
            cross_release(baseline,table,read,emit,route)
        audit_real(table,emit,route,pred)
        audit_synthetic(table,read,route,emit)
        print("PASS: public aggregate audit and synthetic replay")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("dest",type=Path)
    parser.add_argument("--baseline",type=Path)
    args = parser.parse_args()
    run(args.archive,args.dest,args.baseline)

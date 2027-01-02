"""Independent review of the public NIGHT13 archive. No model, private data or upstream scorer."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

PIN = "7bcb6205d5a2f5d48d72626a76a590262127ccdc795c6bdb9bc6f2f1b4561cc8"
ROOT = "night13_results_v1/"
ARMS = ["LOCAL", "C_JOINT", "PERM", "C_LONG", "C_SHORT", "S_ONLY"]
KEY = ["mode", "policy", "arm"]
PARTS = {
    "events": ["long1_5", "long6", "mixed", "short"],
    "density": ["zero", "below_1pct", "at_least_1pct"],
    "overlap": ["U279", "OTHER71"]
}


def equal(a,b):
    np.testing.assert_allclose(a,b,atol=2e-10,rtol=0)


def check_zip(archive, tree):
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==PIN
    external = archive.with_suffix(".zip.sha256")
    if external.is_file():
        assert external.read_text().split()[0]==PIN
    z = zipfile.ZipFile(archive)
    assert z.testzip() is None
    names = [s for s in z.namelist() if not s.endswith("/")]
    lines = z.read(ROOT+"SHA256SUMS").decode().splitlines()
    assert len(names)==len(set(names))==len(lines)+1
    verified = set()
    for line in lines:
        h, name = line.split(maxsplit=1)
        name = name.removeprefix("./")
        assert name not in verified and ".." not in Path(name).parts
        content = z.read(ROOT+name)
        assert hashlib.sha256(content).hexdigest()==h
        if tree:
            rel = name[5:] if name.startswith("code/") else "night13/"+name
            assert (tree/rel).read_bytes()==content, rel
        verified.add(name)
    assert {ROOT+s for s in verified} | {ROOT+"SHA256SUMS"}==set(names)
    config = json.loads(z.read(ROOT+"manifest.json"))
    assert config["exposed"] and config["D"]["real"]==0
    return z,len(lines)


def ranking(read,save):
    r = read("ranking.csv").set_index("arm")
    assert r.index.is_unique and len(r)==22 and (r.n==350).all()
    assert (r.status=="OK").all() and (r.max_error<1e-9).all()
    assert r.index[r.vus>=.69].tolist()==["LOCAL"] and r.vus.max()<.7
    official = pd.concat([read("official_metrics.csv"),read("local_metrics.csv")]).set_index("arm")
    assert len(official)==9 and official.index.is_unique
    for a,row in official.drop(index="N0").iterrows():
        equal(r.loc[a,["vus","AP","standard"]].astype(float),
              row[["VUS-PR","AP","Standard-F1"]].astype(float))
    g = read("rank_groups.csv").query('reference=="W2"')
    ceiling = []
    for kind,panels in PARTS.items():
        p = g[g.panel.isin(panels)]
        sizes = p.pivot(index="panel",columns="arm",values="n")
        assert (sizes.nunique(axis=1)==1).all() and sizes.W2.sum()==350
        for k in ["vus","AP"]:
            table = p.pivot(index="panel",columns="arm",values=k)
            equal((table*sizes).sum()/350,r.loc[table.columns,k])
        table = p.pivot(index="panel",columns="arm",values="vus")
        for lib,arms in [("pair",["LOCAL","C_JOINT"]),("all22",list(table))]:
            v = table[arms]
            score = float((v.max(axis=1)*sizes.W2).sum()/350)
            ceiling.append(dict(grouping=kind,library=lib,oracle=score,over_LOCAL=score-r.loc["LOCAL","vus"],
                                chosen="|".join(f"{i}={v.loc[i].idxmax()}" for i in panels)))
    long5 = g[g.panel=="long1_5"].set_index("arm")
    volume = long5.loc["LOCAL","n"]/350
    room = volume*(long5.loc["CAP240","vus"]-long5.loc["LOCAL","vus"])
    ceiling.append(dict(grouping="events",library="single_switch",oracle=r.loc["LOCAL","vus"]+room,
                        over_LOCAL=room,chosen="long1_5=CAP240|rest=LOCAL",
                        fraction_to_70=(.7-r.loc["LOCAL","vus"])/room))
    save("oracle",ceiling)
    by = g.pivot(index="panel",columns="arm",values="vus")
    n = g.query("arm=='W2'").set_index("panel").n
    decomp = []
    for arm,base in [("LOCAL","W2"),("C_JOINT","C_LONG"),("C_JOINT","C_SHORT"),
                     ("C_SHORT","PERM"),("C_LONG","PERM"),("LOCAL","C_JOINT")]:
        for panel in by.index:
            if panel in ["active","inactive"]:
                continue
            diff = by.loc[panel,arm]-by.loc[panel,base]
            decomp.append(dict(panel=panel,arm=arm,reference=base,n=n[panel],delta=diff,
                               contribution=diff*n[panel]/350))
    save("subgroups",decomp)
    q = read("rank_sources.csv").query('reference=="W2"')
    u = q.pivot(index="source",columns="arm",values="contribution")
    counts = q.query('arm=="LOCAL"').set_index("source").n
    assert len(u)==20 and counts.sum()==350 and counts["pooled"]==4
    equal(u.sum(),r.loc[u.columns,"vus"]-r.loc["W2","vus"])
    effects = []
    for label,d in {
        "LOCAL-W2":u.LOCAL, "LOCAL-C_JOINT":u.LOCAL-u.C_JOINT,
        "C_JOINT-W2":u.C_JOINT, "C_LONG-PERM":u.C_LONG-u.PERM,
        "C_SHORT-PERM":u.C_SHORT-u.PERM, "C_JOINT-C_LONG":u.C_JOINT-u.C_LONG,
        "C_JOINT-C_SHORT":u.C_JOINT-u.C_SHORT,
        "interaction":u.C_JOINT-u.C_LONG-u.C_SHORT+u.PERM
    }.items():
        for src,part in d.items():
            k = counts[src]
            effects.append(dict(effect=label,omitted=src,n=k,full=d.sum(),contribution=part,
                                group_mean=part*350/k,share=part/d.sum(),
                                remaining=(d.sum()-part)*350/(350-k)))
    save("source_influence",effects)
    return r,counts


def alarms(read,save,counts):
    agg = read("alarm/alarm.csv.gz").query('panel=="U350"').set_index(KEY)
    f = read("alarm/f1_source.csv").query('panel=="U350"')
    assert len(f)==23*22*13 and not f.duplicated(KEY+["source"]).any()
    assert (f.groupby(KEY).n.sum()==350).all()
    mass = f.groupby("source").n.first()
    equal(mass.loc[counts.drop("pooled").index],counts.drop("pooled"))
    assert (mass[~mass.index.isin(counts.index)]==1).sum()==4
    for name,cols in {"author_f1":["edges","empty","missed"],
                      "one_f1":["tp11","fp11","fn11"],
                      "point_micro":["tp_points","normal","fn_points"]}.items():
        tp,fp,fn = [f[c] for c in cols]
        equal(2*tp/(2*tp+fp+fn).clip(lower=1),f[name])
    alpha = f[f.policy.str.startswith("a0.")]
    oracle = alpha.groupby(["mode","arm","source"]).author_f1.max()
    f["maximum"] = oracle.reindex(pd.MultiIndex.from_frame(f[["mode","arm","source"]])).values
    equal(f.maximum,f.author_oracle)
    grouped = f.groupby(KEY)
    for col in ["author_f1","one_f1","author_oracle"]:
        equal(grouped[col].mean(),agg[col].sort_index())
    for col in ["points","tp_points","normal","boxes","empty","missed","tp11","edges","truth_points"]:
        equal(grouped[col].sum(),agg[col].sort_index())
    equal((f.point_f1*f.n).groupby([f[k] for k in KEY]).sum()/350,agg.point_f1.sort_index())
    for name in ["single","short2","short","long","peak_single","peak_short2","peak_short","peak_long"]:
        for (mode,policy),a in agg.groupby(level=[0,1]):
            equal(a[name]-a.loc[(mode,policy,"M2"),name],a["gain_"+name]-a["lost_"+name])
    assert (agg["short"]==agg.single+agg.short2).all()
    # Pair using the *public*, sorted, pseudonymous IDs. The private RNG ordering is unknown.
    order = np.random.default_rng(13).integers(0,23,(10000,23))
    draws = np.zeros((10000,23),dtype=np.int32)
    np.add.at(draws,(np.arange(10000)[:,None],order),1)
    rows,policies = [],[]
    f = f.set_index(KEY+["source"]).sort_index()
    for mode in ["Bi","CAP240"]:
        for policy in ["a0.1","points","boxes_points"]:
            base = f.loc[(mode,policy,"M2")]
            ref = agg.loc[(mode,policy,"M2")]
            for arm in ARMS:
                z = f.loc[(mode,policy,arm)]
                cur = agg.loc[(mode,policy,arm)]
                assert z.index.equals(base.index)
                if policy!="a0.1":
                    equal(z.points,base.points)
                if policy=="boxes_points":
                    equal(z.boxes,base.boxes)
                fields = ["author_f1","one_f1","point_f1","normal","empty","tp_points"]
                if policy=="a0.1":
                    fields.append("maximum")
                for col in fields:
                    delta = (z[col]-base[col]).to_numpy()
                    denom = np.ones(23) if col in ["author_f1","one_f1","maximum"] else z.n.to_numpy()
                    num = delta*denom if col=="point_f1" else delta
                    value = num.sum()/denom.sum()
                    colname = "author_oracle" if col=="maximum" else col
                    equal(value,(cur[colname]-ref[colname])/(350 if col in ["normal","empty","tp_points"] else 1))
                    lo,hi = np.quantile((draws@num)/(draws@denom),[.025,.975])
                    loo = (num.sum()-num)/(denom.sum()-denom)
                    rows.append(dict(arm=arm,mode=mode,policy=policy,metric=col,delta=value,lo=lo,hi=hi,
                                     pos=int((delta>1e-12).sum()),neg=int((delta< -1e-12).sum()),
                                     loo_min=loo.min(),loo_max=loo.max()))
                changes = {k:cur[k]-ref[k] for k in ["points","normal","empty","tp_points","covered_long",
                           "short","single","long","peak_single","peak_short2","peak_long","one_f1","author_f1"]}
                policies.append(dict(mode=mode,policy=policy,arm=arm,**changes,
                           **{k:cur[k] for k in ["lost_long","lost_short","lost_peak_single","lost_peak_long",
                              "less_long","fallback","full_fallback"]}))
    save("paired_bootstrap",rows)
    save("policy_deltas",policies)
    return agg,f


def singleton(read,save,agg,f):
    # A missed non-singleton consumes >=2 FN points. Partially covered events
    # may consume additional FN points, making this deliberately conservative.
    base = f.loc[("Bi","a0.1","M2")].copy()
    base["min_single"] = (2*base.events-base.truth_points).clip(lower=0)
    base["min_unseen"] = (2*base.missed-base.fn_points).clip(lower=0)
    base["slots"] = 25*base.n
    base["min_unserved"] = (base.min_unseen-base.slots).clip(lower=0)
    dense = base.nlargest(2,"events")
    fields = ["n","events","truth_points","tp_points","missed","fn_points","min_single",
              "min_unseen","slots","min_unserved"]
    save("capacity",base[fields].sort_values("events",ascending=False).reset_index())
    primary = agg.loc[("Bi","a0.1","M2")]
    missing = int(primary.truth_single-primary.single)
    min_unseen = int(dense.min_unseen.sum())
    min_unserved = int(dense.min_unserved.sum())
    info = dict(outside=missing,files=int(dense.n.sum()),events=int(dense.events.sum()),
                min_single=int(dense.min_single.sum()),min_unseen=min_unseen,
                share_lower=min_unseen/missing,min_unserved=min_unserved,
                max_possible_new=missing-min_unserved,
                max_possible_recall=1-min_unserved/missing)
    assert 0<=min_unserved<=min_unseen<=missing
    equal(base.fn_points,base.truth_points-base.tp_points)
    assert base.min_unseen.sum()<=missing
    bounds = []
    for k in [1,5,10,25,50,100,250,500,1000]:
        unserved = int((base.min_unseen-k*base.n).clip(lower=0).sum())
        upper = min(missing-unserved,k*350)
        bounds.append(dict(per_file=k,marks=350*k,remaining_lower=missing-upper,
                           recovery_upper=upper,recall_upper=upper/missing))
    save("singleton_bounds",bounds)
    for arm in ["M2"]+ARMS:
        v = f.loc[("Bi","a0.1",arm)].loc[dense.index]
        info[arm] = {k:int(v[k].sum()) for k in ["missed","boxes","normal","tp_points"]}
    funnel = read("marks/singleton_funnel.csv").query(
        'panel=="U350" and arm=="C_JOINT" and group=="all"').set_index("state")
    assert funnel.loc["outside","events"]==missing
    sequence = ["events"]+["survive_"+k for k in
        ["candidate","ink","residual","fine","score","local_max","spacing","quota","exact"]]
    assert (np.diff(funnel[sequence].values,axis=1)<=0).all()
    for mode in ["Bi","CAP240"]:
        for tag,arm in [("pre","C_LONG"),("post","C_JOINT")]:
            a = agg.loc[(mode,"a0.1",arm)]
            assert a.single==funnel[f"{mode}_{tag}_alarm"].sum()
            assert a.peak_single==funnel[f"{mode}_{tag}_peak"].sum()
    save("singleton_flow",funnel[sequence+["Bi_pre_alarm","Bi_post_alarm","Bi_pre_peak","Bi_post_peak",
           "survive_Bi_alarm","survive_Bi_peak","CAP240_pre_alarm","CAP240_post_alarm",
           "CAP240_pre_peak","CAP240_post_peak","survive_CAP240_alarm","survive_CAP240_peak"]].reset_index())
    m = read("marks/budget.csv").query('panel=="U350"').set_index(["policy","arm"])
    pairs = read("marks/paired.csv").query('panel=="U350"').set_index(["policy","arm","reference"])
    stage = []
    for kind in ["context","group","m2","single"]:
        policy = kind+".5windows"
        prev = None
        for arm in ["ink3","s3","s2","pool"]:
            v = m.loc[(policy,arm)]
            assert v.sent==8750 and v.sent_none+v.sent_isolated+v.sent_dense==8750
            assert v.new_single<=v.visible<=v.oracle
            assert v.new_single<=v.pooled_cap
            # Count distinct hits first, then separate those already seen by the base.
            seen = v.sent-v.normal-v.repeat_event-v.new_total
            assert seen>=0
            changes = {}
            if prev is not None:
                changes = {"delta_"+k:int(v[k]-prev[k]) for k in
                    ["new_single","normal","repeat_event","new_total","sent_dense"]}
            if arm!="ink3":
                pair = pairs.loc[(policy,arm,"ink3")]
                assert pair.single_gain-pair.single_lost==v.new_single-m.loc[(policy,"ink3"),"new_single"]
            stage.append(dict(windows=kind,arm=arm,visible=int(v.visible),capacity=int(v.pooled_cap),
                         new_single=int(v.new_single),new_total=int(v.new_total),normal=int(v.normal),
                         repeats=int(v.repeat_event),old_distinct=int(seen),sent_dense=int(v.sent_dense),
                         hit_dense=int(v.hit_dense),**changes))
            prev = v
    save("mark_steps",stage)
    return info


def main():
    p = argparse.ArgumentParser()
    p.add_argument("archive",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--snapshot",type=Path,help="autofocus_v1 tree at 2193ddd2")
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("assertions required")
    z,n = check_zip(args.archive,args.snapshot)
    args.out.mkdir(parents=True,exist_ok=False)
    def read(name):
        return pd.read_csv(io.BytesIO(z.read(ROOT+name)),compression="gzip" if name.endswith(".gz") else None)
    def save(name,rows):
        pd.DataFrame(rows).to_csv(args.out/(name+".csv"),index=False,float_format="%.10f")
    cpu = read("gpu/gpu_controls.csv").query("used==1").set_index(["case","layer"])
    gpu = read("cuda/gpu_controls.csv").query("used==1").set_index(["case","layer"])
    equal(cpu.accepted.sort_index(),gpu.accepted.sort_index())
    rank,counts = ranking(read,save)
    agg,source = alarms(read,save,counts)
    info = singleton(read,save,agg,source)
    report = dict(zip_sha256=PIN,verified_files=n,ranking_arms=len(rank),alarm_policies=len(agg),
                  source_rows=len(source),capacity_top_two=info)
    (args.out/"checks.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print("Verified public aggregates",len(source),"source rows,",n,"files.")


if __name__=="__main__":
    main()

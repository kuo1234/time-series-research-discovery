"""Shared group summaries for the exposed audit and the frozen synthetic run."""
import numpy as np
import pandas as pd

import detect as d
import evaluate as ev


def locations(e,w):
    keys = ev.SETTING+["length_class"]
    cap = w.groupby(keys+["width"],as_index=False)[ev.CAP].sum()
    assert ((cap.P<=cap.K_pick)&(cap.K_pick<=cap.K_any)&(cap.K_any<=cap.C)&(cap.C<=cap.N)).all()
    x = e[e.arm.isin(d.FULL)]
    overlaps = x.groupby(keys+["bits"])[["covered","peak"]].sum()
    overlaps["events"] = x.groupby(keys+["bits"]).size()
    grid = x[keys].drop_duplicates().merge(pd.DataFrame({"bits":range(8)}),how="cross")
    o = grid.join(overlaps,on=keys+["bits"]).fillna(0)
    for label,bit in (("L",4),("G",2),("M_0",1)):
        o[label+"_only"] = o.events*(o.bits==bit)
        o[label] = o.events*((o.bits & bit)>0)
        assert o[label].sum()==x[label].sum()
    o["uncovered"] = o.events-o.covered
    o["union"] = o.events*(o.bits!=0)
    o["new_hit"] = o.peak*(o.bits==0)
    o["lost"] = (o.events-o.peak)*(o.bits!=0)
    o["retained"] = o.peak*(o.bits!=0)
    assert o.events.sum()==len(x) and o.peak.sum()==x.peak.sum()
    o["bits"] = o.bits.map(lambda n:f"{n:03b}")
    # Each marker is compared to the fixed-mask three-way output. Across
    # masks the reference flags are carried on the same original event.
    tables = []
    for marker in (*d.MARKS,*d.ROT):
        z = x[x[marker].notna()]
        if z.empty:
            continue
        values = dict(events=np.ones(len(z),dtype=int),covered=z.covered,peak=z[marker])
        for label,hit in (("same_LGM",z.peak),("orig",z.hit_orig),("A3P",z.hit_A3P),
                          ("AB",z.hit_AB),("AM0",z.hit_AM0),("AD",z.hit_AD),("parent",z.hit_parent)):
            values["gain_"+label] = z[marker]*(1-hit)
            values["lost_"+label] = (1-z[marker])*hit
            values["both_"+label] = z[marker]*hit
            values["neither_"+label] = (1-z[marker])*(1-hit)
            cov = z["cov_"+("orig" if label=="A3P" else label)] if label!="same_LGM" else z.covered
            values["covered_lost_peak_"+label] = (1-z[marker])*hit*z.covered
            values["lost_cover_"+label] = (1-z.covered)*cov
            values["gain_cover_"+label] = z.covered*(1-cov)
        table = pd.concat([z[keys],pd.DataFrame(values,index=z.index)],axis=1).groupby(keys).sum()
        assert (table.gain_orig+table.both_orig==table.peak).all()
        assert (table.gain_orig+table.both_orig+table.lost_orig+table.neither_orig==table.events).all()
        tables.append(table.reset_index().assign(marker=marker))
    loc = pd.concat(tables,ignore_index=True).merge(
        cap[cap.length_class.isin(ev.SIZES)][keys+["K_any","K_pick","P"]],on=keys,validate="many_to_one")
    assert (loc.peak<=loc.K_any).all()
    assert (loc.loc[loc.marker=="LGM_0","peak"]==loc.loc[loc.marker=="LGM_0","P"]).all()
    return loc,o,cap


def references(arm,policy):
    refs = {"orig":("A","raw","A"),"A3P":("A","raw","LGM_0"),
            "AD":("A+D111","raw","LGM_0")}
    if policy!="raw":
        refs["parent"] = (arm,"raw","LGM_0")
        if arm!="A":
            refs["same_policy"] = ("A",policy,"LGM_0")
        if policy=="guard":
            for k in ("weak","quota"):
                refs[k] = (arm,k,"LGM_0")
    elif arm in d.MAIN[1:]:
        refs["AM0" if arm=="A+B" else "AB"] = (
            "A+D000" if arm=="A+B" else "A+B","raw","LGM_0")
    return refs


def aggregate(s,e,extra):
    keys = ["batch","arm","direction","policy","alpha"]+extra
    totals = ev.scores(s.groupby(keys)[ev.COUNTS].sum(min_count=1))
    values = {"events":np.ones(len(e),dtype=int),"covered":e.covered,"peak":e.peak,
              "A_peak":e.A,"local_peak":e.L}
    for name in ("orig","A3P","AB","AM0","AD","parent","same_policy","weak","quota"):
        cov = e["cov_"+("orig" if name=="A3P" else name)]
        hit = e["hit_"+name]
        values[name+"_gain_cov"] = e.covered*(1-cov)
        values[name+"_lost_cov"] = (1-e.covered)*cov
        values[name+"_gain_peak"] = e.peak*(1-hit)
        values[name+"_lost_peak"] = (1-e.peak)*hit
        values[name+"_lost_peak_still_covered"] = (1-e.peak)*hit*e.covered
    event_counts = pd.concat([e[keys+["length_class"]],pd.DataFrame(values,index=e.index)],axis=1)
    wide = event_counts.groupby(keys+["length_class"]).sum().unstack("length_class")
    wide.columns = [length+"_"+field for field,length in wide]
    out = totals.join(wide).fillna({k:0 for k in wide}).reset_index()
    missing = {l+"_"+c:0 for l in ev.SIZES for c in values if l+"_"+c not in out}
    return pd.concat([out,pd.DataFrame(missing,index=out.index)],axis=1).copy()


def risk(s,e,real=False):
    s = s[s.arm.isin(d.FULL)]
    e = e[e.arm.isin(d.FULL)]
    # Real T strata with fewer than five inputs stay private. Overall and
    # dataset-level rows always include all inputs, including normal ones.
    groups = []
    for cols in ([],["source"],["T"],["source","T"]):
        t = aggregate(s,e,cols)
        if real and "T" in cols:
            t = t[t.series>=5]
        if "source" not in cols:
            t["source"] = "ALL"
        if "T" not in cols:
            t["T"] = "ALL"
        groups.append(t)
    t = pd.concat(groups,ignore_index=True)
    t["lineage_group"] = t.source
    nums = ["FP","FN","outside","inside","normal_fp","normal_alerted","injected_fp",
            "alerts","events","covered","peak","A_peak","normal_n","normal_points","F1","series"]
    nums += [length+"_"+k for length in ev.SIZES for k in ("events","covered","peak","A_peak")]
    keys = ["source","T","direction","alpha"]
    by = {(a,p):x.set_index(keys) for (a,p),x in t.groupby(["arm","policy"])}
    rows = []
    for (a,p),x in by.items():
        for label,(arm,policy,marker) in references(a,p).items():
            if (arm,policy) not in by:
                continue
            z = x.join(by[arm,policy][nums].add_prefix("ref_"),how="inner")
            for r in z.reset_index().to_dict("records"):
                if r["series"]!=r["ref_series"]:
                    continue
                assert r["events"]==r["ref_events"] and r["normal_n"]==r["ref_normal_n"]
                out = {k:v for k,v in r.items() if k not in x.columns or
                       not k.startswith(("one_","two60_","long_"))}
                out.update(ref=arm,ref_policy=policy,ref_marker=marker,comparison=label,marker="LGM_0")
                for length in ev.SIZES:
                    for c in ("events","covered","peak","A_peak","local_peak"):
                        out[length+"_"+c] = r[length+"_"+c]
                    for c in ("gain_cov","lost_cov","gain_peak","lost_peak","lost_peak_still_covered"):
                        out[length+"_"+c] = r[length+"_"+label+"_"+c]
                if marker=="A":
                    for prefix in ("","one_","two60_","long_"):
                        out["ref_"+prefix+"peak"] = r["ref_"+prefix+"A_peak"]
                for k in nums:
                    out["delta_"+k] = out[k]-out["ref_"+k]
                for length in ev.SIZES:
                    for field,short in (("peak","peak"),("covered","cov")):
                        assert out["delta_"+length+"_"+field]==(
                            out[length+"_gain_"+short]-out[length+"_lost_"+short])
                risk_ok = out["delta_FP"]<0 and all(out["delta_"+k]<=0 for k in (
                    "FN","outside","normal_fp","normal_alerted"))
                retain = all(out["delta_"+l+"_"+k]>=0 for l in ev.SIZES[:2] for k in ("covered","peak"))
                out["risk_status"] = ("PASS" if risk_ok else "FAIL") if r["normal_n"] else "INSUFFICIENT"
                out["short_status"] = ("PASS" if retain else "FAIL") if min(
                    r["one_events"],r["two60_events"]) else "INSUFFICIENT"
                out["normal_all_triggered"] = int(r["normal_alerted"]==r["normal_n"]>0)
                out["cal95_target"] = ("PASS" if r["normal_rate"]<=.05 else "FAIL") if (
                    p=="cal95" and r["normal_n"]) else "NA"
                rows.append(out)
    result = pd.DataFrame(rows)
    # A raw and A3P share a mask: exact ties are required in every risk field.
    same = (result.arm=="A") & (result.policy=="raw") & (result.comparison=="orig")
    assert result.loc[same,["delta_FP","delta_FN","delta_outside","delta_inside",
                            "delta_normal_fp","delta_normal_alerted","delta_F1"]].eq(0).all().all()
    result["A3P_risk_tie"] = same.astype(int)
    return result,result[result.policy!="raw"].copy()

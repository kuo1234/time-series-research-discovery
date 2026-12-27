"""Standard library only. Verify anonymous B summaries in the supplied directory."""
from collections import defaultdict
import csv
import math
from pathlib import Path

B1 = "PEAK SCORE CROSS SAME RANDOM EARLY MISPAIR MEDIAN MINUS_G FLANK".split()
B2 = "CTX SCORE CROSS SAME RANDOM MISPAIR".split()
B3 = "M2 VETO LOW NARROW".split()
REF = "CROSS SAME RANDOM EARLY MISPAIR".split()
TABLES = ("priority availability reference priority_upper veto outside capacity dense "
          "b_cost b_phase b_audit b_ci b_leave_out b_tail b_holm b_gate").split()
STANDARD = "panel arm reference policy n status reason".split()
TEXT = set(STANDARD)-{"n"} | {"group","metric","family"}


def check(ok, message):
    if not ok:
        raise ValueError("NIGHT15 B: "+message)


def close(a,b):
    return math.isclose(a,b,abs_tol=1e-10,rel_tol=1e-10)


def read(root,name):
    with (root/(name+".csv")).open(encoding="utf-8",newline="") as f:
        rdr = csv.DictReader(f)
        fields = rdr.fieldnames or []
        check(set(STANDARD)<=set(fields) and len(fields)==len(set(fields)),name+" columns")
        rows = list(rdr)
    check(rows,name+" empty")
    for row in rows:
        check(None not in row and None not in row.values(),name+" width")
        check(row["status"] in ("PASS","FAIL","PARTIAL","NOT_RUN") and
              (row["status"]=="PASS" or row["reason"]),name+" status")
        for key,value in row.items():
            if key not in TEXT and value!="":
                row[key] = float(value) if any(c in value for c in ".eE") else int(value)
                check(math.isfinite(row[key]),name+" nonfinite")
        check(isinstance(row["n"],int) and row["n"]>0,name+" denominator")
    return rows


def index(rows,fields):
    lookup = {tuple(r[k] for k in fields):r for r in rows}
    check(len(lookup)==len(rows),"duplicate rows")
    return lookup


def decisions(tables):
    def get(table,policy,arm):
        return next(r for r in tables[table] if (r["panel"],r["policy"],r["arm"])==("U350",policy,arm))
    results = []
    def decision(key,a,b,tests):
        failed = [name for name,ok in tests.items() if not ok]
        status = a["status"] if a["status"]!="PASS" else ("FAIL" if failed else "PASS")
        reason = "; ".join(filter(None,[a["reason"],*failed]))
        results.append(dict(panel="U350",arm=a["arm"],reference=b["arm"],policy=key,n=a["n"],
                            status=status,reason=reason,failed=len(failed)))
    p,c = [get("priority","first",a) for a in ("PEAK","CROSS")]
    decision("B1",c,p,{
        "no swappable first":get("availability","B1","CROSS")["swappable"]>0,
        "window":c["window"]>p["window"], "normal":c["normal"]<p["normal"],
        "box":c["box"]>=p["box"], "no in-box gain":c["inside"]>p["inside"],
        "short":c["short"]>=p["short"], "exact single":c["anchor_single"]>=p["anchor_single"],
        "lost long":c["lost_long"]==0})
    for a in ("SAME","RANDOM","MISPAIR"):
        other = get("priority","first",a)
        decision("B1_"+a,c,other,{"no window advantage":c["window"]>other["window"]})
    p,c = [get("outside","K5",a) for a in ("CTX","CROSS")]
    decision("B2",c,p,{
        "quota":c["sent"]==p["sent"]==25*c["n"],
        "single windows":c["single_windows"]>p["single_windows"], "new singles":c["single"]>p["single"],
        "events":c["events"]>=p["events"], "normal":c["normal"]<=p["normal"],
        "empty":c["empty"]<=p["empty"], "no cost reduction":c["normal"]<p["normal"] or c["empty"]<p["empty"],
        "lost long":c["lost_long"]==0, "lost visible long":c["lost_visible_long"]==0})
    m,v,l,w = [get("veto","Bi",a) for a in B3]
    decision("B3",v,m,{
        "no veto":v["removed"]>0,
        "normal":all(v["normal"]<a["normal"] for a in (m,l,w)),
        "empty":all(v["empty"]<a["empty"] for a in (m,l,w)),
        "lost events":v["lost_short"]+v["lost_long"]==0,
        "lost peaks":v["lost_peak_short"]+v["lost_peak_long"]==0,
        "author":v["author"]>=m["author"], "one":v["one"]>=m["one"]})
    return results


def events(row,ref,prefix=""):
    for k in ("single","short2","short","long"):
        t = prefix+k
        check(row[t]==ref[t]+row["gain_"+t]-row["lost_"+t] and
              0<=row["lost_"+t]<=ref[t] and 0<=row["gain_"+t]<=row[t],"gross events "+t)
    check(row[prefix+"single"]+row[prefix+"short2"]==row[prefix+"short"],"short bins")
    if prefix+"events" in row and "gain_"+prefix+"events" in row:
        for p in ("","gain_","lost_"):
            check(row[p+prefix+"events"]==row[p+prefix+"short"]+row[p+prefix+"long"],"event total")


def panel_checks(panel,n,t):
    def get(name,policy,arm):
        return t[name][panel,policy,arm]
    audit = get("b_audit","fixed","PEAK")
    base = get("veto","Bi","M2")
    check(audit["checked"]==n and audit["points"]==base["total"] and
          audit["boxes"]==audit["p0_checked"]==base["boxes"] and
          audit["d0_checked"]==audit["small_windows_checked"]==base["d0_centers"],"audit")
    for policy in ("first","three","equal"):
        peak = get("priority",policy,"PEAK")
        for a in B1:
            r = get("priority",policy,a)
            check(r["window"]==peak["window"]+r["correct_swap"]-r["wrong_swap"]==
                  r["both_hit"]+r["correct_swap"]==r["inside"]+r["outside_only"]==
                  r["delivered"]-r["empty"],"window counts")
            check(r["changed"]==r["changed_hit"]+r["changed_miss"]+r["correct_swap"]+r["wrong_swap"] and
                  r["window"]+r["both_miss"]+r["wrong_swap"]==n,"swaps")
            check(r["points"]+r["repeat_points"]==61*r["sent"] and
                  0<=r["normal"]<=r["points"] and close(r["service_rate"],r["window"]/n) and
                  r["point"]<=r["inside"]<=r["box"]<=r["delivered"]<=n,"read cost")
            if policy=="equal":
                check(r["points"]==r["ref_points"] and r["equal_cost"]==n and
                      r["window"]==r["ref_window"]+r["correct_swap"]-r["wrong_swap"],"equal prefix")
            else:
                check(r["sent"]==peak["sent"] and r["ref_points"]==peak["points"],"unequal supply")
            if policy=="first":
                check(r["sent"]==r["delivered"] and r["repeat_points"]==0 and
                      r["lost_long"]==r["delayed_long"] and r["point"]==r["anchor_events"],"first")
            for prefix in ("","anchor_","box_"):
                events(r,peak,prefix)
            d = get("dense",policy,a)
            check(d["points"]==r["points"] and d["normal"]==r["normal"],"dense cost")
    peak,cross = [get("priority","first",a) for a in ("PEAK","CROSS")]
    upper = [get("priority_upper",k,"ORACLE") for k in ("all","movable","protected")]
    check(upper[0]["can_hit"]>=upper[1]["can_hit"]>=upper[2]["can_hit"]>=peak["window"] and
          cross["window"]<=upper[1]["can_hit"] and cross["correct_swap"]<=upper[1]["rescue"] and
          upper[0]["choices"]==base["boxes"],"priority upper")
    for u in upper:
        check(u["can_hit"]==peak["window"]+u["rescue"] and u["can_inside"]<=u["can_hit"] and
              u["max_events"]>=peak["events"] and u["min_normal"]<=peak["normal"],"upper bound")
    for k in (1,3,5):
        policy = "K"+str(k)
        ctx = get("outside",policy,"CTX")
        cap = get("capacity",policy,"ORACLE")
        check(ctx["windows"]==audit[f"ctx{k}_windows"] and ctx["sent"]==audit[f"ctx{k}_marks"] and
              cap["front"]+cap["tail"]+cap["outside_ten"]==cap["targets"] and
              cap["ink_max"]<=cap["gap3_max"]<=cap["visible_max"] and
              cap["movable_ink_max"]<=cap["ink_max"] and cap["full_budget"]==5*cap["supplied"],"capacity")
        if k==5:
            check(ctx["visible"]==cap["front"] and ctx["single_windows"]==cap["front_windows"],"front pool")
        for a in B2:
            r = get("outside",policy,a)
            check(r["windows"]+r["shortage"]==k*n and 61*r["windows"]==r["points"]==r["extra_d0"] and
                  r["sent"]==ctx["sent"]==5*r["windows"] and
                  r["d0_plus_marks"]==r["sent"]+base["d0_centers"],"outside quota")
            check(r["found"]==ctx["found"]+r["rescued"]-r["reversed"] and
                  r["sent"]==r["normal"]+r["events"]+r["repeated"]+r["seen_events"] and
                  r["found"]<=r["single"]<=r["visible"]==r["visible_single"] and
                  r["dense_full"]<=r["dense"]<=r["single_windows"]<=r["windows"]-r["empty"],"outside hits")
            prev = 0 if k==1 else get("outside",f"K{k-2}",a)["single"]
            check(prev+r["marginal_gain"]-r["marginal_lost"]==r["single"],"marginal single")
            events(r,ctx)
            events(r,ctx,"visible_")
            check(r["single"]<=cap["ink_max"] and r["single_windows"]<=cap["selected_max"] and
                  (a=="SCORE" or r["single"]<=cap["movable_ink_max"] and
                   r["changed_set"]<=r["swappable"]),"achievable capacity")
            d = get("dense",policy,a)
            check(d["dense_windows"]==r["dense"] and d["full_windows"]==r["dense_full"] and
                  d["normal_marks"]==r["normal"] and d["dense_exact"]<=d["dense_targets"] and
                  d["missing_all"]<=d["missing_any"]<=d["missing_groups"]<=d["groups"] and
                  d["dense_normal_marks"]<=d["dense_marks"]<=r["sent"],"dense windows")
    for policy,arms in [(p,B1) for p in ("first","three","equal")]+[(p,B2) for p in ("K1","K3","K5")]:
        for arm in arms:
            d,ref = [get("dense",policy,a) for a in (arm,arms[0])]
            for kind in ("visible","exact"):
                key = "all_"+kind
                check(d[key]==ref[key]+d["gain_"+key]-d["lost_"+key] and
                      d[key]<=d["any_"+kind]<=d["groups"]==base["dense_groups"],"dense groups")
    for a in B3:
        r = get("veto","Bi",a)
        check(r["removed"]==base["boxes"]-r["boxes"] and
              r["removed_points"]==base["points"]-r["points"] and
              r["removed_empty"]==base["empty"]-r["empty"] and
              r["removed_normal"]==base["normal"]-r["normal"] and
              r["removed_points"]<=60*r["removed"],"removal")
        check(r["events"]==r["tp11"]+r["fn11"]==r["short"]+r["long"]+r["missed"] and
              r["boxes"]==r["tp11"]+r["fp11"]==r["empty"]+r["hit_boxes"] and
              r["points"]==r["normal"]+r["tp_points"] and r["lost_long"]==0,"alarm geometry")
        check(r["lost_long"]+r["lost_short"]<=r["removed"]*base["events"] and
              r["d0_centers"]==base["d0_centers"] and r["d0_windows_affected"]==r["d0_outside"] and
              r["removed"]<=r["repeated_pool"]<=r["legal_pool"]<=r["narrow_pool"],"D0 and pool")
        if a!="M2":
            check(r["removed"]==get("veto","Bi","VETO")["removed"],"controls")
        for prefix in ("","peak_","raw_"):
            events(r,base,prefix)
    if panel=="CLEAN16":
        check(base["normal_total"]==base["total"] and not base["events"] and
              base["normal"]==base["points"] and base["empty"]==base["boxes"],"clean")
    for lane,arms in (("B1",B1),("B2",B2)):
        info = get("availability",lane,"CROSS")
        reasons = "long_band dense no_embed no_two_sides too_few zero_flank phase_or_quality zero_center matched".split()
        check(info["candidates"]==sum(info[k] for k in reasons)==info["matched"]+info["abstained"] and
              n==info["embed"]+info["missing"]+info["unobservable"]==info["multi"]+info["solitary_match"]+info["no_match"] and
              n==info["none"]+sum(info["first_"+k] for k in reasons) and
              info["swappable"]<=info["first_matched"],"availability")
        state = "NOT_RUN" if not info["embed"] else ("PARTIAL" if info["missing"] else "PASS")
        check(get("priority","first","CROSS")["status"]==get("outside","K5","CROSS")["status"]==
              get("veto","Bi","VETO")["status"]==state,"embedding status")
        if lane=="B1":
            check(info["candidates"]==base["boxes"] and cross["changed"]<=info["swappable"],"swappable")
        else:
            check(info["candidates"]==get("capacity","K5","ORACLE")["supplied"],"option count")
        pairs = 6*info["matched"]
        for arm in REF:
            z = get("reference",lane,arm)
            check(z["pairs"]==pairs==2*z["nearest"] and
                  z["same_anchor_event"]<=z["same_column_event"]<=z["same_view_event"]<=z["same_group_event"]<=pairs and
                  z["same_nearest"]<=z["same_column_event"]<=z["query_column_event"] and
                  z["same_two_thirds"]<=z["same_queries"]<=info["matched"],"reference contamination")
            if arm in ("CROSS","MISPAIR"):
                check(z["changed_pair"]==(0 if arm=="CROSS" else pairs),"pairing")
        shared = get("b_cost",lane,"SHARED")
        phase = [get("b_phase",lane,f"h{h:+d}") for h in range(-7,8)]
        check(sum(z["selected"] for z in phase)==pairs and
              sum(z["tested"] for z in phase)*8==shared["left"]==shared["right"] and
              phase[7]["selected"]==get("reference",lane,"CROSS")["zero_shift"] and
              phase[7]["tested"]==shared["tested"],"shift or flank totals")
        for field,arm in (("cross_sum","CROSS"),("same_sum","SAME"),("miss_sum","MISPAIR")):
            check(close(sum(p[field] for p in phase),get("reference",lane,arm)["distance_sum"]),"distance totals")
        for a in [*arms,"SHARED"]:
            c = get("b_cost",lane,a)
            factor = 0 if a in ("PEAK","SCORE","CTX") else (5 if a=="SHARED" else 1)
            check(c["left"]==c["right"]==(shared["left"] if factor else 0) and
                  c["central"]==factor*pairs and c["unique_central"]<=c["central"] and
                  c["column_products"]==896*(2*c["left"]+c["central"]) and not c["new_forwards"],"comparisons")


def source_checks(tables,t,n,production):
    fields = ("policy","arm","reference","metric")
    ci = index(tables["b_ci"],fields)
    check(len(ci)==724,"paired comparisons")
    leave,tail = defaultdict(list),defaultdict(list)
    for name,group in (("b_tail",tail),("b_leave_out",leave)):
        for row in tables[name]:
            group[tuple(row[k] for k in fields)].append(row)
        check(group.keys()==ci.keys(),name+" coverage")
    for key,z in ci.items():
        policy,arm,ref,metric = key
        source = leave[key]
        sign = z["direction"]
        g = z["sources"]
        check(z["draws"]==10000 and z["seed"]==15 and z["n"]==n and sign in (1,-1) and
              g==len(source)==z["source_win"]+z["source_loss"]+z["source_tie"] and
              g==(23 if production else g) and z["win"]+z["loss"]+z["tie"]==n and
              z["low"]<=z["high"] and z["macro_low"]<=z["macro_high"] and
              z["arm_low"]<=z["arm_high"] and z["ref_low"]<=z["ref_high"],"paired CI")
        check([r["group"] for r in source]==[f"S{i+1:02d}" for i in range(g)] and
              sum(r["files"] for r in source)==n,"source roster")
        name = "veto" if policy=="Bi" else ("outside" if policy.startswith("K") else "priority")
        for method,value in ((arm,z["value"]),(ref,z["baseline"])):
            r = t[name]["U350",policy,method]
            expected = r[metric] if metric in ("author","one","point_f1","point_micro","normal_rate") else r[metric]/n
            check(close(value,expected),"source aggregate "+metric)
        check(close(z["value"]-z["baseline"],z["delta"]) and
              close(sum(r["contribution"] for r in source),z["delta"]) and
              close(sum(r["source_delta"] for r in source)/g,z["macro"]),"recomposition")
        def total(rows,field):
            return math.fsum(r[field] for r in rows)
        x,y,u,v = (total(source,k) for k in ("arm_num","ref_num","arm_den","ref_den"))
        check(close(x/u,z["value"]) and close(y/v,z["baseline"]),"source denominators")
        for r in source:
            check(close(r["without"],(x-r["arm_num"])/(u-r["arm_den"])-(y-r["ref_num"])/(v-r["ref_den"])) and
                  close(r["contribution"],r["arm_num"]/u-r["ref_num"]/v) and
                  close(r["source_delta"],r["arm_num"]/r["arm_den"]-r["ref_num"]/r["ref_den"]),"leave out")
        check(close(min(r["without"] for r in source),z["loo_min"]) and
              close(max(r["without"] for r in source),z["loo_max"]),"leave range")
        kept = [r for r in source if not r["trimmed"]]
        positive = sorted([sign*r["contribution"] for r in source if sign*r["contribution"]>0],reverse=True)
        check(g-len(kept)==z["trim_count"]==min(2,len(positive)) and
              close(sum(sign*r["contribution"] for r in source if r["trimmed"]),sum(positive[:2])) and
              close(total(kept,"arm_num")/total(kept,"arm_den")-
                    total(kept,"ref_num")/total(kept,"ref_den"),z["trim"]),"trim")
        worst = tail[key]
        check([r["rank"] for r in worst]==list(range(1,min(10,n)+1)) and
              all(sign*a["delta"]<=sign*b["delta"] for a,b in zip(worst,worst[1:])),"tail")
    families = defaultdict(list)
    for row in tables["b_holm"]:
        if row["status"]!="NOT_RUN":
            families[row["family"]].append(row)
    if t["availability"]["U350","B1","CROSS"]["embed"]:
        check({k:len(v) for k,v in families.items()}==dict(B1_controls=8,B2_controls=8,B3_controls=4),"Holm families")
    for group in families.values():
        level = 0.
        for i,r in enumerate(sorted(group,key=lambda r:r["p"])):
            level = max(level,min(1.,(len(group)-i)*r["p"]))
            check(r["family_size"]==len(group) and 0<r["p"]<=1 and close(level,r["adjusted"]),"Holm")


def check_tables(root,production):
    tables = {name:read(root,name) for name in TABLES}
    t = {name:index(rows,("panel","policy","arm")) for name,rows in tables.items()
         if name not in ("b_ci","b_leave_out","b_tail","b_holm","b_gate")}
    sizes = {z["panel"]:z["n"] for z in tables["b_audit"]}
    n = sizes["U350"]
    if production:
        for panel,k in dict(U350=350,U279=279,OTHER71=71,OMIT30=320,CLEAN16=16).items():
            check(sizes.get(panel)==k,"panel "+panel)
        v = t["veto"]["U350","Bi","M2"]
        for field,expected in dict(total=18160361,events=16308,truth_single=11536,truth_short=13640,
                truth_long=2668,boxes=1902,hit_boxes=942,points=1908840,normal=1488905,empty=960,
                single=1312,short=1907,long=1101,d0_centers=5551,d0_single=72,d0_short=449,d0_long=619).items():
            check(v[field]==expected,"M2 "+field)
        peak = t["priority"]["U350","first","PEAK"]
        check((peak["box"],peak["window"],peak["point"],peak["normal"])==(306,296,254,9138),"PEAK regression")
        for k,count in ((1,52),(3,168),(5,268)):
            ctx = t["outside"]["U350","K"+str(k),"CTX"]
            check(ctx["sent"]==1750*k and ctx["single"]==count,"CTX regression")
    check(sizes.get("FIXED",0)+sizes.get("SWAPPABLE",0)==n and
          sizes.get("SWAPPABLE",0)==t["availability"]["U350","B1","CROSS"]["swappable"] and
          sizes.get("OUTSIDE_SWAP",0)==t["availability"]["U350","B2","CROSS"]["swappable"] and
          sizes.get("OUTSIDE_K5",0)==t["outside"]["U350","K5","CROSS"]["swappable"] and
          sizes.get("DROPPED",0)==t["veto"]["U350","Bi","VETO"]["removed"] and
          sizes.get("EMBED",0)==t["availability"]["U350","B1","CROSS"]["embed"],"subsets")
    for panel,size in sizes.items():
        panel_checks(panel,size,t)
    for name,lookup in t.items():
        for (panel,policy,arm),row in lookup.items():
            check(row["n"]==sizes[panel],"panel denominator")
            expected = "CTX" if policy=="B2" or policy.startswith("K") else "PEAK"
            if name=="veto":
                expected = "M2"
            elif name in ("reference","b_phase"):
                expected = "CROSS"
            check(row["reference"]==expected,name+" reference")
            if panel!="U350":
                continue
            for part in (("U279","OTHER71"),("SWAPPABLE","FIXED")):
                left,right = [lookup.get((p,policy,arm)) for p in part]
                for k,value in row.items():
                    if isinstance(value,int) and k not in ("delay_max","max_drop_points_long","max_lost_long","max_gap_long"):
                        check(value==sum(z[k] for z in (left,right) if z),name+" partition "+k)
    source_checks(tables,t,n,production)
    check(tables["b_gate"]==decisions(tables),"decision mismatch")


def verify(root):
    check_tables(Path(root),production=True)


if __name__=="__main__":
    import sys
    verify(Path(sys.argv[1]) if len(sys.argv)>1 else Path.cwd())
    print("NIGHT15 B verified")

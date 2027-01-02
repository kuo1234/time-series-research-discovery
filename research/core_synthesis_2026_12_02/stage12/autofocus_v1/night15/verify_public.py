"""Standard library verifier. Run from a checkout or extracted release with -IB."""
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
ARCHIVE = (ROOT/"code/night15").is_dir()
CODE = ROOT/"code/night15" if ARCHIVE else ROOT
ARMS = "M2 J14 LOCAL R15 R_SAFE R_TAPER R_ALL R_IN R_OUT R_SWAP R_NO_SHORT R_STRONG R_FLOOR".split()
BASE = dict(M2=.6775200208320329,LOCAL=.6917874136363409,J14=.6948496263364365)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def eq(a,b):
    check(math.isfinite(float(a)) and math.isclose(float(a),float(b),abs_tol=1e-10,rel_tol=1e-12),
          f"{a} != {b}")


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def meta(p):
    return json.loads(p.read_bytes())


def read(name, folder=ROOT):
    with (folder/(name+".csv")).open("r",encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def unique(rows,*keys):
    index = {tuple(r[k] for k in keys):r for r in rows}
    check(len(rows)==len(index),f"duplicate {keys}")
    return index


def holm(rows,n):
    eq(len(rows),n)
    last = 0.
    for i,r in enumerate(sorted(rows,key=lambda z:float(z["p"]))):
        check(0<float(r["p"])<=1,"p domain")
        last = min(1.,max(last,(n-i)*float(r["p"])))
        eq(r["holm"],last)


def stable(r):
    return all(float(r[k])>0 for k in ("lo","equal","loo_min"))


def receipts():
    d = meta(ROOT/"freeze_public.json")
    eq(d["replayed"],396)
    check(d["union"]=="5e46b85445d524e8ed72a2ca7af21db7b8281040f38b67bb1790ce48b8f5e8c8" and
          d["bank"]=="762854d543ace429839c2c9ce43be101c99f6179915577c045a433c8a843beba","VP2 bank")
    check(len(d["shards"])==3 and len(d["times"])==5,"replays")
    for cfg in d["times"].values():
        check(cfg["start"] < cfg["end"] <= d["at"],"clock")
    for group,root in [("code",CODE),("plan",CODE.parent/"night15_plan")]:
        for name,h in d[group].items():
            path = ROOT/"blind_protocol.md" if ARCHIVE and name=="BLIND.md" else root/name
            check(digest(path)==h,name)
    ledger = meta(ROOT/"rank_receipt.json")
    eq(ledger["n"],13*350)
    check(ledger["rank"]==d["rank"] and ledger["code"]==digest(CODE/"report15.py"),"native binding")
    for name,h in ledger["files"].items():
        check(digest(ROOT/name)==h,name)
    return d,ledger


def native_counts(r):
    for tag in ("","quick_"):
        hit,miss = int(r[tag+"HIT"]),int(r[tag+"MISS"])
        check(min(hit,miss)>=0 and hit+miss==350,"native coverage")
    check(0<=int(r["independent"])<=350,"opt-250 count")


def ranking():
    rank = {a:r for (a,),r in unique(read("ranking"),"arm").items()}
    suite = {a:r for (a,),r in unique(read("official_metrics"),"arm").items()}
    check(rank.keys()==set(ARMS) and suite.keys()==set(ARMS+["N0"]),"arms")
    check(suite["N0"]["policy"]=="VP2_reproduction","N0 provenance")
    for r in suite.values():
        for field in ("AP","AUC-PR","AUC-ROC","VUS-PR","VUS-ROC","Standard-F1","PA-F1",
                      "Event-based-F1","R-based-F1","Affiliation-F","full","check"):
            check(math.isfinite(float(r[field])),field)
        check(0 <= float(r["max_check"]) <= 1e-9,"suite cross-check")
    for a,r in rank.items():
        eq(r["n"],350)
        eq(suite[a]["n"],350)
        check(suite[a]["policy"]=="get_metrics","policy")
        native_counts(r)
        for m in ("VUS-PR","AP","Standard-F1"):
            eq(r[m],suite[a][m])
        eq(r["AP"],suite[a]["AUC-PR"])
        for label in ("independent_error","quick_error","ap_error","standard_error"):
            check(0 <= float(r[label]) <= 1e-9,"metric audit")
        if a in BASE:
            eq(r["VUS-PR"],BASE[a])
    check(350 <= sum(int(r["independent"]) for r in rank.values()) <= 4550,"distinct checks")
    args = ("arm","reference","metric")
    ci,leave,tail = [unique(read(x),*args) for x in ("source_ci","leave_out","tail")]
    check(len(ci)==153 and ci.keys()==leave.keys()==tail.keys(),"CI grid")
    for (a,b,m),r in ci.items():
        v = lambda name: float(suite[name][m])
        if a=="interaction":
            eq(r["mean"],v("R15")-v("R_IN")-v("R_OUT")+v("J14"))
        else:
            eq(r["mean"],v(a)-(0 if b=="absolute" else v(b)))
        if b=="absolute" and m=="VUS-PR" and a in rank:
            eq(r["worst"],rank[a]["worst"])
        eq(sum(int(r[t]) for t in ("wins","losses","ties")),350)
        eq(sum(int(r[t]) for t in ("positive","negative","tie")),23)
        check(float(r["lo"])<=float(r["hi"]),"CI order")
        for t,key,n in [(tail,"worst",10),(leave,"omit",23)]:
            values = [float(t[a,b,m][f"{key}_{i+1}"]) for i in range(n)]
            check(sorted(values)==values,key)
            if n==10:
                eq(values[0],r["worst"])
                eq(math.fsum(values)/10,r["worst10"])
            else:
                eq(values[0],r["loo_min"])
                eq(values[-1],r["loo_max"])
    holm([r for r in ci.values() if r["family"]=="rank"],11)
    sources = read("rank_sources")
    unique(sources,"arm","reference","group")
    eq(len(sources),26*20)
    for a,b in {(r["arm"],r["reference"]) for r in sources}:
        subset = [r for r in sources if (r["arm"],r["reference"])==(a,b)]
        eq(len(subset),20)
        eq(sum(int(r["n"]) for r in subset),350)
        total = math.fsum(float(r["contribution"]) for r in subset)
        pair = ci[a,b,"VUS-PR"]
        eq(total,pair["mean"])
        # Four one-file sources share one public row. They retain four votes.
        pooled, = [r for r in subset if r["group"]=="pooled"]
        eq(pooled["n"],4)
        eq((math.fsum(float(r["mean"]) for r in subset)+3*float(pooled["mean"]))/23,pair["equal"])
        drops = [float(leave[a,b,"VUS-PR"][f"omit_{i+1}"]) for i in range(23)]
        for r in subset:
            eq(float(r["mean"])*int(r["n"])/350,r["contribution"])
            eq((total-float(r["contribution"]))*350/(350-int(r["n"])),r["drop"])
            if r["group"]!="pooled":
                closest = min(drops,key=lambda x:abs(x-float(r["drop"])))
                eq(closest,r["drop"])
                drops.remove(closest)
        eq(4*total-349*math.fsum(drops)/350,pooled["contribution"])
    sub = unique(read("subgroups"),"arm","panel")
    for arm in rank:
        for labels in ("short mixed long1_5 long6","U279 OTHER71","zero below_1pct at_least_1pct",
                       "off low high full","lt10k mid10k100k ge100k","substitute two_scales",
                       "safe_1.0 safe_0.5 safe_0.25 safe_0.125 safe_0.0625 safe_0.0"):
            subset = [sub[arm,p] for p in labels.split()]
            eq(sum(int(r["n"]) for r in subset),350)
            eq(math.fsum(float(r["contribution"]) for r in subset if int(r["n"])),
               float(rank[arm]["VUS-PR"])-BASE["J14"])
        eq(sub[arm,"U279"]["n"],279)
        eq(sub[arm,"OMIT30"]["n"],320)
    return rank,ci


def rollback(rolled,weights):
    eq(sum(int(r["n"]) for r in rolled),350)
    counts = {w:sum(int(r["n"]) for r in rolled if float(r["weight"])==w)
              for w in (1,.5,.25,.125,.0625,0)}
    eq(sum(counts.values()),350)
    eq(sum(int(r["same_m2"]) for r in rolled),counts[0])
    eq(sum(int(r["same_r15"]) for r in rolled),counts[1])
    for mode in ("Bi","CAP240"):
        rows = [r for r in weights if r["mode"]==mode]
        check(len(rows)==6 and {float(r["weight"]):int(r["take"]) for r in rows}==counts,
              mode+" raw rollback")


def geometry():
    weights = read("alarm_weights",ROOT if ARCHIVE else ROOT/"alarm")
    rollback(read("rollback"),[r for r in weights if r["panel"]=="U350" and r["level"]=="raw"])
    for r in read("baseline"):
        eq(r["actual"],r["expected"])
    moves = unique(read("turnover"),"panel","arm","policy")
    eq(len(moves),260)
    for r in moves.values():
        for tag in ("in","out"):
            eq(sum(int(r[tag+"_"+k]) for k in ("exterior","valley","edge","core","short")),r["enter"])
            eq(int(r[tag+"_start"])+int(r[tag+"_end"]),r[tag+"_edge"])
            check(0<=int(r[tag+"_dense"])<=int(r[tag+"_single"])<=int(r[tag+"_short"]),"dense")
        eq(int(r["old"])+int(r["gain"])-int(r["lost"]),r["new"])
        diff = sum(int(r["in_"+k])-int(r["out_"+k]) for k in ("short","edge","core"))
        eq(diff,int(r["true"])-int(r["prior_true"]))
    found = unique(read("oracle"),"panel","policy")
    eq(len(found),15)
    for (p,t),r in found.items():
        eq(sum(int(v) for k,v in r.items() if k.startswith("picked_")),r["n"])
        eq(float(r["vus"])-float(r["baseline"]),r["delta"])
        eq(float(r["blind"])+float(r["remaining"]),r["delta"])
        if t=="free":
            eq(r["picked_M2"],0)
            eq(r["lower"],0)
        else:
            for mode in ("Bi","CAP240"):
                eq(r[mode+"_lost"],0)
                if t=="cover_peak":
                    eq(r[mode+"_peak_lost"],0)
    for policy in ("free","cover","cover_peak"):
        eq(sum(float(found[p,policy]["contribution"]) for p in ("short","mixed","long1_5","long6")),
           found["U350",policy]["delta"])
    for p in ("U350","short","mixed","long1_5","long6"):
        eq(found[p,"free"]["higher"],int(found[p,"free"]["n"])-int(found[p,"free"]["j14_best"]))


def attrition():
    rows = unique(read("attrition"),"panel","policy","reference","length","endpoint")
    eq(len(rows),360)
    for (p,m,ref,length,kind),r in rows.items():
        eq(r["lost"],sum(int(r[k]) for k in ("inner_only","outer_only","either","joint_only")))
        eq(r["new"],int(r["old"])+int(r["gain"])-int(r["lost"]))
        if p=="U350":
            for split in (("off","low","high","full"),("short","mixed","long1_5","long6")):
                for key in ("n","lost","gain","old","new","inner_only","outer_only","either","joint_only"):
                    eq(r[key],sum(int(rows[t,m,ref,length,kind][key]) for t in split))
        if ref=="M2":
            check(0<=int(r["already_lost_j14"])<=int(r["lost"]),"inherited")
        if length=="short":
            for key in ("old","new","lost","gain"):
                eq(r[key],sum(int(rows[p,m,ref,t,kind][key]) for t in ("single","short2")))
    moves = unique(read("turnover"),"panel","arm","policy")
    for panel in ("U350","short","mixed","long1_5","long6"):
        for key in ("old","new","gain","lost"):
            eq(moves[panel,"R15","B"][key],sum(int(rows[panel,"raw_B","J14",t,"hit"][key])
                                                for t in ("short","long")))


def retrieval():
    h = unique(read("shifts"),"policy","h")
    eq(len(h),45)
    for r in read("flank_check"):
        eq(r["views"],302821)
        eq(int(r["matched"])*6,r["pairs"])
        eq(int(r["matched"])+int(r["gain"])-int(r["lost"]),r["clean"])
        eq(sum(int(h[r["policy"],str(i)]["n"]) for i in range(-7,8)),r["pairs"])
        for k,out in (("cross_sum","CROSS_D"),("same_sum","SAME_D"),("mispaired_sum","MISPAIR_D")):
            eq(math.fsum(float(h[r["policy"],str(i)][k]) for i in range(-7,8))/int(r["pairs"]),r[out])
        eq(h[r["policy"],"0"]["cross_sum"],h[r["policy"],"0"]["same_sum"])
        check(int(r["changed"])<=int(r["pairs"]),"shuffle")
        check(int(r["matched"])<=int(r["replayed"])<=int(r["queries"]),"audits")
    tests = read("controls_holm")
    for name,n in (("first",10),("extra",6)):
        holm([r for r in tests if r["family"]==name],n)
    t = unique(read("controls"),"policy","arm")
    for k,x in dict(window=296,box=306,point=254,normal=9138).items():
        eq(t["first","PEAK"][k],x)
    for policy,arm in t:
        if policy.startswith("K"):
            eq(t[policy,arm]["sent"],1750*int(policy[1:]))
    for k,x in [(1,52),(3,168),(5,268)]:
        eq(t[f"K{k}","CTX"]["single"],x)
    for row in tests:
        policy,m = ("first","window") if row["family"]=="first" else ("K5","single")
        eq((int(t[policy,"CROSS"][m])-int(t[policy,row["reference"]][m]))/350,row["mean"])
    return t


def preflight(rank,control):
    checks = {k:r for (k,),r in unique(read("preflight"),"check").items()}
    eq(len(checks),27)
    for key,r in checks.items():
        if key in ("clean_vectors","original_per_file","unseen"):
            check(r["status"]=="NOT_RUN" and r["detail"].strip(),key)
        else:
            check(r["status"]=="PASS",key)
            eq(r["observed"],r["expected"])
    for arm in BASE:
        eq(checks[arm]["observed"],rank[arm]["VUS-PR"])
    for field in ("window","normal","box","point"):
        eq(checks[field]["observed"],control["first","PEAK"][field])
    for k in (1,3,5):
        eq(checks[f"CTX{k}"]["observed"],control[f"K{k}","CTX"]["single"])
    for tag,n in (("unique",350),("clean",16),("groups",23),("aliases",30),("anchors",1902),
                  ("centers",5551),("blind_review",396),("blind_raw",396),("blind_rebuild",396)):
        eq(checks[tag]["observed"],n)


def costs(rank,control,alarms):
    rows = unique(read("cost"),"panel","arm","policy")
    check(all(r["new_real_images"]=="0" for r in rows.values()),"unexpected real images")
    n = rows["U350","ALL13","NONE"]
    eq(n["n"],4550)
    eq(n["independent"],3905)
    eq(n["failed"],0)
    check(1<=int(n["workers"])<=12 and float(n["wall_s"])>0 and int(n["peak_kib"])>0,"worker budget")
    for k in ("HIT","MISS","quick_HIT","quick_MISS","independent","seconds","q_seconds","check_seconds"):
        eq(n[k],math.fsum(float(r[k]) for r in rank.values()))
    eq(rows["U350","VP2","export"]["cached_W60"],302821)
    eq(sum(int(r["synthetic_images"]) for r in rows.values() if r["synthetic_images"]!="NA"),264192)
    eq(sum(int(r["calls"]) for r in rows.values() if r["calls"]!="NA"),33024)
    eq(sum(int(rows["BLIND",f"controls{i}","seal"]["n"]) for i in range(3)),396)
    clean = unique(read("clean",ROOT if ARCHIVE else ROOT/"alarm"),
                   "panel","mode","policy","arm","reference")
    for panel in ("U350","CLEAN16"):
        for mode in ("Bi","CAP240"):
            for arm in ("M2","J14","R15","R_SAFE"):
                r = rows[panel,arm,mode+"_0.1"]
                source = alarms if panel=="U350" else clean
                a = source[panel,mode,"0.1",arm,"M2"]
                eq(a["points"],r["alarm_points"])
                for key in ("normal","empty","n"):
                    eq(a[key],r[key])
    for (p,arm,policy),r in rows.items():
        if policy in ("first","K1","K3","K5"):
            a = control[policy,arm]
            eq(r["normal"],a["normal"])
            eq(r["review_points"],350*61*(1 if policy=="first" else int(policy[1:])))
            if policy=="first":
                eq(int(r["empty"])+int(a["window"]),350)
            else:
                eq(r["marks"],a["sent"])
                eq(r["empty"],a["empty"])


def audit_files():
    manifest = meta(ROOT/"manifest.json")
    required = set(("README.md decision.md status.csv environment.txt tests.log preflight.csv cost.csv "
                    "freeze_public.json ranking.csv official_metrics.csv routing.csv oracle.csv turnover.csv "
                    "alarm.csv f1_source.csv events_paired.csv long_tail.csv clean.csv priority.csv "
                    "availability.csv reference.csv priority_upper.csv veto.csv outside.csv capacity.csv "
                    "dense.csv source_ci.csv leave_out.csv tail.csv subgroups.csv gpu_controls.csv "
                    "gpu_cost.csv gpu_decision.md verify_public.py").split())
    check(required<=set(manifest["public_files"]),"missing deliverable")
    check({p for p in manifest["public_files"] if p.endswith(".csv")}==manifest["tables"].keys(),
          "unverified table")
    check({p for p in manifest["public_files"] if p.endswith(".json")}==manifest["receipts"].keys(),
          "unverified receipt")
    if ARCHIVE:
        paths = {}
        for p in ROOT.rglob("*"):
            rel = p.relative_to(ROOT)
            check(not p.is_symlink() and all(re.fullmatch("[A-Za-z0-9][A-Za-z0-9_.-]*",t)
                                               for t in rel.parts),"unsafe entry")
            if p.is_file() and p!=ROOT/"SHA256SUMS":
                paths[p.relative_to(ROOT).as_posix()] = p
        check(manifest["public_files"]==sorted(paths.keys()-{"manifest.json"}),"public inventory")
        hashes = {}
        for line in (ROOT/"SHA256SUMS").read_text(encoding="utf8").splitlines():
            h,name = line.split("  ",1)
            check(name not in hashes and re.fullmatch("[0-9a-f]{64}",h),"duplicate or bad hash")
            hashes[name] = h
        check(hashes=={name:digest(f) for name,f in paths.items()},"checksums")
        check(digest(CODE/"verify_public.py")==digest(ROOT/"verify_public.py"),"validator version")
    else:
        check({f.name for f in ROOT.rglob("*.csv")}==manifest["tables"].keys(),"table inventory")
    total = 0
    for name,rec in manifest["tables"].items():
        path = ROOT/name if ARCHIVE else ROOT/rec["file"]
        check(path.name==name and digest(path)==rec["sha256"],name)
        with path.open(encoding="utf-8-sig",newline="") as f:
            reader = csv.reader(f)
            fields = next(reader)
            check(len(fields)==len(set(fields)) and
                  {"panel","arm","reference","policy","n","status"}<=set(fields),name+" header")
            n = 0
            for row in reader:
                check(len(fields)==len(row),name+" width")
                n += 1
            eq(n,rec["rows"])
            total += n
    eq(total,manifest["rows"])
    for name,h in manifest["receipts"].items():
        check(digest(ROOT/name)==h,name)
    check(manifest["public"]==digest(ROOT/"freeze_public.json"),"public binding")
    freeze,ledger = receipts()
    check(manifest["opened"]==ledger["opened"] and manifest["fixed"]==ledger["fixed"],"opening binding")
    check(freeze["at"]<manifest["announced_at"]<manifest["opened_at"]<ledger["at"],"opening order")
    check(manifest["exposed"] and manifest["draws"]==10000 and manifest["seed"]==15,"scope")
    check(manifest["sources"]==23 and manifest["aliases"]==30 and manifest["blind"]==396,"panel sizes")
    check(manifest["panels"]==dict(U350=350,U279=279,OTHER71=71,OMIT30=320,CLEAN16=16),"panels")
    check(freeze["original_plan"]==manifest["plan"] and
          manifest["public"]=="492ebd6bf51689c7c99f99cea242c7864b0edcbf241050eabd2a887991ca5d79",
          "announced prediction lock")
    announcement = dict(public=manifest["public"],at=manifest["opened_at"],book=manifest["book"],
                        driver=freeze["code"]["native15.py"],announcement=float(manifest["announced_at"]))
    encoded = json.dumps(announcement,sort_keys=True,separators=(",",":")).encode()
    check(hashlib.sha256(encoded).hexdigest()==manifest["opened"],"opening receipt")
    return manifest


def load_module(folder,name):
    spec = importlib.util.spec_from_file_location(name,CODE/folder/f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_module(folder,name):
    return load_module(folder,name).verify(ROOT if ARCHIVE else ROOT/folder)


def gpu():
    pin = load_module("gpu","check_lock").rebuild(CODE/"gpu",CODE.parent)
    folder = ROOT if ARCHIVE else ROOT/"gpu"
    bills = read("gpu_cost",folder)
    eq(sum(int(r["images"]) for r in bills if r["images"]!="NA"),264192)
    eq(sum(int(r["calls"]) for r in bills if r["calls"]!="NA"),33024)
    hold, = [r for r in bills if r["panel"]=="holdout" and r["arm"]=="G1"]
    check(hold["lock"]==pin and hold["n"]=="880","GPU lock")
    eq(hold["matched"],669)
    check(hold["protocol"]==digest(CODE/"gpu/protocol.md"),"protocol")
    return verify_module("gpu","verify_gpu")


def alarms_full():
    result = {}
    for name in ("alarm","events_paired","long_tail"):
        table = unique(read(name,ROOT if ARCHIVE else ROOT/"alarm"),
                       "panel","mode","policy","arm","reference")
        if result:
            check(result.keys()==table.keys(),name)
        for key,r in table.items():
            target = result.setdefault(key,{})
            check(all(target[k]==r[k] for k in target.keys()&r.keys()),"alarm table drift")
            target.update(r)
    attr = unique(read("attrition"),"panel","policy","reference","length","endpoint")
    for (p,mode,ref,length,kind),r in attr.items():
        if mode=="raw_B" or p!="U350":
            continue
        other = result[p,mode,"0.1","R15",ref]
        suffix = ("peak_" if kind=="exact" else "")+length
        eq(r["new"],other[suffix])
        for key in ("gain","lost"):
            eq(r[key],other[key+"_"+suffix])
    return result


def check_fixed():
    alarms = alarms_full()
    rows = unique(read("routing"),"panel","policy","arm","reference")
    eq(len(rows),108)
    for (p,mode,a,ref),r in rows.items():
        if p!="U350":
            continue
        other = alarms[p,mode,"0.1",a,"M2"]
        for field,key in dict(lost="lost_long",gain="gain_long",peak_lost="lost_peak_long",
                             peak_gain="gain_peak_long",points="points",normal="normal",
                             boxes="boxes",empty="empty").items():
            eq(r[field],other[key])
    return alarms


def rank_decisions(rank,ci):
    r = rank["R15"]
    c = ci["R15","J14","VUS-PR"]
    reached = float(r["VUS-PR"])>=.700000
    passed = reached and float(c["mean"])>0 and all(float(r[k])>=float(rank["J14"][k])
                                                     for k in ("AP","Standard-F1"))
    return dict(R15=passed, R15_stability=stable(c), R15_absolute=float(ci["R15","absolute","VUS-PR"]["lo"])>.70,
                R_SAFE_70=float(rank["R_SAFE"]["VUS-PR"])>=.7)


def protected(alarms,arm,policies):
    for mode in ("Bi","CAP240"):
        for policy in policies:
            key = ("U350",mode,policy)
            a = alarms[(*key,arm,"M2")]
            b = alarms[(*key,"M2","M2")]
            if int(a["lost_long"]) or int(a["lost_peak_long"]):
                return False
            if (float(a["sum_fraction_long"])<float(b["sum_fraction_long"])
                    or int(a["covered_long"])<int(b["covered_long"])
                    or int(a["fragments_long"])>int(b["fragments_long"])):
                return False
    return True


def review(control,alarms):
    folder = ROOT if ARCHIVE else ROOT/"review"
    def table(name):
        return unique([r for r in read(name,folder) if r["panel"]=="U350"],"policy","arm")
    first,outside = table("priority"),table("outside")
    for (policy,arm),r in control.items():
        if arm in ("clean","shuffle"):
            continue
        if policy=="first":
            other = first[policy,arm]
            fields = ("window","box","inside","point","changed","normal")
        else:
            other = outside[policy,arm]
            fields = ("single","events","lost_long","sent","empty","single_windows","normal")
        for k in fields:
            eq(r[k],other[k])
    for policy,where in (("first","B1"),("extra","B2")):
        row, = [r for r in read("flank_check") if r["policy"]==policy]
        comparisons = table("b_cost")[where,"CROSS"]
        availability = table("availability")[where,"CROSS"]
        eq(availability["missing"],0)
        eq(availability["unobservable"],2)
        eq(availability["embed"],348)
        eq(availability["candidates"],row["queries"])
        eq(availability["matched"],row["matched"])
        eq(comparisons["new_forwards"],0)
        eq(row["matched"],comparisons["matched"])
        eq(row["pairs"],comparisons["central"])
    peak = first["first","PEAK"]
    cross = first["first","CROSS"]
    eq(int(peak["window"])+int(cross["correct_swap"])-int(cross["wrong_swap"]),cross["window"])
    eq(table("priority_upper")["protected","ORACLE"]["can_hit"],297)
    cap = table("capacity")["K5","ORACLE"]
    eq(cap["selected_max"],outside["K5","CTX"]["single_windows"])
    eq(int(cap["front"])+int(cap["tail"])+int(cap["outside_ten"]),cap["targets"])
    v = table("veto")
    baseline = alarms["U350","Bi","0.1","M2","M2"]
    for arm in ("M2","LOW","NARROW","VETO"):
        r = v["Bi",arm]
        eq(r["removed"],0)
        for key in ("points","normal","empty","boxes","single","short","long","peak_long"):
            eq(r[key],baseline[key])
        eq(r["author"],baseline["author_source"])
        eq(r["one"],baseline["one_source"])
    return {r["policy"]:r["status"] for r in read("b_gate",folder)}


def statuses(rank,ci,alarms,b,g):
    expected = rank_decisions(rank,ci)
    expected["R15_long"] = protected(alarms,"R15",["0.1"])
    expected["R_SAFE"] = protected(alarms,"R_SAFE",["0.1"])
    expected["R_SAFE_points"] = protected(alarms,"R_SAFE",["points"])
    gates = read("alarm_gate", ROOT if ARCHIVE else ROOT/"alarm")
    for a in ("R15","R_SAFE"):
        q = [r for r in gates if r["arm"]==a and r["policy"] in ("0.1","points")]
        eq(len(q),4)
        expected[a+"_alarms"] = all(int(r["alarm_pass"]) for r in q)
    expected["comprehensive"] = expected["R15"] and expected["R15_long"] and expected["R15_alarms"]
    tags = {name:"PASS" if result else "FAIL" for name,result in expected.items()}
    tags.update({k:b[k] for k in ("B1","B2","B3")})
    tags.update(g)
    for name in ("P3","real_GPU","CLEAN16_cross","ViT4TS_original","independent"):
        tags[name]="NOT_RUN"
    rows = {key:r for (key,),r in unique(read("status"),"test").items()}
    check(rows.keys()==tags.keys(),"status inventory")
    for key,row in rows.items():
        check(row["status"]==tags[key] and row["reason"].strip(),key+" decision")
    return len(rows)


def main():
    check(__debug__,"run with assertions enabled")
    m = audit_files()
    rank,ci = ranking()
    geometry()
    attrition()
    control = retrieval()
    preflight(rank,control)
    verify_module("alarm","verify_alarm")
    alarms = check_fixed()
    costs(rank,control,alarms)
    verify_module("review","verify_review")
    b = review(control,alarms)
    g = gpu()
    count = statuses(rank,ci,alarms,b,g)
    print("NIGHT15 verified:",len(m["tables"]),"tables,",m["rows"],"rows,",count,"decisions")
    print("U350, 13 x 350 native, 23 sources, 396 sealed, 30 aliases, CLEAN16 separate.")
    print("R15",rank["R15"]["VUS-PR"],"R_SAFE",rank["R_SAFE"]["VUS-PR"],"J14",rank["J14"]["VUS-PR"])
    print("Public aggregate checks only. Raw decisions and full scoring require private inputs.")


if __name__=="__main__":
    main()

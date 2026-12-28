"""Offline verification: standard library and NumPy only. Never reads private files."""
import csv,hashlib,json,math,sys
from collections import defaultdict,Counter
from pathlib import Path,PurePosixPath
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str((HERE/"code" if (HERE/"code").exists() else HERE.parent)/"night17_plan"))
from stats17 import summarize

N=dict(Full822=822,U350=350,New472=472,New248=248,Stock10=10,UCR152=152,WSD86=86,
       YAHOO224=224,Tuning48=48,All870=870)
S=dict(Full822=23,U350=23,New472=4,New248=3,Stock10=1,UCR152=1,WSD86=1,YAHOO224=1,Tuning48=19,All870=23)
NEW="J_RANK O_ONLY S_ONLY19 O19 S19 F19 B19 SX19 O19_L4 O19_L8".split()
PRIMARY=("O19","S19")
METRICS=("VUS-PR","AP","Standard-F1")
PARTS={"Full822":["U350","New472"],"All870":["Full822","Tuning48"],
       "New472":["New248","YAHOO224"],"New248":["Stock10","UCR152","WSD86"]}
F1=dict(author=("edges","empty","missed"),one=("tp11","fp11","fn11"),point=("tp_points","normal","fn_points"))
TABLES=set(("alarm blind_checks cluster cost dense diagnostics f1_source gain_loss influence layers mapping "
            "native oracle overlap paired parent_edges positions ranking regression strata stress tie transfer").split())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def near(x,y,eps=1e-10):
    assert math.isclose(float(x),float(y),abs_tol=eps,rel_tol=1e-12),(x,y)


def load(root):
    tables={}
    for key in TABLES:
        path=root/(key+".csv")
        if path.exists():
            with path.open(newline="") as stream:
                reader=csv.DictReader(stream)
                rows=list(reader)
                assert rows and len(set(reader.fieldnames))==len(reader.fieldnames)
                assert all(r["version"]=="19.1" and r["panel"] in N and r["missing"]=="0"
                           and None not in r and None not in r.values() for r in rows)
                tables[key]=rows
    for k in ("audit","frames"):
        if (root/(k+".json")).exists():
            tables[k]=json.loads((root/(k+".json")).read_bytes())
    return tables


def index(t,key,cols,size,full=True):
    d={}
    for r in t[key]:
        k=tuple(r[c] for c in ("panel "+cols).split())
        assert k not in d and (not full or int(r["n"])==N[k[0]]),k
        d[k]=r
    assert len(d)==size,(key,len(d),size)
    return d


def diagnostic(t):
    ties=index(t,"tie","arm policy",120)
    for (p,a,order),r in ties.items():
        near(r["exits"],float(r["below"])+float(r["tied"]),1e-6)
        assert 0<=float(r["normal_entry"])<=float(r["exits"])+1e-7<=int(r["top"])+1e-6
        assert int(r["distinct"])<=int(r["thresholds"])==250*N[p]
        assert int(r["top_values"])<=int(r["top"])
    for a,x in (("R18",305),("R18_BAND",95551),("R18_WRONG",25241)):
        near(ties["Full822",a,"early"]["exits"],x)
    for r in index(t,"transfer","mode policy unit",80).values():
        assert int(r["lost"])==int(r["m1_j1_r0"])+int(r["m0_j1_r0"])
        assert int(r["gain"])==int(r["m1_j0_r1"])+int(r["m0_j0_r1"])
    for (p,),r in index(t,"overlap","",10).items():
        assert int(r["large"])+int(r["targets"])-int(r["both"])+int(r["neither"])==N[p]
        assert int(r["paired"])+int(r["unmatched"])==int(r["large"])
    for r in t["diagnostics"]+t["strata"]:
        assert 5<=int(r["n"])<=N[r["panel"]]
        near(float(r["headroom"])+float(r["score"]),1)
    for policy in ("length","events","positive","ratio","scales"):
        rows=[r for r in t["diagnostics"] if r["panel"]=="Full822" and r["policy"]==policy]
        assert sum(int(r["n"]) for r in rows)==822
        near(sum(int(r["n"])*float(r["score"]) for r in rows)/822,.6671333265465389)


def check_upper(oracle,arms):
    old=set("M2 J14 R_IN R_OUT R15 R_TAPER R_ALL R_FLOOR L8 L30 L60 R16 R17 R17_SHORT R17_LONG T17 RT17 A17 R18 R18_BAND".split())
    pools=dict(old20=[],add_O=["O19"],add_S=["S19"],add_O_only=["O_ONLY"],add_S_only=["S_ONLY19"],
               add_layers=["O19","O19_L4","O19_L8"],add_both=["O19","S19"],
               add_six=["O19","S19","O_ONLY","S_ONLY19","O19_L4","O19_L8"])
    assert old<=arms
    levels="free contact smooth raw coverage".split()
    for (p,a,b),r in oracle.items():
        allowed=old.union(pools[a])
        assert sum(int(r["wins_"+x]) for x in allowed)==N[p]
        assert all(0<=int(r["wins_"+x])<=N[p] if x in allowed else int(r["wins_"+x])==0 for x in arms)
        assert N[p]<=int(r["eligible"])<=len(allowed)*N[p] and 0<=float(r["upper"])<=1
        if b=="free":
            assert int(r["eligible"])==len(allowed)*N[p]
        if p in PARTS:
            near(r["upper"],sum(N[q]*float(oracle[q,a,b]["upper"]) for q in PARTS[p])/N[p])
            for f in ["eligible"]+["wins_"+x for x in allowed]:
                assert int(r[f])==sum(int(oracle[q,a,b][f]) for q in PARTS[p])
        for f in ("upper","eligible"):
            assert float(oracle[p,"old20",b][f])<=float(r[f])+1e-12
            assert float(oracle[p,"add_six",b][f])+1e-12>=float(r[f])
            assert float(r[f])<=float(oracle[p,a,levels[max(0,levels.index(b)-1)]][f])+1e-12
        if a=="add_six":
            # Eligibility is per arm and does not depend on which other arms are present.
            extra=sum(int(oracle[p,x,b]["eligible"]) for x in ("add_layers","add_S","add_O_only","add_S_only"))
            assert int(r["eligible"])==extra-3*int(oracle[p,"old20",b]["eligible"])
    near(oracle["Full822","old20","coverage"]["upper"],.7043640666230354)


def rank(t):
    rankings=index(t,"ranking","arm",400)
    receipts=index(t,"native","arm",400)
    arms={a for p,a in rankings if p=="Full822"}
    assert set(NEW)<=arms and len(arms)==40
    assert rankings.keys()==receipts.keys()=={(p,a) for p in N for a in arms}
    for (p,a),r in rankings.items():
        v=receipts[p,a]
        assert sum(int(v[k]) for k in ("legacy","shared","fresh"))==N[p]
        assert int(v["legacy"])==(0 if a in NEW else N[p]) and float(v["max_error"])<=1e-9
        for f in METRICS:
            assert 0<=float(r[f])<=1
            if p in PARTS:
                near(r[f],sum(N[q]*float(rankings[q,a][f]) for q in PARTS[p])/N[p])
            if a=="J_RANK":
                near(r[f],rankings[p,"J14"][f],1e-9)
        for n in (69,70):
            assert int(r["reach"+str(n)])==int(float(r["VUS-PR"])>=n/100)
    near(rankings["Full822","J14"]["VUS-PR"],.6671333265465389)
    check=index(t,"regression","arm metric",143,False)
    for (p,a,f),r in check.items():
        assert a in ["J14"]+NEW and p=="All870" and int(r["n"])==42
        assert int(r["failures"])==0 and float(r["max_error"])<=1e-9
    assert len({f for p,a,f in check})==13
    for (p,a,b,m),r in index(t,"layers","arm reference policy",80).items():
        assert sum(int(r[k]) for k in ("both","first","second","neither"))==N[p]
        assert float(r["with_j"])+1e-12>=float(r["upper"])>=float(rankings[p,a]["VUS-PR"])-1e-12
        assert not int(r["defined"]) or abs(float(r["rho"]))<=1.0000001
    check_upper(index(t,"oracle","arm policy",400),arms)
    for r in t["positions"]:
        assert int(r["events"])>=int(r["n"])>=5
        assert all(0<=float(r[f])<=int(r["events"]) for f in ("center","ends"))
    return rankings


def alarms(t):
    al=index(t,"alarm","mode policy arm",2200)
    source=index(t,"f1_source","mode policy arm group",220*sum(S.values()))
    def f1(r,cols):
        a,b,c=(int(r[f]) for f in cols)
        return 2*a/(2*a+b+c) if a else 0.
    for k,r in al.items():
        p,mode,policy,a=k
        base=al[p,mode,"0.1","M2"]
        if policy in ("points","boxes_points"):
            assert r["points"]==base["points"] and int(r["same_points"])==N[p]
            if policy=="boxes_points":
                assert r["boxes"]==base["boxes"] and int(r["same_boxes"])==N[p]
        assert sum(int(r["w"+str(i)]) for i in range(6))==N[p]
        assert int(r["normal"])+int(r["tp_points"])==int(r["points"])
        assert int(r["hit_boxes"])+int(r["empty"])==int(r["boxes"])
        assert int(r["tp11"])+int(r["fn11"])==int(r["events"])
        rows=[source[k+(str(i),)] for i in range(S[p])]
        assert sum(int(z["units"]) for z in rows)==N[p]
        for tag,cols in F1.items():
            for f in cols:
                assert sum(int(z[f]) for z in rows)==int(r[f])
            for z in rows:
                near(z[tag],f1(z,cols))
            near(r[tag+"_macro"],math.fsum(float(z[tag]) for z in rows)/len(rows))
            near(r[tag+"_micro"],f1(r,cols))
    for mode,b,e in (("Bi",4295,2122),("CAP240",9192,6083)):
        r=al["Full822",mode,"0.1","M2"]
        assert (int(r["boxes"]),int(r["empty"]))==(b,e)
    gain,edges,dense=[index(t,key,"mode policy arm reference",4300) for key in ("gain_loss","parent_edges","dense")]
    assert gain.keys()==edges.keys()==dense.keys()
    for k,r in gain.items():
        p,mode,policy,a,ref=k
        x=al[k[:4]]
        b=al[p,mode,policy,ref]
        e,d=edges[k],dense[k]
        assert (e["parents"],e["edges"],e["original"])==(b["boxes"],b["edges"],b["tp_points"])
        assert int(e["lost_long"])<=int(e["shortened_long"])<=int(e["long"])
        assert int(e["kept"])<=int(e["original"]) and int(e["lost_long"])>=int(r["lost_contact_long"])
        assert int(x["normal"])-int(b["normal"])==int(r["normal_add"])-int(r["normal_drop"])
        for kind in ("contact","peak","raw"):
            assert int(d[kind+"_old"])-int(d[kind+"_lost"])+int(d[kind+"_gain"])==int(d[kind+"_new"])
            for group in ("single","short2","long"):
                field=kind+"_"+group
                before=gain[p,mode,policy,ref,"M2"][field]
                assert int(before)+int(r["gain_"+field])-int(r["lost_"+field])==int(r[field])
                if kind!="raw":
                    assert r[field]==x[("" if kind=="contact" else "peak_")+group]
    for r in index(t,"mapping","arm",100).values():
        assert 0<=int(r["histogram_changed"])<=int(r["points"]) and float(r["histogram_l1"])>=0
    return al


def statistics(t):
    groups=defaultdict(list)
    for r in t["cluster"]:
        groups[r["comparison"]].append(r)
    paired={r["comparison"]:r for r in t["paired"]}
    assert len(groups)==len(paired)==len(t["paired"])==4440 and groups.keys()==paired.keys()
    scores=index(t,"ranking","arm",400)
    al=index(t,"alarm","mode policy arm",2200)
    for key,rows in groups.items():
        r=paired[key]
        p,a,b,f=r["panel"],r["arm"],r["reference"],r["metric"]
        assert len(rows)==S[p]
        assert all(all(z[k]==r[k] for k in ("panel","mode","policy","arm","reference","metric")) for z in rows)
        result=summarize(rows)
        for field,v in result.items():
            if field=="status" or v is None:
                assert r[field]==("NA" if v is None else v)
            else:
                near(r[field],v)
        assert sum(int(r[k]) for k in ("wins","ties","losses"))==int(r["n"])==int(r["units"])
        if f in METRICS:
            assert int(r["n"])==N[p]
            near(r["estimate"],float(scores[p,a][f])-(0 if b=="absolute" else float(scores[p,b][f])))
        else:
            assert int(r["n"])==S[p] and f in F1
            cell=p,r["mode"],r["policy"]
            near(r["estimate"],float(al[cell+(a,)][f+"_macro"])-float(al[cell+(b,)][f+"_macro"]))
        if key not in PRIMARY:
            assert r["holm2"]=="NA"
    # Second, independent reconstruction with common draws and manual quantiles.
    weights=np.random.Generator(np.random.PCG64(16)).multinomial(23,[1/23]*23,size=10000)
    prob={}
    for a in PRIMARY:
        row=paired[a]
        assert (row["panel"],row["arm"],row["reference"],row["metric"])==("Full822",a,"J14","VUS-PR")
        entries=sorted(groups[a],key=lambda r:int(r["group"]))
        n=[int(z["n"]) for z in entries]
        x=[float(z["total"]) for z in entries]
        mu=math.fsum(x)/822
        boot=np.sort((weights*x).sum(1)/(weights*n).sum(1))
        for field,q in (("lo",.025),("hi",.975)):
            u=9999*q
            near(row[field],boot[int(u)]+(u%1)*(boot[int(u)+1]-boot[int(u)]))
        prob[a]=(1+np.count_nonzero(abs(boot-mu)>=abs(mu)))/10001
        near(row["p"],prob[a])
    for a in PRIMARY:
        near(paired[a]["holm2"],min(1,max(prob[a],2*min(prob.values()))))
        print(a,*(paired[a][f] for f in ("estimate","lo","hi","p","holm2")))
    for (p,a,j),r in index(t,"influence","arm group",990,False).items():
        key=a if a in PRIMARY and p=="Full822" else f"{p}/NONE/native/{a}/J14/VUS-PR"
        z=groups[key][int(j)]
        assert z["n"]==r["n"] and j==z["group"]
        near(r["total"],z["total"])
        near(r["contribution"],float(r["total"])/N[p])
        if S[p]>1:
            near(r["without"],(float(paired[key]["estimate"])*N[p]-float(r["total"]))/(N[p]-int(r["n"])))
    for a in NEW:
        r=next(x for x in t["stress"] if x["panel"]=="Full822" and x["arm"]==a and x["policy"]=="no_YAHOO")
        assert int(r["n"])==568 and int(r["sources"])==22
        near(r["delta"],next(x["without"] for x in t["influence"] if x["panel"]=="Full822" and x["arm"]==a and x["group"]=="22"))


def gpu_costs(t):
    frames=t["frames"]
    device_rows=[r for r in t["cost"] if r["unit"]=="scale_seconds"]
    assert len(device_rows)==6
    for w,z in frames["scales"].items():
        rows=[r for r in device_rows if r["policy"]==w]
        assert {r["arm"] for r in rows}=={"G19_host","G19_peer"}
        assert sum(int(r["n"]) for r in rows)==z["files"]
        assert sum(int(r["images"]) for r in rows)==z["images"]
        for r in rows:
            assert int(r["files"])==int(r["n"])==int(r["fresh"])+int(r["reused"])
            assert int(r["images"])==int(r["computed"])+int(r["saved"])
            assert 0<=24*int(r["reused"])<=int(r["saved"])
            assert 0<=24*int(r["fresh"])<=int(r["computed"])
            assert float(r["seconds"])>=0
            if r["arm"]=="G19_host":
                assert int(r["reused"])==0
            elif w=="60":
                assert int(r["n"])==frames["restored"]<=frames["peer"]["planned"]==755
                assert int(r["reused"])==870-frames["unique_files"]
    cross=[]
    batch=[]
    for r in t["blind_checks"]:
        if r["mode"]!="GPU":
            continue
        assert int(r["hook_errors"])==int(r["rank_changes"])==0
        assert int(r["n"])==32 and int(r["centers"])==28 and 0<=float(r["max_abs"])<1e-3
        if r["policy"]=="cross_device":
            assert r["pixels_equal"]=="True" and 0<=float(r["cos_error"])<1e-8
            cross.append((int(r["width"]),int(r["layer"])))
        else:
            assert r["policy"]=="batch32"
            batch.append((r["device"],r["arm"]))
    assert sorted(cross)==sorted((w,l) for w in (60,60,240,960) for l in (4,8,12))
    assert sorted(batch)==sorted((d,l) for d in ("peer","host") for l in ("L4","L8","L12"))


def lineage(t):
    audit=t["audit"]
    frames=t["frames"]
    assert audit["method"]["arms"]==NEW and audit["method"]["primary"]==list(PRIMARY)
    assert audit["counts"]["files"]==870 and audit["counts"]["arms"]==40 and audit["counts"]["repeats"]==42
    assert audit["ap_one_ulp"]=={"F19":1}
    dates=[audit["utc"][k] for k in ("s0","gpu","s1","s2","ledger","report")]
    assert all(b>a>0 for a,b in zip(dates,dates[1:])) and audit["max_rank_drift"]<=1e-9
    assert frames["images"]==1467406 and sum(frames["by_count"].values())==870
    assert frames["by_count"]=={"0":0,"1":282,"2":158,"3":430}
    assert 852==frames["signals"]<=frames["unique_files"]<=870
    assert audit["s0"]=="313d90e007332ed9ff07771e590c867500209e28e8d976926181dc512305007d"
    assert audit["peer_plan"]=="4794a36399e5db1bd634ea8c4f75879ee1a48b7e52c3a4d21612ad0878011e08"
    assert audit["peer_probe"]=="c6d03dcd03d371ffb33e498aa8f16822ca023b329879f8e159edaaa810ce1c08"
    assert audit["peer_done"]=="2eb2b643b010acda84746ccf80794bccfc78c9d6a1c72949d8af1b2595e38a43"
    assert frames["restored"]==755 and frames["unique_files"]==852
    costs=[r for r in t["cost"] if r["unit"]=="scale_seconds"]
    assert sum(int(r["saved"]) for r in costs)==28795
    for device,count in (("G19_host",1025695),("G19_peer",412916)):
        assert sum(int(r["computed"]) for r in costs if r["arm"]==device)==count
    assert all(len(bytes.fromhex(audit[k]))==32 for k in ("cache_index","peer_done","gpu","s1","s2","ledger"))
    recipe=frames["recipe"]
    assert recipe["weights"]=="f65b63daa30d38e9c4afe87ebd40140cee700cf0a1091711248f512f48706840"
    assert recipe["extractor"]==audit["code"]["gpu19.py"] and recipe["precision"]=="FP32" and not recipe["tf32"]
    assert recipe["batch"]==32 and recipe["widths"]==[60,240,960] and recipe["layers"]==[4,8,12]
    gpu_costs(t)
    for w,n,count in (("60",870,1124409),("240",588,276824),("960",430,66173)):
        z=frames["scales"][w]
        assert z["images"]==count and z["files"]==n and z["raw_bytes"]==count*10752
        assert z["skipped"]==870-n and set(z["layers"])=={"4","8","12"}
    assert len(t["blind_checks"])==119
    control,=[r for r in t["blind_checks"] if r["policy"]=="normalization"]
    assert audit["normalization"]=="fefc114d1dc8093cc5b1beec557a86d9aa099626cd9c0c59c66ecfcb59f5ee52"
    assert int(control["files"])==870 and int(control["thresholds"])==870*250
    assert int(control["points"])==33768217==sum(frames["support"])
    assert int(control["threshold_changes"])==int(control["subtract_merges"])==0
    assert int(control["normalized_ties"])-int(control["raw_ties"])==int(control["one_ulp"])==int(control["affected"])==1
    for r in t["blind_checks"]:
        if r["policy"]=="replay":
            assert int(r["byte_errors"])==0 and int(r["n"])==N[r["panel"]]
            if r["panel"]=="All870":
                assert int(r["points"])==sum(frames["support"]) and int(r["abstain"])==frames["support"][0]
    native=[r for r in t["native"] if r["panel"]=="All870"]
    paid=[r for r in t["cost"] if r["policy"]=="native"]
    assert sum(int(r["legacy"]) for r in native)==26100
    fresh=sum(int(r["fresh"]) for r in native)
    assert sum(int(r["fresh"]) for r in paid)==fresh
    assert sum(int(r["repeat"]) for r in paid)==462
    assert sum(int(r["n"]) for r in paid)==audit["counts"]["jobs"]==fresh+462
    assert all(int(r["n"])==int(r["fresh"])+int(r["repeat"]) for r in paid)


def rank_gate(row,no_yahoo,new248,controls,safety):
    if float(row["estimate"])<.003 or min(no_yahoo,new248,*controls)<=0:
        return "STOP"
    if (float(row["lo"])<=0 or float(row["holm2"])>=.05 or
            float(row["leave_low"])<=0 or min(safety)<0):
        return "EXPLORATORY"
    return "STABLE"


def decisions(t):
    p="Full822"
    result=[]
    def add(a,ref,policy,status,mode="NONE",panel=p):
        n=str(N.get(panel,"NA"))
        result.append(dict(version="19.1",panel=panel,arm=a,reference=ref,mode=mode,policy=policy,
                           n=n,missing=n if status=="NOT_RUN" else "0",status=status))
    pairs={r["comparison"]:r for r in t["paired"]}
    stress={(r["arm"],r["policy"]):r for r in t["stress"] if r["panel"]==p}
    def delta(a,b="J14",panel=p,f="VUS-PR"):
        key=a if (panel,b,f)==(p,"J14","VUS-PR") and a in PRIMARY else f"{panel}/NONE/native/{a}/{b}/{f}"
        return float(pairs[key]["estimate"])
    for a,controls in (("O19",["F19","B19"]),("S19",["SX19"])):
        safety=[float(stress[a,g]["delta"]) for g in ("events/mixed","long")]
        safety.extend(delta(a,f=f) for f in ("AP","Standard-F1"))
        verdict=rank_gate(pairs[a],float(stress[a,"no_YAHOO"]["delta"]),delta(a,panel="New248"),
                          [delta(a,b) for b in controls],safety)
        add(a,"J14","native",verdict)
    for a in ("O_ONLY","S_ONLY19"):
        add(a,"J14","native","HYPOTHESIS" if delta(a)>0 else "STOP")
    upper={r["arm"]:float(r["upper"]) for r in t["oracle"] if r["panel"]==p and r["policy"]=="coverage"}
    for a in sorted(set(upper)-{"old20"}):
        add(a,"old20","coverage","HYPOTHESIS" if upper[a]-upper["old20"]>=.005 else "STOP")
    for panel in (p,"U350"):
        for a in ["J14"]+NEW:
            row=pairs[f"{panel}/NONE/native/{a}/absolute/VUS-PR"]
            for threshold in (.69,.70):
                verdict="LOWER" if float(row["lo"])>=threshold else "POINT" if float(row["estimate"])>=threshold else "BELOW"
                add(a,"absolute",f"{threshold:.2f}",verdict,panel=panel)
    def cells(name):
        return {(r["mode"],r["policy"],r["arm"]):r for r in t[name]
                if r["panel"]==p and r["reference"]=="M2" and r["policy"] in ("0.1","points")}
    alarms,losses,edges,dense=map(cells,("alarm","gain_loss","parent_edges","dense"))
    for k,row in sorted(alarms.items()):
        mode,policy,a=k
        if a=="M2":
            continue
        base=alarms[mode,policy,"M2"]
        no_loss=not any(int(v) for f,v in losses[k].items() if f.startswith("lost_") or f=="less_long")
        no_loss &= not any(int(v) for f,v in dense[k].items() if f.endswith("_lost"))
        no_loss &= int(edges[k]["lost_long"])==0
        passes=(no_loss and float(pairs[f"{p}/{mode}/{policy}/{a}/M2/author"]["lo"])>0 and
                int(row["normal"])<int(base["normal"]) and int(row["empty"])<=int(base["empty"]) and
                float(row["one_macro"])>=float(base["one_macro"]))
        add(a,"M2",policy,"PASS_CELL" if passes else "FAIL_CELL",mode)
    for a in ("P3","VLM","ViT4TS"):
        add(a,"absolute","unavailable","NOT_RUN",panel="All870")
    add("confirmation","J14","unseen","NOT_RUN",panel="Unseen")
    return result


def check(t):
    assert set(t)==TABLES|{"audit","frames"}
    diagnostic(t)
    lineage(t)
    rank(t)
    alarms(t)
    statistics(t)


def manifest(root):
    sums={}
    for line in (root/"SHA256SUMS").read_text().splitlines():
        h,key=line.split("  ",1)
        p=PurePosixPath(key)
        assert not p.is_absolute() and ".." not in p.parts and "\\" not in key and key not in sums
        assert not (root/key).is_symlink() and sha(root/key)==h,key
        sums[key]=h
    files={str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}
    assert files==set(sums)|{"SHA256SUMS"}
    meta=json.loads((root/"manifest.json").read_bytes())
    assert sorted(set(sums)-{"manifest.json"})==meta["files"] and meta["exposed"] is True
    audit=json.loads((root/"audit.json").read_bytes())
    assert meta["audit"]==sums["audit.json"] and meta["plan"]==audit["plan"] and meta["parent"]==audit["parent"]
    assert sums["verify_public.py"]==sums["code/night19/verify_public.py"]
    recipe=json.loads((root/"frames.json").read_bytes())["recipe"]
    assert recipe["scene"]==sums["code/night19_plan/scene19.py"] and recipe["setup"]==sums["code/night10/gpu/cache.py"]
    assert set(audit["tables"])=={k+".csv" for k in TABLES}|{"frames.json"}
    assert all(sums[k]==h for k,h in audit["tables"].items())
    assert all(sums["code/night19/"+k]==h for k,h in audit["code"].items())


if __name__=="__main__":
    assert __debug__
    root=Path(sys.argv[1]) if len(sys.argv)>1 else HERE
    if (root/"manifest.json").exists():
        manifest(root)
    elif len(sys.argv)==1:
        raise ValueError("missing manifest")
    tables=load(root)
    check(tables)
    statuses=decisions(tables)
    status=root/"status.csv"
    if (root/"manifest.json").exists() or status.exists():
        with status.open(newline="") as f:
            assert list(csv.DictReader(f))==statuses
    for row in statuses:
        if row["policy"] in ("native","coverage"):
            print(row["arm"],row["status"])
    print("Alarm cells",Counter(r["status"] for r in statuses if r["mode"]!="NONE"))
    print("NIGHT19 PASS: 34800 records, 462 replays, source F1, budgets, edges, strata, rank and Holm2")

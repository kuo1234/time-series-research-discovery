"""Offline release verification: python3 -IB verify_public.py (requires NumPy)."""
import csv,hashlib,json,math,os,sys
from collections import Counter,defaultdict
from pathlib import Path
for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[var]="1"
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"code/night18" if (ROOT/"code").exists() else ROOT))
from stats18 import PRIMARY,rebuild
from sources18 import influence
import numpy as np

N=dict(U350=350,New472=472,Full822=822,All870=870,Tuning48=48,New248=248,
       New472_Stock=10,New472_UCR=152,New472_WSD=86,New472_YAHOO=224)
PARTS={"All870":["Full822","Tuning48"],"Full822":["U350","New472"],
       "New472":["New248","New472_YAHOO"],"New248":["New472_Stock","New472_UCR","New472_WSD"]}
NEW={"R18","R18_UNLOCK","R18_SMALL","R18_SHIFT","R18_BAND","R18_WRONG"}

def near(a,b):
    assert math.isfinite(float(a)) and abs(float(a)-float(b))<=1e-10,(a,b)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def rows(name):
    with (ROOT/(name+".csv")).open(newline="",encoding="utf8") as stream:
        reader=csv.DictReader(stream)
        assert len(reader.fieldnames)==len(set(reader.fieldnames))
        for r in reader:
            assert None not in r and None not in r.values()
            yield r

def index(name,extra,n):
    out={}
    for r in rows(name):
        k=tuple(r[field] for field in ("panel "+extra).split())
        assert k not in out and int(r["n"])==N[k[0]] and r["missing"]=="0",name
        out[k]=r
    assert len(out)==n,(name,len(out))
    return out

def additivity(table,fields,weighted=False):
    for (p,*key),r in table.items():
        if p not in PARTS:
            continue
        for f in fields.split():
            total=math.fsum(float(table[(q,*key)][f])*(N[q] if weighted else 1) for q in PARTS[p])
            near(total/(N[p] if weighted else 1),r[f])

def alarm():
    data=index("alarm","mode policy arm",800)
    extra=index("trim","mode policy arm",40)
    sources=defaultdict(dict)
    f1=dict(author=("edges","empty","missed"),one=("tp11","fp11","fn11"),point=("tp_points","normal","fn_points"))
    for r in rows("f1_source"):
        k=r["panel"],r["mode"],r["policy"],r["arm"]
        g=int(r["group"])
        assert g not in sources[k]
        sources[k][g]=r
        for t,cols in f1.items():
            a,b,c=(int(r[f]) for f in cols)
            near(r[t],2*a/(2*a+b+c) if a else 0)
    assert sources.keys()==data.keys()|extra.keys()
    for k,r in {**data,**extra}.items():
        p,mode,policy,a=k
        groups=sources[k]
        assert set(groups)==set(range(len(groups))) and sum(int(v["units"]) for v in groups.values())==N[p]
        for t,cols in f1.items():
            near(r[t+"_macro"],math.fsum(float(v[t]) for v in groups.values())/len(groups))
            x,y,z=(int(r[f]) for f in cols)
            near(r[t+"_micro"],2*x/(2*x+y+z) if x else 0.)
            for f in cols:
                assert int(r[f])==sum(int(v[f]) for v in groups.values())
        base=data[p,mode,"0.1","M2"]
        if policy in ("points","boxes_points"):
            assert r["points"]==base["points"] and (policy=="points" or r["boxes"]==base["boxes"])
        if policy=="offline":
            assert int(r["lost_long"])==0 and int(r["normal_removed"])<=int(r["normal_upper"])
            assert int(r["removed"])==int(base["points"])-int(r["points"])
            assert r["removed"]==extra[p,mode,"offline","trim"]["removed"]
        else:
            assert sum(int(r["w"+str(i)]) for i in range(6))==N[p]
    additivity(data,"normal boxes points edges empty missed tp11 fp11 fn11 lost_long less_long")
    for mode,boxes,empty in (("Bi",4295,2122),("CAP240",9192,6083)):
        r=data["Full822",mode,"0.1","M2"]
        assert (int(r["boxes"]),int(r["empty"]))==(boxes,empty)
    for r in index("components","mode policy arm",810).values():
        for end,col in (("_before","old_boxes"),("_after","new_boxes")):
            assert sum(int(v) for k,v in r.items() if k.endswith(end) and v!="NA")==int(r[col])
    for k,r in index("peak_cross","mode policy arm",800).items():
        for size in ("single","short2","long"):
            for track,tag in (("smooth","peak"),("raw","raw")):
                assert r[track+"_new_mask_new_score_"+size]==data[k][tag+"_"+size]
    return data

def outside():
    data=index("outside","arm",110)
    flow=index("flow","arm",110)
    additivity(data,"targets positive paid normal new repeat_global single short2 long visible_single lost_single gain_single")
    for (p,a),r in data.items():
        base=data[p,"W0_M0"]
        assert 25*N[p]==int(r["paid"])==sum(int(r[f]) for f in ("normal","new","repeat_global"))
        assert int(r["new"])==sum(int(r[f]) for f in ("single","short2","long"))
        for f in ("single","short2","long","visible_single","visible_short2","visible_long"):
            assert int(r[f])-int(base[f])==int(r["gain_"+f])-int(r["lost_"+f])
        labels=("outside","visible","exact")
        for first,v in enumerate((r,base)):
            want=[int(v["targets"])-int(v["visible_single"]),int(v["visible_single"])-int(v["single"]),int(v["single"])]
            got=[sum(int(flow[p,a]["_to_".join((l,t) if first else (t,l))]) for t in labels) for l in labels]
            assert got==want
    ref=data["Full822","W0_M0"]
    assert [int(ref[f]) for f in ("targets","positive","visible_single","single","normal","repeat_global","new")]==[20254,125,977,671,19080,510,960]
    cap=index("capacity","arm policy",150)
    for (p,a,b),r in cap.items():
        assert int(r["optimal"])+int(r["infeasible"])==N[p] and r["optimal"]==r["verified"]
        if int(r["optimal"]):
            near(r["max_gap"],0)
        if a!="actual":
            assert int(r["infeasible"])==0
            assert int(r["exact_feasible"])<=int(cap[p,"expanded",b]["exact_feasible"])
        assert int(r["exact_feasible"])<=int(cap[p,a,"none"]["exact_feasible"])
    assert [int(cap["Full822","ten",a]["exact_feasible"]) for a in ("none","all")]==[948,838]
    for r in index("dense","arm definition",780).values():
        assert int(r["full"])-int(r["old_full"])==int(r["gain_full"])-int(r["lost_full"])
    return data

def handoff():
    data=index("intersections","arm d0 raw smooth keep",480)
    additivity(data,"events")
    for k,r in data.items():
        if k[2]=="1" and k[-1]=="0":
            assert int(r["events"])==0
    for a,want in (("single",[107,121,42,345]),("short2",[48,328,310,901])):
        z=[r for (p,t,*_),r in data.items() if p=="Full822" and t==a]
        counts=[sum(int(r["events"]) for r in z if r["raw"]+r["smooth"]==bits) for bits in ("01","10","11")]
        assert counts+[sum(int(r["events"]) for r in z if r["d0"]=="1")]==want
    result=index("handoff","arm",20)
    for (p,a),r in result.items():
        assert int(r["paid"])==sum(int(r[f]) for f in ("normal","repeat","new"))
        assert int(r["new"])==int(r["first"])+int(r["second"])
        assert r["paid"]==result[p,"stay"]["paid"]
        for f in ("single","short2","long"):
            assert int(r[f])-int(result[p,"stay"][f])==int(r["gain_"+f])-int(r["lost_"+f])
    funnel=index("h18_funnel","arm",90)
    for p in N:
        assert int(funnel[p,"offered"]["candidates"])==2*int(result[p,"stay"]["paid"])
    for (p,a,b),r in index("h18_ceiling","arm policy",150).items():
        assert int(r["witness"])==N[p] and int(r["joint_new"])<=int(r["max_new"])
        assert int(r["joint_new"])==sum(int(r["joint_"+f]) for f in ("single","short2","long"))
    assert result["All870","stay"]["paid"]=="662"
    paid=index("h18_paid","arm policy",150)
    for (p,a,b),r in paid.items():
        assert r["paid"]==result[p,"stay"]["paid"]
        assert int(r["joint_new"])==int(r["new"])==int(r["joint_short"])+int(r["joint_long"])
        assert int(r["min_normal"])<=int(r["joint_normal"])<=int(r["paid"])-int(r["joint_new"])
        assert int(r["switch_second"])<=int(r["second_short"])<=int(r["short"])
        for f in ("new","single","short","long","switch_second"):
            assert int(paid[p,a,"all"][f])<=int(paid[p,a,"long"][f])<=int(paid[p,a,"free"][f])
            limits=[int(paid[p,t,b][f]) for t in ("stay","two","first","double","all")]
            assert limits==sorted(limits)
    h=paid["Full822","two","all"]
    assert [int(h[f]) for f in ("short","new","switch_second","opportunity_sources","without_largest")]==[48,52,3,2,1]

def native():
    rank=index("ranking","arm",300)
    additivity(rank,"VUS-PR AP Standard-F1",True)
    check=index("native","arm",300)
    assert rank.keys()==check.keys()
    arms={a for p,a in rank if p=="All870"}
    assert len(arms)==30 and NEW<=arms and set(rank)=={(p,a) for p in N for a in arms}
    for (p,a),r in check.items():
        assert sum(int(r[f]) for f in ("legacy","fresh","shared"))==N[p] and float(r["max_error"])<=1e-9
        assert int(r["legacy"])==(0 if a in NEW else N[p])
        for target in (69,70):
            v=rank[p,a]
            assert all(0<=float(v[f])<=1 for f in ("VUS-PR","AP","Standard-F1"))
            assert int(v["reach"+str(target)])==int(float(v["VUS-PR"])>=target/100)
    assert sum(int(r["legacy"]) for (p,a),r in check.items() if p=="All870")==20880
    assert sum(int(check["All870",a]["fresh"]) for a in NEW)==5195
    near(rank["Full822","J14"]["VUS-PR"],.6671333265465389)
    evidence=set()
    for r in rows("regression"):
        key=r["arm"],r["metric"]
        assert key not in evidence and int(r["n"])==23 and int(r["failures"])==0 and float(r["max_error"])<=1e-9
        evidence.add(key)
    fields="AP AUC-PR AUC-ROC Affiliation-F Event-based-F1 PA-F1 R-based-F1 Standard-F1 VUS-PR VUS-ROC check full opt"
    assert evidence=={(a,f) for a in arms for f in fields.split()}
    for (p,a),r in index("rank_change","arm",60).items():
        assert int(r["changed"])+int(r["fallback"])==N[p]
        assert a in NEW and int(r["positions"])<=int(r["points"])-int(r["locked"])
        if (p,a)==("All870","R18"):
            assert int(r["undo_n"])==1071
        if int(r["changed"]):
            for target in (69,70):
                near(r["need"+str(target)],(target/100-float(rank[p,"J14"]["VUS-PR"]))*N[p]/int(r["changed"]))
        near(min(float(r["loose_upper"]),float(rank[p,a]["VUS-PR"])),rank[p,a]["VUS-PR"])
        if a not in ("R18_BAND","R18_WRONG"):
            assert int(r["positions"])==2*int(r["exchanges"])<=2*int(r["limit"])
            assert sum(int(v) for k,v in r.items() if k.startswith("up") and "_down" in k and v!="NA")==int(r["exchanges"])
    oracle=index("oracle","arm policy",200)
    for (p,a,b),r in oracle.items():
        assert sum(int(v) for k,v in r.items() if k.startswith("wins_"))==N[p]
        for f in ("upper","eligible"):
            assert float(oracle[p,"both20",b][f])+1e-12>=float(r[f])>=float(oracle[p,"old18",b][f])-1e-12
            levels=["free","contact","smooth","raw","coverage"]
            assert float(r[f])<=float(oracle[p,a,levels[max(0,levels.index(b)-1)]][f])+1e-12
    return rank

def supplement(alarm,loc,rank):
    fixed=index("fixed_parent","mode policy arm",320)
    for (p,mode,policy,a),r in fixed.items():
        ref=alarm[p,mode,"0.1","M2"]
        assert r["parents"]==ref["boxes"] and r["edges"]==ref["edges"] and r["original"]==ref["tp_points"]
        assert int(r["kept"])<=int(r["original"]) and int(r["lost_long"])>=int(alarm[p,mode,policy,a]["lost_long"])
        assert int(r["lost_long"])<=int(r["shortened_long"])<=int(r["long"])
    paid=index("paid_events","arm",110)
    for k,r in paid.items():
        assert int(r["original"])==int(r["retained"])+int(r["lost"])
        assert int(r["final"])==int(r["retained"])+int(r["gained"])
        assert int(r["extra_positions"])==61*int(loc[k]["added_windows"])
        assert r["positive"]==loc[k]["positive"] and r["targets"]==loc[k]["targets"]
    detail={}
    for r in rows("sensitivity"):
        p,a,b=r["panel"],r["arm"],r["policy"]
        assert (p,a,b) not in detail and int(r["wins"])+int(r["losses"])<=int(r["n"])<=N[p]
        detail[p,a,b]=r
        if b=="all" and a in NEW:
            near(r["score"],rank[p,a]["VUS-PR"])
            near(r["delta"],float(r["score"])-float(rank[p,"J14"]["VUS-PR"]))
    assert len(detail)==720
    for p in N:
        for a in NEW|{"dup_taper","dup_j14"}:
            for cells in (("duplicate","distinct"),("long","short","mixed"),("under2640","middle","large")):
                group=[detail[p,a,b] for b in cells]
                assert sum(int(r["n"]) for r in group)==N[p]
                near(sum(float(r["score"])*int(r["n"]) for r in group if int(r["n"]))/N[p],detail[p,a,"all"]["score"])
    seen=set()
    for r in rows("stress"):
        p,a,b=r["panel"],r["arm"],r["policy"]
        assert (p,a,b) not in seen and a in NEW
        seen.add((p,a,b))
        if b=="no_YAHOO" and p=="Full822":
            assert int(r["n"])==568 and int(r["sources"])==22
        if b in ("short","long","mixed","one_scale","two_scales"):
            ref=detail[p,a,{"one_scale":"duplicate","two_scales":"distinct"}.get(b,b)]
            assert r["n"]==ref["n"]
            if int(r["n"]):
                near(r["delta"],ref["delta"])
    assert len(seen)==600

def independent(primary,result):
    """Second implementation, limited to the preregistered family."""
    weights=np.random.Generator(np.random.PCG64(16)).multinomial(23,[1/23]*23,size=10000)
    counts=None
    probability={}
    for key in PRIMARY:
        entries=sorted(primary[key],key=lambda r:int(r["group"]))
        assert [int(r["group"]) for r in entries]==list(range(23))
        sizes=[int(r["n"]) for r in entries]
        assert sum(sizes)==822 and (counts is None or counts==sizes)
        counts=sizes
        d=[float(r["total"]) for r in entries]
        estimate=math.fsum(d)/822
        boot=np.sort((weights*d).sum(axis=1)/(weights*sizes).sum(axis=1))
        def quantile(frac):
            j=frac*9999
            return boot[int(j)]+(j-int(j))*(boot[int(j)+1]-boot[int(j)])
        probability[key]=(1+sum(abs(x-estimate)>=abs(estimate) for x in boot))/10001
        for name,v in (("estimate",estimate),("p",probability[key]),("lo",quantile(.025)),("hi",quantile(.975))):
            near(v,result[key][name])
    for k in PRIMARY:
        adjusted=max(min(1.,(3-sum(t<q for t in probability.values()))*q)
                     for q in probability.values() if q<=probability[k])
        near(result[k]["holm3"],adjusted)

def statistics(rank,loc):
    result=rebuild(ROOT/"cluster.csv")
    main=defaultdict(list)
    for r in rows("cluster"):
        if r["comparison"] in PRIMARY:
            main[r["comparison"]].append(r)
    independent(main,result)
    keys=("source_delta","contribution","without")
    for r,expected in zip(rows("influence"),influence(ROOT),strict=True):
        for k,x in expected.items():
            if k in keys:
                near(r[k],x)
            else:
                assert r[k]==str(x)
    seen=set()
    for r in rows("paired"):
        name=r["comparison"]
        assert name not in seen
        seen.add(name)
        assert int(r["wins"])+int(r["ties"])+int(r["losses"])==int(r["units"])==int(r["n"])
        if name not in PRIMARY:
            assert r["holm3"]=="NA"
        p,a,b,f=r["panel"],r["arm"],r["reference"],r["metric"]
        if f in ("AP","VUS-PR","Standard-F1"):
            near(r["estimate"],float(rank[p,a][f])-(0 if b=="absolute" else float(rank[p,b][f])))
        if r["policy"]=="K5" and f!="interaction":
            near(r["estimate"],(int(loc[p,a][f])-int(loc[p,b][f]))/N[p])
        for f,x in result[name].items():
            if f=="status":
                assert x==r[f]
            elif x is None:
                assert r[f]=="NA"
            else:
                near(r[f],x)
    assert seen==result.keys() and len(seen)==5440
    for key,a in (("R18","R18"),("B18","R18_BAND")):
        near(result[key]["estimate"],float(rank["Full822",a]["VUS-PR"])-float(rank["Full822","J14"]["VUS-PR"]))
    near(result["C18"]["estimate"],(int(loc["Full822","W2_M1"]["single"])-671)/822)
    for k in PRIMARY:
        print(k,*(result[k][f] for f in ("estimate","lo","hi","p","holm3")))

def gpu():
    receipt=json.loads((ROOT/"gpu_receipt.json").read_bytes())
    assert receipt["images"]==26880 and sha(ROOT/"synthetic.csv")==receipt["synthetic"]
    seen=set()
    sends=Counter()
    thresholds={}
    for r in rows("synthetic"):
        key=tuple(r[f] for f in ("panel","family","kind","arm","policy"))
        assert key not in seen and int(r["n"])==8 and int(r["paid"])==2*int(r["sent"])
        seen.add(key)
        assert int(r["sent"])<=8 and (r["policy"]!="fixed" or int(r["sent"])==8)
        assert int(r["both"])<=int(r["visible_both"])
        assert thresholds.setdefault(r["arm"],r["threshold"])==r["threshold"]
        if r["policy"]=="refuse":
            sends[r["panel"],r["arm"]]+=int(r["sent"])
    assert len(seen)==receipt["rows"]==6240
    seen=set()
    for r in rows("matched"):
        p,a,b,policy=(r[f] for f in ("panel","arm","reference","policy"))
        assert (p,a,b,policy) not in seen and a!=b
        seen.add((p,a,b,policy))
        assert sends[p,a]==int(r["sent"]) and sends[p,b]==int(r["ref_sent"])
        keep=int(r["retained"])
        assert 2*keep==int(r["paid"]) and keep<=min(sends[p,a],sends[p,b])
        assert policy=="common" or (policy=="matched" and keep==min(sends[p,a],sends[p,b]))
    assert len(seen)==200

def inventory():
    assert not any(p.is_symlink() for p in ROOT.rglob("*"))
    files={f.relative_to(ROOT).as_posix() for f in ROOT.rglob("*") if f.is_file()}
    files.remove("SHA256SUMS")
    manifest=json.loads((ROOT/"manifest.json").read_bytes())
    assert sorted(files-{"manifest.json"})==manifest["files"] and manifest["primary"]=="Full822" and manifest["exposed"]
    assert sha(ROOT/"code/night18/verify_public.py")==sha(ROOT/"verify_public.py")
    for line in (ROOT/"SHA256SUMS").read_text().splitlines():
        h,k=line.split("  ",1)
        assert k in files and sha(ROOT/k)==h
        files.remove(k)
    assert not files
    audit=json.loads((ROOT/"audit.json").read_bytes())
    assert audit["replay"]==870 and audit["opening"]["start"]<audit["opening"]["end"]<audit["opening"]["utc"]
    assert audit["s2"]=="c59e3a4209f6fc2b7c6bda60b6d187a932b208ba627aa5d2378c2c0b6ea31736"
    assert audit["work"]=="aac8a1ec177a2710cff24dfbd7db04c339c82726baa012ffabf3fe4a3e4ddd78"
    assert [a["peer"] for a in audit["workers"]]==[0,1,2] and sum(a["n"] for a in audit["workers"])==6956
    for w in audit["workers"]:
        assert w["n"]==audit["costs"]["native"]["jobs"+str(w["peer"])]
    costs={r["arm"]:r for r in rows("cost")}
    workers=["peer0","peer1","central"]
    for i,a in enumerate(workers):
        r=costs[a]
        assert int(r["n"])==sum(int(r[f]) for f in ("fresh","replay","undo"))==audit["workers"][i]["n"]
        near(float(r["seconds"])/3600,audit["costs"]["native"]["seconds"+str(i)]/3600)
    assert [sum(int(costs[a][f]) for a in workers) for f in ("fresh","replay","undo")]==[5195,690,1071]
    for key in ("alarm","capacity","loc"):
        near(costs[key]["seconds"],audit["costs"][key]["file_seconds"])
    g=json.loads((ROOT/"gpu_receipt.json").read_bytes())
    near(g["elapsed"],costs["G18"]["seconds"])
    for name,field in (("gpu18","code"),("gpu_score18","scorer")):
        assert sha(ROOT/("code/night18/"+name+".py"))==g[field]
    for k,h in audit["tables"].items():
        assert Path(k).name==k and sha(ROOT/k)==h
    hand=json.loads((ROOT/"h18_summary.json").read_bytes())
    assert audit["lanes"]["h"]==hand["shared"]=="da32d89c1b35e64a5d19573e338a6e2f49536ef18ecf2eba4a2deabc20d11def"
    assert hand["files"]==audit["opening"]["h18"]["files"]==870
    assert hand["eligible"]==audit["opening"]["h18"]["eligible"]==662 and hand["zero"]==208
    assert sha(ROOT/"code/night18/opening.py")==audit["opening"]["checker"]
    assert sha(ROOT/"matched.csv")=="7bce210aa0a749336ec91f6b480d1dfe2d64ae6c4d32fbcd1b644ad279261599"

if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    inventory()
    alarms=alarm()
    handoff()
    gpu()
    rank,loc=native(),outside()
    supplement(alarms,loc,rank)
    statistics(rank,loc)
    print("NIGHT18 PASS: 26100 receipts, 690 uncached replays, F1, H18, capacity, payments, CI and Holm3")

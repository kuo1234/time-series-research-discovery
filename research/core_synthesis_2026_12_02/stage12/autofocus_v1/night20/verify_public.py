"""Recompute NIGHT20 aggregates with Python 3.11+ and NumPy. No private data access."""
import csv,hashlib,json,math,sys
from collections import defaultdict
from pathlib import Path,PurePosixPath
import numpy as np

if not __debug__:
    raise RuntimeError("Assertions required")
HERE=Path(__file__).resolve().parent
CODE=HERE/"code" if (HERE/"code").is_dir() else HERE.parent
sys.path.insert(0,str(CODE/"night17_plan"))
from stats17 import summarize

N=dict(U350=350,New472=472,Full822=822,Tuning48=48,All870=870,New248=248,Stock10=10,
       UCR152=152,WSD86=86,YAHOO224=224,NoYAHOO=568,NoUCR=600,Unique=805)
S=dict(zip(N,(23,4,23,19,23,3,1,1,1,1,22,22,23)))
PARTS={"Full822":["U350","New472"],"All870":["Full822","Tuning48"],
       "New472":["New248","YAHOO224"],"New248":["Stock10","UCR152","WSD86"]}
NEW="R20 C20 R_BREAK C_BREAK R_SHIFT C_SHIFT".split()
PRIMARY=NEW[:2]
METRICS=("VUS-PR","AP","Standard-F1")
F1=dict(author=("edges","empty","missed"),one=("tp11","fp11","fn11"),point=("tp_points","normal","fn_points"))
TABLES=set(("alarm anchors blind_checks cluster cost dense edits f1_source gain_loss influence mapping mechanism native oracle "
            "oracle_source overlap paired pair_cost parent_edges ranking reference_overlap regression retrieval strata stress top trigger").split())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def near(x,y,eps=1e-10):
    assert math.isclose(float(x),float(y),abs_tol=eps,rel_tol=1e-12),(x,y)


def load(root):
    t={k:json.loads((root/(k+".json")).read_bytes()) for k in ("audit","cache")}
    assert set(t["audit"]["tables"])=={k+".csv" for k in TABLES}|{"cache.json"}
    for f,h in t["audit"]["tables"].items():
        assert sha(root/f)==h
    for key in sorted(TABLES):
        with (root/(key+".csv")).open(newline="") as stream:
            reader=csv.DictReader(stream)
            rows=list(reader)
            assert rows and len(set(reader.fieldnames))==len(reader.fieldnames)
            assert set("version panel arm reference mode policy n missing status".split())<=set(reader.fieldnames)
            assert all(r["version"]=="20.1" and r["panel"] in N and r["missing"]=="0" and
                       None not in r and None not in r.values() for r in rows)
            t[key]=rows
    return t


def index(t,key,cols,size,full=True):
    d={}
    for r in t[key]:
        k=tuple(r[c] for c in ("panel "+cols).split())
        assert k not in d and (not full or int(r["n"])==N[k[0]]),k
        d[k]=r
    assert len(d)==size,(key,len(d),size)
    return d


def lineage(t):
    a,c=t["audit"],t["cache"]
    assert a["plan"]=="5fdae5cc8c86f811f32258e14f33cb24e7f0449a"
    assert a["parent"]=="c37272e9f36560b2a897d2077d78556fe70039af"
    assert a["prior_audit"]=="6e7fdc123578178c0ed95e5ad6cfc43b9e9907fe738a3f229c944ab3f24719e2"
    assert a["parent_s2"]=="64286ec34db9fdb982fd6c9f546929984553e57914d6fe71a130892ccb38c5e0"
    assert a["parent_ledger"]=="1a59964fe7b1e1a3f523bcb5e4b6521733df1c0add141d895a17a38d9f7dc65a"
    assert a["prior_zip"]=="507c083476bef874fc16fe04cdfba7986b3d120b2cbe12739387157a0a884c76"
    assert a["cache_index"]==c["index"]=="f1201205004f3f038df697ccfaf1faccee426e062053d1636065cbe3963a97a0"
    assert [a[k] for k in ("s0","s1","s2","work")]==[
        "96e1298186ff5fc6f732a98f355e83281b20d2fe61223730f16928d65dfe52c8",
        "9c034b1e51615f22dd0c4bbb283d5a6b38a3ad69af9acf1d4fb73ed7fd865597",
        "06981401c4218bd008fc628fe854a659005d06413e0de0c5d36975d02f40c7f9",
        "45dd4da31528bbc073258bad57af152fffe8f27e35bfa86370bc4e54d798b828"]
    dates=[a["utc"][k] for k in ("s0","s1","s2","work","last","ledger","report")]
    assert all(b>a>0 for a,b in zip(dates,dates[1:]))
    assert a["method"]==dict(arms=NEW,primary=PRIMARY,seed=16,draws=10000,holm=2,panel="Full822",metric="VUS-PR",
        modes=["Bi","CAP240"],policies=["0.1","0.01","0.001","points","boxes_points"],
        floor=.003,source_tests=["no_YAHOO","no_UCR","New248"],controls=["BREAK","SHIFT"])
    assert a["counts"]==dict(files=870,old=34800,new=5220,formal=40020,repeats=294,jobs=3397)
    assert c["devices"]=={"host":115,"peer":755} and c["signals"]==852 and c["receipts"]==870
    assert c["images"]==c["reused"]==1467406 and c["gpu_jobs"]==c["missing"]==0
    assert c["recipe"]["layers"]==[4,8,12] and c["recipe"]["widths"]==[60,240,960]
    assert c["recipe"]["batch"]==32 and c["recipe"]["precision"]=="FP32" and not c["recipe"]["tf32"]
    assert c["recipe"]["weights"]=="f65b63daa30d38e9c4afe87ebd40140cee700cf0a1091711248f512f48706840"
    assert c["recipe"]["dimensions"]==896 and c["recipe"]["stride"]=="half" and not c["recipe"]["projected"]
    assert c["parent_frames"]=="3bdaf5b8841473f5df41a38ce0d30d422782ff5e16e9d164855d93a57b5baf76"
    assert a["support"]=="16fe3ed453c47c92bf33fa2afb5df1cb1eddc8839749ab4c7508ae51e0e6b2e2"
    assert a["detail"]=="8ddfcbca6e1794f5cc5d7ff16ba1526ab64d02a91c001d2109ea140fcea460cd"
    assert [c["scales"][w]["images"] for w in ("60","240","960")]==[1124409,276824,66173]
    assert {r["arm"] for r in t["blind_checks"]}==set(NEW)
    for r in t["blind_checks"]:
        assert int(r["n"])==int(r["production_replays"])==int(r["replays"])==870
        assert int(r["byte_errors"])==int(r["missing_frames"])==0 and int(r["isolation_denials"])==8
        assert int(r["unsupported"])==282 and int(r["points"])==33768217
    paid=[r for r in t["cost"] if r["policy"]=="native"]
    assert len(paid)==3 and all(int(r["n"])==int(r["fresh"])+int(r["repeat"]) for r in paid)
    assert sum(int(r["repeat"]) for r in paid)==294 and sum(int(r["fresh"]) for r in paid)==3103
    assert all(float(r["seconds"])>0 and float(r["wall"])>0 for r in t["cost"])


def rank(t):
    rankings=index(t,"ranking","arm",46*len(N))
    receipts=index(t,"native","arm",46*len(N))
    arms={a for p,a in rankings if p=="Full822"}
    assert set(NEW+["J14","R_SHIFT_legacy"])<=arms and len(arms)==46
    assert rankings.keys()==receipts.keys()=={(p,a) for p in N for a in arms}
    paired={r["comparison"]:r for r in t["paired"]}
    for (p,a),r in rankings.items():
        v=receipts[p,a]
        assert sum(int(v[k]) for k in ("legacy","shared","fresh"))==N[p]
        assert int(v["legacy"])==(0 if a in NEW else N[p]) and 0<=float(v["max_error"])<=1e-9
        assert 0<=int(v["shared_j14"])<=int(v["shared"])
        for f in METRICS:
            assert 0<=float(r[f])<=1
            if p in PARTS:
                near(r[f],sum(N[q]*float(rankings[q,a][f]) for q in PARTS[p])/N[p])
        for cut in (69,70):
            lo=paired[f"{p}/NONE/native/{a}/absolute/VUS-PR"]["lo"]
            assert int(r["reach"+str(cut)])==int(float(r["VUS-PR"])>=cut/100)
            assert r["lower"+str(cut)]==("NA" if lo=="NA" else str(int(float(lo)>=cut/100)))
    near(rankings["Full822","J14"]["VUS-PR"],.6671333265465389)
    near(rankings["U350","J14"]["VUS-PR"],.6948496263364365)
    allrows=[r for (p,a),r in receipts.items() if p=="All870"]
    assert [sum(int(r[k]) for r in allrows) for k in ("legacy","fresh","shared")]==[34800,3103,2117]
    edits=index(t,"edits","arm",6*len(N))
    for (p,a),z in edits.items():
        h=int(z["changed_files"])
        assert h+int(z["unchanged"])==N[p] and int(z["untouched_delta"])==0
        assert h<=int(z["masked_files"])<=N[p] and h<=int(z["changed"])<=int(z["masked"])<=int(z["points"])
        assert int(z["normal_changed"])+int(z["positive_changed"])==int(z["changed"])
        assert 0<=int(z["rank_changed_inside"])<=int(z["rank_changed"])<=int(z["points"])
        near(z["score"],rankings[p,a]["VUS-PR"])
        base=float(rankings[p,"J14"]["VUS-PR"])
        near(float(z["total_delta"])/N[p],float(z["score"])-base)
        if h:
            near(z["mean_changed"],float(z["total_delta"])/h)
        else:
            assert z["mean_changed"]=="NA"
        assert max(float(z["score"]),base)-1e-12<=float(z["upper"])<=min(1,base+h/N[p])+1e-12
        assert int(receipts[p,a]["fresh"])<=h and int(z["unchanged"])<=int(receipts[p,a]["shared"])
        if a in PRIMARY:
            assert z["masked"]==edits[p,a[0]+"_SHIFT"]["masked"]
        if p in PARTS:
            for f in ("points","masked","changed","changed_files","positive_changed","normal_changed","rank_changed"):
                assert int(z[f])==sum(int(edits[q,a][f]) for q in PARTS[p])
            near(z["upper"],sum(N[q]*float(edits[q,a]["upper"]) for q in PARTS[p])/N[p])
        for cut in (69,70):
            assert int(z["possible"+str(cut)])==int(float(z["upper"])>=cut/100)
    for r in t["regression"]:
        assert int(r["n"])==42 and int(r["failures"])==0 and 0<=float(r["max_error"])<=1e-9
    assert len(index(t,"regression","arm metric",7*13,False))==91
    stress=index(t,"stress","arm policy",6*5*len(N),False)
    for p in N:
        for a in NEW:
            r=stress[p,a,"all"]
            near(r["score"],rankings[p,a]["VUS-PR"])
            near(r["delta"],float(r["score"])-float(rankings[p,"J14"]["VUS-PR"]))
            assert sum(int(stress[p,a,k]["n"]) for k in ("pure_short","mixed","pure_long"))==N[p]


def diagnostics(t):
    for (p,a,order),r in index(t,"top","arm policy",30*len(N)).items():
        for x,y in (("below","tied"),("normal_entry","positive_entry"),("normal_exit","positive_exit")):
            near(r["exits"],float(r[x])+float(r[y]),1e-6)
        assert int(r["distinct"])<=int(r["thresholds"])==250*N[p]
        if a in ("J14","J_RANK"):
            near(r["exits"],0)
    for (p,policy),r in index(t,"overlap","policy",2*len(N)).items():
        assert int(r["large"])+int(r["targets"])-int(r["both"])+int(r["neither"])==N[p]
        assert int(r["supported"])+int(r["no_support"])==int(r["paired"])+int(r["unmatched"])==int(r["large"])
        if p=="Full822":
            assert (r["large"],r["targets"],r["both"],r["paired"])==("125","125","3","66")
        if p=="New472":
            assert r["large"]==r["ucr_large"]=="55"
    sums=defaultdict(int)
    base={(r["panel"],r["policy"],r["group"]):r for r in t["strata"] if r["arm"]=="J14"}
    for r in t["strata"]:
        k=r["panel"],r["policy"],r["group"]
        sums[k[:2]+(r["arm"],)]+=int(r["n"])
        if int(r["n"])>=5:
            near(float(r["score"])-float(base[k]["score"]),r["delta"])
        else:
            assert r["score"]==r["delta"]=="NA"
    assert all(n==N[p] for (p,_,_),n in sums.items())
    rows=index(t,"pair_cost","arm policy group",54*len(N))
    counts=defaultdict(int)
    for (p,a,zone,g),r in rows.items():
        counts[p,a]+=int(r["pairs"])
        assert int(r["valid"])+int(r["zero"])==N[p]
        assert int(r["new_cost2"])-int(r["old_cost2"])==int(r["tie_delta2"])+int(r["strict_delta2"])
        assert abs(int(r["tie_delta2"]))<=int(r["old_tied"])<=int(r["pairs"])
        if a=="J_RANK":
            assert int(r["strict_delta2"])==int(r["tie_delta2"])==0
        for k in ("pairs","old_cost2","new_cost2","tie_delta2","strict_delta2"):
            if p in PARTS:
                assert int(r[k])==sum(int(rows[q,a,zone,g][k]) for q in PARTS[p])
            if k!="pairs" and int(r["pairs"]):
                near(r["rate_"+k],int(r[k])/(2*int(r["pairs"])))
    assert all(n==counts[p,"J_RANK"] for (p,a),n in counts.items())
    assert counts["Full822","J_RANK"]==196565001603
    for (p,a),r in index(t,"mechanism","arm",9*len(N)).items():
        cells=[rows[p,a,zone,g] for zone in ("near","far") for g in ("1","2","3")]
        for field in ("pairs","old_tied","old_cost2","new_cost2","tie_delta2","strict_delta2"):
            assert int(r[field])==sum(int(z[field]) for z in cells)
            if field.endswith("2"):
                near(r["rate_"+field],int(r[field])/(2*int(r["pairs"])))
        near(float(r["mean_new_cost2"])-float(r["mean_old_cost2"]),
             float(r["mean_tie_delta2"])+float(r["mean_strict_delta2"]))
        assert int(r["after"])-int(r["before"])==sum(int(r[k+"_in"])-int(r[k+"_out"]) for k in ("positive","normal"))
        assert int(r["low_lifted"])<=min(int(r["lifted"]),int(r["low_positive"]))
        if a=="J_RANK":
            assert int(r["crossed"])==0
    ret=index(t,"retrieval","policy",3*len(N),False)
    anchors=index(t,"anchors","policy",3*len(N))
    for (p,w),r in ret.items():
        assert int(r["n"])+int(r["inactive"])==N[p]
        assert int(r["trusted"])+int(r["abstained"])==int(r["queries"])
        assert 4*int(r["queries"])==int(r["references"])==int(r["rewired"])
        z=anchors[p,w]
        assert r["n"]==z["active"] and r["queries"]==z["queries"]
        assert 10*int(r["queries"])<=int(z["candidates"])<=192*int(r["queries"])
        if p in PARTS:
            for k in ("anchors","queries","candidates","active"):
                assert int(z[k])==sum(int(anchors[q,w][k]) for q in PARTS[p])
    triggers=index(t,"trigger","arm policy kind quintile",len(N)*3*4*27,False)
    for (p,a,w,k,g),r in triggers.items():
        if r["status"]=="SUPPRESSED":
            assert 0<int(r["n"])<5 and r["same"]=="NA"
            continue
        assert sum(int(r[f]) for f in ("same","other","normal"))==4*int(r["queries"])
        assert sum(int(r[f+"_hit"]) for f in ("same","other","normal"))==4*int(r["triggered"])
        assert 0<=int(r["real"])<=int(r["triggered"])<=int(r["trusted"])<=int(r["queries"])
        if k=="all":
            assert all(ret[p,w][f]==r[f] for f in ("queries","trusted","n"))
    overlap=index(t,"reference_overlap","arm policy sample",len(N)*3*4*2,False)
    for (p,a,w,s),r in overlap.items():
        z=triggers[p,a,w,s,"-1"]
        assert r["status"]==z["status"] and r["n"]==z["n"]
        assert int(r["subset"])==(N[p] if s=="all" else math.ceil(.05*N[p]))
        assert (r["queries"],r["triggered"])==(z["queries"],z["triggered"])
        if r["status"]=="SUPPRESSED":
            assert r["repeated"]==r["repeated_hits"]=="NA"
            continue
        assert int(z["multi"])<=int(r["repeated"])<=int(r["queries"])
        assert int(z["multi_hit"])<=int(r["repeated_hits"])<=int(r["repeated_trusted"])<=int(r["repeated"])
        assert int(r["hit_files"])<=int(r["repeated_files"])<=int(r["n"])
        if s=="all" and p in PARTS:
            for f in ("repeated","repeated_files","repeated_hits","repeated_trusted","hit_files"):
                assert int(r[f])==sum(int(overlap[q,a,w,s][f]) for q in PARTS[p])


def library(t):
    levels="free contact smooth raw coverage edges events budget".split()
    before=set("M2 J14 R_IN R_OUT R15 R_TAPER R_ALL R_FLOOR L8 L30 L60 R16 R17 R17_SHORT R17_LONG T17 RT17 A17 R18 R18_BAND".split())
    pools=dict(old20=[],add_six="O19 S19 O_ONLY S_ONLY19 O19_L4 O19_L8".split(),
               controls="J_RANK F19 B19 SX19 R17_SHIFT R18_SHIFT".split(),
               main=NEW[:2],broken=NEW[2:4],shift=NEW[4:])
    oracle=index(t,"oracle","arm policy",48*len(N))
    source=index(t,"oracle_source","arm policy group",48*sum(S.values()),False)
    for (p,a,b),r in oracle.items():
        allowed=before.union(pools[a])
        assert sum(int(r["wins_"+x]) for x in allowed)==N[p]
        assert all(int(v)==0 for k,v in r.items() if k.startswith("wins_") and k[5:] not in allowed)
        assert int(r["baseline_feasible"])==int(r["nested"])==N[p]
        assert int(r["size"])==len(allowed)
        assert N[p]<=int(r["eligible"])<=len(allowed)*N[p] and 0<=float(r["upper"])<=1
        if b=="free":
            assert int(r["eligible"])==len(allowed)*N[p]
        if p in PARTS:
            near(r["upper"],sum(N[q]*float(oracle[q,a,b]["upper"]) for q in PARTS[p])/N[p])
            for f in ["eligible"]+["wins_"+x for x in allowed]:
                assert int(r[f])==sum(int(oracle[q,a,b][f]) for q in PARTS[p])
        for f in ("upper","eligible"):
            assert float(oracle[p,"old20",b][f])<=float(r[f])+1e-12
            assert float(r[f])<=float(oracle[p,a,levels[max(0,levels.index(b)-1)]][f])+1e-12
        rows=[source[p,a,b,str(i)] for i in range(S[p])]
        near(r["increment"],float(r["upper"])-float(oracle[p,"old20",b]["upper"]))
        near(r["increment"],sum(float(z["total"]) for z in rows)/N[p])
        assert sum(int(z["n"]) for z in rows)==N[p]
        for z in rows:
            near(z["contribution"],float(z["total"])/N[p])
            if S[p]>1:
                near(z["without"],(N[p]*float(r["increment"])-float(z["total"]))/(N[p]-int(z["n"])))
    near(oracle["Full822","old20","coverage"]["upper"],.7043640666230354)
    near(oracle["Full822","add_six","coverage"]["upper"],.720204551848863)


def alarms(t):
    al=index(t,"alarm","mode policy arm",140*len(N))
    source=index(t,"f1_source","mode policy arm group",140*sum(S.values()))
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
        near(r["fallback"],int(r["w5"])/N[p])
        assert int(r["normal"])+int(r["tp_points"])==int(r["points"])
        assert int(r["hit_boxes"])+int(r["empty"])==int(r["boxes"])
        assert int(r["tp11"])+int(r["fn11"])==int(r["events"])
        assert int(r["tp11"])+int(r["fp11"])==int(r["boxes"])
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
    gain,edges,dense=[index(t,key,"mode policy arm reference",270*len(N)) for key in ("gain_loss","parent_edges","dense")]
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
    for (p,a),r in index(t,"mapping","arm",6*len(N)).items():
        assert r["points"]==al[p,"Bi","0.1",a]["total"]
        assert 0<=int(r["histogram_changed"])<=int(r["points"]) and float(r["histogram_l1"])>=0


def statistics(t):
    groups=defaultdict(list)
    for r in t["cluster"]:
        groups[r["comparison"]].append(r)
    paired={r["comparison"]:r for r in t["paired"]}
    assert len(groups)==len(paired)==len(t["paired"])==468*len(N) and groups.keys()==paired.keys()
    scores=index(t,"ranking","arm",46*len(N))
    al=index(t,"alarm","mode policy arm",140*len(N))
    for key,rows in groups.items():
        r=paired[key]
        p,a,b,f=r["panel"],r["arm"],r["reference"],r["metric"]
        assert len(rows)==S[p]
        assert all(all(z[k]==r[k] for k in ("panel","mode","policy","arm","reference","metric")) for z in rows)
        for field,v in summarize(rows).items():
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
    for (p,a,j),r in index(t,"influence","arm group",6*sum(S.values()),False).items():
        key=a if a in PRIMARY and p=="Full822" else f"{p}/NONE/native/{a}/J14/VUS-PR"
        z=groups[key][int(j)]
        assert z["n"]==r["n"] and j==z["group"]
        near(r["total"],z["total"])
        near(r["contribution"],float(r["total"])/N[p])
        if S[p]>1:
            near(r["without"],(float(paired[key]["estimate"])*N[p]-float(r["total"]))/(N[p]-int(r["n"])))


def verdict(row,filters,safety):
    if float(row["estimate"])<.003 or min(filters)<=0:
        return "STOP"
    if float(row["lo"])<=0 or float(row["holm2"])>=.05 or float(row["leave_low"])<=0 or min(safety)<0:
        return "EXPLORATORY"
    return "STABLE"


def decisions(t):
    p="Full822"
    result=[]
    def add(a,ref,policy,status,mode="NONE",panel=p,reason=""):
        n=str(N.get(panel,"NA"))
        result.append(dict(version="20.1",panel=panel,arm=a,reference=ref,mode=mode,policy=policy,
                           n=n,missing=n if status=="NOT_RUN" else "0",status=status,reason=reason))
    pairs={r["comparison"]:r for r in t["paired"]}
    stress={(r["arm"],r["policy"]):r for r in t["stress"] if r["panel"]==p}
    def delta(a,b="J14",panel=p,f="VUS-PR"):
        return float(pairs[f"{panel}/NONE/native/{a}/{b}/{f}"]["estimate"])
    def cells(name):
        return {(r["mode"],r["policy"],r["arm"]):r for r in t[name]
                if r["panel"]==p and r["reference"]=="M2" and r["policy"] in ("0.1","points")}
    al,losses,edges,dense=map(cells,("alarm","gain_loss","parent_edges","dense"))
    passed=defaultdict(int)
    for k,row in sorted(al.items()):
        mode,policy,a=k
        if a=="M2":
            continue
        base=al[mode,policy,"M2"]
        tests=dict(author=float(pairs[f"{p}/{mode}/{policy}/{a}/M2/author"]["lo"])>0,
            normal=int(row["normal"])<int(base["normal"]),empty=int(row["empty"])<=int(base["empty"]),
            one=float(row["one_macro"])>=float(base["one_macro"]),point=float(row["point_macro"])>=float(base["point_macro"]),
            events=not any(int(v) for f,v in losses[k].items() if f.startswith("lost_") or f=="less_long"),
            dense=not any(int(v) for f,v in dense[k].items() if f.endswith("_lost")),edges=int(edges[k]["lost_long"])==0)
        passed[a]+=int(all(tests.values()))
        add(a,"M2",policy,"PASS_CELL" if all(tests.values()) else "FAIL_CELL",mode,
            reason=";".join(k for k,v in tests.items() if not v))
    for a in PRIMARY:
        tests={panel:delta(a,panel=panel) for panel in ("NoYAHOO","New248","NoUCR")}
        for c in ("_BREAK","_SHIFT"):
            tests[c[1:]]=delta(a,a[0]+c)
        safety=[float(stress[a,g]["delta"]) for g in ("pure_short","mixed","pure_long")]
        safety.extend([delta(a,panel="U350"),delta(a,f="AP"),delta(a,f="Standard-F1")])
        status=verdict(pairs[a],list(tests.values()),safety)
        reasons=["floor"] if float(pairs[a]["estimate"])<.003 else []
        reasons.extend(k for k,x in tests.items() if x<=0)
        add(a,"J14","native",status,reason=";".join(reasons))
        add(a,"M2","alarm","UPGRADE" if passed[a]==4 else "KEEP_M2")
        add(a,"J14","joint","PASS" if status=="STABLE" and passed[a]==4 else "FAIL")
    for panel in (p,"U350"):
        for a in ["J14"]+NEW:
            row=pairs[f"{panel}/NONE/native/{a}/absolute/VUS-PR"]
            for threshold in (.69,.70):
                status="LOWER" if float(row["lo"])>=threshold else "POINT" if float(row["estimate"])>=threshold else "BELOW"
                add(a,"absolute",f"{threshold:.2f}",status,panel=panel)
    for a in ("P3","VLM","ViT4TS"):
        add(a,"absolute","unavailable","NOT_RUN",panel="All870",reason="out_of_scope" if a!="ViT4TS" else "missing_receipt")
    add("confirmation","J14","unseen","NOT_RUN",panel="Unseen",reason="exposed")
    return result


def check(t):
    for fn in (lineage,rank,diagnostics,library,alarms,statistics):
        fn(t)


def check_status(t,rows):
    assert len(rows)==90 and rows==decisions(t)


def manifest(root):
    sums={}
    for line in (root/"SHA256SUMS").read_text().splitlines():
        h,key=line.split("  ",1)
        p=PurePosixPath(key)
        assert not p.is_absolute() and ".." not in p.parts and "\\" not in key and key not in sums
        assert not (root/key).is_symlink() and sha(root/key)==h,key
        sums[key]=h
    assert not any(p.is_symlink() for p in root.rglob("*"))
    assert {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}==set(sums)|{"SHA256SUMS"}
    meta=json.loads((root/"manifest.json").read_bytes())
    assert sorted(set(sums)-{"manifest.json"})==meta["files"] and meta["exposed"] is True
    assert {"README.md","decision.md","protocol.md","deviations.md","status.csv","verify.log","tests.txt"}<=set(sums)
    a=json.loads((root/"audit.json").read_bytes())
    assert meta["audit"]==sums["audit.json"] and meta["plan"]==a["plan"] and meta["parent"]==a["parent"]
    assert sums["verify_public.py"]==sums["code/night20/verify_public.py"]
    assert sums["code/night20_plan/rank20.py"]=="cd26bca2cf60ca4aac246fea903bc0169bd4582c8c769a70106be92b51557987"
    assert all(sums["code/night20/"+f]==h for f,h in a["code"].items())


if __name__=="__main__":
    root=Path(sys.argv[1]) if len(sys.argv)>1 else HERE
    if (root/"manifest.json").exists():
        manifest(root)
    t=load(root)
    check(t)
    status=decisions(t)
    path=(root.parent if root.name=="public" else root)/"status.csv"
    if path.exists():
        with path.open(newline="") as f:
            check_status(t,list(csv.DictReader(f)))
    for r in t["paired"]:
        if r["comparison"] in PRIMARY:
            print(r["comparison"],*(r[k] for k in ("estimate","lo","hi","p","holm2")))
    for r in status:
        if r["policy"] in ("native","alarm","joint"):
            print(r["arm"],r["policy"],r["status"],r["reason"])
    print("NIGHT20 PASS: 40020 records, 294 replays, paired intervals, Holm2, alarms, retrieval, pair costs and oracle")

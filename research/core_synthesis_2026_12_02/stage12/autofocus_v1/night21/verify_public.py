"""Offline verifier. Reads a clean release root, prints only aggregates, writes nothing."""
from pathlib import Path
import csv,datetime,hashlib,io,json,math,re,sys
from collections import defaultdict,Counter
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE/"code/night21"),str(HERE/"code/night21_plan"),str(HERE),str(HERE.parent/"night21_plan")]
from stats21 import interval,decision,holm,alarm_gates,location_gates,rank_gates,F1,METRICS,PRIMARY,f1
import post21

TABLES=set("""native ranking paired cluster gap70 stress regression f1_source alarm f1_paired gain_loss parent_edges
    dense switch layers proposals window_transfer inside location_source paid guard d21 strata phase support top
    synthetic fixture_pairs oracle oracle_source witness_checks cost frames cache blind_checks status jobs""".split())
N=dict(Full822=822,U350=350,New472=472,New248=248,Stock10=10,WSD86=86,UCR152=152,YAHOO224=224,
       NoYAHOO=568,NoUCR=600,All870=870,Tuning48=48,Distinct805=805)
FULL="Full822"
S0="a96818d4c5b90fecf36e07e6414dcf50cac41df2cc3f7862e9018c6c77f894b3"

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def safe(name):
    assert name and "\\" not in name and ":" not in name and "\0" not in name
    assert all(k not in ("",".","..") for k in name.split("/"))

def inventory(root):
    p=root/"SHA256SUMS"
    assert p.is_file() and not p.is_symlink() and not root.is_symlink()
    pins={}
    for line in p.read_text().splitlines():
        h,sep,k=line.partition("  ")
        safe(k)
        assert sep and re.fullmatch("[a-f0-9]{64}",h) and k not in pins
        pins[k]=h
    files=list(root.rglob("*"))
    assert not any(f.is_symlink() for f in files)
    assert set(pins)=={f.relative_to(root).as_posix() for f in files if f.is_file() and f!=p}
    assert all(sha(root/k)==h for k,h in pins.items())
    return pins

def unique(pairs):
    v=dict(pairs)
    assert len(v)==len(pairs)
    return v

def check_bytes(blob,h):
    assert hashlib.sha256(blob).hexdigest()==h

def read_tables(root,audit):
    hashes=audit["tables"]
    assert set(hashes)=={k+".csv" for k in TABLES}
    tables={}
    for name in sorted(TABLES):
        raw=(root/(name+".csv")).read_bytes()
        pin=hashes[name+".csv"]
        check_bytes(raw,pin)
        data=csv.DictReader(io.StringIO(raw.decode()))
        names=data.fieldnames
        assert len(names)==len(set(names))
        if name!="jobs":
            assert names[:9]=="version panel arm reference mode policy n missing status".split()
        rows=tables[name]=list(data)
        assert rows
        for r in rows:
            assert None not in r and all(x and x.lower() not in ("nan","inf","-inf") for x in r.values())
            if name!="jobs":
                assert r["version"]=="21.1" and r["missing"]=="0" and int(r["n"])>=0
        # Independently exercise the audited digest for a modified cell in every table.
        i=raw.index(b"\n")+1
        try:
            check_bytes(raw[:i]+bytes([raw[i]^1])+raw[i+1:],pin)
        except AssertionError:
            pass
        else:
            raise AssertionError(name)
    return tables

def same(actual,expected):
    if expected is None:
        assert actual=="NA"
    else:
        assert abs(float(actual)-expected)<1e-9,(actual,expected)

def check(row,values):
    for k,v in values.items():
        same(row[k],v)

def key(r,fields):
    return tuple(r[k] for k in fields.split())

def index(rows,fields):
    return unique([(key(r,fields),r) for r in rows])

def groups(rows,fields):
    out=defaultdict(list)
    for r in rows:
        out[key(r,fields)].append(r)
    for rows in out.values():
        rows.sort(key=lambda r:int(r["group"]))
        assert [int(r["group"]) for r in rows]==list(range(len(rows)))
    return out

def source_count(rows,n):
    x=np.array([int(r["units"]) for r in rows])
    assert x.min()>0 and x.sum()==n
    return x

def rankings(t):
    fields="panel arm reference metric"
    parts=groups(t["cluster"],fields)
    paired=index(t["paired"],fields)
    rank=index(t["ranking"],"panel arm")
    table=index(t["native"],"panel arm")
    assert len(rank)==13*60 and set(rank)==set(table)
    assert len(paired)==13*(60+14+12)*3 and paired.keys()==parts.keys()
    totals={}
    result={}
    for k,rows in parts.items():
        panel,a,ref,f=k
        n=source_count(rows,N[panel])
        values=np.array([float(r["total"]) for r in rows])
        if ref=="absolute":
            assert (values>=0).all() and (values<=n+1e-9).all()
            totals[panel,a,f]=values
        row=paired[k]
        z=result[k]=interval(n,values)
        check(row,z)
        assert sum(int(row[g]) for g in ("wins","ties","losses"))==int(row["n"])==N[panel]
        for j,r in enumerate(rows):
            same(r["omit"],(values.sum()-values[j])/(n.sum()-n[j]) if len(rows)>1 else None)
    for (panel,a,ref,f),rows in parts.items():
        if ref!="absolute":
            delta=totals[panel,a,f]-totals[panel,ref,f]
            assert len(delta)==len(rows)
            for z,r in zip(delta,rows):
                same(r["total"],z)
    for (p,a),row in rank.items():
        for f in METRICS:
            z=result[p,a,"absolute",f]
            same(row[f],z["mean"])
        z=result[p,a,"absolute","VUS-PR"]
        check(row,dict(sources=z["sources"],lo=z["lo"],hi=z["hi"],**decision(z["mean"],z["lo"])))
        r=table[p,a]
        assert float(r["max_error"])<=1e-9 and int(r["n"])==int(row["n"])==N[p]
        assert sum(int(r[k]) for k in ("fresh","shared","legacy"))==N[p]
    main={a:result[FULL,a,"J14","VUS-PR"] for a in PRIMARY}
    holm(main)
    x=post21.rank_report(source_count(parts[FULL,"J14","absolute","VUS-PR"],822),
            {a:totals[FULL,a,"VUS-PR"] for a in (*PRIMARY,"J14")})
    for a in PRIMARY:
        check(paired[FULL,a,"J14","VUS-PR"],x["deltas"][a])
    for r in t["gap70"]:
        p,a=r["panel"],r["arm"]
        v=result[p,a,"absolute","VUS-PR"]["mean"]
        base=result[p,"J14","absolute","VUS-PR"]["mean"]
        target=float(r["target"])
        count=int(r["h"])
        check(r,dict(actual=v,total=N[p]*v,gap=N[p]*(target-v),
                     required_mean=N[p]*(target-base)/count if count else None))
        assert v<=float(r["ceiling"])+1e-9
    assert len(t["regression"])==106 and all(int(r["failures"])==0 and float(r["max_error"])<=1e-9 for r in t["regression"])
    stress={(r["arm"],r["policy"]):float(r["delta"]) for r in t["stress"] if r["panel"]==FULL}
    cuts=index(t["stress"],"panel arm policy")
    for (p,a,tag),row in cuts.items():
        assert int(row["n"])==sum(int(row[k]) for k in ("wins","ties","losses"))
        assert 5<=int(row["n"])<=N[p]
        if tag in ("all","available_3"):
            check(row,dict(n=N[p],mean=float(rank[p,a]["VUS-PR"]),
                           delta=float(rank[p,a]["VUS-PR"])-float(rank[p,"J14"]["VUS-PR"])))
    for a in (*PRIMARY,"J14"):
        assert all((p,a,"available_3") in cuts for p in N)
        for names in (("pure_short","pure_long","mixed"),("duplicate_0","duplicate_1")):
            rows=[cuts[FULL,a,k] for k in names]
            assert sum(int(r["n"]) for r in rows)==822
            same(rank[FULL,a]["VUS-PR"],math.fsum(float(r["mean"])*int(r["n"]) for r in rows)/822)
    for a in PRIMARY:
        check(rank[FULL,a],{"VUS-PR":sum(float(rank[p,a]["VUS-PR"])*N[p] for p in ("U350","New472"))/822})
        print(a,"Full822",rank[FULL,a]["VUS-PR"],"delta",main[a]["mean"],"CI",
              main[a]["lo"],main[a]["hi"],"Holm2",main[a]["holm2"])
    return {a:rank_gates(a,result,stress) for a in PRIMARY}

def edge(r):
    assert 0<=int(r["lost_long"])<=min(int(r["long"]),int(r["lost"]),int(r["shortened_long"]))
    assert int(r["lost"])<=int(r["shortened"])<=int(r["edges"])
    assert 0<=int(r["kept"])<=int(r["original"])

def numbers(r):
    out={}
    for name,x in r.items():
        if re.fullmatch("-?[0-9]+",x):
            out[name]=int(x)
    return out

def alarms(t):
    fields="panel arm mode policy"
    base=index(t["alarm"],fields)
    parts=groups(t["f1_source"],fields)
    assert len(base)==13*16*10 and parts.keys()==base.keys()
    macro={}
    for k,rows in parts.items():
        row=base[k]
        source_count(rows,N[k[0]])
        for f in ("boxes","events","points","truth_points","normal_total"):
            check(row,{f:sum(int(r["total" if f=="points" else f]) for r in rows)})
        for metric,names in F1.items():
            counts=np.array([[int(r[f]) for f in names] for r in rows])
            check(row,dict(zip(names,counts.sum(0))))
            z=macro[k,metric]=np.array([f1(*x) for x in counts])
            same(row[metric],z.mean())
            for v,r in zip(z,rows):
                same(r[metric],v)
        assert int(row["normal"])+int(row["tp_points"])==int(row["points"])
        assert int(row["tp11"])+int(row["fp11"])==int(row["boxes"])
        if k[-1] in ("points","boxes_points"):
            old=base[k[0],"M2",k[2],"0.1"]
            assert row["points"]==old["points"] and row["same_points"]==row["n"]
            if k[-1]=="boxes_points":
                assert row["boxes"]==old["boxes"] and row["same_boxes"]==row["n"]
    checks=index(t["f1_paired"],fields+" reference metric")
    changes={name:index(t[name],fields+" reference") for name in ("gain_loss","parent_edges","dense")}
    gates={}
    assert len(checks)==960 and all(len(x)==320 for x in changes.values())
    for k,r in changes["gain_loss"].items():
        p,a,mode,policy,ref=k
        before=p,ref,mode,policy
        after=k[:4]
        z,old=map(numbers,(base[after],base[before]))
        stats={}
        for metric in F1:
            diff=macro[after,metric]-macro[before,metric]
            stats[metric]=interval(np.ones(len(diff),int),diff)
            check(checks[(*k,metric)],stats[metric])
        e=changes["parent_edges"][k]
        edge(e)
        assert int(e["edges"])==old["edges"] and int(e["lost_long"])>=int(r["lost_contact_long"])
        assert int(r["normal_add"])-int(r["normal_drop"])==z["normal"]-old["normal"]
        for size in ("single","short2","long"):
            assert int(r["gain_contact_"+size])-int(r["lost_contact_"+size])==z[size]-old[size]
        if ref=="M2" and a in PRIMARY and policy in ("0.1","points"):
            gates[a,mode,policy]=alarm_gates(stats,numbers(r),numbers(e),numbers(changes["dense"][k]),z,old)
    assert len(gates)==8
    return gates

def locations(t):
    data=index(t["paid"],"panel mode arm")
    guard=index(t["guard"],"panel mode arm")
    assert len(data)==4*28 and data.keys()==guard.keys()
    for k,r in data.items():
        count=int(r["n"])
        assert int(r["paid"])==25*count==sum(int(r[f]) for f in ("normal","repeat_global","new"))
        assert int(r["within0"])==int(r["single"])<=int(r["within1"])<=int(r["within2"])
        for f in ("normal_more","repeat_more","lost_single","lost_short2","lost_long","lost_long_edges","alarm13_lost_full"):
            assert guard[k][f]==r[f]
        before=data[k[0],"Z0","O"]
        assert int(r["single"])-int(before["single"])==int(r["gain_single"])-int(r["lost_single"])
    parts=groups(t["location_source"],"mode policy arm")
    expected={"paid":"paid","inside":"inside","proposals":"proposals","transfer":"window_transfer"}
    net=[]
    for policy,table in expected.items():
        for r in t[table]:
            if r["panel"]!=FULL:
                continue
            k=r["mode"],policy,r["arm"]
            rows=parts[k]
            assert len(source_count(rows,822))==23
            for name in list(r)[9:]:
                if r[name]!="NA":
                    same(r[name],math.fsum(float(x[name]) for x in rows))
            if k==("Z0","paid","Z21"):
                net=[int(x["gain_single"])-int(x["lost_single"]) for x in rows]
            if policy=="inside":
                assert int(r["paid"])==sum(int(r[f]) for f in ("new","normal","repeat"))
    paid={a:numbers(z) for (p,m,a),z in data.items() if p==FULL and m=="Z0"}
    check(data[FULL,"Z0","O"],dict(visible_single=977,single=671,visible_miss=306,target_file=125))
    assert len(net)==23
    return location_gates(paid,net)

def bound(r):
    assert r["status"]=="ORACLE" and r["reference"]=="truth_bound"

def upper(t):
    by=groups(t["oracle_source"],"mode arm policy")
    checks=index(t["witness_checks"],"mode arm policy")
    assert len(t["oracle"])==62 and len(checks)==50
    for r in t["oracle"]:
        bound(r)
        k=key(r,"mode arm policy")
        parts=by[k]
        assert len(source_count(parts,822))==23
        assert all(x["status"]=="ORACLE" for x in parts)
        if r["mode"]=="rank":
            same(r["source"],math.fsum(float(x["total"]) for x in parts)/822)
            same(r["file"],math.fsum(float(x["file_sum"]) for x in parts)/822)
            assert float(r["source"])<=float(r["file"])+1e-9
            if k==("rank","old46","free"):
                same(r["source"],.6875162377659289)
        else:
            bound(checks[k])
            for f in "optimal infeasible unresolved joint upper gap witnesses forced visible feasible eligible targets points windows forced_complete".split():
                assert int(r[f])==sum(int(x[f]) for x in parts)==int(checks[k][f])
            assert int(checks[k]["verified"])==int(r["witnesses"])
            assert int(r["forced_complete"])+int(r["unresolved"])==822
            assert int(r["joint"])<=int(r["forced"])<=int(r["eligible"])<=int(r["visible"])<=int(r["targets"])
            assert int(r["upper"])-int(r["joint"])==int(r["gap"])>=0
            assert sum(int(r[f]) for f in ("optimal","infeasible","unresolved"))==822

def resources(t,a):
    c=a["counts"]
    assert c["formal"]==52200 and c["legacy"]==40020 and c["fresh"]+c["shared"]==12180 and c["repeat"]==630
    assert len(t["jobs"])==22
    f=[r for r in t["frames"] if r["arm"]=="global"]
    assert sum(int(r["real"]) for r in f)==1475678 and sum(int(r["batches"]) for r in f)==47505
    assert all(int(r["real"])+int(r["pad"])==int(r["slots"])==32*int(r["batches"]) for r in t["frames"])
    for row in t["cost"]:
        if row["policy"]=="extract":
            parts=[r for r in t["frames"] if r["arm"]==row["arm"]]
            for field in ("real","batches","slots","pad"):
                assert sum(int(r[field]) for r in parts)==int(row[field])
    assert sum(int(r["repeat"]) for r in t["cost"] if r["mode"]=="VP4")==630
    assert sum(int(r["fresh"]) for r in t["cost"] if r["mode"]=="VP4")==c["fresh"]
    assert sum(int(r["receipts"]) for r in t["cache"] if r["policy"]=="accounting")==52830
    assert all(int(r["failed"])==0 for r in t["blind_checks"] if r["check"]=="byte_replay")
    assert all(int(r["pairs"])>=int(r["impossible"])+int(r["double"]) for r in t["synthetic"])
    assert all(int(r["wins"])+int(r["ties"])+int(r["losses"])==600 for r in t["fixture_pairs"])
    assert len(t["phase"])==150 and all(r["n"]=="42" for r in t["phase"])
    assert all(float(r["score_mae"])==0 for r in t["phase"] if r["policy"] in ("base","dup","repeat"))

def gates(t,rank,alarm,loc):
    table=index(t["status"],"arm gate mode policy")
    def test(a,gate,ok,mode="NONE",policy="native"):
        row=table[a,gate,mode,policy]
        assert row["status"]==("PASS" if ok else "STOP")
    test("Z21","location",all(loc.values()),"Z0","paid")
    for a in PRIMARY:
        for name,r in rank[a].items():
            test(a,name,all(r.values()))
        good=[]
        for (arm,mode,p),z in alarm.items():
            if arm==a:
                good.append(all(z.values()))
                test(a,"alarm",good[-1],mode,p)
        assert len(good)==4
        test(a,"joint",all(good) and all(rank[a]["stable"].values()) and all(loc.values()))
        absolute=next(r for r in t["ranking"] if r["panel"]==FULL and r["arm"]==a)
        for f in ("over69","over70","lower69","lower70"):
            test(a,f,int(absolute[f]))
    assert {r["arm"] for r in t["status"] if r["status"]=="NOT_RUN"}=={"ViT4TS","unseen"}

def main(root):
    if not __debug__:
        raise RuntimeError("assertions required")
    if (root/"SHA256SUMS").exists():
        pins=inventory(root)
        manifest=json.loads((root/"manifest.json").read_bytes(),object_pairs_hook=unique)
        assert manifest["audit"]==pins["audit.json"] and set(manifest["files"])==set(pins)-{"manifest.json"}
        assert pins["verify_public.py"]==pins["code/night21/verify_public.py"]
    else:
        assert root.name.startswith("public") and (root.parent/"freeze.json").is_file()
    a=json.loads((root/"audit.json").read_bytes(),object_pairs_hook=unique)
    assert a["s0"]==S0 and a["revision"]=="ea0bc7242f97c7c2b021bb807f57793163ad0ec0"
    ext=a["supplement"]
    assert a["transport"]=="444bb194408e009a7cf2ece37cd002d03f80cc9d6f92b3f0f3c85b0c9b7fd9fe"
    check_bytes(json.dumps(ext,sort_keys=True,separators=(",",":")).encode(),a["transport"])
    assert ext["s0"]==S0 and a["utc"]["s0"]<ext["utc"]<a["utc"]["s1"]
    assert all(a["code"][name]==h for name,h in ext["code"].items())
    assert a["plan_zip"]=="dbf8f44a7d443aea3a60c450733e1bb020742e46e63397c0c027bd8ff5eff340"
    assert a["parent_zip"]=="3a52dccba42a932fa6ab81f8dcd133f93cc2e1ce00b74ba833aa3e564de6ab2c"
    assert re.fullmatch(r"https://github.com/kuo1234/time-series-research-discovery/pull/128#issuecomment-\d+",a["announcement"])
    z=a["utc"]
    assert z["s0"]<z["s1"]<datetime.datetime.fromisoformat(z["notice"]).timestamp()<=z["s2"]<z["start"]<z["end"]
    for f,h in a["code"].items():
        assert Path(f).name==f and sha((root/"code/night21" if (root/"code").exists() else root.parent)/f)==h
    t=read_tables(root,a)
    resources(t,a)
    upper(t)
    gates(t,rankings(t),alarms(t),locations(t))
    print("NIGHT21 PASS",len(TABLES),"audited table mutations rejected; 52,200 formal; 630 independent")

if __name__=="__main__":
    main(Path(sys.argv[1]) if len(sys.argv)>1 else HERE)

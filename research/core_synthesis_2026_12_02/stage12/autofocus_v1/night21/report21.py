"""Post-S2 statistical tables. Only source aggregates and pooled diagnostics leave the host."""
import sys,csv,math,resource,time
from pathlib import Path
from collections import Counter,defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from native21 import H,P,OLD,NEW,Batch,m,np,s,env,load,sha,write,prev,shadow20,S0,validate_keys
from stats21 import PRIMARY,METRICS,F1,decision,interval,holm,f1,rank_gates,alarm_gates,location_gates
from alarm21 import MODES,POLICIES,MAIN,ARMS
from report20 import PANEL,weighted
import post21,native21,alarm21,location21,diagnose21,upper21,history21,counterfactual21

D21="aecd6b70665b64293f6e8666925e045a18e1b5ae83e90350225dce0cb721840d"
FULL="Full822"

def head(panel,arm,n,ref="J14",mode="NONE",policy="native",status="OK"):
    return dict(version="21.1",panel=panel,arm=arm,reference=ref,mode=mode,policy=policy,
                n=int(n),missing=0,status=status)

def totals(rows):
    r=Counter()
    for x in rows:
        r.update(x)
    return dict(r)

def save(path,rows):
    assert rows
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("x",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fields,lineterminator="\n")
        writer.writeheader()
        for r in rows:
            row={}
            for key in fields:
                v=r.get(key)
                if isinstance(v,np.generic):
                    v=v.item()
                assert v is None or isinstance(v,(int,float,str))
                assert not isinstance(v,float) or math.isfinite(v)
                row[key]="NA" if v is None else v
            writer.writerow(row)

def panel_map(b):
    panels={PANEL.get(p,p):ix for p,ix in b.panels.items()}
    full=panels[FULL]
    for name in ("YAHOO","UCR"):
        panels["No"+name]=full[b.src[full]!=name]
    signal=[b.cfg["inputs"][b.keys[i]]["x"] for i in full]
    panels["Distinct805"]=full[np.sort(np.unique(signal,return_index=True)[1])]
    assert len(panels)==13 and len(panels["Distinct805"])==805
    return panels

def sources(b,ix):
    labels,group,n=np.unique(b.src[ix],return_inverse=True,return_counts=True)
    return n,[ix[group==i] for i in range(len(labels))]

def group_sum(values,rows):
    return np.asarray([math.fsum(values[i] for i in group) for group in rows])

def panel_groups(b,ix,bins):
    copies=Counter(b.cfg["inputs"][b.keys[i]]["x"] for i in ix)
    groups=defaultdict(list)
    for i in ix:
        k=b.keys[i]
        event=bins[i]["events"]
        groups["pure_long" if event.startswith("long") else "pure_short" if event=="short" else "mixed"].append(i)
        for field in ("length","positive","ratio"):
            groups[f"{field}_{bins[i][field]}"].append(i)
        groups["duplicate_"+str(int(copies[b.cfg["inputs"][k]["x"]]>1))].append(i)
        # The old D19 scale bins refer to different windows.
        scales=sum(w<=b.items[k]["n"] for w in s.GLOBAL)
        groups[f"available_{scales}"].append(i)
    return {name:np.array(ids) for name,ids in sorted(groups.items()) if len(ids)>=5}

def paired_row(h,metric,n,z,v):
    r=interval(n,z)
    return dict(h,metric=metric,**r,holm2=None,wins=int((v>0).sum()),ties=int((v==0).sum()),
                losses=int((v<0).sum()),worst5=float(np.sort(v)[:math.ceil(.05*len(v))].mean()))

def ranking(b,panels,rank,bins,tables):
    arms=OLD+NEW
    vals={(a,f):np.array([r["values"][a][f] for r in rank]) for a in arms for f in METRICS}
    stats,stress={},{}
    for panel,ix in panels.items():
        n,groups=sources(b,ix)
        strata=panel_groups(b,ix,bins)
        sums={k:group_sum(v,groups) for k,v in vals.items()}
        if panel==FULL:
            ref=post21.rank_report(n,{a:sums[a,"VUS-PR"] for a in arms})
        for a in arms:
            h=head(panel,a,len(ix),"absolute")
            kind=Counter(rank[i]["status"][a] for i in ix)
            tables["native"].append(dict(h,legacy=kind["legacy"],fresh=kind["fresh"],shared=kind["shared"],
                constant=sum(rank[i]["constant"][a] for i in ix),max_error=max(rank[i]["errors"][a] for i in ix)))
            refs=["absolute"]
            if a in NEW:
                refs+=["J14"]
            if a in PRIMARY:
                refs+=[a+"_"+k for k in ("ONE","MIS","POOL","60","8","12")]
            for name in refs:
                for f in METRICS:
                    u=vals[a,f][ix]
                    z=sums[a,f]
                    if name!="absolute":
                        u=u-vals[name,f][ix]
                        z=z-sums[name,f]
                    base=dict(h,reference=name)
                    for j,mass in enumerate(z):
                        omit=(z.sum()-mass)/(len(ix)-n[j]) if len(n)>1 else None
                        tables["cluster"].append(dict(base,metric=f,group=j,units=n[j],total=mass,omit=omit))
                    row=paired_row(base,f,n,z,u)
                    assert abs(row["mean"]-u.mean())<1e-12
                    stats[panel,a,name,f]=row
                    tables["paired"].append(row)
            absrow=stats[panel,a,"absolute","VUS-PR"]
            tables["ranking"].append(dict(h,sources=len(n),**{f:stats[panel,a,"absolute",f]["mean"] for f in METRICS},
                lo=absrow["lo"],hi=absrow["hi"],**decision(absrow["mean"],absrow["lo"])))
            if a not in NEW+["J14"]:
                continue
            mean=vals[a,"VUS-PR"]
            base=vals["J14","VUS-PR"]
            delta=mean-base
            changed=np.array([a!="J14" and b.vis[b.keys[i]]["fields"][a]!=b.host["files"][b.keys[i]]["pins"]["J14"]
                              for i in ix],bool)
            for target in (.69,.70):
                bound=post21.opportunity(base[ix],mean[ix],changed,target)
                tables["gap70"].append(dict(h,reference="J14",target=target,
                    total=math.fsum(mean[ix]),gap=target*len(ix)-math.fsum(mean[ix]),**bound))
            for name,take in dict(strata,all=ix).items():
                if not len(take):
                    continue
                r=dict(h,reference="J14",policy=name,n=len(take),sources=len(set(b.src[take])),
                       mean=mean[take].mean(),delta=delta[take].mean(),
                       wins=(delta[take]>0).sum(),ties=(delta[take]==0).sum(),losses=(delta[take]<0).sum(),
                       worst5=np.sort(delta[take])[:math.ceil(len(take)*.05)].mean())
                tables["stress"].append(r)
                if panel==FULL:
                    stress[a,name]=r["delta"]
    main={a:stats[FULL,a,"J14","VUS-PR"] for a in PRIMARY}
    holm(main)
    for a in PRIMARY:
        assert all(main[a][k]==v for k,v in ref["deltas"][a].items())
    for a in ("J14",*NEW):
        checks=[r["replay"][a] for r in rank if r["replay"]]
        assert len(checks)==42
        for f in METRICS+("opt",):
            tables["regression"].append(dict(head("All870",a,42,a,policy="uncached"),metric=f,
                max_error=max(c[f] for c in checks),failures=sum(c[f]>1e-9 for c in checks)))
    for a in OLD:
        tables["regression"].append(dict(head("All870",a,870,a,policy="historical"),metric="native",
                max_error=max(r["errors"][a] for r in rank),failures=sum(r["errors"][a]>1e-9 for r in rank)))
    return {a:rank_gates(a,stats,stress) for a in PRIMARY}

def alarms(b,panels,rows,tables):
    gates={}
    for panel,ix in panels.items():
        n,groups=sources(b,ix)
        for mode in MODES:
            for policy in POLICIES:
                macro,base={},{}
                for arm in ARMS:
                    key=f"{mode}/{policy}/{arm}"
                    by=[totals(rows[i]["alarm"][key] for i in g) for g in groups]
                    base[arm]=totals(by)
                    h=head(panel,arm,len(ix),"absolute",mode,policy)
                    macro[arm]={metric:np.array([f1(*(r[k] for k in fields)) for r in by]) for metric,fields in F1.items()}
                    for j,r in enumerate(by):
                        tables["f1_source"].append(dict(h,group=j,units=n[j],total=r["points"],
                            **{f:r[f] for f in ("edges","empty","missed","tp11","fp11","fn11","tp_points","normal",
                                "fn_points","boxes","events","truth_points","normal_total")},
                            **{f:v[j] for f,v in macro[arm].items()}))
                    tables["alarm"].append(dict(h,sources=len(n),**base[arm],
                        **{f:v.mean() for f,v in macro[arm].items()}))
                if panel!=FULL:
                    continue
                for arm in ARMS:
                    for ref in ("M2","J14"):
                        key=f"{mode}/{policy}/{arm}/{ref}"
                        h=head(panel,arm,len(ix),ref,mode,policy)
                        means={}
                        for f in F1:
                            v=macro[arm][f]-macro[ref][f]
                            means[f]=interval(np.ones(len(v),int),v)
                            tables["f1_paired"].append(dict(h,metric=f,**means[f]))
                        delta={}
                        for t in ("gain_loss","parent_edges","dense"):
                            delta[t]=totals(rows[i]["delta"][key][t] for i in ix)
                            tables[t].append(dict(h,**delta[t]))
                        if ref=="M2" and arm in PRIMARY and policy in MAIN:
                            gates[arm,mode,policy]=alarm_gates(means,delta["gain_loss"],delta["parent_edges"],
                                delta["dense"],base[arm],base["M2"])
                            for part in ("fixed","peak","mask","both"):
                                label=f"{mode}/{policy}/{arm}/{part}"
                                tables["switch"].append(dict(h,part=part,**totals(rows[i]["cross"][label] for i in ix)))
    assert len(gates)==8
    return gates

def locations(b,panels,rows,tables):
    full=panels[FULL]
    positive=np.array([r["baseline"]["targets"]>0 for r in rows])
    n,groups=sources(b,full)
    assert positive[full].sum()==125
    for panel,ix in (("All870",panels["All870"]),(FULL,full),("Target125",full[positive[full]]),
                     ("Zero697",full[~positive[full]])):
        for field,table in (("paid","paid"),("inside","inside"),("proposals","proposals"),("transfer","window_transfer")):
            for label in rows[0][field]:
                if field=="paid":
                    mode,a=label.split("/")
                else:
                    mode,a={"inside":"H21","proposals":"Z0","transfer":"Z1"}[field],label
                h=head(panel,a,len(ix),"stay" if mode=="H21" else "O",mode,field)
                vals=totals(rows[i][field][label] for i in ix)
                tables[table].append(dict(h,**vals))
                if field=="paid":
                    test={k:v for k,v in vals.items() if "lost" in k or k in ("normal_more","repeat_more","long_edges")}
                    tables["guard"].append(dict(h,**test))
                if panel==FULL:
                    for j,group in enumerate(groups):
                        z=totals(rows[i][field][label] for i in group)
                        value=z.get("single",z.get("paid_exact",z.get("paid")))
                        tables["location_source"].append(dict(h,group=j,units=n[j],total=value,**z))
    paid={r["arm"]:r for r in tables["paid"] if r["panel"]==FULL and r["mode"]=="Z0"}
    assert (paid["O"]["visible_single"],paid["O"]["single"])==(977,671)
    net=[r["gain_single"]-r["lost_single"] for r in tables["location_source"]
         if r["mode"]=="Z0" and r["arm"]=="Z21" and r["policy"]=="paid"]
    assert len(net)==23
    return location_gates(paid,net)

def status(rank,alarm,loc,tables):
    def put(a,tag,tests,mode="NONE",policy="native",ref="J14"):
        failed=[name for name,v in tests.items() if not v]
        tables["status"].append(dict(head(FULL,a,822,ref,mode,policy,"STOP" if failed else "PASS"),
                                     gate=tag,reason=";".join(failed) or "all"))
        return not failed
    ok=put("Z21","location",loc,"Z0","paid","O")
    for a in PRIMARY:
        for name,t in rank[a].items():
            put(a,name,t)
        good=[put(a,"alarm",alarm[a,m,p],m,p,"M2") for m in MODES for p in MAIN]
        put(a,"joint",dict(stable=all(rank[a]["stable"].values()),alarms=all(good),location=ok))
        absolute=next(r for r in tables["ranking"] if r["panel"]==FULL and r["arm"]==a)
        for f in ("over69","over70","lower69","lower70"):
            put(a,f,{f:absolute[f]},ref="absolute")
    for a,why in (("ViT4TS","same-protocol receipt unavailable"),("unseen","no untouched cohort")):
        tables["status"].append(dict(head("External",a,0,status="NOT_RUN"),gate="confirmation",reason=why))

def receipt_set(b,book,folder,modules,tables):
    validate_keys(b.keys,book["files"])
    assert book["code"]==sha(modules.__file__)
    if folder=="history":
        assert book["pin"]==b.a20["s2"] and book["s0"]==S0
    else:
        assert book["pin"]==b.pin and b.op21["utc"]<=book["start"]<=book["utc"]
    out=[]
    cpu=peak=size=0
    for k in b.keys:
        p=H/folder/(k+".json")
        r=load(p,book["files"][k])
        assert r["key"]==k and r["pin"]==book["pin"]
        if folder!="history":
            assert r["truth"]==b.items[k]["truth"]
        if folder!="rank":
            assert r["code"]==book["code"]
        if folder=="rank":
            assert r["work"]==book["work"]
            for a,h in r["receipts"].items():
                assert sha(H/"scores"/(k+"-"+a+".json"))==h
        size+=p.stat().st_size
        cpu+=r["cpu"]
        peak=max(peak,r["rss"])
        out.append(r["data"])
    tables["cost"].append(dict(head("All870",folder,len(b.keys),"CPU","host","ledger"),
        seconds=book["utc"]-book["start"],cpu=cpu,rss_kib=peak,bytes=size))
    return out

def accounting(rank):
    # Keep the complete schema when a receipt type never occurs.
    counts=Counter(legacy=0,fresh=0,shared=0)
    for row in rank:
        counts.update(row["status"].values())
    assert set(counts)=={"legacy","fresh","shared"}
    return counts

def run(pin,name):
    import re,summary21,cost21,witness21
    env()
    assert re.fullmatch("public[0-9]+",name)
    dest=H/name
    dest.mkdir()
    start=time.time()
    tables=defaultdict(list)
    ledger=load(H/"ledger.json",pin)
    b=Batch(ledger["pin"])
    panels=panel_map(b)
    full=panels[FULL]
    idx=load(prev.OLD/"d19.json",b.audit["d19"])["files"]
    copies=Counter(b.cfg["inputs"][b.keys[i]]["x"] for i in full)
    bins=[dict(idx[k]["bins"],duplicates=int(copies[b.cfg["inputs"][k]["x"]]>1)) for k in b.keys]
    rank=receipt_set(b,ledger,"rank",native21,tables)
    counts=accounting(rank)
    assert counts["legacy"]==40020 and counts["fresh"]+counts["shared"]==12180
    assert sum(len(r["replay"]) for r in rank)==630
    work=load(H/"work.json",ledger["work"])
    assert len(work["jobs"])==counts["fresh"]+630
    post={k:sha(H/k/"done.json") for k in ("alarm","location","upper","witness","diagnose","synthetic")}
    post.update(history=D21)
    books={k:load(H/k/"done.json",h) for k,h in post.items()}
    def read(folder,mod):
        return receipt_set(b,books[folder],folder,mod,tables)
    old=read("history",history21)
    summary21.history(b,full,old,rank,bins,tables)
    r=ranking(b,panels,rank,bins,tables)
    print("native",dict(counts),flush=True)
    loc=locations(b,panels,read("location",location21),tables)
    al=read("alarm",alarm21)
    alarm=alarms(b,panels,al,tables)
    summary21.layers(full,al,tables)
    upper=read("upper",upper21)
    checks=read("witness",witness21)
    assert books["upper"]["utc"]<=books["witness"]["start"]
    for k,row,checked in zip(b.keys,upper,checks):
        assert checked["upper"]==post["upper"] and checked["receipt"]==books["upper"]["files"][k]
        assert checked["checked"]=={name:len(q["witness"]) for name,q in row.items()}
    summary21.oracle(b,full,old,rank,al,upper,checks,tables)
    del al,old
    print("alarms and joint bounds",flush=True)
    summary21.diagnostics(full,read("diagnose",diagnose21),tables)
    assert books["synthetic"]["pin"]==b.pin and books["synthetic"]["code"]==sha(counterfactual21.__file__)
    summary21.synthetic(books["synthetic"],tables)
    status(r,alarm,loc,tables)
    cost21.compute(b,books,rank,tables)
    for table,rows in tables.items():
        save(dest/(table+".csv"),rows)
    jobs=(P/"night21_plan/jobs.csv").read_bytes()
    with (dest/"jobs.csv").open("xb") as f:
        f.write(jobs)
    cfg=load(H/"freeze.json",S0)
    notice=load(H/"announcement.json",b.op21["comment"])
    seal=load(H/"S1.json",b.op21["s1"])
    code={p.name:sha(p) for p in H.iterdir() if p.suffix in (".py",".sh") and p.name!="detach.py"}
    audit=dict(plan=cfg["plan"],plan_zip=cfg["plan_zip"],parent=cfg["parent"],parent_zip=cfg["prior_zip"],
        revision=cfg["revision"],s0=S0,s1=b.op21["s1"],s2=b.pin,keys=cfg["keys"],utc=dict(s0=cfg["utc"],
        s1=seal["utc"],notice=notice["created_at"],s2=b.op21["utc"],start=start,end=time.time()),
        announcement=notice["url"],transport=seal["transport"],supplement=load(H/"transport.json",seal["transport"]),
        roster=cfg["roster"],evaluator=cfg["evaluator"],devices=cfg["devices"],
        cpu=cfg["cpu"],budget=cfg["budget"],method=cfg["method"],books=post,ledger=pin,work=ledger["work"],
        environments=b.a20["environments"],code=code,counts=dict(counts,keys=870,formal=52200,repeat=630),
        tables={f.name:sha(f) for f in dest.glob("*.csv")},sealed=b.op21["counts"],
        report_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print("TABLES",len(audit["tables"]),write(dest/"audit.json",audit))

if __name__=="__main__":
    run(*sys.argv[1:])

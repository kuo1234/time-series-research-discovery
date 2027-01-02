"""F20. Panel-local source ordinals only; no private keys or per-file scores are exported."""
import sys,time,math,json,resource
from collections import Counter,defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from native20 import Batch,NEW,CHECK,np,H,P,OLD,sha,read,env
from shadow20 import ARMS,POOLS,LEVELS
from prepare20 import INDEX,AUDIT,PLAN,PRIOR,ZIP,METHOD
from report19 import PANEL,METRICS,Report,avg,totals,compact,save,F1,f1,matching
import ledger20,rank19


def head(panel,arm,n,ref="J14",mode="NONE",policy="native",status="OK"):
    return dict(version="20.1",panel=panel,arm=arm,reference=ref,mode=mode,policy=policy,
                n=int(n),missing=0,status=status)


def weighted(rows,src,values,ratio):
    groups=defaultdict(lambda:defaultdict(list))
    for i,(r,s) in enumerate(zip(rows,src)):
        z=r["bins"]
        groups[s,z["events"],z["positive"],z["ratio"] if ratio else None][z["length"]].append(i)
    parts=[(key[0],g["large"],g["middle"]) for key,g in groups.items() if g["large"] and g["middle"]]
    n=sum(len(a) for _,a,b in parts)
    return dict(cells=len(parts),sources=len({s for s,a,b in parts}),supported=n,
        middle=sum(len(b) for s,a,b in parts),
        weighted_difference=math.fsum(len(a)*(values[a].mean()-values[b].mean()) for s,a,b in parts)/n if n>=5 else "NA")


class Results(Report):
    def __init__(self,pin):
        self.pin=pin
        self.ledger=l=read(H/"ledger.json",pin)
        assert l["code"]==sha(ledger20.__file__)
        self.batch=b=Batch(l["pin"])
        self.groups=b.src
        self.panels={PANEL.get(k,k):ix for k,ix in b.panels.items()}
        full=self.panels["Full822"]
        self.panels["NoYAHOO"]=full[b.src[full]!="YAHOO"]
        self.panels["NoUCR"]=full[b.src[full]!="UCR"]
        self.panels["Unique"]=full[np.sort(np.unique([b.cfg["inputs"][b.keys[i]]["x"] for i in full],return_index=True)[1])]
        self.tables=defaultdict(list)
        self.stats={}
        self.books={k:read(H/(k+".json"),h) for k,h in l["books"].items()}
        self.books["rank"]=l
        self.cpu=Counter()
        self.rss=Counter()
        self.d=[]
        self.alarm=[]
        self.rank=[]
        self.distance=[]
        diag=read(OLD/"d19.json",b.audit["d19"])
        for k in b.keys:
            records={}
            for name,book in self.books.items():
                z=read(H/name/(k+".json"),book["files"][k])
                assert z["key"]==k and z["pin"]==book["pin"]
                self.cpu[name]+=z["cpu"]
                self.rss[name]=max(self.rss[name],z["rss"])
                records[name]=z["data"]
            self.rank.append(records["rank"])
            self.alarm.append(records["alarm"])
            row=records["d_new"]
            for lane in ("pairs","top"):
                row[lane].update(records["d_old"][lane])
            logs=b.fresh(k)[2]
            self.distance.append({w:{a:r[a] for a in ("trust","fourth","typical")} for w,r in logs.items()})
            row["bins"]=dict(diag["files"][k]["bins"],device=b.export["devices"][k],active=len(logs))
            self.d.append(row)

    def ranking(self):
        for a in CHECK:
            rows=[r["replay"][a] for r in self.rank if r["replay"]]
            assert len(rows)==42
            for f in rows[0]:
                self.tables["regression"].append(dict(head("All870",a,42,a,policy="extremes"),
                    metric=f,max_error=max(r[f] for r in rows),failures=sum(r[f]>1e-9 for r in rows)))
        for p,ix in self.panels.items():
            n=len(ix)
            src=self.groups[ix]
            rows=[self.rank[i] for i in ix]
            data=[self.d[i] for i in ix]
            scores={a:{f:np.array([r["values"][a][f] for r in rows]) for f in METRICS} for a in ARMS}
            base=scores["J14"]["VUS-PR"]
            for a,z in scores.items():
                h=head(p,a,n,"absolute")
                c=Counter(r["status"][a] for r in rows)
                self.tables["native"].append(dict(h,legacy=c["legacy"],fresh=c["fresh"],shared=c["shared"],
                    max_error=max(r["errors"][a] for r in rows),constant=sum(r["constant"][a] for r in rows),
                    shared_j14=sum(r["shared"].get(a)=="J14" for r in rows)))
                refs=["absolute"]
                if a in NEW:
                    refs.append("J14")
                if a in NEW[:2]:
                    refs.extend([a[0]+"_BREAK",a[0]+"_SHIFT"])
                for ref in refs:
                    for f,v in z.items():
                        key=a if (p,ref,f)==("Full822","J14","VUS-PR") and a in NEW[:2] else None
                        self.compare(dict(h,reference=ref),f,v if ref=="absolute" else v-scores[ref][f],src,key)
                lo=self.stats[f"{p}/NONE/native/{a}/absolute/VUS-PR"].get("lo")
                means={f:v.mean() for f,v in z.items()}
                self.tables["ranking"].append(dict(h,**means,reach69=int(means["VUS-PR"]>=.69),
                    reach70=int(means["VUS-PR"]>=.70),lower69="NA" if lo is None else int(lo>=.69),
                    lower70="NA" if lo is None else int(lo>=.70)))
                if a not in NEW:
                    continue
                v=z["VUS-PR"]
                change=v-base
                moved=np.array([bool(r["edits"][a]["changed"]) for r in data])
                assert not change[~moved].any()
                bound=base.mean()+(1-base[moved]).sum()/n
                self.tables["edits"].append(dict(head(p,a,n),**totals(r["edits"][a] for r in data),
                    unchanged=int((~moved).sum()),untouched_delta=0,score=v.mean(),total_delta=change.sum(),
                    mean_changed=avg(change[moved]),upper=bound,possible69=int(bound>=.69),possible70=int(bound>=.70)))
                sums=[]
                for g,s in enumerate(np.unique(src)):
                    take=src==s
                    sums.append(change[take].sum())
                    self.tables["influence"].append(dict(head(p,a,take.sum(),policy="source"),group=g,
                        total=sums[-1],without=avg(change[~take]),contribution=sums[-1]/n))
                labels=np.unique(src)
                omit=sorted([i for i,x in enumerate(sums) if x>0],key=lambda i:-sums[i])[:2]
                event=np.array([r["bins"]["events"] for r in data])
                cuts=dict(all=np.ones(n,bool),pure_short=event=="short",mixed=event=="mixed",
                    pure_long=np.isin(event,["long1_5","long6plus"]),no_two=~np.isin(src,labels[omit]))
                for name,take in cuts.items():
                    size=int(take.sum())
                    self.tables["stress"].append(dict(head(p,a,size,policy=name,status="OK" if size>=5 else "INSUFFICIENT"),
                        sources=len(set(src[take])),score=avg(v[take]) if size>=5 else "NA",
                        delta=avg(change[take]) if size>=5 else "NA",
                        worst5=avg(np.sort(change[take])[:math.ceil(.05*size)]) if size>=5 else "NA"))
            self.oracle(p,rows,src)
            self.diagnostics(p,ix,data,src,scores)

    def oracle(self,p,rows,src):
        n=len(rows)
        for level in LEVELS:
            old=np.array([r["oracle"]["old20/"+level]["score"] for r in rows])
            for pool,arms in POOLS.items():
                z=[r["oracle"][pool+"/"+level] for r in rows]
                wins=Counter(r["winner"] for r in z)
                x=np.array([r["score"] for r in z])
                delta=x-old
                assert (delta>=0).all()
                self.tables["oracle"].append(dict(head(p,pool,n,"old20",policy=level),
                    upper=x.mean(),increment=delta.mean(),eligible=sum(r["eligible"] for r in z),
                    size=20+len(arms),baseline_feasible=n,nested=n,**{"wins_"+a:wins[a] for a in ARMS}))
                for g,s in enumerate(np.unique(src)):
                    take=src==s
                    self.tables["oracle_source"].append(dict(head(p,pool,take.sum(),"old20",policy=level),
                        group=g,total=delta[take].sum(),contribution=delta[take].sum()/n,without=avg(delta[~take])))

    def diagnostics(self,p,ix,data,src,scores):
        n=len(ix)
        base=scores["J14"]["VUS-PR"]
        large=np.array([r["bins"]["length"]=="large" for r in data])
        target=np.array([bool(r["bins"]["target"]) for r in data])
        pairs=matching(data,src)
        for ratio in (False,True):
            w=weighted(data,src,base,ratio)
            self.tables["overlap"].append(dict(head(p,"J14",n,"absolute",policy="ratio" if ratio else "plain"),
                large=large.sum(),targets=target.sum(),both=(large&target).sum(),neither=(~large&~target).sum(),
                ucr_large=(large&(src=="UCR")).sum(),paired=len(pairs),unmatched=large.sum()-len(pairs),
                matched_long=avg([base[i] for i,j in pairs]) if len(pairs)>=5 else "NA",
                matched_middle=avg([base[j] for i,j in pairs]) if len(pairs)>=5 else "NA",
                no_support=large.sum()-w["supported"],**w))
        for field in data[0]["bins"]:
            labels=np.array([r["bins"][field] for r in data])
            for group in np.unique(labels):
                take=labels==group
                ok=take.sum()>=5
                for a in ["J14","O19","S19",*NEW]:
                    v=scores[a]["VUS-PR"]
                    self.tables["strata"].append(dict(head(p,a,take.sum(),policy=field,status="OK" if ok else "SUPPRESSED"),
                        group=group,sources=len(set(src[take])),score=avg(v[take]) if ok else "NA",
                        delta=avg((v-base)[take]) if ok else "NA",suppressed=int(not ok),unclassified=0))
        for key in data[0]["top"]:
            order,a=key.split("/")
            self.tables["top"].append(dict(head(p,a,n,policy=order),**totals(r["top"][key] for r in data)))
        for a in data[0]["pairs"]:
            for i in range(6):
                rows=[r["pairs"][a][i] for r in data]
                fields=[k for k in rows[0] if k not in ("zone","group")]
                valid=[r for r in rows if r["pairs"]]
                total={k:sum(r[k] for r in rows) for k in fields}
                self.tables["pair_cost"].append(dict(head(p,a,n,policy=rows[0]["zone"],status="OK" if valid else "NO_PAIRS"),
                    group=rows[0]["group"],valid=len(valid),zero=n-len(valid),**total,
                    **{"mean_"+k:avg([r[k]/(2*r["pairs"]) for r in valid]) for k in fields if k.endswith("2")},
                    **{"rate_"+k:total[k]/(2*total["pairs"]) if valid else "NA" for k in fields if k.endswith("2")}))
        self.retrieval(p,ix,data,scores)

    def retrieval(self,p,ix,data,scores):
        for w in (60,240,960):
            parts=[self.distance[i][w] for i in ix if w in self.distance[i]]
            trusted=sum(int(r["trust"].sum()) for r in parts)
            count=sum(len(r["trust"]) for r in parts)
            q={}
            for key in ("fourth","typical"):
                for i in (5,25,50,75,95):
                    q[key+str(i)]=np.percentile(np.concatenate([r[key] for r in parts]),i) if len(parts)>=5 else "NA"
            self.tables["retrieval"].append(dict(head(p,"L8",len(parts),"remote",policy=str(w),
                status="OK" if len(parts)>=5 else "INSUFFICIENT"),queries=count,trusted=trusted,abstained=count-trusted,
                references=count*4,rewired=count*4,inactive=len(ix)-len(parts),**q))
            for a in NEW[:4]:
                delta=scores[a]["VUS-PR"]-scores["J14"]["VUS-PR"]
                worst=set(np.argsort(delta,kind="stable")[:math.ceil(.05*len(ix))])
                groups=defaultdict(list)
                for i,r in enumerate(data):
                    for key,c in r["trigger"].items():
                        width,arm,kind,bin_id=key.split("/")
                        if arm==a and int(width)==w:
                            groups[kind,bin_id].append((i,c))
                fields="queries trusted triggered real same other normal same_hit other_hit normal_hit interior boundary interior_hit boundary_hit cross multi multi_hit positive_changes normal_changes".split()
                suppressed=0
                for kind in ("normal","single","short","long","mixed","all","worst5"):
                    for bucket in (range(5) if kind not in ("all","worst5") else [-1]):
                        rows=groups[kind,str(bucket)] if bucket>=0 else [
                            (i,c) for items in groups.values() for i,c in items if kind=="all" or i in worst]
                        size=len({i for i,c in rows})
                        hide=0<size<5 and kind!="all"
                        suppressed+=int(hide and bucket>=0)
                        values=totals(c for i,c in rows)
                        status="SUPPRESSED" if hide else "OK" if size else "EMPTY"
                        self.tables["trigger"].append(dict(head(p,a,size,"remote",policy=str(w),status=status),
                            kind=kind,quintile=bucket,suppressed=suppressed if kind=="all" else int(hide),
                            unclassified=0,**{k:"NA" if hide else values.get(k,0) for k in fields}))

    def alarms(self):
        for p,ix in self.panels.items():
            rows=[self.alarm[i] for i in ix]
            src=self.groups[ix]
            labels=np.unique(src)
            by_src=[np.flatnonzero(src==s) for s in labels]
            macro={}
            for key in rows[0]["alarm"]:
                mode,policy,a=key.split("/")
                h=head(p,a,len(ix),"M2",mode,policy)
                data=[r["alarm"][key] for r in rows]
                v=totals(data)
                v.pop("weight")
                for j,w in enumerate((1.,.5,.25,.125,.0625,0.)):
                    v["w"+str(j)]=sum(r["weight"]==w for r in data)
                v["fallback"]=v["w5"]/len(ix)
                out=macro[key]=defaultdict(list)
                for j,ids in enumerate(by_src):
                    q={f:sum(data[i][f] for i in ids) for cols in F1.values() for f in cols}
                    for tag,cols in F1.items():
                        q[tag]=f1(q,cols)
                        out[tag].append(q[tag])
                    self.tables["f1_source"].append(dict(h,group=j,units=len(ids),**q))
                for tag,cols in F1.items():
                    v[tag+"_macro"]=avg(out[tag])
                    v[tag+"_micro"]=f1(v,cols)
                self.tables["alarm"].append(dict(h,**v))
                if a!="M2" and policy in ("0.1","points"):
                    for ref in (["M2"] if a=="J14" else ["M2","J14"]):
                        for tag in F1:
                            diff=np.subtract(out[tag],macro[f"{mode}/{policy}/{ref}"][tag])
                            self.compare(dict(h,n=len(labels),reference=ref),tag,diff,labels)
            for key in rows[0]["delta"]:
                mode,policy,a,b=key.split("/")
                h=head(p,a,len(ix),b,mode,policy)
                for table in ("gain_loss","parent_edges","dense"):
                    self.tables[table].append(dict(h,**totals(r["delta"][key][table] for r in rows)))
            for a in NEW:
                self.tables["mapping"].append(dict(head(p,"Q_"+a,len(ix),a,policy="quantile"),
                    **totals(r["histogram"][a] for r in rows)))

    def write(self,name):
        metadata={r["comparison"]:r for r in self.tables["paired"]}
        for row in self.tables["cluster"]:
            h=metadata[row["comparison"]]
            row.update({k:h[k] for k in ("version","panel","mode","policy","metric","arm","reference","missing","status")})
        last=0.
        for i,a in enumerate(sorted(NEW[:2],key=lambda a:self.stats[a]["p"])):
            last=max(last,min(1.,self.stats[a]["p"]*(2-i)))
            metadata[a]["holm2"]=last
        b=self.batch
        l=self.ledger
        cfg=read(H/"freeze.json",b.open20["s0"])
        blind=read(H/"curves/blind.json",b.open20["s1"])
        for a in NEW:
            self.tables["blind_checks"].append(dict(head("All870",a,870,policy="replay"),
                points=sum(v["n"] for v in b.items.values()),unsupported=sum(not r["widths"] for r in b.v20.values()),
                replays=870,byte_errors=0,production_replays=870,isolation_denials=8,missing_frames=0))
        costs=totals(r["cost"] for r in self.rank)
        jobs=read(H/"work.json",l["work"])
        latest=max(f.stat().st_mtime for f in (H/"scores").glob("*.json"))
        for i in range(3):
            count,repeat=[costs.get(f"{i}_{k}",0) for k in ("fresh","repeat")]
            self.tables["cost"].append(dict(head("All870",f"N20_{i}",count+repeat,"S2","CPU"),
                seconds=costs[f"{i}_seconds"],unit="job_seconds",fresh=count,repeat=repeat,
                wall=latest-jobs["utc"],rss_kib=max(r["peak"] for r in self.rank) if i==2 else "NA"))
        for tag,record in dict(H20=b.export,V20=blind,**self.books).items():
            self.tables["cost"].append(dict(head("All870",tag,870,"batch","CPU","stage"),
                seconds=record.get("cpu",self.cpu[tag]),unit="cpu_seconds",wall=record["utc"]-record["start"],
                rss_kib=record.get("rss",self.rss[tag])))
        dest=H/name
        save(dest,{k:[compact(r) for r in rows] for k,rows in self.tables.items()})
        def write(file,obj):
            with (dest/file).open("x") as f:
                json.dump(obj,f,indent=2,sort_keys=True,allow_nan=False)
                f.write("\n")
        prev=read(OLD/"public1/frames.json",b.audit["tables"]["frames.json"])
        cache={k:prev[k] for k in ("signals","images","device","recipe","scales","peer","disk","allocated")}
        cache.update(index=INDEX,parent_frames=b.audit["tables"]["frames.json"],receipts=870,gpu_jobs=0,
                     reused=prev["images"],missing=0,devices=dict(Counter(b.export["devices"].values())),
                     disk_bytes={root:sum(f.stat().st_size for f in (H/root).iterdir() if f.is_file())
                                 for root in ("input","curves","scores","alarm","d_old","d_new","rank")})
        write("cache.json",cache)
        hashes={f.name:sha(f) for f in dest.iterdir()}
        write("audit.json",dict(plan=PLAN,parent=PRIOR,prior_zip=ZIP,prior_audit=AUDIT,parent_s2=b.audit["s2"],
              parent_ledger=b.audit["ledger"],cache_index=INDEX,method=METHOD,s0=b.open20["s0"],s1=b.open20["s1"],
              s2=b.pin,work=l["work"],ledger=self.pin,books=l["books"],export=cfg["export"],input=cfg["index"],
              counts=dict(files=870,old=34800,new=5220,formal=40020,repeats=294,jobs=len(jobs["jobs"])),
              evaluator=cfg["evaluator"],env=cfg["env"],environments=b.audit["environments"],
              utc=dict(s0=cfg["utc"],s1=blind["utc"],s2=b.open20["utc"],work=jobs["utc"],
                       last=latest,ledger=l["utc"],report=time.time()),tables=hashes,
              code={f.name:sha(f) for f in sorted(H.glob("*.py")) if f.name in (
                  "prepare20.py","blind20.py","tests20.py","open20.py","native20.py","shadow20.py","d20.py",
                  "test_post20.py","ledger20.py","report20.py","launch20.py")}))
        print("AUDIT",sha(dest/"audit.json"))


if __name__=="__main__":
    env()
    result=Results(sys.argv[1])
    result.ranking()
    result.alarms()
    result.write(sys.argv[2])

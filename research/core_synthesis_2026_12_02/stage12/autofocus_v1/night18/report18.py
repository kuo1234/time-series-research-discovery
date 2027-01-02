"""Anonymous public aggregates only. Keep the keyed inputs and source roster on site."""
import sys,os,time,csv,math,json
from pathlib import Path
from collections import Counter,defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from host18 import Batch,H,m,NEW,ARMS,read,s,np,save
from report870 import F1,f1
import stats18

def head(panel,arm,n,reference="M2",mode="NONE",policy="native",status="OK"):
    return dict(version="18.1",panel=panel,arm=arm,reference=reference,mode=mode,policy=policy,
                n=int(n),missing=0,status=status)

def totals(rows):
    c=Counter()
    for r in rows:
        c.update(r)
    return dict(c)

def avg(values):
    return math.fsum(values)/len(values) if len(values) else "NA"

def compact(row):
    return {k:("NA" if v is None else v.item() if isinstance(v,np.generic) else v) for k,v in row.items()}

class Report:
    def __init__(self,pin):
        self.batch=b=Batch(pin)
        self.groups=b.src
        self.panels=b.panels
        self.tables=defaultdict(list)
        self.stats={}
        self.book={}
        self.cost={}

    def load(self,job):
        b=self.batch
        files=self.book[job]={}
        out=[]
        elapsed=[]
        for k in b.keys:
            path=H/job/(k+".json")
            files[k]=s.digest(path)
            r=b.get(job,k)
            elapsed.append(r["seconds"])
            out.append(r["data"])
        assert len(files)==len(list((H/job).glob("*.json")))==870
        self.cost[job]=dict(file_seconds=sum(elapsed),slowest=max(elapsed))
        return out

    def compare(self,h,metric,values,src,key=None):
        name=key or "/".join([h["panel"],h["mode"],h["policy"],h["arm"],h["reference"],metric])
        assert name not in self.stats
        x=np.asarray(values,float)
        labels,idx,n=np.unique(src,return_inverse=True,return_counts=True)
        sums=np.bincount(idx,weights=x)
        rows=[dict(comparison=name,group=i,n=int(size),total=float(sums[i])) for i,size in enumerate(n)]
        self.tables["cluster"].extend(rows)
        result=stats18.summarize(rows)
        assert abs(result["estimate"]-x.mean())<1e-10
        self.stats[name]=result
        self.tables["paired"].append(dict(h,comparison=name,metric=metric,**result,
            worst5=float(np.sort(x)[:math.ceil(.05*len(x))].mean()),wins=int((x>0).sum()),
            ties=int((x==0).sum()),losses=int((x<0).sum())))

    def loc(self):
        data=self.load("loc")
        caps=self.load("capacity")
        for p,ix in self.panels.items():
            rows=[data[i] for i in ix]
            for a in rows[0]["outside"]:
                h=head(p,a,len(ix),"W0_M0","Bi","K5")
                z=[d["outside"][a] for d in rows]
                r=totals(v["metrics"] for v in z)
                assert r["paid"]==len(ix)*25==r["normal"]+r["repeat_global"]+r["new"]
                r["per_positive"]=r["single"]/r["positive"] if r["positive"] else "NA"
                r["micro"]=r["single"]/r["targets"] if r["targets"] else "NA"
                r["at_least_one"]=sum(v["metrics"]["single"]>0 for v in z)
                self.tables["outside"].append(dict(h,**r))
                self.tables["flow"].append(dict(h,**totals(v["flow"] for v in z)))
                for g in z[0]["dense"]:
                    self.tables["dense"].append(dict(h,definition=g,**totals(v["dense"][g] for v in z)))
                refs=["W0_M0"] if a!="W0_M0" else []
                if a=="W2_M1":
                    refs+=["W1_M1","W2_M0","RAND_M1","SHIFT_M1"]
                for b in refs:
                    for f in ("single","visible_single","normal","repeat_global"):
                        key="C18" if (p,a,b,f)==("Full822","W2_M1","W0_M0","single") else None
                        self.compare(dict(h,reference=b),f,[d["outside"][a]["metrics"][f]-d["outside"][b]["metrics"][f]
                            for d in rows],self.groups[ix],key)
            for family,base in (("W1","W0"),("W2","W1")):
                def interaction(d):
                    vals={a:r["metrics"]["single"] for a,r in d["outside"].items()}
                    return vals[family+"_M1"]-vals[family+"_M0"]-vals[base+"_M1"]+vals[base+"_M0"]
                self.compare(head(p,family,len(ix),base,"Bi","K5"),"interaction",
                             list(map(interaction,rows)),self.groups[ix])
            for key in caps[0]:
                a,rule=key.split("/")
                z=[caps[i][key] for i in ix]
                tally=Counter(r["state"] for r in z)
                assert not tally["UNRESOLVED"]
                self.tables["capacity"].append(dict(head(p,a,len(ix),"W0_M0","K5",rule),
                    optimal=tally["OPTIMAL"],infeasible=tally["INFEASIBLE"],verified=tally["OPTIMAL"],
                    exact_feasible=sum(r.get("value",0) for r in z),max_gap=max((r["gap"] for r in z if "gap" in r),default="NA"),
                    simple_witness=sum(r.get("shortcut",0) for r in z)))
            cells=totals(d["cells"] for d in rows)
            for name,v in cells.items():
                g,d0,raw,smooth,keep=name.split("/")
                self.tables["intersections"].append(dict(head(p,g,len(ix),"D0","Bi","0.1"),
                     d0=d0,raw=raw,smooth=smooth,keep=keep,events=v))
            for field,table in (("ceiling","h18_ceiling"),("funnel","h18_funnel")):
                for step in rows[0][field]:
                    a,_,policy=step.partition("/")
                    absent=a in ("sent","parsed","switched")
                    h=head(p,a,len(ix),"stay","Bi",policy or "one","NOT_RUN" if absent else "OK")
                    r=totals(d[field][step] for d in rows)
                    self.tables[table].append(dict(h,**({k:"NA" for k in r} if absent else r)))
            for a in ("stay","other"):
                h=head(p,a,len(ix),"keep","Bi","one")
                z=[r["handoff"][a] for r in rows]
                self.tables["handoff"].append(dict(h,**totals({k:v for k,v in r.items() if k!="dense"} for r in z)))
                for g in z[0]["dense"]:
                    self.tables["dense"].append(dict(h,definition=g,**totals(r["dense"][g] for r in z)))

    def alarm(self):
        data=self.load("alarm")
        for p,ix in self.panels.items():
            subset=[data[i] for i in ix]
            src=self.groups[ix]
            labels=np.unique(src)
            source_rows=[np.flatnonzero(src==label) for label in labels]
            def summarize(h,z,table):
                exclude={"weight","threshold","author_file","one_file","point_f1","max_drop_points_long",
                         "max_drop_fraction_long","max_lost_long","max_gap_long"}
                fields=[k for k in z[0] if k not in exclude]
                v=totals({k:x for k,x in r.items() if k not in exclude} for r in z)
                macro=defaultdict(list)
                for j,indices in enumerate(source_rows):
                    q={f:sum(z[i][f] for i in indices) for cols in F1.values() for f in cols}
                    for tag,cols in F1.items():
                        q[tag]=f1(q,cols)
                        macro[tag].append(q[tag])
                    self.tables["f1_source"].append(dict(h,group=j,units=len(indices),**q))
                for tag,cols in F1.items():
                    v[tag+"_macro"]=avg(macro[tag])
                    v[tag+"_micro"]=f1(v,cols)
                if "weight" in z[0]:
                    for j,w in enumerate((1.,.5,.25,.125,.0625,0.)):
                        v["w"+str(j)]=sum(r["weight"]==w for r in z)
                    v["threshold_mean"]=avg([r["threshold"] for r in z if r["threshold"] is not None])
                v["normal_rate"]=v["normal"]/v["normal_total"] if v["normal_total"] else "NA"
                self.tables[table].append(dict(h,**v))
                return macro
            ref={}
            for key in data[0]["alarm"]:
                mode,policy,a=key.split("/")
                z=[d["alarm"][key] for d in subset]
                h=head(p,a,len(ix),"M2",mode,policy)
                macro=summarize(h,z,"alarm")
                if a=="M2":
                    ref[mode,policy]=(z,macro)
                elif policy in ("0.1","points","boxes_points"):
                    old,base=ref[mode,policy]
                    for f,t in macro.items():
                        self.compare(dict(h,n=len(labels)),f+"_macro",np.subtract(t,base[f]),labels)
                    for f in ("normal","empty","lost_long","less_long"):
                        self.compare(h,f,[r[f]-b[f] for r,b in zip(z,old)],src)
            for key in data[0]["trim"]:
                mode,a=key.split("/")
                summarize(head(p,a,len(ix),"M2",mode,"offline"),[r["trim"][key] for r in subset],"trim")
            for field in ("components","peak_cross"):
                for key in data[0][field]:
                    mode,policy,a=key.split("/")
                    r=totals(d[field][key] for d in subset)
                    self.tables[field].append(dict(head(p,a,len(ix),"M2",mode,policy),**r))

    def rank(self):
        data=self.load("rank")
        self.cost["native"]=totals(r["cost"] for r in data)
        for a in ARMS:
            checks=[r["replay"][a] for r in data if r["replay"]]
            assert len(checks)==23
            for f in checks[0]:
                self.tables["regression"].append(dict(head("All870",a,len(checks),"native","NONE","repeat"),
                    metric=f,max_error=max(c[f] for c in checks),failures=sum(c[f]>1e-9 for c in checks)))
        for p,ix in self.panels.items():
            src=self.groups[ix]
            rows=[data[i] for i in ix]
            scores={a:{f:np.array([r["values"][a][f] for r in rows]) for f in ("VUS-PR","AP","Standard-F1")} for a in ARMS}
            for a in ARMS:
                h=head(p,a,len(ix),"absolute")
                z=scores[a]
                states=Counter(r["source"][a] for r in rows)
                self.tables["native"].append(dict(h,legacy=states["legacy"],shared=states["shared"],fresh=states["fresh"],
                    max_error=max(r["errors"][a] for r in rows)))
                values={f:float(t.mean()) for f,t in z.items()}
                self.tables["ranking"].append(dict(h,**values,reach69=int(values["VUS-PR"]>=.69),
                      reach70=int(values["VUS-PR"]>=.70)))
                refs=["absolute"]
                if a in NEW:
                    refs+=["J14","R_TAPER","R_FLOOR","R17","R18_SHIFT","R18_WRONG"]
                for b in refs:
                    if a==b:
                        continue
                    for f,v in z.items():
                        primary={"R18":"R18","R18_BAND":"B18"}.get(a) if (p,b,f)==("Full822","J14","VUS-PR") else None
                        self.compare(dict(h,reference=b),f,v if b=="absolute" else v-scores[b][f],src,primary)
            base=scores["J14"]["VUS-PR"]
            dup=np.array([r["duplicate"] for r in rows])
            for a in NEW:
                flags=np.array([bool(r["changes"][a]["changed"]) for r in rows])
                z=totals(r["changes"][a] for r in rows)
                count=int(flags.sum())
                z.update(fallback=len(ix)-count,loose_upper=float(np.where(flags,1.,base).mean()))
                for threshold in (69,70):
                    z["need"+str(threshold)]=(threshold/100-base.mean())*len(ix)/count if count else "NA"
                undo=[u for r in rows for u in r["undo"]] if a=="R18" else []
                self.tables["rank_change"].append(dict(head(p,a,len(ix),"J14"),**z,
                    undo_n=len(undo),undo_mean=avg(undo),undo_negative=sum(u<0 for u in undo)))
            for a in [*NEW,"dup_taper","dup_j14"]:
                vus=scores[a]["VUS-PR"] if a in NEW else np.where(dup==(a=="dup_taper"),scores["R_TAPER"]["VUS-PR"],base)
                delta=vus-base
                groups=dict(all=np.ones(len(ix),bool),duplicate=dup,distinct=~dup)
                for g in ("mixed","short","long"):
                    groups[g]=np.array([r["group"]==g for r in rows])
                for g,test in [("under2640",lambda n:n<2640),("middle",lambda n:2640<=n<50000),("large",lambda n:n>=50000)]:
                    groups[g]=np.array([test(r["n"]) for r in rows])
                for g,mask in groups.items():
                    n=int(mask.sum())
                    self.tables["sensitivity"].append(dict(head(p,a,n,"J14","NONE",g,"OK" if n else "NA"),
                        score=avg(vus[mask]),delta=avg(delta[mask]),worst5=avg(np.sort(delta[mask])[:math.ceil(.05*n)]),
                        wins=int((delta[mask]>0).sum()),losses=int((delta[mask]<0).sum())))
            for key in rows[0]["oracle"]:
                pool,level=key.split("/")
                z=[d["oracle"][key] for d in rows]
                wins=Counter(r["winner"] for r in z)
                self.tables["oracle"].append(dict(head(p,pool,len(ix),"J14","fixed_points",level),
                    upper=avg([r["score"] for r in z]),eligible=sum(r["eligible"] for r in z),
                    **{"wins_"+a:wins[a] for a in ARMS}))

    def finish(self,name):
        if all(k in self.stats for k in stats18.PRIMARY):
            stats18.holm(self.stats)
            for r in self.tables["paired"]:
                if r["comparison"] in stats18.PRIMARY:
                    r.update(self.stats[r["comparison"]])
                    print(r["comparison"],self.stats[r["comparison"]])
        tables={k:[compact(r) for r in v] for k,v in self.tables.items()}
        save(H/name,tables)
        if "R18" in self.stats:
            assert stats18.rebuild(H/name/"cluster.csv")==self.stats
        print("LEDGER",s.save(H/(name+"_ledger.json"),dict(pin=self.batch.pin,files=self.book,cost=self.cost,
            tables={p.name:s.digest(p) for p in (H/name).iterdir()},utc=time.time())))

if __name__=="__main__":
    assert __debug__
    os.umask(0o077)
    report=Report(sys.argv[1])
    for job in sys.argv[3:]:
        getattr(report,job)()
    report.finish(sys.argv[2])

"""Keyed input, aggregate output. Source ordinals are local to each panel."""
import os,sys,time,json,math,itertools
from collections import Counter,defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from rank19 import H,RANK,Open,CHECK,NEW,ARMS,LEGACY,np,m,read,sha,seal
from native19 import Batch,OLD,config
from report18 import Report,avg,totals,compact,save,F1,f1

DIAG="ce25184c628724b8100727223c5e4087b95090df1f8f605b57dd8ec86db678d4"
METRICS=("VUS-PR","AP","Standard-F1")
PANEL={"New472_Stock":"Stock10","New472_UCR":"UCR152","New472_WSD":"WSD86","New472_YAHOO":"YAHOO224"}


def head(p,a,n,ref="J14",mode="NONE",policy="native",status="OK"):
    return dict(version="19.1",panel=p,arm=a,reference=ref,mode=mode,policy=policy,
                n=int(n),missing=0,status=status)


def matching(rows,src):
    cells=defaultdict(lambda:defaultdict(list))
    for i,(d,s) in enumerate(zip(rows,src)):
        z=d["bins"]
        cells[s,z["events"],z["positive"]][z["length"]].append(i)
    return [(a,b) for v in cells.values() for a,b in zip(v["large"],v["middle"])]


def by_group(rows,fields):
    out=defaultdict(list)
    for i,r in enumerate(rows):
        out[tuple(r[k] for k in fields)].append(i)
    return out


class Results(Report):
    def __init__(self,pin,legacy=False):
        self.batch=b=Batch(OLD) if legacy else Open(pin)
        self.s0=pin if legacy else b.op["s0"]
        self.cfg=config(self.s0)
        self.panels={PANEL.get(p,p):ix for p,ix in b.panels.items()}
        self.groups=b.src
        self.tables=defaultdict(list)
        self.stats={}
        self.cost={}
        diag=read(H/"d19.json",DIAG)
        assert diag["s0"]==self.s0 and diag["code"]==sha(H/"diagnose19.py")
        self.d=[diag["files"][k] for k in b.keys]
        self.cost["D19"]=sum(r["seconds"] for r in self.d)

    def diagnostics(self):
        for p,ix in self.panels.items():
            rows=[self.d[i] for i in ix]
            src=self.groups[ix]
            _,idx=np.unique(src,return_inverse=True)
            bins=[dict(r["bins"],source=int(s)) for r,s in zip(rows,idx)]
            h=head(p,"J14",len(ix),"absolute")
            for key in rows[0]["ties"]:
                order,a=key.split("/")
                self.tables["tie"].append(dict(head(p,a,len(ix),policy=order),
                                              **totals(r["ties"][key] for r in rows)))
            for key in rows[0]["transfer"]:
                mode,policy,unit=key.split("/")
                self.tables["transfer"].append(dict(head(p,"R18",len(ix),"J14",mode,policy),unit=unit,
                                                   **totals(r["transfer"][key] for r in rows)))
            large=np.array([z["length"]=="large" for z in bins])
            targets=np.array([bool(z["target"]) for z in bins])
            matches=matching(rows,src)
            values=np.array([r["base"] for r in rows])
            n=len(matches)
            keep=n>=5
            self.tables["overlap"].append(dict(h,large=large.sum(),targets=targets.sum(),both=(large&targets).sum(),
                neither=(~large&~targets).sum(),paired=n,unmatched=large.sum()-n,
                matched_long=avg([values[i] for i,j in matches]) if keep else "NA",
                matched_middle=avg([values[j] for i,j in matches]) if keep else "NA"))
            for field in ("length","events","positive","ratio","scales"):
                for (group,),ids in by_group(bins,[field]).items():
                    if len(ids)>=5:
                        self.tables["diagnostics"].append(dict(head(p,"J14",len(ids),"absolute",policy=field),
                            group=group,score=values[ids].mean(),sources=len(set(src[ids])),
                            headroom=1-values[ids].mean(),need70=(.7-values.mean())*len(ix)/len(ids)))
            factors=["source","events","positive","ratio"]
            for size in range(1,5):
                for combo in itertools.combinations(factors,size):
                    fields=("length",)+combo
                    for cell,ids in by_group(bins,fields).items():
                        if len(ids)<5:
                            continue
                        self.tables["strata"].append(dict(head(p,"J14",len(ids),"absolute",policy="/".join(fields)),
                            **dict(zip(fields,cell)),score=values[ids].mean(),headroom=1-values[ids].mean()))

    def load_rank(self,ledger):
        b=self.batch
        self.rank=[]
        self.alarm=[]
        self.cost.update(A19=0,N19_check=0)
        assert ledger["pin"]==b.pin and ledger["code"]==sha(H/"rank19.py")
        for k in b.keys:
            r=read(RANK/(k+".json"),ledger["files"][k])
            al=read(H/"alarm"/(k+".json"),r["alarm"])
            assert r["key"]==al["key"]==k and r["pin"]==al["pin"]==b.pin and r["work"]==ledger["work"]
            assert r["code"]==ledger["code"] and al["code"]==sha(H/"alarm19.py")
            self.cost["A19"]+=al["seconds"]
            self.cost["N19_check"]+=r["seconds"]
            self.rank.append(r["data"])
            self.alarm.append(al["data"])
        assert len(self.rank)==len(self.alarm)==870

    def ranking(self):
        for a in CHECK:
            rows=[r["replay"][a] for r in self.rank if r["replay"]]
            assert len(rows)==len(self.batch.repeat)
            for f in rows[0]:
                self.tables["regression"].append(dict(head("All870",a,len(rows),a,policy="extremes"),
                    metric=f,max_error=max(r[f] for r in rows),failures=sum(r[f]>1e-9 for r in rows)))
        for p,ix in self.panels.items():
            rows=[self.rank[i] for i in ix]
            src=self.groups[ix]
            scores={a:{f:np.array([r["values"][a][f] for r in rows]) for f in METRICS} for a in ARMS}
            for a,z in scores.items():
                h=head(p,a,len(ix),"absolute")
                states=Counter(r["status"][a] for r in rows)
                self.tables["native"].append(dict(h,legacy=states["legacy"],fresh=states["fresh"],shared=states["shared"],
                    max_error=max(r["errors"][a] for r in rows),
                    constant=sum(r["constant"][a] for r in rows) if a in NEW else "NA"))
                means={f:v.mean() for f,v in z.items()}
                self.tables["ranking"].append(dict(h,**means,reach69=int(means["VUS-PR"]>=.69),
                                                    reach70=int(means["VUS-PR"]>=.70)))
                refs=["absolute"]
                if a in NEW:
                    refs.append("J14")
                    if a!="J_RANK":
                        refs.append("J_RANK")
                refs+=dict(O19=["F19","B19","O19_L4","O19_L8"],S19=["SX19"]).get(a,[])
                for ref in refs:
                    for f,v in z.items():
                        key=a if (p,ref,f)==("Full822","J14","VUS-PR") and a in ("O19","S19") else None
                        x=v if ref=="absolute" else v-scores[ref][f]
                        self.compare(dict(h,reference=ref),f,x,src,key)
            self.sensitivity(p,ix,rows,scores)
            for key in rows[0]["oracle"]:
                pool,level=key.split("/")
                z=[r["oracle"][key] for r in rows]
                winners=Counter(t["winner"] for t in z)
                self.tables["oracle"].append(dict(head(p,pool,len(ix),"old20",policy=level),
                    upper=avg([t["score"] for t in z]),eligible=sum(t["eligible"] for t in z),
                    **{"wins_"+a:winners[a] for a in ARMS}))
            for key in rows[0]["correlation"]:
                a,b,method=key.split("/")
                x,y=(scores[t]["VUS-PR"] for t in (a,b))
                base=scores["J14"]["VUS-PR"]
                valid=[r["correlation"][key] for r in rows if r["correlation"][key] is not None]
                self.tables["layers"].append(dict(head(p,a,len(ix),b,policy=method),rho=avg(valid),defined=len(valid),
                    both=((x>base)&(y>base)).sum(),first=((x>base)&(y<=base)).sum(),
                    second=((y>base)&(x<=base)).sum(),neither=((x<=base)&(y<=base)).sum(),
                    upper=np.maximum(x,y).mean(),with_j=np.maximum.reduce([x,y,base]).mean()))
            positions=defaultdict(list)
            for r in rows:
                for key,v in r["positions"].items():
                    if v["events"]:
                        positions[key].append(v)
            for key,items in positions.items():
                if len(items)<5:
                    continue
                a,w,boundary,ratio=key.split("/")
                self.tables["positions"].append(dict(head(p,a,len(items),policy="event_rank"),
                    width=w,boundary=boundary,ratio=ratio,**totals(items)))

    def sensitivity(self,p,ix,rows,scores):
        src=self.groups[ix]
        data=[self.d[i] for i in ix]
        groups={key:np.array([r["bins"][key] for r in data]) for key in data[0]["bins"]}
        signals=[self.cfg["inputs"][self.batch.keys[i]]["x"] for i in ix]
        unique=np.unique(signals,return_index=True)[1]
        matched=matching(data,src)
        filters=dict(no_YAHOO=src!="YAHOO",unique=np.isin(np.arange(len(ix)),unique),
                     long=np.isin(groups["events"],["long1_5","long6plus"]))
        for f in ("length","events","positive","ratio","scales","target"):
            for g in np.unique(groups[f]):
                filters[f+"/"+str(g)]=groups[f]==g
        for j,name in enumerate(("matched_long","matched_middle")):
            filters[name]=np.isin(np.arange(len(ix)),[pair[j] for pair in matched])
        base=scores["J14"]["VUS-PR"]
        for a in NEW:
            v=scores[a]["VUS-PR"]
            d=v-base
            labels=np.unique(src)
            sums=np.array([d[src==s].sum() for s in labels])
            for j,s in enumerate(labels):
                take=src==s
                n=int(take.sum())
                self.tables["influence"].append(dict(head(p,a,n,policy="source"),group=j,total=sums[j],
                    contribution=sums[j]/len(ix),without=avg(d[~take]),j14=base[take].mean(),
                    headroom=1-base[take].mean(),need70=(.7-base.mean())*len(ix)/n))
            filters["no_top_positive"]=src!=labels[sums.argmax()] if sums.max()>0 else np.ones(len(src),bool)
            for name,take in filters.items():
                n=int(take.sum())
                ok=n>=5
                self.tables["stress"].append(dict(head(p,a,n,policy=name,status="OK" if ok else "INSUFFICIENT"),
                    sources=len(set(src[take])),score=avg(v[take]) if ok else "NA",delta=avg(d[take]) if ok else "NA",
                    worst5=avg(np.sort(d[take])[:math.ceil(.05*n)]) if ok else "NA"))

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
                    for tag in F1:
                        diff=np.subtract(out[tag],macro[f"{mode}/{policy}/M2"][tag])
                        self.compare(dict(h,n=len(labels)),tag,diff,labels)
            for key in rows[0]["delta"]:
                mode,policy,a,b=key.split("/")
                h=head(p,a,len(ix),b,mode,policy)
                for table in ("gain_loss","parent_edges","dense"):
                    self.tables[table].append(dict(h,**totals(r["delta"][key][table] for r in rows)))
            for a in NEW:
                self.tables["mapping"].append(dict(head(p,"Q_"+a,len(ix),a,policy="quantile"),
                    **totals(r["histogram"][a] for r in rows)))

    def write(self,name):
        metadata={r["comparison"]:r for r in self.tables.get("paired",[])}
        for row in self.tables.get("cluster",[]):
            h=metadata[row["comparison"]]
            row.update({k:h[k] for k in ("version","panel","mode","policy","metric","arm","reference","missing","status")})
        if self.stats:
            last=0
            for i,a in enumerate(sorted(("O19","S19"),key=lambda t:self.stats[t]["p"])):
                r=self.stats[a]
                last=max(last,min(1.,r["p"]*(2-i)))
                next(v for v in self.tables["paired"] if v["comparison"]==a)["holm2"]=last
                print(a,r,last)
        dest=H/name
        save(dest,{k:[compact(r) for r in rows] for k,rows in self.tables.items()})
        return {f.name:sha(f) for f in dest.iterdir()}


if __name__=="__main__":
    assert __debug__
    os.umask(0o077)
    mode,pin,name=sys.argv[1:]
    if mode=="D19":
        report=Results(pin,True)
        report.diagnostics()
        print(report.write(name))
    else:
        from receipts19 import receipts
        assert mode=="all"
        ledger=read(H/"ledger.json",pin)
        report=Results(ledger["pin"])
        report.diagnostics()
        report.load_rank(ledger)
        report.ranking()
        report.alarms()
        receipts(report,ledger,pin,name)

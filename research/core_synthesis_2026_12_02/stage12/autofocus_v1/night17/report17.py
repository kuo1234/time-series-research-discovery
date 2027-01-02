"""Aggregate sealed private receipts. Run under night10/run.sh from night14."""
from collections import Counter,defaultdict
import csv,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import score17 as m
from bind17 import ARMS,NEW,OLD,H,B,s,read
from report870 import panels,save,BASE,F1,f1
from stats16 import paired
import stats17


def header(panel,a,n,ref="absolute",mode="NONE",policy="native"):
    return dict(version="17.1",panel=panel,arm=a,reference=ref,mode=mode,policy=policy,n=n,missing=0,status="OK")


class Report:
    def __init__(self,pin):
        self.pin=pin
        self.items=m.setup(pin)
        self.keys=sorted(self.items)
        self.panels,self.src=panels(m.prior.registry(),self.keys)
        self.tables=defaultdict(list)
        self.book={}
        self.stats={}

    def load(self,job):
        files=self.book[job]={}
        for k in self.keys:
            d=self.items[k]
            if job=="repeat" and "repeat" not in d:
                continue
            path=H/job/(k+".json")
            files[k]=s.digest(path)
            r=read(path,files[k])
            assert (r["key"],r["pin"],r["job"],r["truth"],r["loc"],r["rank"])==(k,self.pin,job,d["truth"],d["loc"],d["rank"])
            yield r["data"]
        assert len(files)==len(list((H/job).glob("*.json")))

    def compare(self,h,metric,x,src,name=None,direction=1):
        title=name or "/".join((h["panel"],h["mode"],h["policy"],h["arm"],h["reference"],metric))
        assert title not in self.stats
        x=np.asarray(x,float)
        labels,idx,n=np.unique(src,return_inverse=True,return_counts=True)
        d=np.bincount(idx,weights=x)
        rows=[dict(comparison=title,group=i,n=int(num),total=float(d[i])) for i,num in enumerate(n)]
        self.tables["cluster"].extend(rows)
        result=stats17.summarize(rows)
        self.stats[title]=result
        r=dict(h,comparison=title,metric=metric,direction=direction,**result)
        private=paired(x,src,direction)
        assert abs(x.mean()-r["estimate"])<1e-10
        if len(labels)>1:
            for f in ("lo","hi","equal","leave_low","leave_high"):
                assert abs(r[f]-private[f])<1e-10
            r.update(trim=private["trim"] if private["trim"] is not None else "NA",
                     worst10=private["worst10"],wins=private["wins"],losses=private["losses"],
                     ties=int((x==0).sum()),private_p=private["p"])
        self.tables["paired"].append(r)

    def location(self):
        data=list(self.load("locate"))
        for kind in ("outside","dense","swap"):
            for key in data[0][kind]:
                fields=key.split("/")
                a,b=("C17",key) if kind=="swap" else fields[:2]
                for panel,ix in self.panels.items():
                    h=header(panel,a,len(ix),"CTX","Bi","K"+b)
                    total=Counter()
                    for i in ix:
                        total.update(data[i][kind][key])
                    if kind=="dense":
                        h["definition"]=fields[2]
                    if kind=="outside":
                        targets=sum(data[i]["targets"] for i in ix)
                        v=[data[i][kind][key]["single"]/data[i]["targets"] for i in ix if data[i]["targets"]]
                        total=dict(total,targets=targets,target_files=len(v),target_recall=np.mean(v) if v else "NA")
                        if a!="CTX":
                            for f in ("single","visible_single","normal","repeat_global","new","lost_single","gain_single"):
                                x=[data[i][kind][key][f]-data[i][kind]["CTX/"+b][f] for i in ix]
                                main=(panel,a,b,f)==("Full822","C17","5","single")
                                self.compare(h,f,x,self.src[ix],"C17" if main else None,
                                    -1 if f in ("normal","repeat_global","lost_single") else 1)
                        if a=="C17":
                            self.compare(dict(h,reference="C17_SHIFT"),"single",
                                [data[i][kind][key]["single"]-data[i][kind]["C17_SHIFT/"+b]["single"] for i in ix],self.src[ix])
                    self.tables[kind].append(dict(h,**total))

    def capacity(self):
        data=list(self.load("capacity"))
        for key in data[0]:
            a,k=key.split("/")
            for p,ix in self.panels.items():
                rows=[data[i][key] for i in ix]
                for keep in ("none","long","all"):
                    states=Counter(r[keep+"_status"] for r in rows)
                    ok=[r for r in rows if r[keep] is not None]
                    assert len(ok)==states["OPTIMAL"]
                    h=header(p,a,len(ix),"CTX",keep,"K"+k)
                    h.update({t:states[t] for t in ("OPTIMAL","INFEASIBLE","TIME_LIMIT","UNRESOLVED","NO_SERVICE")})
                    h.update({t:sum(r[t] for r in rows) for t in ("slots","subsets","visible_max","gap_max","ink_max","window_max")})
                    h.update(exact_optimal=sum(r[keep] for r in ok) if ok else "NA",
                             bound_optimal=sum(r["gap_max"] for r in ok),missing=len(rows)-len(ok))
                    if h["missing"]:
                        h.update(status="PARTIAL",reason="see solver counts")
                    self.tables["capacity"].append(h)

    def alarm(self):
        fields=BASE+["weight","changed","same_boxes","same_points"]
        arrays={}
        for i,d in enumerate(self.load("alarm")):
            assert len(d["alarm"])==720 and len(d["cross"])==144
            for kind in ("alarm","cross"):
                for key,r in d[kind].items():
                    if kind=="alarm" and not key.endswith("/M2") and key.split("/")[2] not in ("A17","R17","R16"):
                        continue
                    if i==0:
                        names=fields if kind=="alarm" else list(r)
                        arrays[kind,key]=(names,np.empty((870,len(names))))
                    names,z=arrays[kind,key]
                    z[i]=[r[f] for f in names]
        macro={}
        for (kind,key),(names,z) in arrays.items():
            mode,b,a,*refs=key.split("/")
            ref=refs[0] if refs else "M2"
            for p,ix in self.panels.items():
                h=header(p,a,len(ix),ref,mode,b)
                if kind=="cross":
                    self.tables["peak_cross"].append(dict(h,**dict(zip(names,z[ix].sum(0).astype(int)))))
                    continue
                labels,idx,n=np.unique(self.src[ix],return_inverse=True,return_counts=True)
                totals=np.zeros((len(labels),len(names)))
                np.add.at(totals,idx,z[ix])
                r={k:int(v) if k not in ("sum_fraction_long","weight") else v for k,v in zip(names,totals.sum(0))}
                groups=[]
                for j,line in enumerate(totals):
                    raw=dict(zip(names,line))
                    g=dict(h,group=f"S{j+1:02}",n=int(n[j]),**{f:int(raw[f]) for v in F1.values() for f in v})
                    g.update({f:f1(raw,v) for f,v in F1.items()})
                    groups.append(g)
                self.tables["f1_source"].extend(groups)
                for f,v in F1.items():
                    values=np.array([g[f] for g in groups])
                    r[f+"_macro"]=values.mean()
                    r[f+"_micro"]=f1(r,v)
                    if ref=="M2":
                        macro[p,mode,b,a,f]=values
                r.update(fpr=r["normal"]/r["normal_total"],sources=len(labels),
                    coverage_long=r["covered_long"]/r["long_points"] if r["long_points"] else "NA",
                    event_long=r["sum_fraction_long"]/r["truth_long"] if r["truth_long"] else "NA")
                weights=z[ix,names.index("weight")]
                for j,w in enumerate((1,.5,.25,.125,.0625,0)):
                    r["mix"+str(j)]=int((weights==w).sum())
                self.tables["alarm"].append(dict(h,**r))
                if a in ("A17","R17") and ref=="M2":
                    baseline=arrays[kind,f"{mode}/{b}/M2/M2"][1]
                    for f in ("normal","empty","lost_long","gain_single","lost_single"):
                        col=names.index(f)
                        self.compare(h,f,z[ix,col]-baseline[ix,col],self.src[ix],direction=1 if f=="gain_single" else -1)
        for (p,mode,b,a,f),v in macro.items():
            if a not in ("A17","R17"):
                continue
            main=(p,mode,b,a,f)==("Full822","Bi","points","A17","author")
            self.compare(header(p,a,len(v),"M2",mode,b),f+"_macro",v-macro[p,mode,b,"M2",f],
                         np.arange(len(v)),"A17" if main else None)

    def native(self):
        data=list(self.load("native"))
        metrics=sorted(data[0]["M2"]["metrics"])
        info=[]
        for k,r in zip(self.keys,data):
            d=self.items[k]
            y,w,curves=m.arrays(k,d)
            assert tuple(r)==ARMS
            old=m.oldrow(k,d)
            seen=set()
            for a,v in r.items():
                assert v["curve"]==m.cache.digest(curves[a]) and set(v["metrics"])==m.cache.native_keys
                if a in OLD:
                    assert all(old[a][f]==v[f] for f in ("curve","metrics","opt"))
                else:
                    point=m.cache.basic_metrics.basic_metricor().metric_PointF1(y,m.normalized(curves[a]),preds=None)
                    m.validate(v["metrics"],v["opt"],point,m.cache.native_keys)
                assert max(v["errors"])<=1e-9 and abs(v["metrics"]["VUS-PR"]-v["opt"])<=1e-9
                assert (v["curve"] in seen)==(v["independent"]=="shared")
                seen.add(v["curve"])
            meta=read(H/"rank"/(k+".json"),d["rank"]["meta"])["rank"]
            widths=np.diff(m.alarm13.runs(y.astype(bool)),axis=1).ravel()
            label="short" if max(widths)<61 else "mixed" if min(widths)<61 else "long1_5" if len(widths)<=5 else "long6plus"
            info.append((label,meta["duplicate"],len(widths)))
            j=curves["J14"]
            size=max(1,len(j)//100)
            top=m.alarm13.top(j,size)
            for a in NEW:
                before=curves["M2"] if a=="A17" else j
                changed=curves[a]!=before
                if a!="A17":
                    assert changed.sum()==meta["moved"][a] and np.array_equal(np.sort(j),np.sort(curves[a]))
                edge=min(61,len(j)//2)
                vals=dict(points=len(j),locked=meta["locked"],duplicate=int(meta["duplicate"]),
                    short=meta["short"],long=meta["long"],moved=int(changed.sum()),
                    left=int(changed[:edge].sum()),right=int(changed[-edge:].sum()),inside=int(changed[edge:-edge].sum()),
                    top=size,common=int((top&m.alarm13.top(curves[a],size)).sum()))
                for h in (0,2,7,30,120,480):
                    vals["valid"+str(h)]=max(0,len(j)-8*h-2)
                r[a]["change"]=vals
            guard=meta["guard"]
            w=guard[-1]["w"]
            if not w:
                assert np.array_equal(curves["M2"],curves["A17"])
            counts=Counter(changed=int(not np.array_equal(curves["M2"],curves["A17"])))
            counts.update({"w"+str(i):int(w==v) for i,v in enumerate((1,.5,.25,.125,.0625,0))})
            for trial in guard:
                counts.update("reject_"+f for f in trial["failed"])
            r["A17"]["guard"]=counts
        z={a:{f:np.array([row[a]["metrics"][f] for row in data]) for f in metrics} for a in ARMS}
        for p,ix in self.panels.items():
            groups=defaultdict(list)
            names=sorted(set(self.src[ix]))
            for i in ix:
                label,dup,_=info[i]
                group=f"S{names.index(self.src[i])+1:02}"
                for tag in (label,group+"/"+label,"duplicate"+str(int(dup)),"all"):
                    groups[tag].append(i)
            for tag,idx in groups.items():
                for a,b in (("R17","J14"),("R17","R17_SHIFT"),("T17","J14"),("RT17","T17")):
                    values=z[a]["VUS-PR"][idx]-z[b]["VUS-PR"][idx]
                    self.tables["sensitivity"].append(dict(header(p,a,len(idx),b),group=tag,events=sum(info[i][2] for i in idx),
                        delta=values.mean(),worst10=np.sort(values)[:10].mean(),wins=int((values>0).sum()),losses=int((values<0).sum())))
            for a in ARMS:
                h=header(p,a,len(ix))
                avg={f:v[ix].mean() for f,v in z[a].items()}
                self.tables["ranking"].append(dict(h,**avg,reach70=int(avg["VUS-PR"]>=.7)))
                rows=[data[i][a] for i in ix]
                self.tables["preflight"].append(dict(h,native_new=sum(v["state"]=="MISS" for v in rows),
                    legacy=sum(v["state"]=="legacy" for v in rows),hits=sum(v["state"]=="HIT" for v in rows),
                    opt_shared=sum(v["independent"]=="shared" for v in rows),opt_new=sum(v["independent"]=="new" for v in rows),
                    max_error=max(max(v["errors"]) for v in rows)))
                if a in NEW:
                    for field,table in (("change","rank_change"),("guard","guard")):
                        if field not in rows[0]:
                            continue
                        counts=Counter()
                        for row in rows:
                            counts.update(row[field])
                        self.tables[table].append(dict(h,reference="M2" if a=="A17" else "J14",**counts))
                for f in ("VUS-PR","AP","Standard-F1"):
                    refs=["absolute","M2","J14","R_FLOOR"]
                    if a in NEW:
                        refs.extend(("R17_SHIFT","R_TAPER","T17"))
                    for b in refs:
                        if b==a:
                            continue
                        x=z[a][f][ix]-(0 if b=="absolute" else z[b][f][ix])
                        main=(p,a,b,f)==("Full822","R17","J14","VUS-PR")
                        self.compare(dict(h,reference=b),f,x,self.src[ix],"R17" if main else None)

    def repeat(self):
        data=list(self.load("repeat"))
        assert len(data)==18
        for a in ARMS:
            for f in sorted(data[0][a]):
                errors=[r[a][f] for r in data]
                assert max(errors)<=1e-9
                self.tables["uncached"].append(dict(header("All870",a,18,"sealed"),metric=f,
                    max_error=max(errors),failures=sum(v>1e-9 for v in errors)))

    def oracle(self):
        data=list(self.load("oracle"))
        scores=[m.record("native",k,self.pin)["data"] for k in self.keys]
        for p,ix in self.panels.items():
            for mode,groups in data[0]["ceilings"].items():
                for pool,levels in groups.items():
                    for level in levels:
                        rows=[data[i]["ceilings"][mode][pool][level] for i in ix]
                        values=np.array([r["score"] for r in rows])
                        gaps=[r["gap"] for r in rows if r["gap"] is not None]
                        winners=Counter(r["winner"] for r in rows)
                        h=header(p,pool,len(ix),"J14",mode,level)
                        self.tables["oracle"].append(dict(h,score=values.mean(),eligible=sum(r["eligible"] for r in rows),
                            only_m2=sum(r["eligible"]==1 for r in rows),gap_n=len(gaps),gap=np.mean(gaps) if gaps else "NA",
                            without_m2=np.mean([r["without_m2"] for r in rows]),
                            **{"wins_"+a:winners[a] for a in ARMS},
                            **{"minus_"+a:np.mean(values-[scores[i][a]["metrics"]["VUS-PR"] for i in ix]) for a in ("R17","J14","A17")}))
                        self.tables["oracle_check"].append(dict(h,nested=len(ix),m2_feasible=len(ix),winner_checked=len(ix)))
            for a,led in data[0]["led"].items():
                for key in led:
                    mode,b=key.split("/")
                    counts=Counter()
                    for i in ix:
                        r=data[i]["led"][a][key]
                        counts.update(reduced=len(r["coverage_reduced"]),normal_delta=r["normal_delta"])
                        for f in ("contact","smooth","raw"):
                            counts[f+"_guard"]+=int(r[f]["guard"])
                            for tag in ("gain","loss","lost_long"):
                                counts[f+"_"+tag]+=len(r[f][tag])
                    self.tables["turnover"].append(dict(header(p,a,len(ix),"M2",mode,b),**counts))

    def regression(self):
        for table,count in (("ranking",170),("alarm",1900),("outside",120)):
            if not self.tables.get(table):
                continue
            def key(r):
                return tuple(r[f] for f in ("panel","arm","reference","mode","policy"))
            index={key(r):r for r in self.tables[table]}
            assert len(index)==len(self.tables[table])
            with (B/"public"/(table+".csv")).open() as stream:
                rows=list(csv.DictReader(stream))
            assert len(rows)==count
            for r in rows:
                current=index[key(r)]
                for f,v in r.items():
                    if f=="version" or str(current[f])==v:
                        continue
                    assert abs(float(current[f])-float(v))<=1e-10,(table,key(r),f)
            print("REGRESSION",table,count)

    def finish(self,dest):
        self.regression()
        if all(k in self.stats for k in ("R17","A17","C17")):
            stats17.holm3(self.stats)
            for r in self.tables["paired"]:
                if r["comparison"] in ("R17","A17","C17"):
                    r["holm3"]=self.stats[r["comparison"]]["holm3"]
                    print(r["comparison"],self.stats[r["comparison"]])
        out=H/dest
        save(out,self.tables)
        with (out/"cluster_check.json").open("x") as f:
            json.dump(self.stats,f,indent=2,sort_keys=True,allow_nan=False)
            f.write("\n")
        print("LEDGER",s.save(H/(dest+"_ledger.json"),dict(pin=self.pin,files=self.book,
            tables={p.name:s.digest(p) for p in out.iterdir()})))


if __name__=="__main__":
    assert __debug__
    report=Report(sys.argv[1])
    for job in sys.argv[3:]:
        getattr(report,job)()
    report.finish(sys.argv[2])

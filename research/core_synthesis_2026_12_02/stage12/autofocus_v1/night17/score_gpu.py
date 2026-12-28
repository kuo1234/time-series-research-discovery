"""Open synthetic cases only after sealed blind decisions; export aggregate counts."""
from collections import Counter,defaultdict
import csv
import read_gpu as blind
from read_gpu import WORK,PLAN,probe,load,g,P,np,sys,save


def write(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("x",newline="") as stream:
        w=csv.DictWriter(stream,fields,restval="NA")
        w.writeheader()
        w.writerows(rows)


def score(row,kind,p,gap,rule,budget,sent):
    points=row["choices"][rule][budget] if sent else []
    starts=([row["start"],row["second"]] if budget==2 else [row["start"]]) if sent else []
    assert all(any(l<=a<l+61 for l in starts) for a in points)
    assert len(points)<2 or abs(points[0]-points[1])>=3
    assert len(starts)<2 or abs(starts[0]-starts[1])>=61
    singles=({p,p+gap} if kind=="pair" else {p} if kind in ("single","mixed") else set())
    short=set(range(p,p+13)) if kind=="short" else set()
    long=set(range(p-160,p-40)) if kind in ("mixed","long") else set()
    visible={a for l in starts for a in range(l,l+61)}
    return dict(sent=int(sent),paid=len(points),negative_sent=int(sent and not singles|short|long),
        exact=int(bool(singles.intersection(points))),both=int(len(singles)==2 and singles<=set(points)),
        visible=int(bool(singles&visible)),visible_both=int(len(singles)==2 and singles<=visible),
        short=int(bool(short.intersection(points))),long=int(bool(long.intersection(points))),
        covered=len(long&visible),long_visible=int(bool(long&visible)),global_long=int(sent and row["peak"] in long),
        mixed_both=int(kind=="mixed" and p in points and bool(long.intersection(points))))


def run(lockpin,hold):
    cfg=load(WORK/"gpu_plan.json",PLAN)
    lock=load(WORK/"dev_lock.json",lockpin)
    assert lock["reader"]==g.digest(P(blind.__file__))
    reg=load(WORK/"registry.json",cfg["registry"])
    destination=WORK/"public"
    destination.mkdir()
    ties=load(WORK/"ties.json",cfg["ties"])
    def header(panel,a,b,policy,n,ref):
        return dict(version="17.1",panel=panel,arm=a,reference=ref,mode="synthetic",policy=policy,
                    budget=b,n=n,missing=0,status="OK")
    write(destination/"ties.csv",[dict(header(panel,a,n,policy,v["n"],"early"),kind=kind,group=group,**v)
        for panel,kind,policy,n,a,group,v in ties])
    costs=[]
    tables=defaultdict(Counter)
    seed_stats=defaultdict(Counter)
    for panel,pin in (("smoke",lock["smoke"]),("dev",lock["dev"]),("holdout",hold)):
        folder=WORK/panel
        read=load(folder/"read.json",pin)
        seal=load(folder/"sealed.json",read["seal"])
        assert read["reader"]==lock["reader"] and read["files"].keys()==cfg["jobs"][panel].keys()
        if panel=="holdout":
            assert read["lock"]==lockpin and lock["utc"]<seal["costs"][0]["start"]
        cases={key:(x,p,gap) for seed in probe.SEEDS[panel] for key,x,_,p,gap in probe.fixtures(seed)}
        for item in seal["costs"]:
            costs.append(dict(header(panel,"ALL",0,"reverse" if item["reverse"] else "forward",len(cases),"G16"),
                **item,read_both_s=read["seconds"] if not item["reverse"] else "NA"))
        for k,h in read["files"].items():
            data=load(folder/"decisions"/(k+".json"),h)
            key=tuple(reg[k])
            x,p,gap=cases.pop(key)
            assert np.array_equal(x,np.load(folder/(k+".npy")))
            seed,period,sign,kind=key
            for name,row in data.items():
                arm,layer,window=name.split("/")
                ref=data["G16/"+layer+"/"+window]
                for policy in ("fixed","refuse"):
                    def send(a,r):
                        return policy=="fixed" or r["strength"]>lock["threshold"][a]
                    for rule in blind.RULES:
                        for b,budget in enumerate(("one","two","split")):
                            v=score(row,kind,p,gap,rule,b,send(name,row))
                            old=score(ref,kind,p,gap,rule,b,send("G16/"+layer+"/"+window,ref))
                            for f in ("long","both","exact","short","mixed_both"):
                                v["old_"+f]=old[f]
                                v["lost_"+f]=max(0,old[f]-v[f])
                                v["gain_"+f]=max(0,v[f]-old[f])
                            if kind=="pair" and gap==2:
                                assert not v["both"]
                            for group in (["all","gap"+str(gap)] if kind=="pair" else ["all"]):
                                tables[panel,name,policy,rule,budget,kind,group].update(n=1,**v)
                            if panel=="holdout" and layer=="L4" and rule=="early":
                                cat="negative" if kind in ("clean","drift","repeat") else kind
                                seed_stats[arm,window,policy,budget,cat,seed].update(n=1,**v)
        assert not cases
    controls=[]
    for (panel,name,policy,rule,budget,kind,group),v in tables.items():
        a,layer,window=name.split("/")
        controls.append(dict(header(panel,a,budget,policy,v["n"],"G16"),layer=layer,window=window,
            rule=rule,kind=kind,group=group,threshold=lock["threshold"][name],**v))
    write(destination/"gpu_controls.csv",controls)
    write(destination/"gpu_cost.csv",costs)
    paired=[]
    rng=np.random.default_rng(16)
    weights=rng.multinomial(40,[1/40]*40,size=10000)
    for a,window,policy,budget,cat,seed in seed_stats:
        if a!="match" or seed!=17101:
            continue
        for ref in ("G16","wrong","global","leaky"):
            for f in {"negative":["sent"],"mixed":["long","exact","mixed_both"],"single":["exact"],
                      "pair":["exact","both"],"short":["short"],"long":["long","covered"]}[cat]:
                def means(arm):
                    rows=[seed_stats[arm,window,policy,budget,cat,i] for i in probe.SEEDS["holdout"]]
                    return np.array([r[f]/r["n"] for r in rows])
                diff=means(a)-means(ref)
                lo,hi=np.quantile(weights@diff/40,[.025,.975])
                paired.append(dict(header("holdout",a,budget,policy,40,ref),window=window,kind=cat,metric=f,
                    delta=diff.mean(),lo=lo,hi=hi))
    write(destination/"gpu_seed.csv",paired)
    print("GPU",len(controls),save(WORK/"gpu_report.json",dict(lock=lockpin,holdout=hold,
        tables={p.name:g.digest(p) for p in destination.iterdir()})))


if __name__=="__main__":
    assert __debug__
    run(*sys.argv[1:])

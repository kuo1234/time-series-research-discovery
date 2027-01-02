"""Trusted P22: replay parent outputs and project only anonymous blind inputs."""
import sys,os,re,zipfile,shutil,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common22 import *
import native21 as parent,alarm21,blind18,archive21,legal

def inspect(k):
    d=b.items[k]
    old=b.host["files"][k]
    v=load(OLD/"geometry"/(k+".json"),old["geometry"])
    meta=b.meta(k)
    assert v["case"]==meta["h"]["case"] and v["o"]==meta["ctx"]["plans"]["W0_M0"]
    assert v["ctx"]==meta["ctx"]["old"] and v["ctx"][:5]==v["o"]["starts"]
    ref=blind18.read(parent.m.B/d["lane"]/(k+".json"),d["meta"])["outside"]
    assert v["first"]==ref["first"] and ref["output"]["CTX/5"]==v["o"]
    assert d0[k]["centers"]==d["centers"] and d0[k]["p0"]==v["case"]["anchors"]
    n=old["n"]
    assert n==d["n"]==v["case"]["n"]
    loc.ctx_windows(n,v["o"]["marks"],v["o"]["starts"])
    a=arrays(OLD/"render"/(k+".npz"),old["raster"])["x"]
    assert a.shape==(n,) and a.dtype==np.float64 and np.isfinite(a).all()
    assert digest(a)==old["signal"]==b.cfg["inputs"][k]["x"]
    y,w,x=parent.m.arrays(k,d)
    hist=arrays(OLD/"historical"/(k+".npz"),old["tracks"])
    assert digest(hist["J14"])==old["pins"]["J14"]==b.cfg["inputs"][k]["j"]
    baseline={arm:x[arm] for arm in ("M2","J14")}
    assert all(digest(t)==old["pins"][arm] for arm,t in baseline.items())
    receipt=load(OLD/"rank"/(k+".json"),ledger["files"][k])
    assert receipt["truth"]==d["truth"] and receipt["pin"]==b.pin and receipt["key"]==k
    assert max(receipt["data"]["errors"].values())<=1e-9
    past=b.scores20(k)
    assert all(receipt["data"]["values"][name]==past["values"][name] for name in parent.OLD)
    prior=load(OLD/"alarm"/(k+".json"),alarms[k])["data"]
    test=alarm21.analyze(y.astype(bool),d["centers"],baseline,prior["alarm"])
    assert all(prior["trace"][u]==z for u,z in test["trace"].items())
    assert prior["trace"]["Bi/0.1/M2"]["boxes"]==v["case"]["boxes"]
    rec=load(OLD/"g21"/(k+".json"),gpu[k])
    assert rec["parent"]==old["signal"] and rec["unit"]==k and rec["job"]==[k,None]
    with np.load(OLD/"g21"/(k+".npz"),allow_pickle=False) as z:
        for width in s.GLOBAL:
            t=z[f"t{width}"]
            assert np.array_equal(t,bg.axes(n,width)[0])
            q=z[f"w{width}_l4"]
            assert q.shape==(len(t),15,30) and q.dtype==np.float32 and np.isfinite(q).all()
            assert digest(q)==rec["log"]["bank"][str(width)]["4"]
    if k in b.repeat:
        replay=archive21.compute("global",rec,arrays(OLD/"g21"/(k+".npz"),rec["out"]))
        assert digest(replay["P21"])==b.vis[k]["fields"]["P21"]
    return dict(n=n,geometry=old["geometry"],signal=old["signal"],tracks=old["tracks"],
                j=old["pins"]["J14"],d0=legal.digest(["D0",blind18.D0,d["centers"]]),
                energy=rec["out"],gpu=gpu[k],extra=[loc.zoom_start(t,n) for t in v["ctx"][5:]])

def run(workers):
    global b,d0,ledger,alarms,gpu
    env()
    assert sha(OLD/"run_record_v1/FINAL.sha256")==ARCHIVE
    assert sha(P/"night22_parent1.log")=="7b874039bdd5e77d52fffda9e1ad95262c08c551f9528c91553a2776e8f9a8f4"
    assert sha(R/"plan2/night22_plan_v1.zip")==ZIP
    with zipfile.ZipFile(R/"plan2/night22_plan_v1.zip") as z:
        assert len(z.namelist())==len(set(z.namelist()))==16 and not z.testzip()
        assert all((P/k).read_bytes()==z.read(k) for k in z.namelist())
    prior=(R/"prior_check.txt").read_text()
    expected=(PLAN/"verified.txt").read_text()
    pattern=r"(?<![a-zA-Z0-9_])-?\d+\.\d+(?:e[+-]?\d+)?"
    assert re.sub(pattern,"_",prior)==re.sub(pattern,"_",expected)
    err=max(abs(float(x)-float(y)) for x,y in zip(re.findall(pattern,prior),re.findall(pattern,expected)))
    assert err<=1e-12 and "PASS (public aggregates and algebra only)" in prior
    assert "Ran 7 tests" in (R/"prototype1.log").read_text() and (R/"prototype1.log").read_text().endswith("OK\n")
    audit=load(OLD/"public2/audit.json",AUDIT)
    assert all(sha(OLD/f)==h for f,h in audit["code"].items())
    assert shutil.disk_usage(H).free>120_000_000_000
    b=parent.Batch(audit["s2"])
    ledger=load(OLD/"ledger.json",audit["ledger"])
    alarms=load(OLD/"alarm/done.json",audit["books"]["alarm"])["files"]
    d0=load(blind18.H/"d0.json",blind18.D0)
    gpu=load(OLD/"g21/done.json",b.op21["books"]["g21"])["files"]
    assert set(gpu)==set(b.keys)==set(alarms)==set(ledger["files"]) and len(gpu)==870
    pin=batch("preflight",AUDIT,sorted(b.keys,key=lambda k:-b.items[k]["n"]),workers,inspect,False)
    rows=load(H/"preflight/done.json",pin)["files"]
    assert sum(len(r["extra"]) for r in rows.values())==4318
    (H/"blind").mkdir(exist_ok=True)
    index=check(H/"blind/index.json",rows)
    tuning=check(H/"context_keys.json",sorted(b.keys[i] for i in b.panels["Tuning48"]))
    print("P22",write(H/"P22.json",dict(utc=time.time(),preflight=pin,index=index,tuning=tuning,
          prior=sha(R/"prior_check.txt"),err=err,books=b.op21["books"],d0=blind18.D0,keys=audit["keys"],
          sample=sha(OLD/"render/sample.json"),render=b.host["index"],code=sha(__file__))))

if __name__=="__main__":
    run(*sys.argv[1:])

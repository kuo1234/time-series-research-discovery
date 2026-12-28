"""Anonymous timing, support and lineage summaries from complete private ledgers."""
import time,sys,os,json
from pathlib import Path
from collections import Counter,defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from blind19 import H,LAYERS,NEW,read,digest,sha,axes,scene,np


def fingerprint(seq):
    return digest(json.dumps(seq,sort_keys=True,separators=(",",":")).encode())


def receipts(report,ledger,pin,name):
    from report19 import head,DIAG,totals
    b=report.batch
    blind=read(H/"blind.json",b.op["s1"])
    gpu=read(H/"gpu.json",blind["gpu"])
    cfg=report.cfg
    counts=Counter()
    costs=Counter()
    disk=0
    summary={}
    times=report.tables["cost"]
    checks=report.tables["blind_checks"]
    receipts=[read(H/"receipts"/(k+".json"),gpu["receipts"][k]) for k in b.keys]
    for w in scene.WIDTHS:
        rows=[r["scales"][str(w)] for r in receipts if str(w) in r["scales"]]
        count=sum(r["count"] for r in rows)
        assert count==cfg["counts"][str(w)]
        tails=[d["n"]%(w//2) for d in cfg["inputs"].values() if d["n"]>=w*12.5]
        summary[str(w)]=dict(images=count,files=len(rows),skipped=870-len(rows),tail_points=sum(tails),
                tail_files=sum(v>0 for v in tails),raw_bytes=count*896*12,
                axes=fingerprint([r["axis"] for r in rows]),raster=fingerprint([r["raster"] for r in rows]),
                layers={str(l):fingerprint([r["cls"][str(l)] for r in rows]) for l in LAYERS})
        times.append(dict(head("All870","G19",len(rows),"frozen","GPU",str(w)),unit="scale_seconds",
                     seconds=sum(r["seconds"] for r in rows),images=count,workers=1))
        for l,v in gpu["check"].items():
            if w==60:
                checks.append(dict(head("All870","L"+l,32,"batch7","GPU","batch32"),**v,hook_errors=0))
    for k in b.keys:
        counts[len(list(axes(b.items[k]["n"])))]+=1
        disk+=(H/"frames"/(k+".npz")).stat().st_size
    support=np.array([blind["files"][k]["support"] for k in b.keys])
    for p,ix in report.panels.items():
        for a in NEW:
            checks.append(dict(head(p,a,len(ix),"reverse","CPU","replay"),byte_errors=0,
                       points=support[ix].sum(),abstain=support[ix,0].sum(),
                       constant=sum(report.rank[i]["constant"][a] for i in ix)))
    for key,seconds in report.cost.items():
        times.append(dict(head("All870",key,870,"legacy","CPU","check"),unit="file_seconds",seconds=seconds))
    for a,start,end,n in (("G19",gpu["start"],gpu["utc"],1),("R19",blind["start"],blind["utc"],12)):
        times.append(dict(head("All870",a,870,"freeze","GPU" if a=="G19" else "CPU","all"),
                          unit="elapsed",seconds=end-start,workers=n))
    costs=totals(r["cost"] for r in report.rank)
    devices=defaultdict(set)
    for r in report.rank:
        for i,h in r["peers"].items():
            devices[i].add(h)
    assert all(len(v)==1 for v in devices.values())
    for i in sorted(devices):
        fresh=costs.get(i+"_fresh",0)
        repeat=costs.get(i+"_repeat",0)
        times.append(dict(head("All870","N19_"+i,fresh+repeat,"VP4","CPU","native"),
                          unit="job_seconds",fresh=fresh,repeat=repeat,seconds=costs[i+"_seconds"]))
    frames=dict(scales=summary,by_count={str(i):counts[i] for i in range(4)},disk=disk,
        images=sum(r["images"] for r in summary.values()),peak=gpu["peak"],device=gpu["device"],
        torch=gpu["torch"],open_clip=gpu["clip"],restored=gpu["restored"],
        support=support.sum(0).tolist(),curves=fingerprint([b.blind[k]["digest"] for k in b.keys]))
    hashes=report.write(name)
    for f in ("tie","overlap","transfer","diagnostics","strata"):
        assert sha(H/"dpreview1"/(f+".csv"))==hashes[f+".csv"]
    dest=H/name
    def write(file,obj):
        with (dest/file).open("x") as out:
            json.dump(obj,out,indent=2,sort_keys=True,allow_nan=False)
            out.write("\n")
        return sha(dest/file)
    hashes["frames.json"]=write("frames.json",frames)
    record=dict(s0=b.op["s0"],s1=b.op["s1"],s2=b.pin,gpu=blind["gpu"],d19=DIAG,work=ledger["work"],ledger=pin,
                parent=cfg["parent"],plan=cfg["revision"],legacy=cfg["ledger"],method=cfg["method"],
                counts=dict(files=len(b.keys),arms=40,repeats=len(b.repeat),jobs=len(read(H/"work.json",ledger["work"])["jobs"])),
                utc=dict(s0=cfg["utc"],gpu=gpu["utc"],s1=blind["utc"],s2=b.op["utc"],ledger=ledger["utc"],report=time.time()),
                eval=cfg["evaluator"],environments={i:next(iter(v)) for i,v in devices.items()},
                max_rank_drift=max(max(r["drift"].values()) for r in report.rank),tables=hashes,
                code={path.name:sha(path) for path in (H/n for n in (
                    "alarm19.py","blind19.py","diagnose19.py","freeze19.py","gpu19.py","isolated19.py",
                    "native19.py","open19.py","rank19.py","report19.py","receipts19.py","tests19.py"))})
    print("AUDIT",write("audit.json",record))

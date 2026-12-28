"""Anonymous timing, support and lineage summaries from complete private ledgers."""
import time,sys,os,json
from pathlib import Path
from collections import Counter,defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from blind19 import H,LAYERS,NEW,read,digest,sha,axes,scene,np
import cache19


def fingerprint(seq):
    return digest(json.dumps(seq,sort_keys=True,separators=(",",":")).encode())


def hardware(receipts,gpu,peer,plan,probe,checks,times):
    from report19 import head
    for device,env in (("host",gpu),("peer",plan["env"])):
        for l,v in env["check"].items():
            checks.append(dict(head("All870","L"+l,32,"batch7","GPU","batch32"),
                               device=device,**v,hook_errors=0))
        for w,r in cache19.by_scale(receipts,device).items():
            times.append(dict(head("All870","G19_"+device,r["files"],"frozen","GPU",w),
                              unit="scale_seconds",workers=1,**r))
    times.append(dict(head("All870","G19_peer",len(peer["files"]),"freeze","GPU","all"),
                      unit="elapsed",seconds=peer["utc"]-peer["start"],workers=1))
    for r in probe["checks"]:
        checks.append(dict(head("All870","L"+str(r["layer"]),r["frames"],"host","GPU","cross_device"),
                           device="peer",hook_errors=0,**r))


def receipts(report,ledger,pin,name):
    from report19 import head,DIAG,totals
    b=report.batch
    blind=read(H/"blind.json",b.op["s1"])
    gpu=read(H/"gpu.json",blind["gpu"])
    cfg=report.cfg
    control_pin="fefc114d1dc8093cc5b1beec557a86d9aa099626cd9c0c59c66ecfcb59f5ee52"
    control=read(H/"curves/control19.json",control_pin)
    assert control["s0"]==b.op["s0"]
    index_pin=cache19.build(blind["gpu"])
    index=cache19.load(index_pin)
    plan=read(H/"peer_plan.json",index["plan"])
    peer=read(H/"peer_done.json",index["peer"])
    probe=read(H/"peer_probe.json",plan["probe"])
    counts=Counter()
    disk=0
    physical={}
    summary={}
    times=report.tables["cost"]
    checks=report.tables["blind_checks"]
    checks.append(dict(head("All870","J_RANK",870,"J14","CPU","normalization"),**control["counts"]))
    receipts=[read(H/"receipts"/(k+".json"),gpu["receipts"][k]) for k in b.keys]
    hardware(receipts,gpu,peer,plan,probe,checks,times)
    for w in scene.WIDTHS:
        rows=[r["scales"][str(w)] for r in receipts if str(w) in r["scales"]]
        count=sum(r["count"] for r in rows)
        assert count==cfg["counts"][str(w)]
        tails=[d["n"]%(w//2) for d in cfg["inputs"].values() if d["n"]>=w*12.5]
        summary[str(w)]=dict(images=count,files=len(rows),skipped=870-len(rows),tail_points=sum(tails),
                tail_files=sum(v>0 for v in tails),raw_bytes=count*896*12,
                axes=fingerprint([r["axis"] for r in rows]),raster=fingerprint([r["raster"] for r in rows]),
                layers={str(l):fingerprint([r["cls"][str(l)] for r in rows]) for l in LAYERS})
    for k in b.keys:
        counts[len(list(axes(b.items[k]["n"])))]+=1
        st=(H/"frames"/(k+".npz")).stat()
        disk+=st.st_size
        physical[st.st_dev,st.st_ino]=st.st_blocks*512
    support=np.array([blind["files"][k]["support"] for k in b.keys])
    for p,ix in report.panels.items():
        for a in NEW:
            checks.append(dict(head(p,a,len(ix),"reverse","CPU","replay"),byte_errors=0,
                       points=support[ix].sum(),abstain=support[ix,0].sum(),
                       constant=sum(report.rank[i]["constant"][a] for i in ix)))
    for key,seconds in report.cost.items():
        times.append(dict(head("All870",key,870,"legacy","CPU","check"),unit="file_seconds",seconds=seconds))
    for a,start,end,n in (("G19",gpu["start"],gpu["utc"],2),("R19",blind["start"],blind["utc"],12)):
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
        recipe=index["recipe"],signals=len(index["signals"]),allocated=sum(physical.values()),
        unique_files=len(physical),peer=dict(peak=peer["peak"],planned=len(plan["keys"]),
            **{k:v for k,v in plan["env"].items() if k!="check"}),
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
    overshoot=Counter(a for row in report.rank for a,v in row["values"].items() if v["AP"]>1)
    assert overshoot=={"F19":1}
    record=dict(s0=b.op["s0"],s1=b.op["s1"],s2=b.pin,gpu=blind["gpu"],d19=DIAG,work=ledger["work"],ledger=pin,
                 ap_one_ulp=overshoot,
                cache_index=index_pin,peer_plan=index["plan"],peer_done=index["peer"],peer_probe=plan["probe"],
                normalization=control_pin,
                parent=cfg["parent"],plan=cfg["revision"],legacy=cfg["ledger"],method=cfg["method"],
                counts=dict(files=len(b.keys),arms=40,repeats=len(b.repeat),jobs=len(read(H/"work.json",ledger["work"])["jobs"])),
                utc=dict(s0=cfg["utc"],gpu=gpu["utc"],s1=blind["utc"],s2=b.op["utc"],ledger=ledger["utc"],report=time.time()),
                eval=cfg["evaluator"],environments={i:next(iter(v)) for i,v in devices.items()},
                max_rank_drift=max(max(r["drift"].values()) for r in report.rank),tables=hashes,
                code={path.name:sha(path) for path in (H/n for n in (
                    "alarm19.py","blind19.py","diagnose19.py","freeze19.py","gpu19.py","isolated19.py",
                    "native19.py","open19.py","rank19.py","report19.py","receipts19.py","tests19.py",
                    "cache19.py","test_cache19.py","scene_host.py","scene_peer.py","control19.py","test_ap19.py"))})
    print("AUDIT",write("audit.json",record))

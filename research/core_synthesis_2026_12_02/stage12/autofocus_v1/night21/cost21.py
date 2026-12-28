"""Aggregate private cost receipts without publishing file identifiers or predictions."""
from pathlib import Path
from collections import Counter,defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from report21 import H,S0,head,load,sha,totals
from seals21 import LANES,BOOKS

def usage(stage,folder,book,device,tables):
    frames=defaultdict(Counter)
    vram=cpu=bytes0=0
    def add(tag,n):
        frames[tag].update(batches=1,real=n,pad=32-n,slots=32)
    for unit,pin in book["files"].items():
        path=H/folder/(unit+".json")
        r=load(path,pin)
        bytes0+=path.stat().st_size+r["size"]
        vram=max(vram,r["vram"])
        cpu+=r["cpu"]
        log=r["log"]
        if stage=="global":
            for w in ("60","240","960"):
                for block in log[w]["blocks"]:
                    add(w,block["real"])
        elif stage in ("z0","z1"):
            add("zoom_15_30_60",log["real"]["real"])
            add("redraw60",log["control"]["real"])
        elif stage=="phase":
            for tag,block in log.items():
                add(tag,block["real"])
        else:
            for tag,blocks in log.items():
                for block in blocks:
                    add(tag,block["real"])
    if stage=="global":
        assert sum(c["real"] for c in frames.values())==1475678
        assert sum(c["batches"] for c in frames.values())==47505
    rows=len(book["files"])
    h=head("Synthetic" if stage.startswith("synth") else "Extremes42" if stage=="phase" else "All870",
           stage,rows,device,"GPU","extract")
    for tag,stats in frames.items():
        fields=stats if tag!="zoom_15_30_60" else dict(stats,w15=15*rows,w30=7*rows,w60=3*rows)
        tables["frames"].append(dict(h,stream=tag,**fields))
    # Warmup, white reference and representative repeat are not production frames.
    extra=4 if stage in ("z0","z1") else 0 if stage=="phase" else 1
    tables["cost"].append(dict(h,seconds=book["utc"]-book["start"],cpu=cpu,bytes=bytes0,vram=vram,
        warmup=32,white=32,probe_slots=32*extra,**totals(frames.values())))

def compute(b,books,rank,tables):
    cfg=load(H/"freeze.json",S0)
    host=b.host
    tables["cost"].append(dict(head("All870","setup",870,"CPU","host","verify"),
        seconds=host["utc"]-host["start"],cpu=host["cpu"],rss_kib=host["rss"]))
    for f,stage in LANES.items():
        book=load(H/f/"done.json",b.op21["books"][f])
        usage(stage,f,book,"RTX3070" if stage.startswith("synth") else "GB10",tables)
    for f in [*(g+"_read" for g in LANES),*BOOKS]:
        book=load(H/f/"done.json",b.op21["books"][f])
        panel="Synthetic" if f in ("peer21_read","local21_read") else "Extremes42" if f=="phase21_read" else "All870"
        h=head(panel,f,len(book["files"]),"CPU","host","replay")
        tables["cost"].append(dict(h,seconds=book["utc"]-book["start"],cpu=book["cpu"],rss_kib=book["rss"],
              bytes=sum(p.stat().st_size for p in (H/f).iterdir() if p.is_file())))
        tables["blind_checks"].append(dict(h,check="byte_replay",checked=len(book["files"]),failed=0))
    syn=books["synthetic"]
    shards=[load(H/"synthetic"/(k+".json"),h) for k,h in syn["files"].items()]
    tables["cost"].append(dict(head("Synthetic","fixtures",12600,"CPU","host","ledger"),
        seconds=syn["utc"]-syn["start"],cpu=sum(r["cpu"] for r in shards),rss_kib=max(r["rss"] for r in shards),
        bytes=sum(p.stat().st_size for p in (H/"synthetic").glob("*.json"))))
    for i,f in enumerate(("smoke2/done.json","run_record_v1/peer_smoke.json")):
        probe=load(H/f,cfg["probes"][i])
        device=probe["device"]["gpu"]
        for tag,v in probe["test"]["batch"].items():
            tables["blind_checks"].append(dict(head("Probe",tag,1,device,"GPU","layout"),
                check="batch",slow=probe["test"]["slow"][tag.split("/")[1]],**v))
        for w,r in probe["longest"].items():
            tables["cost"].append(dict(head("Probe","W"+w,1,device,"GPU","longest"),
                seconds=r["wall"],io=r["io"],rss_kib=r["rss"],vram=r["vram"],bytes=r["size"],real=r["frames"]))
    costs=totals(r["cost"] for r in rank)
    for j in range(3):
        fresh=costs.get(f"{j}_fresh",0)
        repeat=costs.get(f"{j}_repeat",0)
        tables["cost"].append(dict(head("All870","endpoint"+str(j),fresh+repeat,"CPU","VP4","native"),
            task_seconds=costs.get(f"{j}_seconds",0.),fresh=fresh,repeat=repeat))
    for name,number in (("historical",40020),("fresh",sum(costs.get(f"{j}_fresh",0) for j in range(3))),
                        ("shared",sum(len(r["shared"]) for r in rank)),("independent",630)):
        tables["cache"].append(dict(head("All870",name,870,"native","NONE","accounting"),receipts=number))
    for name,n in b.op21["counts"].items():
        tables["cache"].append(dict(head("Synthetic" if name in ("peer21","local21") else
            "Extremes42" if name=="phase21" else "All870",name,n,"S1","sealed","units"),receipts=n))

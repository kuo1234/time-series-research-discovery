"""Check final receipts against the validated preview tables and export aggregate metadata."""
import csv,json,sys,hashlib,subprocess
from collections import Counter,defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from bind17 import H,read,s,NEW,OLD
import score17 as m


def audit(dest,pin):
    out=H/dest
    led=read(H/(dest+"_ledger.json"),pin)
    opened=read(H/"opened.json",led["pin"])
    freeze=read(H/"freeze_public.json",opened["public"])
    assert freeze["utc"]<=opened["announcement"]<opened["utc"]
    for name,h in led["tables"].items():
        s.check(out/name,h)
    checks={}
    for prior,h,fields in (
        ("preview_alarm","bfd3485b2aecb8e5056f260993370af754bf3a1ba02b548a43cdf5c7b92129b4","alarm f1_source peak_cross"),
        ("preview_loc2","bb172347db1921d58c5af1fb45b7dfcbae97d1d1631f24f21614458001a52097","outside swap dense capacity")):
        preview=read(H/(prior+"_ledger.json"),h)
        for job,files in preview["files"].items():
            assert led["files"][job]==files
        for name in fields.split():
            file=name+".csv"
            assert led["tables"][file]==preview["tables"][file]
            checks[name]=True
    counts=defaultdict(Counter)
    elapsed=defaultdict(float)
    peak_seconds=defaultdict(float)
    environments=defaultdict(set)
    items=m.setup(led["pin"])
    assert set(led["files"])==set("alarm native repeat oracle locate capacity".split())
    for job,files in led["files"].items():
        assert set(files)=={k for k,d in items.items() if job!="repeat" or "repeat" in d}
        for k,h in files.items():
            r=read(H/job/(k+".json"),h)
            assert r["pin"]==led["pin"] and r["key"]==k and r["truth"]==items[k]["truth"]
            group=job if "peer" not in r else job+"_peer"+str(r["peer"])
            if "peer" in r:
                assert r["peer_code"]==s.digest(H/"peer17.py")
                environments[group].add(r["environment"])
            elapsed[group]+=r["seconds"]
            peak_seconds[group]=max(peak_seconds[group],r["seconds"])
            c=counts[group]
            c["files"]+=1
            if job=="native":
                seen={}
                for a,v in r["data"].items():
                    h=v["curve"]
                    if h in seen:
                        assert seen[h]==(v["metrics"],v["opt"])
                    seen[h]=v["metrics"],v["opt"]
                    c[v["state"]]+=1
                    c["opt_"+v["independent"]]+=1
                c["distinct"]+=len(seen)
                assert tuple(r["data"])==OLD+NEW
            if job=="repeat":
                assert tuple(r["data"])==tuple(reversed(OLD+NEW))
                for row in r["data"].values():
                    assert max(row.values())<=1e-9 and set(row)==m.cache.native_keys|{"independent"}
                c["uncached"]+=len(r["data"])
            if job=="oracle":
                for key,proof in r["data"]["led"]["A17"].items():
                    for f in ("raw","smooth","contact"):
                        assert proof[f]["guard"] and not proof[f]["lost_long"]
                        c["guards"]+=1
    assert all(len(v)==1 for v in environments.values())
    summary=sum(counts.values(),Counter())
    assert summary["legacy"]==14790 and summary["HIT"]+summary["MISS"]==6090
    assert summary["distinct"]==10975+summary["opt_new"] and summary["uncached"]==432
    assert summary["guards"]==870*12
    raw=subprocess.check_output([sys.executable,"-B",str(H.parent/"night17_plan/stats17.py"),str(out/"cluster.csv")])
    assert json.loads(raw)==json.loads((out/"cluster_check.json").read_bytes())
    result=dict(ledger=pin,opened=led["pin"],freeze=opened["public"],utc=opened["utc"],
                announcement=opened["announcement"],tables=led["tables"],counts=counts,
                elapsed_file_sum_s=elapsed,slowest_file_s=peak_seconds,preview=checks,
                source_stats=True,rank_reverse=870,loc_reverse=870,
                peer_environments={k:sorted(v) for k,v in environments.items()})
    print("AUDIT",s.save(H/(dest+"_audit.json"),result),dict(summary))


if __name__=="__main__":
    assert __debug__
    audit(*sys.argv[1:])

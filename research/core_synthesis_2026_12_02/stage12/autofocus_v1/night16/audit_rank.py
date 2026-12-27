"""Read-only lab audit of the final public numbers against private paired records."""
from pathlib import Path
import sys
from collections import Counter
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from verify_public import read,rank
from native16 import HERE,io,opened,prev,NAMES,PRIOR_CHECKS,ROOT,require
from stats16 import paired


def run(dest,pin):
    import opening14 as op
    import score14,rankwork,cache
    receipt = io.read(HERE/(dest+"_ledger.json"),pin)
    lanes = opened(receipt["pin"])
    io.check(HERE/"report_rank.py",receipt["report"])
    out = HERE/dest
    for name,h in receipt["tables"].items():
        io.check(out/name,h)
    rank(out)
    book = op.load(prev.BOOK)
    keys = sorted(k for k,r in book["rows"].items() if not r["clean"])
    sources = [book["rows"][k]["source"] for k in keys]
    prior = io.read(ROOT/"night15/opt_checks.json",PRIOR_CHECKS)
    files = io.read(HERE/"rank/sealed.json",lanes["rank"])["files"]
    records,counts = [],Counter()
    for k in keys:
        r = io.read(HERE/f"native/{k}.json",receipt["files"][k])
        require(r["opened"]==receipt["pin"] and r["pin"]==lanes["rank"],"provenance")
        distinct = {}
        with np.load(io.check(HERE/f"rank/{k}.npz",files[k]["pred"])) as z:
            for a in NAMES:
                info = r["data"][a]
                digest = cache.digest(z[a])
                require(digest==info["curve"] and abs(info["metrics"]["VUS-PR"]-info["opt"])<=1e-9,"metric")
                name = f"{k}_{digest}.check"
                if digest in distinct:
                    require(distinct[digest]==(info["opt"],info["metrics"]),"same curve")
                    label = "shared"
                elif name in prior:
                    label = "historical"
                    require(io.read(ROOT/"night15/native"/name,prior[name])["vus"]==info["opt"],"reuse")
                else:
                    label = "new"
                require(label==info["independent"],"opt status")
                counts.update([label,info["state"]])
                distinct[digest] = (info["opt"],info["metrics"])
        records.append(r["data"])
    for r in read(out,"official_metrics"):
        for f in cache.native_keys:
            require(abs(float(r[f])-np.mean([d[r["arm"]]["metrics"][f] for d in records]))<1e-12,f)
    main = io.read(HERE/"review/run/private/main.json",receipt["review"])
    hits = 0
    for r in read(out,"source_ci"):
        a,b,f = (r[t] for t in ("arm","reference","metric"))
        if a in NAMES and b in (*NAMES,"absolute"):
            x = [d[a]["metrics"][f]-(0 if b=="absolute" else d[b]["metrics"][f]) for d in records]
        elif a in ("B16","CTX_C16"):
            x = [main[k][a][f]-main[k][b][f] for k in keys]
        else:
            continue
        stats = paired(x,sources,int(r["direction"]))
        for key,value in stats.items():
            if key!="status" and value is not None:
                require(abs(float(r["delta" if key=="mean" else key])-value)<1e-10,key)
        hits += 1
    print("AUDITED",len(keys)*len(NAMES),dict(counts),"paired",hits)


if __name__=="__main__":
    run(*sys.argv[1:])

"""Read sealed B rows and additional controls only after opening."""
from collections import Counter, defaultdict
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from native15 import io, opened, s
from analysis15 import cluster, family, stats, head, save


def diagnostic(block, rows, aggregate, shifts):
    z = aggregate[block]
    z["queries"] += len(rows)
    for row in rows:
        if not row:
            continue
        z["replayed"] += row["audit"]
        matched = "shuffle" in row
        clean = "clean" in row
        z["both"] += int(matched and clean)
        z["lost"] += int(matched and not clean)
        z["gain"] += int(clean and not matched)
        z["matched"] += int(matched)
        z["clean"] += int(clean)
        z["clean_cost"] += row["clean_cost"]
        z["changed"] += row["changed"]
        for name,total in row.get("errors",{}).items():
            z[name+"_D"] += total
        for h, cells in enumerate(row["h"]):
            shifts[block][h] += cells


def run(pin):
    pub,_ = opened(pin)
    import opening14 as op
    book = op.load(s.BOOK)
    main = io.read(HERE/"boxes/sealed.json",pub["boxes"])["files"]
    extra = io.read(HERE/"extra.json",pub["extra"])
    aggregate = defaultdict(Counter)
    shifts = defaultdict(lambda:np.zeros((15,7)))
    first,more = defaultdict(list),defaultdict(list)
    sources = []
    views = 0
    for k,_,y,meta,_,_ in op.cases(book):
        row = book["rows"][k]
        if row["clean"]:
            continue
        p = io.read(HERE/f"boxes/{k}.json",main[k]["meta"])
        shard,h = extra[k]
        x = io.read(HERE/f"controls{shard}/{k}.json",h)
        assert x["primary"] == main[k]["meta"]
        sources.append(row["source"])
        views += x["views"]
        for block in ("first","extra"):
            diagnostic(block,x[block]["audits"],aggregate,shifts)
        diagnostic("probes",x["probes"],aggregate,shifts)
        orig = s.reviews(y,p,op.blind(book,k))
        assert not orig["empty_file"]
        for name,a in orig["arms"].items():
            first[name].append(a)
        # Evaluate supplemental orders without altering the primary receipts.
        for name,order in x["first"]["orders"].items():
            idx = order[0]
            r = p["rows"][idx]
            a,b,l,t = r["a"],r["b"],r["start"],r["p"]
            win = y[l:l+61]
            first[name].append(dict(window=bool(win.any()),normal=int((~win).sum()),
                  box=bool(y[a:b].any()),inside=bool(y[max(a,l):min(b,l+61)].any()),
                  point=bool(y[t]),changed=idx!=p["orders"]["PEAK"][0]))
        expanded = dict(p["outside"],output={**p["outside"]["output"],**x["output"]})
        for name,a in s.supplement(y,expanded,meta).items():
            more[name].append(a)
    assert len(sources)==350
    cl = cluster(sources)
    summary,tests = [],[]
    for name,rows in first.items():
        summary.append(dict(head(name,"PEAK","first"),**{m:sum(r[m] for r in rows)
                            for m in ("window","box","inside","point","changed","normal")}))
    for name,rows in more.items():
        arm,count = name.split("/")
        summary.append(dict(head(arm,"CTX",f"K{count}"),single=sum(r["events"][0] for r in rows),
                       events=sum(sum(r["events"]) for r in rows),lost_long=sum(r["lost"][2] for r in rows),
                       **{m:sum(r[m] for r in rows) for m in ("sent","empty","single_windows","normal")}))
    for label,arms,values in [
            ("first","SAME RANDOM MISPAIR EARLY MEDIAN MINUS_G FLANK SCORE shuffle clean",
             {a:np.array([int(r["window"]) for r in rows]) for a,rows in first.items()}),
            ("extra","SAME RANDOM MISPAIR SCORE shuffle clean",
             {a.split("/")[0]:np.array([r["events"][0] for r in rows]) for a,rows in more.items()
              if a.endswith("/5")})]:
        group = [dict(head("CROSS",a,label),**stats(cl,values["CROSS"]-values[a])) for a in arms.split()]
        family(group,label)
        tests.extend(group)
    diag,by_h = [],[]
    for name,z in aggregate.items():
        n = 6*z["matched"]
        assert shifts[name][:,1].sum() == n and z["matched"]-z["lost"]+z["gain"] == z["clean"]
        diag.append(dict(head("CROSS","clean",name), views=views, pairs=n,
                    **{k:(v/n if k.endswith("_D") and n else v) for k,v in z.items()}))
        for h,(total,chosen,legal,cross,same,flank,miss) in enumerate(shifts[name]):
            by_h.append(dict(head("CROSS","SAME",name,n=int(chosen)), h=h-7,
                    candidates=int(total),legal=int(legal),cross_sum=cross,same_sum=same,
                    side_sum=flank,mispaired_sum=miss))
    dest = HERE/"extra_pub"
    dest.mkdir()
    for name,rows in dict(controls=summary, b_holm=tests, flank_check=diag, shifts=by_h).items():
        path = dest/f"{name}.csv"
        save(path,rows)
        print(path.name, len(rows), io.sha(path))


if __name__ == "__main__":
    run(sys.argv[1])

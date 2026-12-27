"""Authorized score host only. Require published R, outside and X0 commitments."""
import argparse
import json
import os
from pathlib import Path
import re
import resource
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRED = "a0d75e2940354e9b711d78ea2828ac7b6742214e289f6afa9bd6046824aa6519"


def arguments():
    p = argparse.ArgumentParser()
    for lane in ("rank","outside","controls"):
        p.add_argument("--"+lane,default=HERE.parent/lane,type=Path)
        p.add_argument("--"+lane+"-pin",required=True)
    p.add_argument("--announcement",required=True)
    p.add_argument("--out",default="run")
    a = p.parse_args()
    if not (__debug__ and Path.cwd().resolve()==ROOT/"night14" and os.getenv("NUMPY_MADVISE_HUGEPAGE")=="0"
            and re.fullmatch(r"https://\S+",a.announcement)
            and re.fullmatch("[a-zA-Z][a-zA-Z0-9_-]*",a.out)
            and all(re.fullmatch("[a-f0-9]{64}",h) for h in (a.rank_pin,a.outside_pin,a.controls_pin))):
        p.error("need lab working directory, environment, announcement URL, valid pins and fresh run name")
    return a


def opened(a,private):
    import numpy as np
    import review_cases as rc
    from base16 import io,require
    from seal16 import verify,code
    from score16 import check_aliases,prev
    from rel16 import handoff

    cache = ROOT/"night11"
    manifest = io.blind(cache)
    rank = verify(a.rank,a.rank_pin,"rank",manifest)
    files = verify(a.outside,a.outside_pin,"outside",manifest)
    seal = io.read(a.outside/"sealed.json",a.outside_pin)
    require(io.read(a.outside/"freeze.json",seal["freeze"])["at"]<=seal["at"]<=time.time(),"seal order")
    xc = io.read(a.controls/"sealed.json",a.controls_pin)
    cfg = io.read(a.controls/"freeze.json",xc["freeze"])
    require(cfg["lane"]=="controls" and not cfg["smoke"] and xc["replayed"]==396
            and cfg["n11"]==io.N11 and cfg["n14"]==io.N14 and cfg["code"]==code()
            and cfg["at"]<=xc["at"]<=time.time(),"X0 seal")
    io.check(HERE.parent/"controls.py",cfg["driver"])
    controls = xc["files"]
    require(set(controls)==set(files),"X0 roster")
    for folder,rows in ((a.outside,files),(a.controls,controls)):
        for key,pins in rows.items():
            io.check(folder/(key+".json"),pins["meta"])
    check_aliases(a.outside,files,"outside")
    check_aliases(a.controls,controls,"outside")
    sys.path.insert(0,str(Path.cwd()))
    import opening14 as op
    import score14
    import marks13
    book = op.load(prev.BOOK)
    links = io.read(cache/"links.json",prev.LINKS)
    origin = io.read(ROOT/"night10u"/"links.json",prev.ORIGIN)
    pilot = {j:k for k,(kind,j) in links.items() if kind=="night10"}
    pred = io.read(op.VP/"out"/"REAL_pred.json",PRED)["files"]
    seen,aliases = set(),set()
    main = {}
    for key,prior,y,meta,d0,_ in op.cases(book):
        start = time.process_time()
        row = book["rows"][key]
        require(key not in seen and row["blind"]==manifest[key],"alignment")
        seen.add(key)
        x = io.load(cache,key,manifest[key])
        plan = io.read(a.outside/(key+".json"),files[key]["meta"])
        control = io.read(a.controls/(key+".json"),controls[key]["meta"])
        extra = control["outside"]
        base = control["supply"]
        require(control["rank_meta"]==rank[key]["meta"] and extra["first"]==plan["first"]
                and all(plan[k]==z for k,z in base.items() if k!="output")
                and all(plan["output"][k]==z for k,z in base["output"].items()),"cross seal")
        require(handoff(x)==plan["handoff"] and np.array_equal(x["d"],op.curves(book,key)["M2"])
                and x["boxes"].tolist()==meta["boxes"] and len(y)==meta["short"]["n"],"fixed M2/P0")
        if not row["clean"]:
            parent = origin[links[key][1]]
            require(row["key"]==parent["key"] and parent["D"]==d0 and prior["source"]==row["source"]
                    and bool(prior["pilot"])==row["pilot"] and prior["outside"]==row["outside"],"origin")
            if parent["pilot"]:
                alias = pilot[parent["pilot"]]
                op.validate_alias(x,io.load(cache,alias,manifest[alias]))
                aliases.add(alias)
            windows,state = marks13.old_windows(row["key"],x,d0,pred)
            require(state=="ok" and [list(w) for w in windows]==row["windows"] and len(d0)==len(windows),"D0")
        else:
            require(not d0 and not y.any(),"clean")
        data = rc.score(y,x,plan,extra,d0,meta,op.extra(book,key))
        union = np.zeros(len(y),bool)
        for l,r in row.get("windows",[]):
            union[l:r] = True
        for (arm,k),z in data["outside"].items():
            spec = plan["output"].get(f"{arm}/{k}",extra["output"].get(f"{arm}/{k}",{}))
            ix = rc.positions(spec.get("starts",[]))
            z.update(d0_plus_paid=len(d0)+z["paid"],d0_window_union=int(union.sum())+len(ix)-int(union[ix].sum()))
        audit = op.baseline(y,meta["boxes"],d0)
        first = plan["first"]
        audit.update(windows_checked=int(not row["clean"]),peak_hit=int(first is not None and y[first:first+61].any()))
        data.update(audit=audit,source=row.get("source"),clean=row["clean"],pilot=row.get("pilot"),
                    outside_panel=row.get("outside"),cpu_seconds=time.process_time()-start)
        if not row["clean"]:
            main[key] = dict(source=row["source"],n=len(y),
                **{a:{m:data["outside"][a,5][m] for m in ("single","repeat_global")} for a in ("B16","CTX","CTX_C16")})
        with (private/(key+".json")).open("x") as stream:
            record = {t:{"/".join(map(str,k)):v for k,v in rows.items()} if isinstance(rows,dict) and t!="audit"
                      else rows for t,rows in data.items()}
            json.dump(record,stream,allow_nan=False,default=lambda v:v.item())
        yield data
        if len(seen)%25==0:
            print("review processed",len(seen),flush=True)
    require(len(main)==350 and len(aliases)==30 and not seen&aliases and seen|aliases==set(files),"roster")
    io.check(a.controls/"sealed.json",a.controls_pin)
    verify(a.outside,a.outside_pin,"outside",manifest)
    io.save(private/"main.json",main)


def main():
    a = arguments()
    os.umask(0o077)
    start,clock = time.process_time(),time.monotonic()
    root = HERE/a.out
    root.mkdir()
    private = root/"private"
    private.mkdir()
    (private/"opening.json").write_text(json.dumps(dict(at=time.time(),announcement=a.announcement,
        rank=a.rank_pin,outside=a.outside_pin,controls=a.controls_pin)))
    sys.path.insert(0,str(HERE))
    import review_tables
    import verify_review
    cases = list(opened(a,private))
    out = review_tables.tables(cases)
    out["bc_audit"][0].update(cpu_seconds=time.process_time()-start,wall_seconds=time.monotonic()-clock,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,workers=1,highs_threads=1)
    stage = root/"staging"
    stage.mkdir()
    review_tables.write(stage,out)
    verify_review.verify(stage)
    stage.rename(root/"public")
    for row in out["bc_gate"]:
        print(row["test"],row["status"],row["reason"])


if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        import traceback
        for frame in traceback.extract_tb(exc.__traceback__):
            print(Path(frame.filename).name,frame.name,frame.lineno,file=sys.stderr)
        raise SystemExit("review halted: "+type(exc).__name__) from None

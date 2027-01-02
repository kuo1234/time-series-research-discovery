"""Authorized, post-publication score host entry point. Single process, aggregate output only."""
import argparse
import os
from pathlib import Path
import re
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRED = "a0d75e2940354e9b711d78ea2828ac7b6742214e289f6afa9bd6046824aa6519"


def output(pin, name):
    if not __debug__ or not re.fullmatch("[0-9a-f]{64}",pin) or not re.fullmatch("[a-zA-Z][a-zA-Z0-9_-]*",name):
        raise ValueError("invalid pin, destination, or disabled assertions")
    return HERE/name


def opened(pin):
    import numpy as np
    import review_cases as rc
    from score15 import io, aliases, LINKS, ORIGIN, BOOK
    boxes = HERE.parent/"boxes"
    cache = ROOT/"night11"
    manifest = io.blind(cache)
    files = io.verify(boxes,pin,"boxes",manifest)
    sealed = io.read(boxes/"sealed.json",pin)
    frozen = io.read(boxes/"freeze.json",sealed["freeze"])
    rc.require(frozen["at"]<=sealed["at"],"seal order")
    aliases(boxes,files,"boxes")
    import opening14 as op
    import marks13
    book = op.load(BOOK)
    links = io.read(cache/"links.json",LINKS)
    origin = io.read(ROOT/"night10u"/"links.json",ORIGIN)
    pilot = {j:k for k,(kind,j) in links.items() if kind=="night10"}
    pred = io.read(op.VP/"out"/"REAL_pred.json",PRED)["files"]
    seen,duplicates = set(),set()
    for k,prior,y,meta,d0,_ in op.cases(book):
        rec = book["rows"][k]
        rc.require(k not in seen and rec["blind"]==manifest[k],"alignment")
        seen.add(k)
        plan = io.read(boxes/(k+".json"),files[k]["meta"])
        x = io.load(cache,k,manifest[k])
        m2 = op.curves(book,k)["M2"]
        rc.require(np.array_equal(x["d"],m2) and
                   np.array_equal(rc.r.alarm(m2,True),rc.r.alarm(x["d"],True)),"M2 input regression")
        windows = []
        if not rec["clean"]:
            parent = origin[links[k][1]]
            rc.require(rec["key"]==parent["key"] and parent["D"]==d0 and
                       rec["source"]==prior["source"] and bool(prior["pilot"])==rec["pilot"] and
                       rec["outside"]==prior["outside"],"origin alignment")
            if parent["pilot"]:
                alias = pilot[parent["pilot"]]
                op.validate_alias(x,io.load(cache,alias,manifest[alias]))
                duplicates.add(alias)
            windows,state = marks13.old_windows(rec["key"],x,d0,pred)
            rc.require(state=="ok" and [list(pair) for pair in windows]==rec["windows"] and
                       len(d0)==len(windows),"historical center/window replay")
        data = rc.score(y,x,plan,d0,windows,meta,op.extra(book,k))
        m = data["veto"]["Bi","M2"]
        for field in ("boxes","empty","points","normal","short","long","single"):
            if field in prior["alarms"]["M2"]:
                rc.require(m[field]==prior["alarms"]["M2"][field],"M2 historical counts")
        if not rec["clean"]:
            for length in ("single","short","long"):
                rc.require(m["d0_"+length]==prior["reviews"]["L6"]["D_"+length],"D0 counts")
        else:
            rc.require(not d0 and not data["availability"]["B1","CROSS"]["embed"],"clean inputs")
        yield {field:rec.get(field) for field in ("clean","source","pilot","outside")},data
        if len(seen)%50==0:
            print("B processed",len(seen),flush=True)
    rc.require(len(duplicates)==30 and len(seen)==366 and not seen&duplicates and
               seen|duplicates==set(files),"alias coverage")
    io.verify(boxes,pin,"boxes",manifest)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--published",required=True,metavar="B_PIN")
    parser.add_argument("--out",default="aggregate")
    args = parser.parse_args()
    destination = output(args.published,args.out)
    if Path.cwd().resolve()!=ROOT/"night14" or destination.exists() or destination.is_symlink():
        raise ValueError("wrong score host directory or existing output")
    os.umask(0o077)
    sys.path[:0] = [str(HERE),str(Path.cwd())]
    import review_tables
    import verify_review
    cases = list(opened(args.published))
    tables = review_tables.tables(cases)
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        staging = Path(tmp)/"tables"
        staging.mkdir()
        review_tables.write(staging,tables)
        verify_review.verify(staging)
        staging.rename(destination)
    for row in tables["b_gate"]:
        print(row["policy"],row["status"],row["reason"])
    print("B verified",len(tables),"tables")


if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        # Never render paths, case identifiers, label coordinates or input values.
        import traceback
        for frame in traceback.extract_tb(exc.__traceback__):
            print(Path(frame.filename).name,frame.name,frame.lineno,file=sys.stderr)
        raise SystemExit("B halted: "+type(exc).__name__) from None

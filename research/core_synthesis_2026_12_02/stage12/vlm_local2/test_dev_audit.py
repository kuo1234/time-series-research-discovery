"""Negative controls for the post-run DEV2 audit; no private inputs needed."""
from dev_audit import check_box, check_receipts, compare


def fails(fn, *args):
    try:
        fn(*args)
    except (ValueError, AssertionError):
        return
    raise AssertionError("invalid receipt accepted")


def main():
    check_box([[10,20,14],16,[19],[12]])
    for a,h in [([19],[]),([14],[12]),([20],[12]),([19,18],[12,11])]:
        fails(check_box, [[10,20,14],16,a,h])
    fails(check_box, [[10,20,14],19,[],[]])
    row = dict(body="a",answer="C",finish="stop",http=200,attempts=1,text_sha256="a"*64)
    reused = dict(row,reused_from="M2")
    q = dict(a="C")
    assert check_receipts(q,[row],{}) == (1,0,1)
    assert check_receipts(q,[reused],{"M2":{"a":row}}) == (0,1,0)
    for rows in [[],[row,row],[reused],[dict(row,finish="length")],[dict(row,answer="A")]]:
        fails(check_receipts,q,rows,{})
    fails(check_receipts,q,[reused],{"M2":{"a":dict(row,text_sha256="f"*64)}})
    old = {(60,0),(60,1)}
    new = {(60,1),(240,1)}
    assert compare(old,new)==dict(shared=1,legacy_only=1,loc_only=1)
    assert compare(set(),set())==dict(shared=0,legacy_only=0,loc_only=0)
    print("PASS: slot parity, move limits, receipts, cache provenance, schedule changes")


def empty_schedule(path):
    import numpy as np
    import dev_views as D
    import dev_evaluate as E
    import dev_audit as A
    F,U = D.F,D.U
    D.DATA = E.DATA = path
    F.ROOT = path/"v0"
    (path/"truth").mkdir()
    keys = [f"d2-{n:04d}" for n in range(224)]
    x = np.linspace(0,1,300)
    readouts = {}
    for sm in U.SMOOTH:
        for al,boxes in U.readout(U.smooth(x,sm),x,(),sm,{}).items():
            readouts[sm+"_"+al] = [[b,b[2],[],[]] for b in boxes]
    (path/"truth/roster.csv").write_text("key,T\n"+"".join(f"{k},300\n" for k in keys))
    (path/"truth/events.csv").write_text("key,start,end\n"+"".join(f"{k},270,280\n" for k in keys))
    U.save(path/"inputs.json",hashes={})
    for arm in ["M2","N0"]:
        (path/arm).mkdir()
        U.save(path/arm/"seal.json",files=dict.fromkeys(keys,True))
        for key in keys:
            np.savez(path/arm/(key+".npz"),d=x)
    for st in D.PROFILES:
        D.setup(st)
        out = F.ROOT/st
        for stage in U.STAGES:
            d = F.folder(st,stage)
            F.K.write(d,"queue.jsonl",[])
            F.K.write(d,"answers.jsonl",[])
        F.K.write(out,"predictions.jsonl",[dict(key=k,readouts=readouts) for k in keys])
        U.save(out/"seal.json",profile=st,n=len(keys),views={},caps=F.CAP,
               files={str(p.relative_to(out)):U.digest(p) for p in out.rglob("*.jsonl")})
    E.main()
    A.main()
    assert (path/"audit/verified.json").is_file()
    print("PASS: mock end to end 32256 rows")


if __name__=="__main__":
    import sys
    from pathlib import Path
    from tempfile import TemporaryDirectory
    main()
    if sys.argv[1:]==["full"]:
        with TemporaryDirectory(dir=".") as tmp:
            empty_schedule(Path(tmp))

"""Score host only. Bind the opening, recompute paired statistics and check CTX margins."""
import csv
import json
import math
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE),str(HERE.parents[1]/"night16_plan")]
from base16 import io,require
import stats16
import verify_review as v


def read(path):
    return json.loads(path.read_bytes())


def verify(run,pin):
    require(__debug__ and Path.cwd().resolve()==HERE.parents[1]/"night14" and
            os.environ["NUMPY_MADVISE_HUGEPAGE"]=="0","lab environment")
    root = HERE/run
    private,public = root/"private",root/"public"
    receipt = io.read(HERE.parent/"opened.json",pin)
    freeze = io.read(HERE.parent/"freeze_public.json",receipt["public"])
    local = read(private/"opening.json")
    require(freeze["at"]<=receipt["announcement"]<receipt["at"]<=local["at"] and
            all(local[k]==p for k,p in freeze["lanes"].items()),"commitment")
    book = io.read(Path("book.json"),receipt["book"])
    main = read(private/"main.json")
    require(len(main)==350 and set(main)=={k for k,r in book["rows"].items() if not r["clean"]},"keys")
    cases = []
    sources = []
    for key,r in book["rows"].items():
        case = read(private/(key+".json"))
        require(case["clean"]==r["clean"] and case["source"]==r["source"] and case["audit"]["points"]==r["n"],"join")
        if r["clean"]:
            continue
        sources.append(r["source"])
        z = case["outside"]
        cases.append(z)
        require(main[key]==dict(source=r["source"],n=r["n"],**{
            a:{m:z[a+"/5"][m] for m in ("single","repeat_global")} for a in ("CTX","B16","CTX_C16")}),"main")
        for k in v.K:
            for a in v.BASE:
                cap = case["capacity"][f"{a}/{k}"]
                require(cap["slots"]==z[f"{a}/{k}"]["windows"] and cap["slots"]==k,"capacity budget")
                if a=="CTX":
                    for keep in ("none","long","all"):
                        require(cap[keep] is None or cap[keep]>=z[f"{a}/{k}"]["single"],"CTX witness")
    v.verify(public)
    with (public/"capacity.csv").open() as f:
        # Public historical reference: NIGHT15 review/capacity.csv, U350 ORACLE/CTX.
        reference = {"K1":(3474,20,128,87,75),"K3":(41241,56,330,248,205),"K5":(86065,92,496,396,316)}
        for row in csv.DictReader(f):
            if row["arm"]=="CTX":
                require(tuple(int(row[t]) for t in ("subsets","window_max","visible_max","gap_max","ink_max"))
                        ==reference[row["policy"]],"historical enumeration")
    with (public/"bc_paired.csv").open() as f:
        count = 0
        for row in csv.DictReader(f):
            m,k = row["metric"],row["policy"][1:]
            x = [r[row["arm"]+"/"+k][m]-r[row["reference"]+"/"+k][m] for r in cases]
            stats = stats16.paired(x,sources,int(row["direction"]))
            require(stats["sources"]==23,"source roster")
            for field in ("mean","lo","hi","equal","leave_low","leave_high","trim","wins","losses","p"):
                require(math.isclose(stats[field],float(row["delta" if field=="mean" else field]),abs_tol=1e-12),
                        "source bootstrap")
            count += 1
    print("OPENED, roster, CTX enumeration, paired rows verified:",count)
    print("main.json SHA256",io.sha(private/"main.json"))
    print("public files",len(list(public.iterdir())))


if __name__=="__main__":
    verify(*sys.argv[1:])

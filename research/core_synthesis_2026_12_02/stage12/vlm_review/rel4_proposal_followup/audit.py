"""Independent calculations on rel4_position_next_cpu_v1.zip. NumPy only."""
import csv
import io
import json
import sys
from hashlib import sha256
from itertools import combinations
from math import comb
from pathlib import Path
from zipfile import ZipFile

import numpy as np

PIN = "fa0fc2a2171dbebf7f98ce4db92f886c0005ed68d2e37a0de960adee120d2900"
ROOT = "rel4_position_next_cpu_v1/"
SRC = [f"S{i:02d}" for i in range(23)]


def require(cond, name):
    if not cond:
        raise ValueError(name)


def archive(path):
    require(sha256(path.read_bytes()).hexdigest() == PIN ==
            Path(str(path)+".sha256").read_text().split()[0], "ZIP")
    with ZipFile(path) as z:
        names = z.namelist()
        require(len(set(names)) == len(names) and z.testzip() is None, "CRC or duplicate")
        require(all(x.startswith(ROOT) and ".." not in Path(x).parts for x in names), "path")
        data = {x[len(ROOT):]: z.read(x) for x in names if not x.endswith("/")}
    lines = data.pop("SHA256SUMS").decode().splitlines()
    require(len(lines) == len(data) == 59 and
            {k: sha256(v).hexdigest() for k,v in data.items()} ==
            {s: h for h,s in (line.split("  ",1) for line in lines)}, "members")
    m = json.loads(data["manifest.json"])
    require(m["commit"] == "1ae2e9718d4714ffd81a1049a1769cbd80aacf2f" and
            m["post"] == 8151532291 and m["posted_utc"] == 1798463853 and
            m["freeze"] == "b3c71e27468e08472e00c362da43bc2884c14411349b970235ae72a34adcb76e" and
            m["blind"] == "21a5e604f081e4eaaab39b05ed5d2a461047e1f7f25266146fcd891a22c34db2", "notice")
    require(m["freeze_utc"] < m["blind_utc"] < m["posted_utc"] < m["open_utc"] <
            m["reg_utc"] < m["analysis_utc"], "sequence")
    require(m["D"] == "NOT_RUN" and m["requests"] == m["official_changes"] == 0, "scope")
    return data


def rows(data, key):
    yield from csv.DictReader(io.TextIOWrapper(io.BytesIO(data[key+".csv"]),encoding="utf-8-sig"))


def audit(path):
    data = archive(path)
    print("59 members OK. D NOT_RUN. No model calls. No official changes.")
    stats = {}
    n = {}
    for row in rows(data,"source"):
        if row["panel"] != "Full822":
            continue
        s = row["source"]
        require(n.setdefault(s,int(row["n"])) == int(row["n"]), "n")
        k = row["table"], row["arm"], row["measure"]
        v = stats.setdefault(k,{})
        require(s not in v, "duplicate")
        v[s] = float(row["total"])
    require(sorted(n)==SRC and sum(n.values())==822, "panel")
    size = np.array([n[s] for s in SRC])

    def vec(g,a,k):
        return np.array([stats[g,a,k][s] for s in SRC])

    def eq(a,b):
        require(np.allclose(a,b,rtol=0,atol=1e-8), "equality")

    # Rebuild every published Full822 paired contrast in blocks from absolute sums.
    draw = np.random.default_rng(4218430).integers(23,size=(10000,23))
    weights = np.column_stack([(draw == i).sum(1) for i in range(23)])
    denom = weights @ size
    contrasts = list(rows(data,"paired"))
    wanted = {("paid","A3","matched"),("paid","A3","O"),("paid","far_V2","O"),
              ("paid","far_V2","expect_far_V2"),("capacity","O/full","O/no_far"),
              ("capacity","O/full","O/U_V2"),("capacity","O/full","O/U")}
    for start in range(0,len(contrasts),64):
        part = contrasts[start:start+64]
        ds = []
        for r in part:
            g,a,b,k = (r[f] for f in ("table","arm","reference","measure"))
            require(r["panel"]=="Full822", "contrast panel")
            ds.append(vec(g,a,k)-vec(g,b,k))
        d = np.column_stack(ds)
        l,h = np.quantile((weights @ d)/denom[:,None],[.025,.975],axis=0)
        sl,sh = np.quantile(weights @ (d/size[:,None])/23,[.025,.975],axis=0)
        for i,r in enumerate(part):
            x = d[:,i]
            got = [x.sum(),x.sum()/822,l[i],h[i],(x/size).mean(),sl[i],sh[i]]
            eq(got,[float(r[f]) for f in "total file_mean lo hi source_mean source_lo source_hi".split()])
            if (r["table"],r["arm"],r["reference"]) in wanted and r["measure"] in ("S","single"):
                print(r["arm"],"minus",r["reference"],"total, mean, file CI, macro, macro CI",
                      *(f"{z:.8f}" for z in got))
    print("rebuilt",len(contrasts),"paired comparisons")
    for a in sorted({a for g,a,k in stats if g=="paid"}):
        p = lambda k: vec("paid",a,k)
        eq(p("k"),25*size)
        eq(p("normal")+p("repeat")+p("new"),p("k"))
        eq(p("single"),vec("paid","O","single")+p("gain_single")-p("loss_single"))
    for a in ("O","V","A1","A2","A3","A4","far_V2","any_V2","far_uniform2"):
        print(a,"S, gain, loss, normal, repeat, unsafe",*(int(vec("paid",a,k).sum()) for k in
              ("single","gain_single","loss_single","normal","repeat")),int(vec("guards",a,"unsafe").sum()))
    d = vec("paid","A3","single")-vec("paid","matched","single")
    print("A3 over matched S22 share",f"{d[22]/d.sum():.6%}")
    empty = vec("empty","V2","empty_windows")
    fresh = vec("empty","V2","fresh_windows")
    covered = vec("empty","V2","covered_windows")
    eq(empty+fresh+covered,5*size)
    for a in ("far_V2","any_V2","far_local2","far_uniform2","far_separated2"):
        v = lambda k: vec("adoption",a,k)
        eq(v("accepted"),v("empty_swaps")+v("covered_swaps")+v("fresh_swaps"))
        print(a,"accepted, empty, fresh, accepted Z, F, donor fallback, reselect fallback",
              *(int(v(k).sum()) for k in ("accepted","empty_swaps","fresh_swaps","accepted_Z",
                                           "accepted_F","donor_fallback","reselect_fallback")))
    cap = lambda a,k="S": vec("capacity","O/"+a,k)
    for a in ("U","U_V2","global_near","no_far","only_far","one_edit","one_out","full"):
        print(a,"S, gain over O, gap, gap files",int(cap(a).sum()),int(cap(a,"gain").sum()),
              int(cap(a,"remaining").sum()),int(cap(a,"remaining_files").sum()))
    eq(cap("global_near"),cap("no_far"))
    eq(cap("only_far"),cap("full"))
    gap = cap("full")-cap("no_far")
    lo,hi = (vec("far",a,"F") for a in ("F_min","F_max"))
    eq(lo,gap)
    eq(hi,vec("far","firstF","F"))
    req = vec("conflicts","safe_far","required")
    possible = vec("conflicts","safe_far","possible")
    missed = vec("verification","checks","missed_possible_F")
    found = possible-missed
    eq(possible,vec("conflicts","safe_far","best"))
    eq(vec("conflicts","safe_all","impossible")-vec("conflicts","safe_all","direct"),
       vec("witness_checks","main","relaxed_cases"))
    require(np.all(req<=lo) and np.all(lo<=hi) and np.all(hi<=possible),"nested")
    focus = np.flatnonzero(possible)
    require(focus.tolist()==[17,18,19],"concentration")
    for i in focus:
        print(SRC[i],"files, fresh, gap files, required, Fmin, Fmax, possible, missed, single-edit witness F",
              *(int(t[i]) for t in (size,fresh,cap("no_far","remaining_files"),req,lo,hi,
                                    possible,missed,cap("one_edit","F"))))
    for label,x in (("required",req),("every optimum",lo),("one F-max solution",hi),
                    ("published one-edit witness",cap("one_edit","F"))):
        print("lower bound on jointly missed F in",label,int(np.maximum(0,x-found).sum()))
    print("focus vs rest fresh",int(fresh[focus].sum()),"/",5*size[focus].sum(),
          int(fresh.sum()-fresh[focus].sum()),"/",5*(822-size[focus].sum()))
    print("mean uniform two per window: F targets, feasible, strictly missed",
          *(f"{2*x/61:.6f}" for x in [vec("conflicts","safe_far","total").sum(),possible.sum(),missed.sum()]))
    # Under independent uniform 2-subsets per window, chance of no hit for m targets
    # in one window is (61-m)(60-m)/(61*60) <= (59/61)**m.
    a,b,c = 1-(59/61)**missed[focus]
    print("lower bound chance missed F hit in >=2 sources",f"{a*b+a*c+b*c-2*a*b*c:.8%}")
    groups = [int(x) for x in cap("no_far","remaining_files")[focus]]
    for k in (24,72,96):
        miss = lambda t: comb(822-t,k)/comb(822,k)
        all3 = sum((-1)**i * miss(sum(sub)) for i in range(4) for sub in combinations(groups,i))
        print("uniform files",k,"zero gap files, all three gap sources",f"{miss(sum(groups)):.6%}",f"{all3:.6%}")
    print("PASS anonymous aggregate checks. No reconstruction of private solutions.")


if __name__ == "__main__":
    audit(Path(sys.argv[1]))

"""After open: audit D0 identity, cutoff movement and raw-curve rollback reasons."""
from collections import Counter, defaultdict
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from native15 import ARMS, io, opened, s
from analysis15 import dense, head, save
import rank15 as r


def check_safe(z, weight, agg):
    base = z["M2"]
    ref = [r.alarm(base,cap) for cap in (False,True)]
    reason = "accepted"
    for w in (1.,.5,.25,.125,.0625,0.):
        v = z["R15"] if w==1 else base+w*(z["R15"]-base)
        fail = [r.lost_possible(mask,r.alarm(v,cap)) for mask,cap in zip(ref,(False,True))]
        if w==1 and any(fail):
            reason = ("both" if all(fail) else "Bi" if fail[0] else "CAP240")
        if not any(fail):
            assert w == weight and np.array_equal(v,z["R_SAFE"])
            agg[w,reason].update(n=1,same_m2=int(np.array_equal(v,base)),
                                 same_r15=int(np.array_equal(v,z["R15"])))
            return
    raise AssertionError("no valid rollback")


def run(pin):
    pub,files = opened(pin)
    import opening14 as op
    import score14, marks13
    from stats14 import top, geometry, region_moves
    book = op.load(s.BOOK)
    old = io.read(op.VP/"out/REAL_pred.json",
          "a0d75e2940354e9b711d78ea2828ac7b6742214e289f6afa9bd6046824aa6519")["files"]
    main = io.read(HERE/"boxes/sealed.json",pub["boxes"])["files"]
    counts = Counter()
    agg,rollback = defaultdict(Counter),defaultdict(Counter)
    for k,p,y,m,d0,_ in op.cases(book):
        if p["clean"]:
            continue
        rec = book["rows"][k]
        x = op.blind(book,k)
        z = dict(op.curves(book,k),**op.array(HERE/f"rank/{k}.npz",files[k]["pred"]))
        info = io.read(HERE/f"rank/{k}.json",files[k]["meta"])
        assert info["duplicate_scale"] == (len(y)<2640)
        assert np.array_equal(x["d"],z["M2"])
        for cap in (False,True):
            m2 = r.alarm(z["M2"],cap)
            assert np.array_equal(r.alarm(x["d"],cap),m2)
            if not cap:
                assert r.runs(m2).tolist() == m["boxes"] == x["boxes"].tolist()
        check_safe(z, info["safe_weight"], rollback)
        windows,status = marks13.old_windows(rec["key"],x,d0,old)
        assert status=="ok" and io.encode(windows)==io.encode(rec["windows"])
        plan = io.read(HERE/f"boxes/{k}.json",main[k]["meta"])
        assert [(a,b,a+int(x["d"][a:b].argmax())) for a,b in m["boxes"]] == [
            (u["a"],u["b"],u["p"]) for u in plan["rows"]]
        counts.update(op.baseline(y,m["boxes"],d0))
        counts["windows_checked"] += 1
        n = len(y)
        cutoffs = dict(B=sum(b-a for a,b in m["boxes"]),pct1=(n+99)//100,
                       pct5=(n+19)//20,pct10=(n+9)//10)
        geom = geometry(y)
        cluster = dense(y)
        ends = np.zeros(n,bool)
        for a,b in r.runs(y):
            if b-a>=61:
                ends[b-30:b] = True
        baseline = top(z["J14"])
        for name in ARMS:
            pos = top(z[name])
            for cut,num in cutoffs.items():
                result = region_moves(y,baseline,pos,num,geom)
                for label,mask in [("in",(pos<num)&(baseline>=num)),
                                   ("out",(pos>=num)&(baseline<num))]:
                    result[label+"_dense"] = int(cluster[mask].sum())
                    result[label+"_end"] = int(ends[mask].sum())
                    result[label+"_start"] = result[label+"_edge"]-result[label+"_end"]
                for panel in ("U350",rec["group"]):
                    agg[name,cut,panel].update(dict(result,n=1))
    assert counts == op.EXPECTED
    dest = HERE/"geometry_pub"
    dest.mkdir()
    tables = dict(turnover=[dict(head(a,"J14",cut,panel,v["n"]), **{k:t for k,t in v.items() if k!="n"})
                            for (a,cut,panel),v in agg.items()],
        rollback=[dict(head("R_SAFE","R15","raw",n=v["n"]),weight=w,initial_failure=reason,
                      same_m2=v["same_m2"],same_r15=v["same_r15"]) for (w,reason),v in rollback.items()],
        baseline=[dict(head("M2_D0","NIGHT14",k),actual=v,expected=op.EXPECTED[k])
                  for k,v in counts.items()])
    for name,rows in tables.items():
        path = dest/f"{name}.csv"
        save(path,rows)
        print(path.name,len(rows),io.sha(path))


if __name__ == "__main__":
    run(sys.argv[1])

"""Uncached post-audit reproducibility check, no changes to predictions or records."""
from pathlib import Path
import sys
import time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from score870 import ARMS,HERE,ROOT,io,registry,inputs


def repeat(ledger):
    import opening14 as op
    import score14,rankwork,cache
    from judge13 import native
    start = time.monotonic()
    results = io.read(HERE/"public_ledger.json",ledger)
    rec,_ = inputs(results["pin"])
    original = io.read(ROOT/"night16/rank_pub_ledger.json",results["u350"])
    labels = io.read(op.VP/"out/REAL_opened.json",rec["truth"])["truth"]
    reg = registry()
    groups = {}
    for k,r in reg.items():
        name = (r["scope"],r["source"] if r["scope"]=="extra" else "")
        groups.setdefault(name,[]).append(k)
    assert len(groups)==6
    io.check(Path(cache.__file__),rankwork.CACHE)
    io.check(Path(cache.basic_metrics.__file__),score14.UPSTREAM)
    evaluate = rankwork.evaluator(cache)
    maximum = 0.
    for group in sorted(groups):
        k = min(groups[group],key=lambda i:(reg[i]["n"],i))
        row = rec["files"][k]
        j = row["u350"]
        if j:
            ref = io.read(ROOT/f"night16/native/{j}.json",original["files"][j])
        else:
            ref = io.read(HERE/f"native/{k}.json",results["native"][k])
        name = reg[k]["key"]
        label = op.array(op.VP/f"private/REAL/labels/{name}.npz",labels[name])
        y,w = label["y"].astype(int),int(label["w"])
        curves = op.array(HERE/row["lane"]/f"{k}.npz",row["pred"])
        for a in reversed(ARMS):
            v = evaluate(curves[a],y,w,False)
            expected = ref["data"][a]
            assert v["status"]=="OK" and set(expected["metrics"])==cache.native_keys
            err = max(abs(v[f]-expected["metrics"][f]) for f in cache.native_keys)
            opt = native(y,curves[a],w,cache.basic_metrics.generate_curve)
            maximum = max(maximum,err,abs(opt-expected["opt"]))
            assert maximum<=1e-9
    print("UNCACHED",len(groups)*len(ARMS),"max",maximum,"seconds",time.monotonic()-start)


if __name__=="__main__":
    assert __debug__
    repeat(sys.argv[1])

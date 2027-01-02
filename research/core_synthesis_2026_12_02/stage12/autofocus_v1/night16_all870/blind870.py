"""Reconstruct the frozen parent stack; no labels, source names, w or identities."""
import ast
import os
from pathlib import Path as P
import sys
import time
import numpy as np
HERE = P(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT/n) for n in ("night16_plan","night14_plan","night10")]
from base16 import io,require,old
import curves14
import rank16
import supply16
import local16
import seal16
import rel16
import protected


def signature():
    result = dict(self=io.sha(P(__file__)),plan=seal16.code())
    for f,h in {
        "night09/dynamic.py":"7472f128def39a2bbe8fe8658ec8cf77db564ca6939de6d98f0ad58d31cc2c43",
        "night09/ranking.py":"7d4f1f80f599b80a3f0f28ef553d91855ea2ae99b91770e529afcf00310a31ab",
        "night10/protected.py":"2140fdfb24646ad6d66e1e0ce42bdd5d69bd04c49a1cdb53099c178c4301a54c",
        "night14_plan/curves14.py":"75d29813ee32a0f600993f504f619fed7eb6bd3780a4f0343e1e2468ac0d9783",
        "night08/routes.py":"2a818e82458279403d3839c87629fd8f79dac5c7fcc2152b967541f53c19e5c5"
    }.items():
        io.check(ROOT/f,h)
        result[f] = h
    return result


def backproject():
    node, = [f for f in ast.parse((ROOT/"night08/routes.py").read_bytes()).body
             if isinstance(f,ast.FunctionDef) and f.name=="backproject"]
    env = dict(np=np)
    exec(compile(ast.Module(body=[node],type_ignores=[]),"routes.py","exec"),env)
    return env["backproject"]


def predict(x):
    z = protected.predict({k:x[k] for k in protected.KEYS})
    x.update(R6=z["R6"],R7=z["R7"])
    parent,_ = curves14.predict(x)
    curves,meta = rank16.predict(x,{a:parent[a] for a in old.BASE})
    b = local16.extend(x,supply16.propose(x))
    b["handoff"] = rel16.handoff(x)
    return curves,dict(rank=meta,outside=b)


def run(lane,visual,deep=None):
    assert __debug__ and lane in ("overlap","new") and (lane=="new")==bool(deep)
    os.umask(0o077)
    sig = signature()
    project = backproject()
    inputs = io.read(HERE/"visual.json",visual)
    manifest = inputs["files"]
    deepfiles = io.read(HERE/"deep_seal.json",deep)["files"] if deep else {}
    if deep:
        require(len(deepfiles)==520 and deepfiles.keys()<manifest.keys(),"deep roster")
    keys = []
    for k,h in manifest.items():
        with np.load(io.check(HERE/f"visual/{k}.npz",h),allow_pickle=False) as a:
            if ("deep" not in a)==bool(deep):
                keys.append(k)
    require(len(keys)==(520 if deep else 350) and (not deep or set(keys)==set(deepfiles)),"scope")
    out = HERE/lane
    out.mkdir()
    pin = io.save(out/"freeze.json",dict(code=sig,visual=visual,deep=deep,lane=lane,at=time.time()))
    print("FREEZE",pin,flush=True)
    results = {}
    for repeat in (False,True):
        for k in sorted(keys,reverse=repeat):
            with np.load(io.check(HERE/f"visual/{k}.npz",manifest[k]),allow_pickle=False) as z:
                x = dict(z)
            if deep:
                with np.load(io.check(HERE/f"maps/{k}.npz",deepfiles[k]),allow_pickle=False) as f:
                    n = len(x["d"])
                    require(set(f.files)==({"w240","w480"} if n>=2640 else {"w240"}),"deep fields")
                    x["deep"] = np.minimum.reduce([project(n,int(a[1:]),f[a]) for a in f.files])
            curves,meta = predict(x)
            path = out/f"{k}.npz"
            if repeat:
                require(io.read(out/f"{k}.json",results[k]["meta"])==meta,"decisions")
                with np.load(io.check(path,results[k]["pred"]),allow_pickle=False) as prior:
                    require(tuple(prior)==rank16.NAMES and all(prior[a].tobytes()==v.tobytes()
                            for a,v in curves.items()),"predictions")
            else:
                with path.open("xb") as stream:
                    np.savez(stream,**curves)
                results[k] = dict(pred=io.sha(path),meta=io.save(out/f"{k}.json",meta))
    require(signature()==sig,"code drift")
    print("SEALED",io.save(out/"sealed.json",dict(freeze=pin,files=results,replayed=len(keys),at=time.time())))


if __name__=="__main__":
    run(*sys.argv[1:])

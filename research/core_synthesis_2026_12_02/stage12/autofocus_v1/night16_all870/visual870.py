"""Trusted visual export. Only pinned prediction artifacts; no score or truth receipts."""
from pathlib import Path as P
from itertools import combinations_with_replacement
import ast
import gzip
import io
import os
import pickle
import sys
import numpy as np
sys.path.insert(0,str(P(__file__).resolve().parent))
from prepare import g,VP
sys.path.insert(0,str(P("../night16_plan").resolve()))
from base16 import old

INPUT = "a1be8e695956ec8be1b2d9d825c23e2778eaa86ab6a88ce3db6750fd60fe06d6"
V4 = P("../vit_parallel4")


def pure(path,pin,name):
    assert g.sha(path)==pin
    node, = [a for a in ast.parse(P(path).read_bytes()).body if isinstance(a,ast.FunctionDef) and a.name==name]
    env = dict(np=np,combinations_with_replacement=combinations_with_replacement)
    exec(compile(ast.Module(body=[node],type_ignores=[]),path,"exec"),env)
    return env[name]


ink_map = pure("../night10u/stage.py","04f4f17225937cd71cf5b17700fdda521a97ffadffeebd34a49ff766407b7dcc","ink_map")
replay = pure("../night13/marks13_core.py","09b4d277776c81e02411ca4350b608da4609d2943445c8e392772a570db20d6f","replay")


class Views(pickle.Unpickler):
    def find_class(self,module,name):
        if (module,name)==("numpy","dtype"):
            return np.dtype
        if module in ("numpy.core.multiarray","numpy._core.multiarray") and name=="scalar":
            return super().find_class(module,name)
        raise pickle.UnpicklingError("unexpected class")


def mapping(path,pin):
    rec = g.read(path/"out/REAL_input.json",pin)
    return g.read(path/"private/REAL/mapping.json",rec["mapping"])


def load(p,h):
    assert g.sha(p)==h
    return np.load(p,allow_pickle=False)


def run():
    assert __debug__
    os.umask(0o077)
    reg = g.read("registry.json",g.read("jobs.json",INPUT)["registry"])
    v4 = mapping(V4,"ba66788e2be5a9b40c0c43b60abf764065791d93771d58d8dc5cd114719bf87f")
    v3 = mapping(P("../vit_parallel3"),"391f9371c8cfcfd38c5b2401d558d93451256ceaecc730328a6ccfacb915c2ed")
    by2 = {v3[v]:k for k,v in v4.items()}
    vp = g.read(V4/"out/REAL_pred.json","46b8cb1692bfb3ee303fdccb640c0ca85e42718ba8a524b9e414011476108334")["files"]
    oldpred = g.read(VP/"out/REAL_pred.json","a0d75e2940354e9b711d78ea2828ac7b6742214e289f6afa9bd6046824aa6519")["files"]
    outside = P("../outside01")
    maps = g.read(outside/"inputs.json","642f50b77647b36c26c23d9b3b9cd94b7d07c67503826008f7a10f43e2e959da")
    keys = {u:k for k,(s,u) in g.read(outside/"mapping.json",maps["mapping"]).items() if s=="REAL"}
    assert set(by2)==set(oldpred)=={r["key"] for r in reg.values()} and len(keys)==len(by2)==870
    previous = g.read("../night10u/manifest.json","d2399079b74faba7a6cd8cdcaa34f254d4a18ba70ae483281f41fbc31b0cb33a")["files"]
    hist = g.read("../night10u/links.json","d5301981b60f7d21f09b96cd5ff5e373b2595a9b94d2915009e06e8d37855f81")
    result,d0 = {},{}
    P("visual").mkdir()
    for token,r in sorted(reg.items(),key=lambda item:item[1]["prior"] is None):
        key,n = r["key"],r["n"]
        u = by2[key]
        v = keys[u]
        q = V4/"private/REAL/pred"/u
        seal = g.read(q/"seal.json",vp[u])
        with load(q/"scores.npz",seal["files"]["scores.npz"]) as scores, load(
                outside/f"blind/{v}.npz",maps["files"][v]) as data:
            assert np.array_equal(data["d"],scores["M2"]) and n==len(data["d"])
            x = {b:data[a].astype(float) for a,b in (("d","d"),("f","fine"),("l4","local"),("c","c"),("c2","c2"))}
            x["w2"] = scores["W2_L4"]
        with load(VP/"private"/r["stage"]/f"maps/{key}.npz",r["maps"]) as z:
            x["ink"] = ink_map(z["s60"],z["dual"],n)
        x["boxes"] = old.runs(old.alarm(x["d"],False))
        q = VP/"private/REAL/pred"/key
        seal = g.read(q/"seal.json",oldpred[key])
        assert seal["cache"]==r["maps"] and seal["T"]==n
        raw = (q/"views.pkl.gz").read_bytes()
        assert g.digest(raw)==seal["files"]["views.pkl.gz"]
        views = Views(io.BytesIO(gzip.decompress(raw))).load()
        detail = views["detail"]["Bi","0.1","K"]["L4_LOCK2"]
        pts = [int(row[2]) for _,slots in detail for row in slots]
        windows = replay(x["d"],x["boxes"],pts,views["grids"]["Bi","0.1"],detail)
        d0[token] = dict(centers=pts,windows=windows)
        if r["prior"]:
            j = r["prior"]
            assert hist[j]["D"]==pts
            with load(P(f"../night10u/blind/{j}.npz"),previous[j]) as prior:
                for field,a in x.items():
                    assert np.array_equal(a,prior[field]),field
                x["deep"] = prior["deep"]
        path = P("visual")/(token+".npz")
        with path.open("xb") as f:
            np.savez(f,**x)
        result[token] = g.sha(path)
    print("VISUAL",g.seal(P("visual.json"),dict(files=result,input=INPUT,code=g.sha(__file__),
        d0=g.seal(P("centers.json"),d0))),len(result),sum(len(x["centers"]) for x in d0.values()))


if __name__=="__main__":
    run()

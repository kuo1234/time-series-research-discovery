"""Offline checks at PR #129, 25c5f964. Optional argument: original v4 result ZIP.
Run normally (no python -O). No server, input data, inference or work directories.
"""
import ast
import gzip
import hashlib
import itertools
import json
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.signal import fftconvolve

ROOT = Path(__file__).resolve().parents[2]
V5 = ROOT / "vlm_parallel_v5"


def checked(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Not the reviewed snapshot: {path}")
    return data


def v4(path):
    checked(path, "c2a5a67ecaa33b9db0579cd0496d4b8900355af3a1d3b5bb8ed3414967473349")
    with zipfile.ZipFile(path) as z, z.open("SCREEN/answers.csv.gz") as raw:
        d = pd.read_csv(gzip.GzipFile(fileobj=raw), dtype=str, keep_default_na=False)
    assert len(d) == 7872
    # Use row-order corrected meanings. One vote per base and case.
    x = d[d.arm.str.startswith("L")].pivot(index=["f", "b", "case"], columns=["arm", "view"], values="meaning")
    for arms in ("LV", "LF", "LC", "LZ", "LG", "LM", "LZ LG", "LZ LG LM", "LZ LC"):
        s = x[list(arms.split())].dropna()
        v = s.iloc[:, 0].where(s.eq(s.iloc[:, 0], axis=0).all(axis=1), "?")
        case = v.index.get_level_values("case")
        yes = case.str.startswith("s")
        ok = (v[yes] == case[yes].str[1:]).sum()
        false = v.isin(list("01234")) & ~yes
        print(arms, f"exact {ok}/{sum(yes)}", dict(Counter(case[false])))
    for arm in ("XO", "XP"):
        q = d[d.arm == arm].copy()
        q["odd"] = q.case.map({"100": "Q", "011": "Q", "010": "1", "110": "2"})
        q["pos"] = ["ABC"[r.index(t)] for r, t in zip(q.rows, q.odd)]
        q["hit"] = q.meaning == q.odd.map({"Q": "12", "1": "2Q", "2": "1Q"})
        print(arm, q.groupby("pos").hit.agg(["sum", "size"]).to_dict())
        q["letter"] = [a[r.index(t)] for r, t, a in zip(q.rows, q.odd, q.labels)]
        print(arm, "printed", q.groupby("letter").hit.sum().to_dict())
    for arm in ("GS", "GZ"):
        q = d[(d.arm == arm) & d.case.str.startswith(("two", "joined"))]
        r = q.groupby(["f", "b", "case"]).meaning.apply(list)
        print(arm, "two peaks", Counter(q[q.case.str.startswith("two")].meaning))
        print(arm, "both endpoints AND two returns", {
            c: sum(v.count("BOTH") == v.count("RETURN") == 2
                   for v in r[r.index.get_level_values("case") == c]) for c in sorted(q.case.unique())})


def v5():
    lock = json.loads(checked(V5 / "freeze.json", "e415701df4384391d9cb84e92dc13e6ec9cc2f66cbea92a6f975eeae58b8f557"))
    for name, sha in (lock["code"] | lock["v3"] | lock["v4"]).items():
        paths = list(ROOT.rglob(name))
        print(name, "matches" if any(hashlib.sha256(p.read_bytes()).hexdigest() == sha for p in paths)
              else "different" if paths else "absent")
    src = V5 / "results/new_files.csv"
    checked(src, "df9ab6be9b239d5c65631a87f8cb53f715e8ab6e80338e0227afe2175b6f3270")
    g = json.loads((V5 / "results/gate.json").read_text())
    d = pd.read_csv(src).set_index(["family", "base", "variant"]).sort_index()
    assert d.index.is_unique and d.shape == (224, 7) and np.isfinite(d).all().all()
    for name, avg in g["means"].items():
        assert abs(d[name].mean() - avg) < 1e-10
    for name, ref in g["paired"].items():
        delta = 100 * (d.VLM - d[name])
        z = delta.unstack()
        assert z.shape == (32, 7) and not z.isna().any().any()
        m = z.mean(axis=1).to_numpy().reshape(4, 8)
        assert (z.groupby(level=0).size().to_numpy() == [8]*4).all()
        rng = np.random.default_rng(6235103)
        trials = np.mean([rng.choice(a, (10000, 8)).mean(1) for a in m], axis=0)
        lo, hi = np.quantile(trials, [.025, .975])
        drop = min(np.delete(m, i, axis=0).mean() for i in range(4))
        assert np.allclose([delta.mean(), lo, hi, drop], [ref[k] for k in ("delta", "lo", "hi", "drop_min")], rtol=0, atol=1e-8)
        if name in ("BASE", "DOWN"):
            print("T4 wins/losses", name, int((z.T4 > 0).sum()), int((z.T4 < 0).sum()))
        print(name, np.round([delta.mean(), lo, hi, drop], 4),
              "wins losses worst base-wins", sum(delta > 0), sum(delta < 0),
              round(delta.min(), 3), (m > 0).sum(), z.mean().round(2).to_dict())
    c = g["cells"]
    print("lowered/event-sent", c["event|-1"], sum(c["event|" + str(i)] for i in [-1, 0, 1]))
    fixed = json.loads((V5 / "results/fixed.json").read_text())
    print("fixed", {k: (v["n"], v["total"]) for k, v in fixed["checks"].items()})
    assert not fixed["passed"] and g["state"] == "STOP_NEW"
    print("gate", g["state"], [k for k, v in g["conditions"].items() if not v])


def functions(name, sha, selected, env):
    # Load only the reviewed function definitions, never module setup or imports.
    tree = ast.parse(checked(ROOT / "vlm_v6" / name, sha))
    tree.body = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name in selected]
    assert len(tree.body) == len(selected)
    exec(compile(tree, name, "exec"), env)
    return SimpleNamespace(**{n: env[n] for n in selected})


def v6():
    k = functions("cells6.py", "6a60eb891be79a6364c5b796e6221d79930d5ae9b0f5dbba5c71e66ba9d9f663",
                  ["reading", "aligned", "references", "fits", "schedule"],
                  dict(np=np, fftconvolve=fftconvolve, LEVELS=(60, 240, 960), PER_BOX=12, TOP=16,
                       pr=SimpleNamespace(tile_rank=lambda d, t: range(1, 17))))
    c = functions("compose6.py", "51e37fc636cb386ebc4d303955fe92ec8400219a83df9162c26302fab587f0c0",
                  ["readings", "signs", "groups", "advise", "curve", "count", "f1"],
                  dict(np=np, Counter=Counter, defaultdict=defaultdict, K=k))
    for order in itertools.permutations("Q12"):
        views = [dict(body=i, order=o) for i, o in enumerate([order, order[1:] + order[:1]])]
        for odd in "Q12":
            a = {v["body"]: "ABC"[v["order"].index(odd)] for v in views}
            assert k.reading(dict(views=views), a) == ("different" if odd == "Q" else "ref_odd")
    print("valid rotations OK, single/duplicate Q2",
          [k.aligned(dict(views=[views[0]]*n), {0: "ALIGNED"}) for n in [1, 2]])
    k.ROOT = Path()
    k.lines = lambda _: [dict(key="x", W=60, j=1, roles=["box0"], views=views, score=1)]
    k.answers = lambda _: {0: "SAME", 1: "SAME"}
    print("Q1 only", c.signs(c.readings("mix", "far", None)["x"]))
    d = np.arange(12000, dtype=float)
    # Generate realistic cell lists through the real schedule, then inject
    # legal decoded signs. No images, answers or labels from the lab.
    for length, a, b, peak, fixture in [
            (12000, 0, 180, 1, {(60, 1): -1, (60, 2): 1}),
            (20000, 960, 15360, 961, {(960, 1): -1, (960, 2): -1, (960, 3): -1, (960, 5): 1}),
            (12005, 11880, 12005, 11883, {(60, 198): 1}),
            (12000, 240, 1200, 305, {(240, j): -1 for j in range(1, 5)} | {(60, 5): 1})]:
        wave = np.arange(length, dtype=float)
        wave[peak] = length * 2
        parent = np.array([[a, b, peak]])
        pool, boxes = k.schedule(wave, parent)
        assert all(cell in pool and k.references(wave, *cell, parent, False)[0] for cell in fixture)
        print("scheduled", boxes, c.advise(wave, boxes, fixture))
    z = np.r_[np.zeros(180), np.ones(20), np.zeros(180), np.ones(160)]
    print("legal starts 0,180,360", [k.references(z, 60, 1, [], b) for b in [True, False]])
    P = np.array([[60*j+1, 60*j+2, 60*j+1] for j in range(1, 85)])
    print("Q1 views", 2*len(k.schedule(d, P)[0]))
    print("12 intended", k.schedule(np.arange(20000), np.array([[0, 14000, 3]]))[1])
    try:
        k.schedule(d[:539], P[:1])
    except ValueError as exc:
        print("T=539", str(exc))
    counts = c.count([(0, 60, 4)], [(4, 5), (12, 13)], 60)
    print(counts, c.f1(counts))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    if len(sys.argv) > 1:
        v4(Path(sys.argv[1]))
    v5()
    v6()

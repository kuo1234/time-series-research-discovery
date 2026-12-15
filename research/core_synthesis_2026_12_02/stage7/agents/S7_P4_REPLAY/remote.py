"""Run via SSH stdin on kuo, read-only; JSON lines on stdout."""
import sys
import json
from pathlib import Path
from multiprocessing import Pool

core = Path.home() / "core2612"
sys.path.insert(0, str(core / "S8_DIRA/A7"))
import round3 as a
import numpy as np
from round2_select import Peaks, SCALES
from g0_ledger import _window_starts


class FastPeaks(Peaks):
    """Same right ECDF as A7; subtract forbidden translations from sorted counts."""
    def pct(self, shape, blocked):
        if len(shape)!=1:
            return super().pct(shape,blocked)
        (start,end), = shape
        length = end-start
        size = self.n-length+1
        skip = []
        for lo,hi in sorted(blocked):
            l,r = max(0,lo-length+1),min(size,hi)
            if skip and skip[-1][1]>=l:
                skip[-1][1] = max(skip[-1][1],r)
            else:
                skip.append([l,r])
        count = size-sum(r-l for l,r in skip)
        out = {}
        for w in SCALES:
            if length<w or not count:
                continue
            v = self.peak(length,w)
            key = ("sorted",length,w)
            if key not in self.cache:
                self.cache[key] = np.sort(v)
            hits = int(self.cache[key].searchsorted(v[start],"right"))
            hits -= sum(np.count_nonzero(v[l:r]<=v[start]) for l,r in skip)
            out[w] = hits/count
        return out,count


def decide(item):
    model,sid,path = item
    if model=="B0":
        x = np.load(path).astype(float)
    else:
        with np.load(path) as f:
            x = f[sid].astype(float)
    return select(model,sid,x)


def select(model,sid,x,regular=False,previous=None):
    assert x.ndim==1 and np.isfinite(x).all()
    peaks = FastPeaks(x)
    if regular:
        grid = np.arange(0,len(x)-239,60)
        means = np.array([x[s:s+240].mean() for s in grid])
        avg = []
        for s in grid[np.lexsort((grid,-means))].tolist():
            if all(abs(s-t)>=120 for t in avg):
                avg.append(s)
            if len(avg)==int(np.ceil(.05*len(grid))):
                break
    else:
        avg = [c.start for c in a.select_fixed_candidates(x,fraction_percent=5)]
        grid = _window_starts(len(x),240,60)
    k = int(np.ceil(.01*len(grid)))
    h = avg[:k]
    peak = h.copy()
    for s in grid[np.lexsort((grid,-peaks.peak(240,16)[grid]))].tolist():
        if len(peak)==len(avg):
            break
        if all(abs(s-t)>=120 for t in peak):
            peak.append(s)
    assert len(peak)==len(avg)
    pools = dict(avg=avg,peak=peak)
    if previous and previous["h"]==h and previous["pools"]==pools:
        return previous
    windows = {s:set(range(s,s+240)) for s in set(avg+peak)}
    kept = [set().union(*(windows[t] for t in h if t!=s)) for s in h]
    drop = [windows[s]-kept[i] for i,s in enumerate(h)]
    methods = ("multi","s16","raw16","rank16","sum")
    plans,legal = {},{}
    for src,pool in pools.items():
        best = {}
        for scope in ("last","any"):
            legal[src+"."+scope] = []
        for s in pool[k:]:
            for i in reversed(range(k)):
                new = windows[s]-kept[i]
                if len(new)!=len(drop[i]):
                    continue
                p = peaks.pair(i,s,new-drop[i],drop[i]-new)
                if p["length"]:
                    for m,v in (("raw16",x),("rank16",peaks.rank)):
                        def value(segments):
                            return max(float(np.lib.stride_tricks.sliding_window_view(
                                v[l:r],16).mean(axis=1).max()) for l,r in segments if r-l>=16)
                        if all(any(r-l>=16 for l,r in p[z]) for z in ("N","D")):
                            p["scores"][m] = value(p["N"])-value(p["D"])
                for scope in (("last","any") if i==k-1 else ("any",)):
                    key = src+"."+scope
                    if not legal[key] or legal[key][-1]!=s:
                        legal[key].append(s)
                    for m,score in p["scores"].items():
                        arm = key+"."+m
                        if score>best.get(arm,0):
                            best[arm] = score
                            plans[arm] = [i,s]
        for scope in ("last","any"):
            for m in methods:
                plans.setdefault(src+"."+scope+"."+m,None)
    return dict(model=model,series=sid,T=len(x),h=h,pools=pools,legal=legal,swaps=plans)


def tasks():
    paths = dict(inputs())
    ids = None
    for model,path in [("P4-ROUTE",core/"S7_P4_RUN_20261213/P4-ROUTE.npz"),
                       ("MSAD-Vote",core/"S7_P4_MSAD_20261214/gpu/MSAD-Vote.npz")]:
        with np.load(path) as f:
            assert len(f.files)==586 and set(f.files)<=paths.keys()
            if ids is None:
                ids = sorted(f.files)
                for sid in ids:
                    yield "B0",sid,paths[sid]
            assert ids==sorted(f.files)
            for sid in ids:
                yield model,sid,path


def inputs():
    for path in sorted((a.S7/"scores").glob("*/meta.json")):
        meta = json.loads(path.read_text())
        yield meta["id"], path.parent/meta["point_scores"]["B0"]["file"]


def gate(item):
    sid, path = item
    x = np.load(path).astype(float)
    def top(p, d=120):
        return [c.start for c in a.select_fixed_candidates(x, fraction_percent=p, nms_distance=d)]
    r = a.replay(x, top(1), top(5), top(1, 240), dict(T=len(x), series=sid), True)
    return {k:r[k] for k in ("series","T","plans","pools","diagnostics")}


def emit(fn, items):
    with Pool(3) as workers:
        for row in workers.imap(fn, items):
            print(json.dumps(row, separators=(",",":")), flush=True)


if sys.argv[1] == "gate":
    emit(gate, inputs())
elif sys.argv[1] == "decide":
    emit(decide,tasks())
elif sys.argv[1] == "labels":
    for sid,path in inputs():
        n = len(np.load(path, mmap_mode="r"))
        print(json.dumps([sid,a.labels(dict(series=sid,T=n,cohort="S7"))]))

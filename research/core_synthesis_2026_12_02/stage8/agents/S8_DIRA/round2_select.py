"""Run `python round2_select.py p4` locally, then normal mode on lab2."""
import json
import sys
from pathlib import Path
from time import process_time


def extract():
    vlm = Path("../S8_VLM")
    packets = json.loads((vlm/"PACKET_MANIFEST_S8_VLM_v2.json").read_text())["packetization"]["packets"]
    calls = json.loads((vlm/"G1PP_REPORT.json").read_text())["calls"]
    scores = {c["packet_id"]: c["scores"] for c in calls if c["phase"] == "exploration"
              and c["prompt"] == "P4" and not c["repeat"]}
    assert len(scores) == len(packets) == 64
    Path("p4.json").write_text(json.dumps({p["series_id"]: [p["packet_id"],
        [c["start"] for c in p["candidates"]], scores[p["packet_id"]]] for p in packets}))


if __name__ == "__main__" and sys.argv[1:] == ["p4"]:
    extract()
    sys.exit()

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from select_dira import ROOT, _read_h0_x30, _window_starts, width

SCALES = (4, 16, 60)


def runs(points):
    result = []
    for t in sorted(points):
        if result and result[-1][1] == t:
            result[-1][1] += 1
        else:
            result.append([t, t+1])
    return result


class Peaks:
    def __init__(self, vit):
        self.n = len(vit)
        # Twice the average rank is integer, avoiding floating point ECDF tie errors.
        self.rank = (rankdata(vit)*2).astype(np.int64)
        c = np.r_[0, self.rank.cumsum()]
        self.local = {w: c[w:]-c[:-w] for w in SCALES}
        self.cache = {}

    def peak(self, length, w):
        if (length, w) not in self.cache:
            size = length-w+1
            self.cache[length, w] = maximum_filter1d(self.local[w], size, origin=-(size//2))[:self.n-length+1]
        return self.cache[length, w]

    def pct(self, shape, blocked):
        start = shape[0][0]
        size = self.n-(shape[-1][1]-start)+1
        valid = np.ones(size, bool)
        for a, b in shape:
            for c, d in blocked:
                left, right = max(0, c-(b-start)+1), min(size, d-(a-start))
                if left < right:
                    valid[left:right] = False
        count = int(valid.sum())
        out = {}
        for w in SCALES:
            vals = [self.peak(b-a, w)[a-start:a-start+size] for a, b in shape if b-a >= w]
            if count and vals:
                v = np.maximum.reduce(vals)
                out[w] = int(np.count_nonzero(valid & (v <= v[start])))/count
        return out, count

    def expand(self, vit, pool, k):
        quota = int((len(pool)-k)*.2+.5)
        grid = _window_starts(self.n, 240, 60)
        high = np.median([rankdata(self.peak(240, w)[grid]) for w in SCALES], axis=0)
        low = rankdata([vit[s:s+240].mean() for s in grid])
        new = []
        for s in grid[np.argsort(low-high, kind="stable")].tolist():
            if len(new) == quota:
                break
            if all(abs(s-j) >= 240 for j in pool) and all(abs(s-j) >= 120 for j in new):
                new.append(s)
        return pool[:len(pool)-len(new)]+new

    def pair(self, i, j, n, d):
        p = dict(i=i, j=j, length=len(n), scores={})
        if not n:
            p["skip"] = "empty"
            return p
        p["scores"]["sum"] = int(self.rank[list(n)].sum()-self.rank[list(d)].sum())
        a, b = runs(n), runs(d)
        x, nx = self.pct(a, a+b)
        y, ny = self.pct(b, a+b)
        p.update(N=a, D=b, bg=[nx, ny], N_pct=x, D_pct=y)
        scales = sorted(x.keys() & y.keys())
        if 16 in scales:
            p["scores"]["s16"] = round(x[16]-y[16], 14)
        if len(scales) < 2:
            p["skip"] = "no_background" if min(nx, ny) == 0 else "few_scales"
            return p
        u, v = [x[w] for w in scales], [y[w] for w in scales]
        p["scores"]["multi"] = round(float(np.median(u)-np.median(v)), 14)
        p["conservative"] = sum(t >= .95 for t in u) >= 2 and max(v) < .8
        return p


def select(r, p4):
    series, pool, h = r["series"], r["pools"]["A"], r["choices"]["H0"]
    k = len(h)
    vit = _read_h0_x30(ROOT/"headroom_a1_full/scores", series, r["T"])
    peaks = Peaks(vit)
    pools = {"old": pool, "new": peaks.expand(vit, pool, k)}
    windows = {s: set(range(s, s+240)) for s in set().union(*pools.values())}
    u = set.union(*(windows[s] for s in h))
    pairs, plans = {}, {"H0": h, "NMS240": r["choices"]["NMS240"]}
    packet = p4.get(series)
    if packet:
        assert packet[1] == pool and len(packet[2]) == len(pool)
    for src, candidates in pools.items():
        assert len(pool) == len(candidates) and candidates[:k] == h
        pairs[src] = []
        for j in range(k, len(candidates)):
            for i in reversed(range(k)):
                v = set.union(*(windows[s] for s in h[:i]+h[i+1:]+[candidates[j]]))
                if len(u) != len(v):
                    continue
                p = peaks.pair(i, j, v-u, u-v)
                if packet and src == "old" and i == k-1 and p["length"]:
                    p["scores"]["P4"] = packet[2][j]-packet[2][i]
                pairs[src].append(p)
        for scope in ("last", "any"):
            options = [p for p in pairs[src] if scope == "any" or p["i"] == k-1]
            prefix = src+"."+scope+"."
            use_p4 = packet and prefix == "old.last."
            for method in ["sum", "s16", "multi", "strict"] + (["P4"] if use_p4 else []):
                field = "multi" if method == "strict" else method
                ok = [p for p in options if p["scores"].get(field, 0) > 0 and
                      (method != "strict" or p["conservative"])]
                plan = h.copy()
                if ok:
                    best = max(ok, key=lambda p: p["scores"][field])
                    plan[best["i"]] = candidates[best["j"]]
                assert len(set(plan)) == k and width(plan) == width(h)
                plans[prefix+method] = plan
            if use_p4:
                plans[prefix+"agree"] = plans[prefix+"P4"] if plans[prefix+"P4"] == plans[prefix+"multi"] else h
    return dict(series=series, group=r["group_id"], family=series.split("_")[1], crop=r["crop"],
                T=r["T"], packet=packet, pools=pools, pairs=pairs, plans=plans)


if __name__ == "__main__":
    start = process_time()
    p4 = json.loads(Path("p4.json").read_text())
    rows = [select(r, p4) for r in json.loads(Path("../plans.json").read_text())]
    assert sum(bool(r["packet"]) for r in rows) == 64
    counts = [sum(scope == "any" or p["i"] == len(r["plans"]["H0"])-1
                  for r in rows for p in r["pairs"]["old"]) for scope in ("last", "any")]
    assert counts == [2164, 7129]
    Path("selection.json").write_text(json.dumps(rows, separators=(",", ":")))
    Path("time.txt").write_text(str(process_time()-start))
    print(counts, process_time()-start)

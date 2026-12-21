"""Reveal and per-series / per-event scoring (RUN.md G4, EVALUATION.md 1, 3, 4).

python nf_evaluate.py reveal PUBLISHED.json        # gate: all_pass + digests, writes reveal.json
python nf_evaluate.py score BATCH [--root DIR]     # truth enters here only, after reveal
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"

import numpy as np
import pandas as pd

import legacy
import nf
import nf_cohorts
import nf_v2

BINS = (("one", 1, 1), ("two60", 2, 60), ("long", 61, 10 ** 9))
SWAP_MASKS = ("N0/NA", "N1/NA", "V2/NA", "V2_PICK/NA", "N6/26011", "N5/26011", "N7/26011")
LOCATORS = ("native", "A", "U", "N5_d", "N6_d", "N6_p", "N7_p")
CAP_MASKS = ("N0/NA", "N1/NA", "V2/NA", "N6/26011")


def wbin(w):
    for name, lo, hi in BINS:
        if lo <= w <= hi:
            return name


def reveal(published):
    vdir = legacy.work() / "verified"
    ap = json.loads((vdir / "all_pass.json").read_text())
    pub = json.loads(Path(published).read_text())
    assert ap["seals"] == pub["seals"], "all_pass does not match publication"
    for b, h in pub["seals"].items():
        assert nf.digest(legacy.work() / "pred" / b / "seal.json") == h, b
    rec = dict(published=pub, all_pass_utc=ap["all_pass_utc"], max_verified_utc=ap["max_verified_utc"],
               reveal_utc=nf.utc())
    assert rec["max_verified_utc"] <= rec["all_pass_utc"] <= rec["reveal_utc"]
    out = legacy.work() / "scored" / "reveal.json"
    if out.exists():
        raise FileExistsError("already revealed")
    nf.atomic(out, json.dumps(rec, indent=1, sort_keys=True).encode())
    print("REVEAL", rec["reveal_utc"], flush=True)


# ---------------------------------------------------------------- per series
G = {}


def match(graph):
    last, n = -1, 0
    for g in graph:
        for i in g:
            if i > last:
                last, n = i, n + 1
                break
    return n


def series_rows(key):
    tr = G["truth"][key]
    T, events = tr["T"], [tuple(e) for e in tr["events"]]
    y = np.zeros(T, bool)
    for a, b in events:
        y[a:b] = True
    normal_pts = int(T - y.sum())
    first = events[0][0] if events else None
    last = events[-1][1] if events else None
    segs_by = G["alarms"].get(key, {})
    quiet = G["quiet"].get(key, {})
    rows, ev_rows = [], []
    combos = [(m, s) for m, s in G["arms"]]
    for (m, s) in combos:
        for direction in nf.DIRECTIONS:
            for alpha in nf.ALPHAS:
                modes = [("raw", segs_by.get((m, s, direction, alpha), []))]
                if alpha == 0.1:
                    r = quiet.get((m, s, direction))
                    if r is not None and r != "NA":
                        modes.append(("NF_QUIET", modes[0][1] if r == "1" else []))
                    if m == "V2":  # v2's own frozen QUIET95 (segment subset), alpha 0.1 only
                        modes.append(("V2_QUIET95", segs_by.get((nf_v2.QUIET_ARM, "NA", direction, alpha), [])))
                for mode, segs in modes:
                    bounds = [(a, b) for a, b, _ in segs]
                    tp, fp, fn, m11 = nf.count(bounds, events)
                    pos = np.zeros(T, bool)
                    for a, b in bounds:
                        pos[a:b] = True
                    inside = int((pos & y).sum())
                    out_mask = pos & ~y
                    outside = int(out_mask.sum())
                    row = dict(key=key, method=m, model_seed=s, direction=direction, alpha=alpha, mode=mode,
                               T=T, events=len(events), alerts=len(bounds), TP=tp, FP=fp, FN=fn, TP11=m11,
                               FP11=len(bounds) - m11, FN11=len(events) - m11, inside=inside, outside=outside,
                               normal_points=normal_pts, pure_normal=int(not events),
                               alerted=int(bool(bounds)),
                               peaks_outside=sum(1 for _, _, p in segs if not y[p]))
                    if events:
                        row.update(out_before=int(out_mask[:first].sum()), out_after=int(out_mask[last:].sum()),
                                   out_between=outside - int(out_mask[:first].sum()) - int(out_mask[last:].sum()))
                    else:
                        row.update(out_before=0, out_after=0, out_between=0)
                    graph = [[i for i, (a, b) in enumerate(bounds) if a < e and st < b] for st, e in events]
                    distinct_cov = sum(bool(g) for g in graph)
                    row.update(distinct_covered=distinct_cov, multi_cover=sum(len(g) > 1 for g in graph),
                               long_fragmented=sum(len(g) > 1 and (e - st) > 60 for g, (st, e) in zip(graph, events)),
                               multi_event_alarms=sum(1 for i, (a, b) in enumerate(bounds)
                                                      if sum(a < e and st < b for st, e in events) > 1))
                    for name, lo, hi in BINS:
                        sel = [j for j, (st, e) in enumerate(events) if lo <= e - st <= hi]
                        row[f"N_{name}"] = len(sel)
                        row[f"C_{name}"] = sum(bool(graph[j]) for j in sel)
                        row[f"P_{name}"] = sum(any(st <= segs[i][2] < e for i in graph[j])
                                               for j in sel for st, e in [events[j]])
                    rows.append(row)
                    if mode == "raw":
                        for j, (st, e) in enumerate(events):
                            hit = any(st <= segs[i][2] < e for i in graph[j])
                            ev_rows.append((key, j, e - st, m, s, direction, alpha, int(bool(graph[j])), int(hit),
                                            len(graph[j])))
    return rows, ev_rows, extra_rows(key, events, T, segs_by) + (overlap_rows(key, events, T, y, segs_by),)


OVERLAPS = (("N0/NA", "V2/NA", "N6/26011"), ("N0/NA", "N1/NA", "N6/26011"))
FP_PAIRS = (("N6/26011", "N0/NA"), ("N0/NA", "N6/26011"), ("N6/26011", "V2/NA"), ("V2/NA", "N6/26011"),
            ("N6/26011", "N1/NA"), ("N1/NA", "N6/26011"))


def overlap_rows(key, events, T, y, segs_by):
    """Normal-time three-bit cells [N0,V2,N6] and [N0,N1,N6] (left = highest bit) and
    FP-segment classes (EVALUATION.md 3)."""
    out = []
    for direction in nf.DIRECTIONS:
        for alpha in nf.ALPHAS:
            masks = {}
            for name in set(x for o in OVERLAPS for x in o):
                m, s = name.split("/")
                pos = np.zeros(T, bool)
                for a, b, _ in segs_by.get((m, s, direction, alpha), []):
                    pos[a:b] = True
                masks[name] = pos
            for trio in OVERLAPS:
                code = (masks[trio[0]].astype(int) * 4 + masks[trio[1]].astype(int) * 2
                        + masks[trio[2]].astype(int))[~y]
                cnt = np.bincount(code, minlength=8)
                label = "cell[" + ",".join(t.split("/")[0] for t in trio) + "]"
                for c in range(8):
                    out.append((key, label, direction, alpha, format(c, "03b"), "", int(cnt[c])))
            for xa, xb in FP_PAIRS:
                ma, sa = xa.split("/")
                mb, sb = xb.split("/")
                A = segs_by.get((ma, sa, direction, alpha), [])
                B = segs_by.get((mb, sb, direction, alpha), [])
                fpA = [(a, b) for a, b, _ in A if not y[a:b].any()]
                fpB = [(a, b) for a, b, _ in B if not y[a:b].any()]
                tpB = [(a, b) for a, b, _ in B if y[a:b].any()]
                cls = [0, 0, 0]
                for a, b in fpA:
                    if any(a < d and c < b for c, d in fpB):
                        cls[0] += 1
                    elif any(a < d and c < b for c, d in tpB):
                        cls[1] += 1
                    else:
                        cls[2] += 1
                for i, name in enumerate(("other_fp", "other_tp_extension", "neither")):
                    out.append((key, "fp_class", direction, alpha, f"{xa}|{xb}", name, cls[i]))
    return out


def extra_rows(key, events, T, segs_by):
    """Same-mask peak swap and candidate capacity (EVALUATION.md 4.3-4.4)."""
    loc = G["locators"](key)
    swap, cap = [], []
    for name in SWAP_MASKS:
        m, s = name.split("/")
        for direction in nf.DIRECTIONS:
            for alpha in nf.ALPHAS:
                segs = segs_by.get((m, s, direction, alpha), [])
                bounds = [(a, b) for a, b, _ in segs]
                graph = [[i for i, (a, b) in enumerate(bounds) if a < e and st < b] for st, e in events]
                base = nf.count(bounds, events)
                for lname, x in [("native", None)] + list(loc.items()):
                    if lname == "native":
                        pk = [p for _, _, p in segs]
                    elif x is None or lname in ("L", "G", "D000"):
                        continue
                    else:
                        pk = [nf.peak(x, a, b) for a, b in bounds]
                    for bname, lo, hi in BINS:
                        sel = [j for j, (st, e) in enumerate(events) if lo <= e - st <= hi]
                        if not sel:
                            continue
                        swap.append((key, name, direction, alpha, lname, bname, len(sel),
                                     sum(bool(graph[j]) for j in sel),
                                     sum(any(st <= pk[i] < e for i in graph[j]) for j in sel for st, e in [events[j]]),
                                     base[0], base[1], base[2], base[3]))
                if name in CAP_MASKS and events:
                    raws = [loc[k] for k in ("L", "G", "D000", "U")]
                    p6 = loc.get("N6_p")
                    for bname, lo, hi in BINS:
                        sel = set(j for j, (st, e) in enumerate(events) if lo <= e - st <= hi)
                        if not sel:
                            continue
                        g_any = [graph[j] if j in sel else [] for j in range(len(events))]
                        g4, g4p = [], []
                        for j, (st, e) in enumerate(events):
                            k4, k4p = [], []
                            if j in sel:
                                for i in graph[j]:
                                    a, b = bounds[i]
                                    in4 = any(st <= nf.peak(r, a, b) < e for r in raws)
                                    inp = p6 is not None and st <= nf.peak(p6, a, b) < e
                                    if in4:
                                        k4.append(i)
                                    if in4 or inp:
                                        k4p.append(i)
                            g4.append(k4)
                            g4p.append(k4p)
                        U = loc["U"]
                        PU = sum(any(st <= nf.peak(U, *bounds[i]) < e for i in graph[j])
                                 for j in sel for st, e in [events[j]])
                        Pp = (sum(any(st <= nf.peak(p6, *bounds[i]) < e for i in graph[j])
                                  for j in sel for st, e in [events[j]]) if p6 is not None else -1)
                        cap.append((key, name, direction, alpha, bname, len(sel), sum(bool(graph[j]) for j in sel),
                                    match(g_any), match(g4), match(g4p), PU, Pp))
    return swap, cap


def locators_factory(root):
    def get(key):
        with np.load(root / "local" / f"{key}.npz", allow_pickle=False) as f:
            ch = {k: f[k] for k in nf.CHANNELS}
        out = {"A": ch["A"], "U": nf.U(ch), "L": ch["local_P"], "G": ch["overview_P"], "D000": ch["D000"]}
        for m, field, name in (("N5", "d", "N5_d"), ("N6", "d", "N6_d"), ("N6", "p", "N6_p"), ("N7", "p", "N7_p")):
            p = root / "fusion" / m / "26011" / f"{key}.npz"
            if p.exists():
                with np.load(p, allow_pickle=False) as f:
                    out[name] = np.asarray(f[field], dtype=np.float64)
            else:
                out[name] = None
        return out
    return get


def score(batch, root, workers):
    scored = legacy.work() / "scored"
    if not (scored / "reveal.json").exists():
        raise PermissionError("no reveal record")
    rv = json.loads((scored / "reveal.json").read_text())
    if batch != nf.SMOKE:
        assert batch in rv["published"]["seals"]
        assert nf.digest(root / "seal.json") == rv["published"]["seals"][batch]
    truth = nf_cohorts.truth(batch)
    seal = json.loads((root / "seal.json").read_text())
    man = pd.DataFrame(seal["manifest"])
    assert set(truth) == set(man.key)
    al = pd.read_csv(root / "predictions" / "alarms.csv.gz", dtype={"key": str, "model_seed": str},
                     keep_default_na=False)
    qd = pd.read_csv(root / "predictions" / "quiet.csv.gz", dtype={"key": str, "model_seed": str, "retain": str},
                     keep_default_na=False)
    alarms = {}
    for (k, m, s, d, a), g in al.groupby(["key", "method", "model_seed", "direction", "alpha"], sort=False):
        g = g.sort_values("mask_id")
        alarms.setdefault(k, {})[(m, s, d, float(a))] = list(zip(g.start.astype(int), g.end.astype(int),
                                                                  g.peak.astype(int)))
    quiet = {}
    for r in qd.itertuples():
        quiet.setdefault(r.key, {})[(r.method, r.model_seed, r.direction)] = r.retain
    arms = ([(m, "NA") for m in nf.FREE] + [(m, "NA") for m in nf_v2.ARMS] +
            [tuple(x.split("/")) for x in seal["registered_models"]])
    G.update(truth=truth, alarms=alarms, quiet=quiet, arms=arms, locators=locators_factory(root))
    keys = sorted(truth)
    rows, evs, swaps, caps, ovs = [], [], [], [], []
    with Pool(workers) as pool:  # fork: workers share G
        for r, e, (sw, cp, ov) in pool.imap(series_rows, keys, chunksize=4):
            rows += r
            evs += e
            swaps += sw
            caps += cp
            ovs += ov
    meta = man.set_index("key")
    per = pd.DataFrame(rows)
    for c in ("source", "pair", "group", "T"):
        per[c if c != "T" else "T_m"] = per.key.map(meta[c])
    per["batch"] = batch
    for k in ("gap", "condition", "width", "p", "r", "block", "side"):
        per[k] = per.key.map({kk: (truth[kk].get(k) if truth[kk].get(k) is not None else "NA") for kk in truth})
    out = scored / batch
    out.mkdir(parents=True, exist_ok=True)
    nf.write_csv(per.drop(columns="T_m"), out / "per_series.csv.gz")
    ev = pd.DataFrame(evs, columns=["key", "event_id", "width", "method", "model_seed", "direction", "alpha",
                                    "covered", "hit", "segments"])
    ev["batch"] = batch
    ev["bin"] = ev.width.map(wbin)
    ev["source"] = ev.key.map(meta["source"])
    for k in ("gap", "condition", "block", "pattern"):
        ev[k] = ev.key.map({kk: str(truth[kk].get(k)) for kk in truth})
    nf.write_csv(ev, out / "events.csv.gz")
    nf.write_csv(pd.DataFrame(swaps, columns=["key", "mask", "direction", "alpha", "locator", "bin", "N", "C", "P",
                                              "TP", "FP", "FN", "TP11"]), out / "location_by_mask.csv.gz")
    nf.write_csv(pd.DataFrame(caps, columns=["key", "mask", "direction", "alpha", "bin", "N", "C", "K_any", "K4",
                                             "K4p", "P_U", "P_p"]), out / "capacity.csv.gz")
    nf.write_csv(pd.DataFrame(ovs, columns=["key", "kind", "direction", "alpha", "cell", "class", "n"]),
                 out / "normal_overlap.csv.gz")
    truth_events = pd.DataFrame([(k, j, a, b, b - a) for k in keys for j, (a, b) in enumerate(truth[k]["events"])],
                                columns=["key", "event_id", "start", "end", "width"])
    nf.write_csv(truth_events, out / "truth_events.csv.gz")
    print(batch, "scored", len(per), len(ev), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("reveal", "score"))
    ap.add_argument("arg")
    ap.add_argument("--root", type=Path)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    if a.what == "reveal":
        reveal(a.arg)
    else:
        score(a.arg, a.root or legacy.work() / "pred" / a.arg, a.workers)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    main()

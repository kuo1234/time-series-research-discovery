"""C1 baseline replay / legacy regression and C3 DEV tables (RUN.md B).

python nf_audit.py replay      # all legacy series: N0/A3P/N1/Y/N1_pre vs tri-v1 detect,
                               # archived predictions and the released evaluator
python nf_audit.py s6regress   # isolated: old S4-S6 bidirectional F1-max vs tri-v1 summary
python nf_audit.py dev         # TRAIN and VAL DEV tables (never fed to any model)
python nf_audit.py v2          # frozen tri-v2 FULL replay on all legacy TRAIN/VAL/CAL series,
                               # bitwise comparison with the published tri-v2 DEV predictions
"""
import argparse
import gzip
import importlib.util
import json
import sys
from collections import defaultdict
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import data
import legacy
import nf
import nf_v2

WIDTH_BINS = (("one", 1, 1), ("two60", 2, 60), ("long", 61, 10 ** 9))


def wbin(w):
    for name, lo, hi in WIDTH_BINS:
        if lo <= w <= hi:
            return name


@lru_cache(maxsize=1)
def tri_detect():
    path = legacy.tree("tri") / "tri_validation/driver/detect.py"
    spec = importlib.util.spec_from_file_location("nf_tri_detect", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@lru_cache(maxsize=1)
def author():
    import os
    path = os.environ["NF_EU"]
    assert nf.digest(path) == nf.EVALUATOR_SHA
    spec = importlib.util.spec_from_file_location("nf_eu", path)
    eu = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eu)
    return eu


def closed(ix):
    return [(int(a), int(b) - 1) for a, b in ix]


def all_arms(ch):
    """{(arm, direction): {alpha: (thr, segs)}} for the training-free arms."""
    out = {}
    for direction in nf.DIRECTIONS:
        for arm, (H, loc) in nf.free_scores(ch, direction).items():
            out[arm, direction] = nf.alarms_from(H, loc)
    return out


def load29(batch, key):
    with np.load(legacy.work() / "archives" / batch / "local" / f"{key}.npz", allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def replay_one(args):
    batch, key, T, events = args
    pts = load29(batch, key)
    ch = {k: pts[k] for k in nf.CHANNELS}
    mine = all_arms(ch)
    det = tri_detect()
    alarms, markers, _ = det.predict(pts, T)
    ref = defaultdict(list)
    for r in alarms:
        ref[r["arm"], r["direction"], r["alpha"]].append((r["start"], r["end"]))
    mk = {(r["arm"], r["direction"], r["alpha"], r["parent_id"], r["marker"]): r["peak"] for r in markers}
    rows = []
    for arm, tarm, marker in (("N0", "A", "A"), ("A3P", "A", "LGM_0"), ("N1", "A+B", "LGM_0"),
                              ("Y", "A+D000", "LGM_0")):
        for direction in nf.DIRECTIONS:
            for alpha in nf.ALPHAS:
                thr, segs = mine[arm, direction][alpha]
                seg_ok = [(a, b) for a, b, _ in segs] == ref[tarm, direction, alpha]
                pk_ok = seg_ok and all(mk[tarm, direction, alpha, i, marker] == p for i, (_, _, p) in enumerate(segs))
                rows.append(dict(batch=batch, key=key, check="tri_detect", arm=arm, direction=direction,
                                 alpha=alpha, ok=bool(seg_ok and pk_ok)))
    # released evaluator: N0_F with its built-in smoothing; N0_Bi as Bi(A) with smoothing off
    eu = author()
    A = np.asarray(ch["A"], dtype=float)
    for direction, vec, smoothing in (("F", A, True), ("Bi", nf.Bi(A), False)):
        for alpha in nf.ALPHAS:
            got = eu.compute_detection_intervals(vec, alpha, smoothing=smoothing)[0]
            segs = [(a, b) for a, b, _ in mine["N0", direction][alpha][1]]
            ok = [tuple(x) for x in got] == closed(segs)
            if events is not None:
                tp, fp, fn, _ = nf.count(segs, events)
                m = eu.window_wise_metrics(closed(events), closed(segs))
                ok = ok and m == dict(TP=tp, FP=fp, FN=fn)
            rows.append(dict(batch=batch, key=key, check="author_evaluator", arm="N0", direction=direction,
                             alpha=alpha, ok=bool(ok)))
    return rows, {(arm, d, al): [(a, b, p) for a, b, p in v[al][1]] for (arm, d), v in mine.items() for al in nf.ALPHAS}


def archived(batch):
    root = legacy.work() / "archives" / batch / "results" / "predictions"
    al = pd.read_csv(root / "alarms.csv.gz", dtype={"key": str})
    mk = pd.read_csv(root / "markers.csv.gz", dtype={"key": str})
    return al, mk


def compare_archive(batch, mine):
    al, mk = archived(batch)
    if "parent" in al:  # AD-v1: raw parents of arm A only
        al = al[(al.arm == "A") & (al.parent == "A")]
        arms = {"N0": "A"}
    else:
        arms = {"N0": "A", "N1": "A+B", "Y": "A+D000"}
    al = al[al.arm.isin(arms.values())]
    groups = {k: list(zip(g.start, g.end)) for k, g in al.sort_values("parent_id").groupby(
        ["key", "arm", "direction", "alpha"])}
    rows = []
    for arm, tarm in arms.items():
        for direction in nf.DIRECTIONS:
            for alpha in nf.ALPHAS:
                n = bad = 0
                for key, segs in mine.items():
                    s = [(a, b) for a, b, _ in segs[arm, direction, alpha]]
                    ref = groups.get((key, tarm, direction, alpha), [])
                    n += 1
                    bad += s != [(int(a), int(b)) for a, b in ref]
                rows.append(dict(batch=batch, check="archived_alarms", arm=arm, direction=direction,
                                 alpha=alpha, series=n, mismatched=bad, status="PASS" if bad == 0 else "FAIL"))
    # markers: A peak for N0 and LGM_0 for A3P/N1/Y where archived
    mcol = "marker"
    if mcol in mk:
        want = [("N0", "A", "A"), ("A3P", "A", "LGM_0"), ("N1", "A+B", "LGM_0"), ("Y", "A+D000", "LGM_0")]
        idx = {(r.key, r.arm, r.direction, r.alpha, r.parent_id, r.marker): r.peak for r in mk.itertuples()
               if (r.arm, r.marker) in {(t, m) for _, t, m in want}}
        for arm, tarm, marker in want:
            if not any(k[1] == tarm and k[5] == marker for k in list(idx)[:200000]):
                continue
            for direction in nf.DIRECTIONS:
                for alpha in nf.ALPHAS:
                    n = bad = 0
                    for key, segs in mine.items():
                        for i, (_, _, p) in enumerate(segs[arm, direction, alpha]):
                            r = idx.get((key, tarm, direction, alpha, i, marker))
                            if r is None:
                                continue
                            n += 1
                            bad += int(r) != p
                    rows.append(dict(batch=batch, check="archived_markers", arm=arm, direction=direction,
                                     alpha=alpha, series=n, mismatched=bad,
                                     status="PASS" if (bad == 0 and n > 0) else "FAIL"))
    return rows


def labels_for(batch, roles):
    with gzip.open(legacy.work() / "labels" / f"{batch}.json.gz") as f:
        lab = json.loads(f.read())
    return {k: v for k, v in lab.items() if v["role"] in roles}


def replay(workers):
    split, _ = data.split_manifest()
    out_rows, arch_rows, cache = [], [], {}
    for batch in nf.LEGACY:
        sp = split[split.batch == batch]
        lab = labels_for(batch, {"TRAIN", "VAL", "CAL"})
        jobs = [(batch, k, int(T), [tuple(e) for e in lab[k]["events"]] if k in lab else None)
                for k, T in zip(sp.key, sp["T"])]
        with Pool(workers) as pool:
            res = pool.map(replay_one, jobs, chunksize=4)
        mine = {}
        for (rows, segs), job in zip(res, jobs):
            out_rows += rows
            mine[job[1]] = segs
        arch_rows += compare_archive(batch, mine)
        cache[batch] = mine
        print(batch, "replayed", len(jobs), flush=True)
    df = pd.DataFrame(out_rows)
    summ = (df.groupby(["batch", "check", "arm", "direction", "alpha"]).ok
            .agg(series="size", matched="sum").reset_index())
    summ["mismatched"] = summ.series - summ.matched
    summ["status"] = np.where(summ.mismatched == 0, "PASS", "FAIL")
    reg = pd.concat([summ.drop(columns="matched"), pd.DataFrame(arch_rows)], ignore_index=True)
    return reg, cache


def s6regress(workers):
    """Isolated old-program check of the published S4-S6 F1-max (uses S6 injected labels
    only inside this process; only aggregate numbers leave it)."""
    tri_c = legacy.cohorts("tri")
    rows = []
    agg = defaultdict(lambda: np.zeros(3, dtype=np.int64))
    for batch in ("S4", "S5", "S6"):
        tr = tri_c.truth(batch)
        man = legacy.roster(batch)
        jobs = [(batch, k, int(T), [tuple(e) for e in nf.runs(tr[k]["y"])]) for k, T in zip(man.key, man["T"])]
        with Pool(workers) as pool:
            res = pool.map(_s6_one, jobs, chunksize=4)
        for (k, src, counts) in res:
            for key2, c in counts.items():
                agg[(src,) + key2] += c
        print("s6regress", batch, len(jobs), flush=True)
    out = {}
    for arm in ("N0", "N1", "V2"):
        for direction in nf.DIRECTIONS:
            per_src = []
            for src in ("sin", "square", "chirp", "ar"):
                best = max(nf.f1(*agg[(src, arm, direction, al)]) for al in nf.ALPHAS)
                per_src.append(best)
            out[arm, direction] = float(np.mean(per_src))
    # tri-v1 summary (N0, N1) and the tri-v2 CPU publication (FULL Bi 60.96%, PR #123 comment 7898876899)
    expected = {("N0", "Bi"): 0.5594, ("N1", "Bi"): 0.6663, ("N0", "F"): 0.5556, ("V2", "Bi"): 0.6096}
    for (arm, direction), v in out.items():
        e = expected.get((arm, direction))
        rows.append(dict(batch="S4+S5+S6", check="published_F1max", arm=arm, direction=direction, alpha="max",
                         series=1728, mismatched=0 if e is None or round(v, 4) == e else 1,
                         status="PASS" if e is None or round(v, 4) == e else "FAIL", value=v,
                         expected=e if e is not None else "NA"))
    return pd.DataFrame(rows)


def _s6_one(args):
    batch, key, T, events = args
    pts = load29(batch, key)
    ch = {k: pts[k] for k in nf.CHANNELS}
    mine = all_arms(ch)
    _, v2 = nf_v2.run(pts, T)
    counts = {}
    for arm in ("N0", "N1", "V2"):
        for direction in nf.DIRECTIONS:
            for alpha in nf.ALPHAS:
                if arm == "V2":
                    segs = [(a, b) for a, b, *_ in v2.get(("FULL", direction, alpha), [])]
                else:
                    segs = [(a, b) for a, b, _ in mine[arm, direction][alpha][1]]
                tp, fp, fn, _ = nf.count(segs, events)
                counts[(arm, direction, alpha)] = np.array([tp, fp, fn])
    return key, _source(batch, key), counts


@lru_cache(maxsize=None)
def _sources(batch):
    split, _ = data.split_manifest()
    sp = split[split.batch == batch]
    return dict(zip(sp.key, sp.source))


def _source(batch, key):
    return _sources(batch)[key]


# ------------------------------------------------------------------ DEV tables
def match(graph):
    last, n = -1, 0
    for g in graph:
        for i in g:
            if i > last:
                last, n = i, n + 1
                break
    return n


def dev_one(args):
    batch, key, T, events, role = args
    pts = load29(batch, key)
    ch = {k: pts[k] for k in nf.CHANNELS}
    mine = all_arms(ch)
    _, v2 = nf_v2.run(pts, T)
    raw = {"L": ch["local_P"], "G": ch["overview_P"], "D000": ch["D000"], "U": nf.U(ch)}
    ev_rows, norm_rows, cap_rows = [], [], []
    for direction in nf.DIRECTIONS:
        for alpha in nf.ALPHAS:
            segs = {arm: mine[arm, direction][alpha][1] for arm in ("N0", "A3P", "N1", "Y")}
            segs["V2"] = [(a, b, p) for a, b, p, _, _ in v2.get(("FULL", direction, alpha), [])]
            if not events:
                for trio in (("N0", "N1", "Y"), ("N0", "N1", "V2")):
                    bits = tuple(int(bool(segs[a])) for a in trio)
                    norm_rows.append(dict(role=role, batch=batch, direction=direction, alpha=alpha,
                                          trio="[" + ",".join(trio) + "]", cell="".join(map(str, bits)),
                                          **{f"fp_{a}": len(segs[a]) for a in trio}))
                continue
            for j, (s, e) in enumerate(events):
                r = dict(role=role, batch=batch, key=key, event=j, width=e - s, bin=wbin(e - s),
                         direction=direction, alpha=alpha)
                for arm in ("N0", "A3P", "N1", "Y", "V2"):
                    inter = [(a, b, p) for a, b, p in segs[arm] if a < e and s < b]
                    r[f"cov_{arm}"] = int(bool(inter))
                    r[f"hit_{arm}"] = int(any(s <= p < e for _, _, p in inter))
                    r[f"nseg_{arm}"] = len(inter)
                ev_rows.append(r)
            # capacity on X (N1) segments and on V2 FULL children (P_U: the arm's own peak)
            for mask in ("N1", "V2"):
                xs = segs[mask]
                graph_any = [[i for i, (a, b, _) in enumerate(xs) if a < e and s < b] for s, e in events]
                graph4 = []
                for (s, e), g in zip(events, graph_any):
                    keep = []
                    for i in g:
                        a, b, _ = xs[i]
                        if any(s <= nf.peak(raw[f], a, b) < e for f in raw):
                            keep.append(i)
                    graph4.append(keep)
                for name, lo, hi in WIDTH_BINS:
                    sel = [j for j, (s, e) in enumerate(events) if lo <= e - s <= hi]
                    if not sel:
                        continue
                    cap_rows.append(dict(role=role, batch=batch, mask="X" if mask == "N1" else mask,
                                         direction=direction, alpha=alpha, bin=name,
                                         N=len(sel), C=sum(bool(graph_any[j]) for j in sel),
                                         K_any=match([graph_any[j] if j in sel else [] for j in range(len(events))]),
                                         K4=match([graph4[j] if j in sel else [] for j in range(len(events))]),
                                         P_U=sum(any(events[j][0] <= nf.peak(raw["U"], xs[i][0], xs[i][1]) < events[j][1]
                                                     for i in graph_any[j]) for j in sel),
                                         P_native=sum(any(events[j][0] <= xs[i][2] < events[j][1]
                                                          for i in graph_any[j]) for j in sel)))
    return ev_rows, norm_rows, cap_rows


def dev(workers, out):
    split, _ = data.split_manifest()
    E, N, C = [], [], []
    for role, batches in (("TRAIN", nf.ROLES["TRAIN"]), ("VAL", nf.ROLES["VAL"])):
        for batch in batches:
            lab = labels_for(batch, {role})
            sp = split[(split.batch == batch) & (split.role == role)]
            jobs = [(batch, k, int(T), [tuple(e) for e in lab[k]["events"]], role) for k, T in zip(sp.key, sp["T"])]
            with Pool(workers) as pool:
                for e, n, c in pool.imap(dev_one, jobs, chunksize=4):
                    E += e
                    N += n
                    C += c
            print("dev", role, batch, flush=True)
    E, N, C = pd.DataFrame(E), pd.DataFrame(N), pd.DataFrame(C)
    out.mkdir(parents=True, exist_ok=True)
    keys = ["role", "batch", "direction", "alpha", "bin"]
    # eight cells (left = highest bit) for coverage and hit, per width bin
    parts = []
    for trio in (("N0", "N1", "Y"), ("A3P", "N1", "Y"), ("N0", "N1", "V2"), ("A3P", "N1", "V2"),
                 ("N0", "V2", "N1")):
        for k in ("cov", "hit"):
            cell = E[f"{k}_{trio[0]}"].astype(str) + E[f"{k}_{trio[1]}"].astype(str) + E[f"{k}_{trio[2]}"].astype(str)
            parts.append(E.assign(trio="[" + ",".join(trio) + "]", kind=k, cell=cell))
    cells = pd.concat(parts).groupby(keys + ["trio", "kind", "cell"]).size().rename("events").reset_index()
    nf.write_csv(cells, out / "event_cells.csv")
    ex = E.assign(
        A_has_X_lost=(E.cov_N0 == 1) & (E.cov_N1 == 0),
        Y_rescues=(E.cov_N0 == 1) & (E.cov_N1 == 0) & (E.cov_Y == 1),
        X_covers_peak_wrong=(E.cov_N1 == 1) & (E.hit_N1 == 0),
        A3P_hit_X_lost=(E.hit_A3P == 1) & (E.hit_N1 == 0),
        X_split=(E.nseg_N1 > 1), A_split=(E.nseg_N0 > 1),
        A_has_V2_lost=(E.cov_N0 == 1) & (E.cov_V2 == 0),
        X_lost_V2_recovers=(E.cov_N1 == 0) & (E.cov_V2 == 1),
        V2_covers_peak_wrong=(E.cov_V2 == 1) & (E.hit_V2 == 0),
        A3P_hit_V2_lost=(E.hit_A3P == 1) & (E.hit_V2 == 0),
        V2_split=(E.nseg_V2 > 1), long_V2_split=(E.nseg_V2 > 1) & (E.width > 60))
    flags = ["A_has_X_lost", "Y_rescues", "X_covers_peak_wrong", "A3P_hit_X_lost", "X_split", "A_split",
             "A_has_V2_lost", "X_lost_V2_recovers", "V2_covers_peak_wrong", "A3P_hit_V2_lost", "V2_split",
             "long_V2_split"]
    cls = ex.groupby(keys)[flags].sum().reset_index()
    tot = E.groupby(keys).size().rename("events").reset_index()
    nf.write_csv(tot.merge(cls, on=keys), out / "exchange.csv")
    nf.write_csv(N.groupby(["role", "batch", "direction", "alpha", "trio", "cell"]).agg(
        series=("cell", "size"), fp_N0=("fp_N0", "sum"), fp_N1=("fp_N1", "sum"), fp_Y=("fp_Y", "sum"),
        fp_V2=("fp_V2", "sum")).reset_index(), out / "normal_cells.csv")
    nf.write_csv(C.groupby(["role", "batch", "mask", "direction", "alpha", "bin"])[
        ["N", "C", "K_any", "K4", "P_U", "P_native"]].sum().reset_index(), out / "capacity.csv")
    # guaranteed per series: a U-peak lies in at most one event (P_U <= K4); a native peak
    # need not be one of the four raw maxima, so only P_native <= K_any
    assert ((C.K4 <= C.K_any) & (C.K_any <= C.C) & (C.C <= C.N) & (C.P_U <= C.K4)
            & (C.P_native <= C.K_any)).all(), "capacity order"


# ------------------------------------------------------------------ frozen tri-v2
V2_PUB_COLS = ["mask_id", "arm", "parent_id", "component_id", "pool_id", "child_id", "start", "end", "peak",
               "U_peak", "strength"]


def _canon(r, with_mask=True):
    def i(x):
        return "NA" if x in ("NA", None) else str(int(float(x)))

    s = r["strength"]
    t = (str(r["arm"]), i(r["parent_id"]), i(r["component_id"]), i(r["pool_id"]),
         i(r["child_id"]), int(r["start"]), int(r["end"]), int(r["peak"]), int(r["U_peak"]),
         "NA" if s in ("NA", None) else repr(float(s)))
    return ((str(r["mask_id"]),) + t) if with_mask else t


def _digest_groups(rows, with_mask=True):
    g = defaultdict(list)
    for r in rows:
        g[r["method"], r["direction"], float(r["alpha"])].append(_canon(r, with_mask))
    return {k: nf.sha(repr(sorted(v)).encode()) for k, v in g.items()}


def v2_one(args):
    """Production call (detect.predict with the frozen QUIET95 calibration) for the replay
    table; for tri-v1 batches also the exact call tri-v2 used for its published DEV
    predictions (audit.py: _predict(v, T, None, midpoint=batch=='CLOSE'))."""
    batch, key, T = args
    pts = load29(batch, key)
    res, out = nf_v2.run(pts, T)
    rows = []
    for direction in nf.DIRECTIONS:
        for alpha in nf.ALPHAS:
            summ = nf_v2.summary(res, direction, alpha)
            for m in nf_v2.KEEP:
                if m.startswith("QUIET95") and alpha != .1:
                    continue
                segs = out.get((m, direction, alpha), [])
                rows.append(dict(batch=batch, key=key, T=T, direction=direction, alpha=alpha, method=m,
                                 alarms=len(segs), mask_id=segs[0][4] if segs else "empty",
                                 masks=";".join(f"{a}-{b}@{p}" for a, b, p, _, _ in segs),
                                 strengths=";".join(repr(s) for *_, s, _ in segs) if m != "PICK" else "", **summ))
    dig = {}
    if nf.LEGACY_SOURCE[batch] == "tri":
        ref = nf_v2.detect()._predict(pts, T, None, batch == "CLOSE")
        dig = dict(ref=_digest_groups(ref["alarms"]), ref_nomask=_digest_groups(ref["alarms"], False),
                   prod_nomask=_digest_groups(res["alarms"], False))
    return rows, dig, nf_v2.check_zH(pts, res), len(res["alarms"])


def _published(batch):
    import zipfile
    z = legacy.work() / "v2pkg" / "tri_v2_cpu.zip"
    with zipfile.ZipFile(z) as zf, zf.open(f"dev/{batch}/predictions/alarms.csv.gz") as f:
        d = pd.read_csv(f, compression="gzip", dtype=str, keep_default_na=False)
    return d


def v2(workers):
    """C1/C2: run the frozen v2 on every legacy TRAIN/VAL/CAL series (no truth needed).
    Check 1 (published): the exact DEV call of tri-v2 reproduces every published alarm row,
    mask_id included. Check 2 (production): our call differs from it only by the QUIET95
    rows that the frozen calibration adds (and CLOSE's MIDPOINT variant, whose extra rows
    renumber mask labels, so content is compared without the label)."""
    z = legacy.work() / "v2pkg" / "tri_v2_cpu.zip"
    assert nf.digest(z) == nf_v2.V2_CPU_ZIP_SHA, "tri_v2_cpu.zip digest"
    split, _ = data.split_manifest()
    rep_rows, eq_rows, zbad, n_alarms = [], [], 0, 0
    for batch in nf.LEGACY:
        sp = split[(split.batch == batch) & split.role.isin(["TRAIN", "VAL", "CAL"])]
        jobs = [(batch, k, int(T)) for k, T in zip(sp.key, sp["T"])]
        mine = {}
        with Pool(workers) as pool:
            for (rows, dig, zb, na), job in zip(pool.imap(v2_one, jobs, chunksize=4), jobs):
                rep_rows += rows
                mine[job[1]] = dig
                zbad += zb
                n_alarms += na
        if nf.LEGACY_SOURCE[batch] != "tri":
            print(batch, "v2 replayed (no published v2 predictions)", len(mine), flush=True)
            continue
        pub = _published(batch)
        pub = pub[pub.key.isin(set(mine))]
        ref = {}
        for (k, m, d, a), g in pub.groupby(["key", "method", "direction", "alpha"], sort=False):
            ref.setdefault(k, {})[m, d, float(a)] = nf.sha(repr(sorted(_canon(r) for r in g.to_dict("records"))).encode())
        for k, dig in mine.items():
            pk = ref.get(k, {})
            for kk in set(dig["ref"]) | set(pk):
                eq_rows.append(dict(batch=batch, check="published_dev_call", method=kk[0], direction=kk[1],
                                    alpha=kk[2], same=int(dig["ref"].get(kk) == pk.get(kk)),
                                    missing_mine=int(kk not in dig["ref"]), missing_ref=int(kk not in pk)))
            for kk in set(dig["prod_nomask"]) | set(dig["ref_nomask"]):
                if kk[0].startswith("QUIET95") or kk[0] == "MIDPOINT":
                    continue
                eq_rows.append(dict(batch=batch, check="production_vs_dev_call", method=kk[0], direction=kk[1],
                                    alpha=kk[2], same=int(dig["prod_nomask"].get(kk) == dig["ref_nomask"].get(kk)),
                                    missing_mine=int(kk not in dig["prod_nomask"]),
                                    missing_ref=int(kk not in dig["ref_nomask"])))
        print(batch, "v2 compared", len(mine), "published keys", pub.key.nunique(), flush=True)
    eq = pd.DataFrame(eq_rows)
    summ = (eq.groupby(["batch", "check", "method", "direction", "alpha"])
            .agg(groups=("same", "size"), identical=("same", "sum"), missing_mine=("missing_mine", "sum"),
                 missing_ref=("missing_ref", "sum")).reset_index())
    summ["mismatched"] = summ.groups - summ.identical
    summ["status"] = np.where(summ.mismatched == 0, "PASS", "FAIL")
    return pd.DataFrame(rep_rows), summ, dict(zH_mismatch=int(zbad), alarms=int(n_alarms))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("replay", "s6regress", "dev", "v2"))
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    cpu = legacy.work() / "cpu"
    if a.what == "replay":
        reg, _ = replay(a.workers)
        nf.write_csv(reg, cpu / "legacy_regression_replay.csv")
        print(reg.groupby("status").size().to_dict())
    elif a.what == "s6regress":
        r = s6regress(a.workers)
        nf.write_csv(r, cpu / "legacy_regression_s6.csv")
        print(r.to_string())
    elif a.what == "v2":
        rep, summ, info = v2(a.workers)
        nf.write_csv(rep, cpu / "v2_replay.csv.gz")
        nf.write_csv(summ, cpu / "v2_equivalence.csv")
        info.update(files=nf_v2.files(), equivalence=summ.groupby("status").size().to_dict(),
                    series=int(rep[["batch", "key"]].drop_duplicates().shape[0]))
        nf.atomic(cpu / "v2_replay.json", json.dumps(info, indent=1, sort_keys=True).encode())
        print(json.dumps(info), flush=True)
    else:
        dev(a.workers, cpu / "dev")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    main()

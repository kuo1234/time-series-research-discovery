"""C1 baseline replay / legacy regression and C3 DEV tables (RUN.md B).

python nf_audit.py replay      # all legacy series: N0/A3P/N1/Y/N1_pre vs tri-v1 detect,
                               # archived predictions and the released evaluator
python nf_audit.py s6regress   # isolated: old S4-S6 bidirectional F1-max vs tri-v1 summary
python nf_audit.py dev         # TRAIN and VAL DEV tables (never fed to any model)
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
    for arm in ("N0", "N1"):
        for direction in nf.DIRECTIONS:
            per_src = []
            for src in ("sin", "square", "chirp", "ar"):
                best = max(nf.f1(*agg[(src, arm, direction, al)]) for al in nf.ALPHAS)
                per_src.append(best)
            out[arm, direction] = float(np.mean(per_src))
    expected = {("N0", "Bi"): 0.5594, ("N1", "Bi"): 0.6663, ("N0", "F"): 0.5556}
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
    counts = {}
    for arm in ("N0", "N1"):
        for direction in nf.DIRECTIONS:
            for alpha in nf.ALPHAS:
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
    raw = {"L": ch["local_P"], "G": ch["overview_P"], "D000": ch["D000"], "U": nf.U(ch)}
    ev_rows, norm_rows, cap_rows = [], [], []
    for direction in nf.DIRECTIONS:
        for alpha in nf.ALPHAS:
            segs = {arm: mine[arm, direction][alpha][1] for arm in ("N0", "A3P", "N1", "Y")}
            if not events:
                bits = tuple(int(bool(segs[a])) for a in ("N0", "N1", "Y"))
                norm_rows.append(dict(role=role, batch=batch, direction=direction, alpha=alpha,
                                      cell="".join(map(str, bits)), fp_N0=len(segs["N0"]),
                                      fp_N1=len(segs["N1"]), fp_Y=len(segs["Y"])))
                continue
            for j, (s, e) in enumerate(events):
                r = dict(role=role, batch=batch, key=key, event=j, width=e - s, bin=wbin(e - s),
                         direction=direction, alpha=alpha)
                for arm in ("N0", "A3P", "N1", "Y"):
                    inter = [(a, b, p) for a, b, p in segs[arm] if a < e and s < b]
                    r[f"cov_{arm}"] = int(bool(inter))
                    r[f"hit_{arm}"] = int(any(s <= p < e for _, _, p in inter))
                    r[f"nseg_{arm}"] = len(inter)
                ev_rows.append(r)
            # capacity on X (N1) segments
            xs = segs["N1"]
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
                cap_rows.append(dict(role=role, batch=batch, direction=direction, alpha=alpha, bin=name,
                                     N=len(sel), C=sum(bool(graph_any[j]) for j in sel),
                                     K_any=match([graph_any[j] if j in sel else [] for j in range(len(events))]),
                                     K4=match([graph4[j] if j in sel else [] for j in range(len(events))]),
                                     P_U=sum(any(events[j][0] <= p < events[j][1]
                                                 for i in graph_any[j] for p in [xs[i][2]]) for j in sel)))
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
    # eight cells [N0, N1, Y] for coverage and hit, per width bin
    for kind in ("cov", "hit"):
        E[f"cell_{kind}"] = (E[f"{kind}_N0"].astype(str) + E[f"{kind}_N1"].astype(str) + E[f"{kind}_Y"].astype(str))
    cells = (pd.concat([E.assign(kind=k, cell=E[f"cell_{k}"]) for k in ("cov", "hit")])
             .groupby(keys + ["kind", "cell"]).size().rename("events").reset_index())
    nf.write_csv(cells, out / "event_cells.csv")
    ex = E.assign(
        A_has_X_lost=(E.cov_N0 == 1) & (E.cov_N1 == 0),
        Y_rescues=(E.cov_N0 == 1) & (E.cov_N1 == 0) & (E.cov_Y == 1),
        X_covers_peak_wrong=(E.cov_N1 == 1) & (E.hit_N1 == 0),
        A3P_hit_X_lost=(E.hit_A3P == 1) & (E.hit_N1 == 0),
        X_split=(E.nseg_N1 > 1), A_split=(E.nseg_N0 > 1))
    cls = ex.groupby(keys)[["A_has_X_lost", "Y_rescues", "X_covers_peak_wrong", "A3P_hit_X_lost",
                            "X_split", "A_split"]].sum().reset_index()
    tot = E.groupby(keys).size().rename("events").reset_index()
    nf.write_csv(tot.merge(cls, on=keys), out / "exchange.csv")
    nf.write_csv(N.groupby(["role", "batch", "direction", "alpha", "cell"]).agg(
        series=("cell", "size"), fp_N0=("fp_N0", "sum"), fp_N1=("fp_N1", "sum"), fp_Y=("fp_Y", "sum")).reset_index(),
        out / "normal_cells.csv")
    nf.write_csv(C.groupby(keys)[["N", "C", "K_any", "K4", "P_U"]].sum().reset_index(), out / "capacity.csv")
    assert ((C.K4 <= C.K_any) & (C.K_any <= C.C) & (C.C <= C.N) & (C.P_U <= C.K4)).all(), "capacity order"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("replay", "s6regress", "dev"))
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
    else:
        dev(a.workers, cpu / "dev")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    main()

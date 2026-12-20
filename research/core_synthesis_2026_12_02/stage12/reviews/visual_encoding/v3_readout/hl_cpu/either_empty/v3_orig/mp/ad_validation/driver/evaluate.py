"""AD v1. Verify every prediction before requesting truth in this process."""
import argparse
import csv
import gzip
import hashlib
import importlib.util
import io
import itertools
import json
import os
import sys
import traceback
from collections import defaultdict
from datetime import datetime, timezone
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import detect as d

EU_SHA = "1bc86c8475c303c9232e96d3aaa0812ecd3908f3ddec391ec7caf962044626ae"
SIZES = ("one", "two60", "long")
ID = ["batch", "source", "arm", "direction"]
SETTING = ID + ["alpha"]
COUNTS = ("TP FP FN events covered repeated alerts inside outside normal_points normal_fp "
          "normal_alerted normal_n injected_fp tp11 fp11 fn11 peak LGM_peak").split()
REAL_COUNTS = {"R_P11":492, "R_EXT6":42}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@lru_cache(maxsize=1)
def author():
    path = Path(os.environ.get("AD_EVALUATOR",
                               "~/vlm4ts_phase_r/VLM4TS/src/evaluation/evaluation_utils.py")).expanduser()
    if digest(path) != EU_SHA:
        raise ValueError("author evaluator SHA")
    spec = importlib.util.spec_from_file_location("eu", path)
    eu = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eu)
    return eu


def closed(ix):
    return [(a, b-1) for a, b in ix]


def count(bounds, events):
    # Author overlap pairs; separately match disjoint ordered intervals greedily.
    tp = fp = matched = j = 0
    hit = set()
    for a, b in bounds:
        overlaps = [i for i, (x, y) in enumerate(events) if a < y and x < b]
        tp += len(overlaps)
        fp += int(not overlaps)
        hit.update(overlaps)
        while j < len(events) and events[j][1] <= a:
            j += 1
        if j < len(events) and events[j][0] < b:
            matched += 1
            j += 1
    return tp, fp, len(events)-len(hit), matched


def lag(a, b):
    x = a[32:-32]
    if len(x) < 2:
        return None, None, None, None, "short"
    if x.min() == x.max():
        return None, None, None, None, "constant"
    x = x - x.mean()
    den = x @ x
    scores = []
    for k in range(-32, 33):
        y = b[32+k:len(b)-32+k]
        if y.min() == y.max():
            return None, None, None, None, "constant"
        y = y - y.mean()
        scores.append((x @ y) / np.sqrt(den * (y @ y)))
    assert np.isfinite(scores).all()
    return int(np.argmax(scores))-32, max(scores), scores[32], scores[48], "ok"


def size(width):
    return "one" if width == 1 else "two60" if width <= 60 else "long"


def assess(v, y, prediction, eu, projection=None):
    """Count once per immutable interval list. Reconstruct each marker's list by parent ID."""
    old = "A00" not in v
    alarms, markers = prediction
    rows, marks = defaultdict(list), defaultdict(list)
    for r in alarms:
        rows[r["arm"], r["direction"], r["alpha"]].append(r)
    for r in markers:
        marks[r["arm"], r["direction"], r["alpha"], r["marker"]].append(
            (r["parent_id"], r["peak"]))
    truth = d.intervals(y)
    classes = defaultdict(list)
    for j, (a,b) in enumerate(truth):
        classes[size(b-a)].append(j)
    n = len(truth)
    normal = int(n == 0)
    negative = len(y) - int(y.sum())
    series, events = [], []
    for direction, alpha in itertools.product(d.DIRECTIONS, d.ALPHAS):
        by_arm, hits, coverage = {}, {}, {}
        for arm in d.arms(old) + d.CONTROLS:
            key = arm, direction, alpha
            all_rows = rows.pop(key, [])
            kept = {r["parent_id"]: (r["new_start"], r["new_end"])
                    for r in all_rows if r["action"] != "delete"}
            bounds = list(kept.values())
            assert all(0 <= a < b <= len(y) for a, b in bounds)
            assert all(b < c for (_, b), (c, _) in zip(bounds, bounds[1:]))
            tp, fp, fn, matched = count(bounds, truth)
            if arm == "A":
                actual, threshold, _ = eu.compute_detection_intervals(
                    v["A"] if direction == "F" else d.Bi(v["A"]), alpha, smoothing=direction == "F")
                assert closed(bounds) == actual and all(r["threshold"] == threshold for r in all_rows)
                reference = eu.window_wise_metrics(closed(truth), actual)
                assert (tp, fp, fn) == tuple(reference[k] for k in ("TP", "FP", "FN"))
            inside = sum(int(y[a:b].sum()) for a, b in bounds)
            outside = sum(b-a for a, b in bounds)-inside
            ids = [[i for i, (a, b) in kept.items() if a < t and s < b] for s, t in truth]
            cov = coverage[arm] = [int(bool(x)) for x in ids]
            assert sum(cov) == n-fn and sum(map(len, ids)) == tp
            assert sum(not y[a:b].any() for a, b in bounds) == fp
            primary = "A" if arm == "A" else "LGM_0"
            base = dict(arm=arm, direction=direction, alpha=alpha)
            row = dict(base, TP=tp, FP=fp, FN=fn, events=n, covered=n-fn, repeated=tp-(n-fn),
                       alerts=len(bounds), inside=inside, outside=outside, normal_points=negative,
                       normal_fp=normal*fp, normal_alerted=normal*int(fp > 0), normal_n=normal,
                       injected_fp=(1-normal)*fp, tp11=matched, fp11=len(bounds)-matched,
                       fn11=n-matched, marker=primary)
            by_arm[arm] = row
            series.append(row)
            if projection:
                s, t = projection
                row["projected_cover"] = int(any(a < t and s < b for a, b in bounds))
            ceilings = {g:count(bounds,[truth[j] for j in sub])[3] for g,sub in classes.items()}
            for name in d.locators(arm, old):
                peaks = marks.pop((*key, name), [])
                # Identical ordered bounds imply identical masks, counts, coverage and F1.
                restored = [kept[i] for i, _ in peaks]
                assert restored == bounds and len(kept) == len(peaks)
                assert all(kept[i][0] <= p < kept[i][1] for i, p in peaks)
                assert count(restored, truth) == (tp, fp, fn, matched)
                found = [[i for i, p in peaks if s <= p < t] for s, t in truth]
                hit = hits[arm, name] = [int(bool(x)) for x in found]
                assert sum(hit) <= matched <= sum(cov) <= n
                if name == "LGM_0":
                    row["LGM_peak"] = sum(hit)
                if name == primary:
                    row["peak"] = sum(hit)
                    if projection:
                        s, t = projection
                        row["projected_peak"] = int(any(s <= p < t for i, p in peaks))
                for group, sub in classes.items():
                    assert sum(hit[j] for j in sub) <= ceilings[group] <= sum(cov[j] for j in sub)
                for j, (s, t) in enumerate(truth):
                    group = size(t-s)
                    events.append(dict(base, marker=name, event=j, width=t-s, length=group,
                                       related=";".join(map(str, ids[j])) or "-",
                                       marked=";".join(map(str, found[j])) or "-",
                                       covered=cov[j], peak=hit[j],
                                       capacity=ceilings[group] if j == classes[group][0] else 0))
            if arm in d.CONTROLS:
                parent = by_arm["A+D"]
                assert len(all_rows) == parent["alerts"]
                rescued = [r for r in all_rows if r["rescued"]]
                row.update(parent_fp=parent["FP"], deleted_fp=sum(
                    r["action"] == "delete" and not y[r["start"]:r["end"]].any() for r in all_rows),
                    lost_last=sum(a-b for a,b in zip(coverage["A+D"], cov)),
                    rescued=len(rescued), rescued_fp=sum(not y[r["start"]:r["end"]].any() for r in rescued),
                    rescued_events=0)
                if arm == "protect":
                    row["rescued_events"] = sum(cov)-sum(coverage["support"])
                if arm == "top":
                    assert len(bounds) == by_arm["protect"]["alerts"]
                if arm == "trim":
                    assert fp >= parent["FP"] and hits[arm, primary] == hits["A+D", primary]
                    assert all(r["start"] <= r["new_start"] < r["new_end"] <= r["end"] for r in all_rows)
                    if alpha == .001:
                        assert all(r["action"] == "keep" for r in all_rows)
                else:
                    assert fp + row["deleted_fp"] == parent["FP"]
        if n:
            for e in reversed(events):
                if e["direction"] != direction or e["alpha"] != alpha:
                    break
                arm, j = e["arm"], e["event"]
                for label, ref, field in (
                    ("cover_A", coverage["A"], "covered"),
                    ("A", hits["A", "A"], "peak"),
                    ("A_LGM", hits["A", "LGM_0"], "peak"),
                    ("same_A", hits.get((arm, "A")), "peak"),
                    ("same_local", hits.get((arm, "local_P")), "peak"),
                    ("same_LGM", hits[arm, "LGM_0"], "peak"),
                ):
                    if ref is None:
                        continue
                    delta = e[field] - ref[j]
                    e["gain_"+label], e["lost_"+label] = max(delta, 0), max(-delta, 0)
                    assert e["gain_"+label]-e["lost_"+label] == e[field]-ref[j]
    assert not rows and not marks
    return series, events


def scores(t):
    t = t.copy()
    for prefix, cols in [("", ["TP", "FP", "FN"]), ("match_", ["tp11", "fp11", "fn11"])]:
        tp, fp, fn = (t[k] for k in cols)
        t[prefix+"P"] = tp / (tp+fp)
        t[prefix+"R"] = tp / (tp+fn)
        den = 2*tp + fp + fn
        t[prefix+"zero_den"] = den.eq(0).astype(int)
        t[prefix+"F1"] = 2*tp / den.clip(lower=1)
    t["outside_rate"] = t.outside / t.normal_points
    t["normal_rate"] = t.normal_alerted / t.normal_n
    return t


def thresholds(series):
    t = scores(series.groupby(SETTING, as_index=False)[COUNTS].sum())
    assert t.groupby(ID).size().eq(3).all()
    for f in ("F1", "match_F1"):
        t[f+"max"] = t.groupby(ID)[f].transform("max")
        best = t[t[f] == t[f+"max"]].sort_values("alpha", ascending=False).groupby(ID).alpha
        t = t.join(best.first().rename(f+"_alpha"), on=ID)
        t = t.join(best.agg(lambda s: ";".join(map(str, s))).rename(f+"_ties"), on=ID)
        for col in (f, f+"max"):
            ref = t[t.arm == "A"].set_index(["batch","source","direction","alpha"])[col]
            t["delta_A_"+col+"_pp"] = 100*(t[col]-t.join(ref.rename("ref"), on=ref.index.names).ref)
    assert (t.TP == t.covered+t.repeated).all() and (t.FN == t.events-t.covered).all()
    assert (t.normal_fp+t.injected_fp == t.FP).all()
    return t


def index_table(t):
    results = []
    for (batch, source, direction, alpha), block in t.groupby(["batch","source","direction","alpha"]):
        for metric in ["F1", "FP", "FN", "covered", "LGM_peak", "outside", "F1max"]:
            if metric == "F1max" and alpha != .1:
                continue
            base = dict(batch=batch, source=source, direction=direction, metric=metric,
                        alpha="max" if metric == "F1max" else str(alpha))
            y = block.set_index("arm")[metric].to_dict()
            for prefix, switches in (("D","HRS"), ("A+D","HRS"), ("A","XZ"), ("B","XZ")):
                n = len(switches)
                total = 0
                assert y[prefix+"1"*n] == y[prefix]
                for j, switch in enumerate(switches):
                    deltas = {}
                    for bits in itertools.product("01", repeat=n-1):
                        s = "".join(bits)
                        left = prefix + s[:j] + "0" + s[j:]
                        right = prefix + s[:j] + "1" + s[j:]
                        deltas[left] = y[right] - y[left]
                    values = []
                    for order in itertools.permutations(range(n)):
                        on = order[:order.index(j)]
                        values.append(deltas[prefix+"".join(str(int(i in on)) for i in range(n))])
                    mean = np.mean(values)
                    total += mean
                    for left, delta in deltas.items():
                        results.append(dict(base, arm=prefix, switch=switch, ref=left,
                                            delta=delta, contribution=mean))
                assert abs(total-(y[prefix]-y[prefix+"0"*n])) < 1e-8
            for arm, ref in [("A00+D","A00"), ("A00+D000","A00"), ("B00","A00"),
                             ("A+D000","A"), ("A+D","A+D000"),
                             *(("A+"+s, ref) for s in d.SHIFTS for ref in ("A+D000","A+D"))]:
                results.append(dict(base, arm=arm, switch="contrast", ref=ref, delta=y[arm]-y[ref]))
    return pd.DataFrame(results)


def marker_tables(events, series):
    keys = SETTING + ["marker"]
    groups = keys + ["length"]
    values = ["peak", "covered", "capacity"] + [c for c in events if c.startswith(("gain_", "lost_"))]
    agg = events.groupby(groups)[values].sum(min_count=1)
    agg["events"] = events.groupby(groups).size()
    # Include absent length classes explicitly, also for the single-width smoke pairs.
    cells = events[keys].drop_duplicates()
    if series.side.eq("real").all():
        # Include sources consisting entirely of normal series.
        methods = pd.DataFrame([(arm,name) for arm in d.arms()+d.CONTROLS
                                for name in d.locators(arm)], columns=["arm","marker"])
        cells = series[SETTING].drop_duplicates().merge(methods, on="arm")
    grid = cells.merge(pd.DataFrame({"length": SIZES}), how="cross")
    m = grid.join(agg, on=groups)
    m.loc[m.events.isna(), ["events", "covered", "capacity", "peak"]] = 0
    m["uncovered"] = m.events-m.covered
    m["shared_limit"] = m.covered-m.capacity
    m["wrong_peak"] = m.capacity-m.peak
    assert (m[["uncovered","shared_limit","wrong_peak"]] >= 0).all().all()
    for col in ("covered","peak"):
        m[col+"_rate"] = m[col]/m.events
    m["coverage_status"] = np.where(m.events > 0, "ok", "INSUFFICIENT")
    own = series.groupby(SETTING).covered.sum()
    assert m.groupby(keys).covered.sum().reset_index().join(
        own.rename("ref"), on=SETTING).eval("covered == ref").all()
    # Reconcile event changes with independently grouped totals for every reference.
    available = m[m.events > 0]
    for label, marker, field, fixed in (
        ("A","A","peak",True), ("cover_A","A","covered",True),
        ("A_LGM","LGM_0","peak",True), ("same_A","A","peak",False),
        ("same_local","local_P","peak",False), ("same_LGM","LGM_0","peak",False),
    ):
        refkeys = SETTING+["length"]
        ref = available[available.marker == marker]
        if fixed:
            ref = ref[ref.arm == "A"]
            refkeys.remove("arm")
        z = available.join(ref.set_index(refkeys)[field].rename("reference"), on=refkeys)
        assert (z["gain_"+label]-z["lost_"+label]).equals(
            (z[field]-z.reference).astype(z["gain_"+label].dtype))
    widths = events.groupby(keys+["width"])[values].sum(min_count=1)
    widths["events"] = events.groupby(keys+["width"]).size()
    widths["peak_rate"] = widths.peak/widths.events
    widths["covered_rate"] = widths.covered/widths.events
    return m, widths.reset_index()


def overlap_table(events):
    keys = SETTING + ["length"]
    part = events[events.arm.isin(d.FULL)]
    wide = part.pivot(index=keys+["key","event","covered"], columns="marker",
                      values="peak").reset_index()
    result = []
    for third in ("D000", "D"):
        z = wide[["local_P","overview_P",third]].astype(int)
        bits = z.local_P*4 + z.overview_P*2 + z[third]
        union = z.max(axis=1)
        u = wide[keys+["covered","LGM_0"]].copy()
        u["bits"] = bits
        u["events"] = 1
        u["uncovered"] = 1-u.covered
        u["union"] = union
        u["intersection"] = z.min(axis=1)
        u["L_vs_G_only"] = z.local_P*(1-z.overview_P)
        u["G_vs_L_only"] = z.overview_P*(1-z.local_P)
        for label, mask in zip(("L","G","M"), (4,2,1)):
            u[label] = z.iloc[:, {"L":0,"G":1,"M":2}[label]]
            u[label+"_only"] = (bits == mask).astype(int)
        for name in ("L","G","M","union"):
            u[name+"_gain"] = (u[name]-u.LGM_0).clip(lower=0)
            u[name+"_lost"] = (u.LGM_0-u[name]).clip(lower=0)
        counts = u.groupby(keys+["bits"]).sum()
        grid = wide[keys].drop_duplicates().merge(pd.DataFrame({"bits":range(8)}), how="cross")
        out = grid.join(counts, on=keys+["bits"]).fillna(0)
        for name, mask in (("L",4), ("G",2), ("M",1), ("union",7)):
            assert (out[name] == out.events*((out.bits & mask) > 0)).all()
            assert ((out[name+"_gain"]-out[name+"_lost"]) == (out[name]-out.LGM_0)).all()
            marginal = out.groupby(keys)[name].sum()
            expected = u.groupby(keys)[name].sum()
            np.testing.assert_array_equal(marginal,expected)
        assert out.events.sum() == len(wide)
        assert out["union"].sum() == union.sum()
        out["third"] = third
        out.bits = out.bits.map(lambda x: f"{x:03b}")
        result.append(out)
    return pd.concat(result, ignore_index=True)


def paired(series):
    keys = SETTING + ["pair", "T", "width", "strength", "sign", "marker"]
    if "condition" in series:
        keys.extend(["condition","block","h","s","r","platform_v"])
    valid = series[series.side != "tail"]
    fields = ["projected_cover","projected_peak","FP","FN","outside","inside","normal_points","key"]
    n, i = (valid[valid.side == s].set_index(keys)[fields] for s in ("normal","injected"))
    assert n.index.is_unique and n.index.sort_values().equals(i.index.sort_values())
    out = n.add_prefix("normal_").join(i.add_prefix("injected_")).reset_index()
    for name in ("cover","peak"):
        a, b = (out[side+"_projected_"+name].astype(int) for side in ("normal","injected"))
        out[name+"_cell"] = np.choose(2*a+b, ["neither","injected_only","normal_only","both"])
    return out


def tables(series, events, lags):
    t = thresholds(series)
    by = t[t.alpha == .1].copy()
    # Independently rebuild denominators, all thresholds and chosen maxima by side.
    both = series.groupby(SETTING+["side"])[COUNTS].sum().groupby(SETTING).sum()
    pd.testing.assert_frame_equal(both, t.set_index(SETTING)[COUNTS].sort_index())
    again = 2*both.TP / (2*both.TP+both.FP+both.FN).clip(lower=1)
    assert again.equals(t.set_index(SETTING).F1.sort_index())
    assert again.groupby(ID).max().equals(by.set_index(ID).F1max.sort_index())
    marker, widths = marker_tables(events, series)
    overlap = overlap_table(events)
    real = series.side.eq("real").all()
    index = index_table(t)
    fp = series[series.arm.isin(("A","A+D",*d.CONTROLS))].copy()
    fp["parent"] = np.where(fp.arm.isin(d.CONTROLS), "A+D", fp.arm)
    fp["equal_quota"] = "top"
    if real:
        keys = ["key","arm","direction","alpha","marker"]
        hits = events.groupby(keys+["length"]).peak.sum().unstack("length")
        hits = hits.reindex(columns=SIZES).fillna(0).add_suffix("_peak")
        fp = fp.join(hits,on=keys)
        fp[hits.columns] = fp[hits.columns].fillna(0).astype(int)
        assert fp[hits.columns].sum(axis=1).eq(fp.peak).all()
    else:
        fp["length"] = fp.width.map(size)
        for length in SIZES:
            fp[length+"_peak"] = fp.peak*(fp.length == length)
    for ref, label in (("A","A"), ("A+D","parent"), ("top","quota")):
        keys = ["key","direction","alpha"]
        cols = ["FP","FN","outside","inside","normal_fp","normal_alerted","covered","peak"]
        refvals = fp[fp.arm == ref].set_index(keys)[cols].add_suffix("_ref")
        joined = fp.join(refvals, on=keys)
        for c in cols:
            fp[c+"_delta_"+label] = fp[c]-joined[c+"_ref"]
    lag_stats = []
    for extra in ([], ["T"]):
        cols = ["batch","source","arm","ref"]+extra
        stats = lags.groupby(cols)[["lead","corr","corr0","corr16"]].agg(["min","median","max","count"])
        stats.columns = ["_".join(c) for c in stats]
        lag_stats.append(stats.reset_index())
    result = dict(per_series=series, thresholds=t, by_source=by,
                  events=events, markers=marker, widths=widths, overlap=overlap, index=index,
                  lag=lags, lag_summary=pd.concat(lag_stats, ignore_index=True),
                  fp_controls=fp,
                  by_length=scores(series.groupby(SETTING+["T"], as_index=False)[COUNTS].sum()))
    if real:
        return result
    pairs = result["pairs"] = paired(series)
    if "condition" in pairs:
        result["square"] = pairs
        keys = SETTING+["width","strength","sign","condition","platform_v","marker"]
        result["square_summary"] = scores(series.groupby(keys, as_index=False)[COUNTS].sum())
    return result


def read_points(work, meta, receipt):
    with np.load(work/"local"/(meta["key"]+".npz"), allow_pickle=False) as f:
        assert len(f.files) == len(d.POINTS) and set(f.files) == set(d.POINTS)
        points = dict(f)
    assert all(x.flags.c_contiguous and x.dtype.str == "<f8" and x.shape == (meta["T"],)
               for x in points.values())
    assert {k: hashlib.sha256(x.tobytes()).hexdigest() for k,x in points.items()} == receipt["scores"]
    assert {k: dict(shape=list(x.shape), dtype=x.dtype.str) for k,x in points.items()} == receipt["arrays"]
    return points


def ordered(fn, jobs, workers):
    if workers == 1:
        yield from map(fn, jobs)
    else:
        with Pool(workers) as pool:
            yield from pool.imap(fn, jobs)


def replay_one(job):
    work, m, receipt = job
    key = m["key"]
    if digest(work/"local"/(key+".npz")) != receipt["npz_sha256"]:
        raise ValueError("NPZ SHA mismatch")
    v = read_points(work, m, receipt)
    constant = [k for k,x in v.items() if x.min() == x.max()]
    chunks = []
    for rows, columns in zip(d.predict(v, m["T"]), (d.ALARM_COLUMNS,d.MARKER_COLUMNS), strict=True):
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerows([m["cohort"],key,*(format(r[c],".17g") if isinstance(r[c],float)
                                            else r[c] for c in columns)] for r in rows)
        chunks.append((len(rows),buf.getvalue().encode()))
    return constant, chunks


def verify(work, batch, expected, checks, workers=1):
    actual = digest(work/"seal.json")
    checks["actual_sha256"] = actual
    if actual != expected:
        raise ValueError("seal SHA mismatch")
    seal = json.loads((work/"seal.json").read_bytes())
    import scores as storage
    assert seal["batch"] == seal["config"]["batch"] == batch
    assert seal["plan_sha"] == storage.PLAN_SHA
    storage.verify_code(seal)
    storage.verify_code(seal["config"])
    assert digest(work/"manifest.csv") == seal["manifest_sha256"]
    manifest = pd.read_csv(work/"manifest.csv", dtype={"key":str,"pair":str,"group":str},
                           keep_default_na=False)
    if batch in REAL_COUNTS:
        assert manifest.seed.eq("").all()
        manifest["seed"] = None
    assert manifest.to_dict("records") == seal["manifest"]
    assert storage.manifest_hash(manifest) == seal["config"]["manifest_sha256"]
    assert manifest.status.isin(["ok","resumed"]).all() and not seal["failed"]
    assert len(manifest) == manifest.key.nunique() == {"SMOKE":9, "Q":544, **REAL_COUNTS}.get(batch,576)
    assert manifest.key.tolist() == seal["success"]
    assert set(manifest.key) == {p.stem for p in (work/"local").glob("*.npz")}
    checks.update(expected=len(manifest), resumed=seal["resumed"], excluded=[], failed=[])
    paths = [work/"predictions"/(k+".csv.gz") for k in ("alarms","markers")]
    assert {p.name:digest(p) for p in paths} == seal["predictions"]
    checks["phase"] = "replay"
    constants = {}
    with gzip.open(paths[0],"rb") as a, gzip.open(paths[1],"rb") as b:
        readers = [a,b]
        cols = [d.ALARM_COLUMNS, d.MARKER_COLUMNS]
        for reader, columns in zip(readers, cols):
            assert reader.readline() == (",".join(["batch","key",*columns])+"\n").encode()
        counts = [0,0]
        jobs = []
        for m, receipt in zip(seal["manifest"], seal["receipts"], strict=True):
            key = checks["key"] = m["key"]
            assert receipt["key"] == key and receipt["batch"] == m["cohort"] == batch
            assert all(receipt[k] == m[k] for k in ("T","windows","input_sha256"))
            jobs.append((work,m,receipt))
        results = ordered(replay_one, jobs, workers)
        for key in seal["success"]:
            checks["key"] = key
            constant, chunks = next(results)
            if constant:
                constants[key] = constant
            for i, (n, expected_rows) in enumerate(chunks):
                observed = readers[i].read(len(expected_rows))
                if observed != expected_rows:
                    checks["file"] = ("alarms","markers")[i]
                    for j,(x,y) in enumerate(itertools.zip_longest(expected_rows.splitlines(),observed.splitlines())):
                        if x != y:
                            checks.update(line=counts[i]+j+2, expected_row=(x or b"").decode().split(","))
                            break
                    raise ValueError("prediction row mismatch")
                counts[i] += n
        assert next(results,None) is None
        for reader in readers:
            assert next(reader, None) is None
        checks.update(alarm_rows=counts[0], marker_rows=counts[1])
    checks.pop("key")
    checks.update(seal="PASS", replay="PASS", constants=constants, aliases="PASS",
                  series=len(manifest), arrays=len(manifest)*len(d.POINTS))
    return seal


def score_one(job):
    work, m, receipt, info = job
    batch, key = m["cohort"], m["key"]
    info = info.copy()
    y = info.pop("y")
    assert m["source"] == info["family"] and m["T"] == info["T"] == len(y)
    assert m["pair"] == info["pair"]
    real = batch in REAL_COUNTS
    if real:
        assert m["source"] == m["group"] == info["dataset"]
        assert info["side"] == "real" and m["pair"] == key and y.dtype==bool
        assert len(d.intervals(y)) == info["events"]
        # Whitelist public metadata. Neither annotations nor original series names leave this step.
        info = dict(side="real", pair=key, T=len(y))
        proj = None
    else:
        if batch == "Q":
            inverse = info["condition"] == "inside" or (info["condition"] == "cross" and info["r"]%2)
            info["platform_v"] = -info["s"] if inverse else info["s"]
        proj = (info["start"], info["end"]) if info["side"] != "tail" else None
        assert d.intervals(y) == ([proj] if info["side"] == "injected" else [])
    v = read_points(work, m, receipt)
    s, e = assess(v, y, d.predict(v, len(y)), author(), proj)
    meta = dict(batch=batch, source=m["source"], key=key, seed=m["seed"], group=m["group"])
    for row in s:
        row.update(meta)
        row.update(info)
    for row in e:
        row.update(meta)
    lags = []
    for arm, ref in (("D","D000"),("D100","D000"),("A","A00"),("B","B00")):
        k, best, zero, lead16, reason = lag(v[arm],v[ref])
        lags.append(dict(meta, T=len(y), arm=arm, ref=ref, support=len(y)-64,
                         lead=k, corr=best, corr0=zero, corr16=lead16, reason=reason))
    return s, pd.DataFrame(e) if real else e, lags


def evaluate(work, batch, seal, checks, workers=1):
    import cohorts
    import scores as storage
    assert seal["config"]["seed"] == cohorts.SEEDS[batch]
    assert storage.manifest_hash(cohorts.manifest(batch)) == seal["config"]["manifest_sha256"]
    author()
    checks["reveal_utc"] = datetime.now(timezone.utc).isoformat()
    truth = cohorts.truth(batch)
    assert set(truth) == set(seal["success"])
    series, events, lags = [], [], []
    jobs = [(work,m,r,truth[m["key"]]) for m,r in zip(seal["manifest"],seal["receipts"],strict=True)]
    results = ordered(score_one, jobs, workers)
    for key in seal["success"]:
        checks["key"] = key
        s, e, lag_rows = next(results)
        series.extend(s)
        if batch in REAL_COUNTS:
            if len(e):
                events.append(e)
        else:
            events.extend(e)
        lags.extend(lag_rows)
    assert next(results,None) is None
    checks.pop("key")
    checks.update(phase="tables", author=len(truth)*6, peak_bounds="PASS",
                  unchanged_intervals="PASS", gain_lost="PASS", fp_controls="PASS")
    series = pd.DataFrame(series)
    if batch in REAL_COUNTS:
        import paper
        checks["exposure"] = paper.EXPOSURE[batch]
        checks["orig"] = paper.compare(batch, seal["manifest"], truth, series)
        events = pd.concat(events, ignore_index=True)
    else:
        events = pd.DataFrame(events)
    frames = tables(series, events, pd.DataFrame(lags))
    checks.update(overlap="PASS", source_totals="PASS", maxima="PASS",
                  pairs=frames["pairs"].pair.nunique() if "pairs" in frames else 0, index="PASS")
    dest = work/"tables"
    dest.mkdir(exist_ok=False)
    checks["tables"] = {}
    for name, frame in frames.items():
        path = dest/(name+".csv.gz")
        frame.to_csv(path, index=False, na_rep="NA", compression=dict(method="gzip",compresslevel=4,mtime=0))
        checks["tables"][path.name] = dict(rows=len(frame), sha256=digest(path))


def run(work, batch, expected, workers=1):
    if not __debug__:
        raise RuntimeError("Run without -O")
    path = work/"checks.json"
    if path.exists():
        raise FileExistsError("Existing checks; preserve this evaluation")
    if workers < 1:
        raise ValueError("workers must be positive")
    checks = dict(batch=batch, workers=workers, phase="verify", status="INCOMPLETE",
                  start_utc=datetime.now(timezone.utc).isoformat())
    try:
        seal = verify(work, batch, expected, checks, workers)
        checks["phase"] = "evaluation"
        report = work.parent/"old_regression.json"
        if report.exists():
            old = json.loads(report.read_bytes())
            assert old["status"] == "PASS" and old["batch"] == "OLD" and old["series"] == 576
            assert old["implementation"] == {p:digest(HERE/p) for p in ("detect.py","evaluate.py","regress_old.py")}
            checks["old_regression"] = old
        else:
            checks["old_regression"] = "see separate OLD replay log"
        evaluate(work, batch, seal, checks, workers)
        checks.update(status="PASS", phase="done")
    except Exception as exc:
        checks["error"] = type(exc).__name__
        checks["trace"] = [f"{Path(t.filename).name}:{t.lineno}" for t in traceback.extract_tb(exc.__traceback__)]
        if isinstance(exc,ValueError) and "/" not in str(exc):
            checks["detail"] = str(exc)
        raise
    finally:
        checks["end_utc"] = datetime.now(timezone.utc).isoformat()
        path.write_text(json.dumps(checks,indent=2)+"\n")
        print(batch, checks["status"], checks["phase"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("batch")
    p.add_argument("expected")
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    run(args.work, args.batch, args.expected, args.workers)

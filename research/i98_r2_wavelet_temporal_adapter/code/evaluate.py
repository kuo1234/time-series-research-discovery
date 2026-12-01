"""Matched evaluation of R2 score stores, with BASE/series bootstrap."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from probe import EXTRA, R2, checked_npz, read, sha
import i94_eval as ev

FARS = (.01, .02)
SYNTHETIC = ("ap_all", "vus_pr_all", "ap_weak_local", "ap_weak_halo", "recall_weak@0.01",
             "cover_weak@0.01", "cover_strong@0.01", "joint_recall@0.01", "recall_weak@0.02",
             "cover_weak@0.02", "cover_strong@0.02", "joint_recall@0.02")
NEGATIVE = tuple(f"{m}@{far}" for m in ("far_point", "fa_ep_per_1k") for far in FARS)
BUCKETS = {"le4": (1, 4), "5to64": (5, 64), "gt64": (65, np.inf)}
REAL = ("ap_all", "vus_pr_all", *(f"ap_{name}" for name in BUCKETS))
PAIRS = (
    [(name, "BASE_LMP") for name in ("BASE_P", "TILE_P", "NUM_diff1", "NUM_knn1_m4",
                                   *R2, *EXTRA, *(f"LMP_{name}" for name in R2 + EXTRA), "P_HAAR")]
    + [("HAAR", ref) for ref in ("DILATED", "FIR", *EXTRA, "NUM_knn1_m4", "NUM_knn1_m16")]
    + [("LMP_HAAR", ref) for ref in
       ("HAAR", *(f"LMP_{name}" for name in R2[1:] + EXTRA), "LMP_HAAR_SHIFT", "P_HAAR")]
    + [("P_HAAR", "BASE_P")]
)
PAIRS += [
    ("GATED_HAAR", ref) for ref in
    ("BASE_LMP", "LMP_HAAR", "POS_HAAR", "GATED_FIR", "GATED_HAAR_SHIFT", "HAAR")
] + [
    ("POS_HAAR", "LMP_HAAR"), ("GATED_FIR", "POS_FIR"), ("GATED_FIR", "LMP_FIR"),
    ("POS_FIR", "LMP_FIR"),
]


def real_metrics(meta, score):
    length = len(score)
    event_masks = []
    buffer = np.zeros(length, bool)
    for spans in meta["events_by_original_id"]:
        mask = np.zeros(length, bool)
        for start, end in spans:
            mask[start:end] = True
            buffer[max(0, start - 16):end + 16] = True
        if mask.any():
            event_masks.append(mask)
    if not event_masks:
        return None
    y = np.any(event_masks, axis=0)
    metrics = dict(ap_all=ev.ap_tieaware(y, score), vus_pr_all=ev.vus_pr(y.astype(int), score, 16))
    for name, (lo, hi) in BUCKETS.items():
        bucket = [mask for mask in event_masks if lo <= mask.sum() <= hi]
        if bucket:
            pos = np.any(bucket, axis=0)
            take = pos | ~buffer
            metrics[f"ap_{name}"] = ev.ap_tieaware(pos[take], score[take])
    return metrics


def load_unit(store, unit):
    name = unit["unit"]
    path = store / "meta" / f"{name}.json"
    assert sha(path) == unit["meta_sha256"], path
    scores, _ = checked_npz(store / "scores" / f"{name}.npz", unit["score_sha256"])
    return scores, read(path)


def evaluate_unit(arg):
    store, unit, mode, thresholds = arg
    scores, metadata = load_unit(store, unit)
    out = []
    for key, score in scores.items():
        arm, cond = key.split("|", 1)
        meta = metadata[cond]
        if mode == "real":
            r = real_metrics(meta, score)
            if r is None:
                continue
            identity = {"bench": meta["bench"], "Tc": meta["Tc"], "T": meta["T"]}
        else:
            r = ev.evaluate(score, meta["labels"], far=FARS, thresholds=thresholds[arm])
            m = meta["meta"]
            identity = {"kind_c": cond.split("|", 1)[0], "gen": m.get("gen"),
                        "weak": m.get("weak"), "strong": m.get("strong"), "pos": m.get("pos"),
                        "label_kind": meta["labels"]["kind"]}
        out.append(dict(unit=unit["unit"], arm=arm, condition=cond, **identity, **r))
    return out


def calibrate(store, units):
    normals = {}
    for unit in units:
        scores, _ = load_unit(store, unit)
        normals[unit["unit"]] = {k: v for k, v in scores.items() if k.split("|", 1)[1] in ("N0", "N1")}
    keys = set(next(iter(normals.values())))
    assert all(keys == set(local) for local in normals.values())
    arms = sorted({k.split("|", 1)[0] for k in keys})
    expected = {f"{a}|{c}" for a in arms for c in ("N0", "N1")}
    assert keys == expected
    rows, thresholds = [], {}
    for held in normals:
        data = [n for base, n in normals.items() if base != held]
        thresholds[held] = {arm: {} for arm in arms}
        for arm in arms:
            vectors = [n[f"{arm}|{c}"] for n in data for c in ("N0", "N1")]
            for far in FARS:
                detail = ev.calibrate_threshold(vectors, far)
                thresholds[held][arm][far] = detail["tau"]
                rows.append(dict(unit=held, arm=arm, n_calib_bases=len(data), nominal_far=far, **detail))
    return thresholds, rows


def strata(frame, mode):
    if mode == "real":
        for bench, g in frame.groupby("bench"):
            yield bench, g, REAL
            if bench == "NAB":
                yield "NAB/non_art", g[~g.unit.str.startswith("art_")], REAL
        return
    for kind, g in frame.groupby("kind_c"):
        normal = g.label_kind.isin(("normal", "benign")).all()
        yield kind, g, NEGATIVE if normal else (*SYNTHETIC, *NEGATIVE)
        if kind in ("WS", "W", "S"):
            for field in ("weak", "strong", "pos"):
                for value, gg in g.groupby(field):
                    yield f"{kind}/{field}={value}", gg, (*SYNTHETIC, *NEGATIVE)


def summarize(frame, mode):
    levels, paired, per_unit = [], [], []
    macro = {}
    for stratum, sample, metrics in strata(frame, mode):
        for metric in metrics:
            if metric not in sample:
                continue
            pivot = sample.pivot(index=["unit", "condition"], columns="arm", values=metric)
            for arm in pivot:
                by_unit = pivot[arm].dropna().groupby(level="unit").mean()
                if len(by_unit):
                    levels.append(dict(stratum=stratum, metric=metric, arm=arm, level=by_unit.mean(), n=len(by_unit)))
            for arm, ref in PAIRS:
                if arm not in pivot or ref not in pivot:
                    continue
                table = pivot[[arm, ref]].dropna().groupby(level="unit").mean()
                if table.empty:
                    continue
                row = dict(stratum=stratum, metric=metric, arm=arm, ref=ref, n_conditions=len(pivot[[arm, ref]].dropna()),
                           arm_level=table[arm].mean(), ref_level=table[ref].mean())
                d = table[arm] - table[ref]
                B, seed = (4000, 202612990096) if mode == "real" else (2000, 202612990001)
                stat = ev.paired_bootstrap(table[arm].to_dict(), table[ref].to_dict(), B=B, seed=seed)
                paired.append(dict(**row, mean=stat["mean"], lo=stat["lo"], hi=stat["hi"], n=stat["n_bases"],
                                   frac_boot_gt0=stat["frac_gt0"], frac_units_gt0=(d > 0).mean()))
                for unit, value in d.items():
                    per_unit.append(dict(stratum=stratum, metric=metric, arm=arm, ref=ref, unit=unit, delta=value))
                if mode == "real" and stratum in {"A3", "A4", "NAB"}:
                    macro.setdefault((metric, arm, ref), {})[stratum] = (d.to_numpy(), row)
    for (metric, arm, ref), by_bench in macro.items():
        if set(by_bench) != {"A3", "A4", "NAB"}:
            continue
        rng = np.random.default_rng(202612990096)
        dr = [by_bench[b][0] for b in ("A3", "A4", "NAB")]
        samples = np.mean([d[rng.integers(0, len(d), (4000, len(d)))].mean(1) for d in dr], axis=0)
        all_d = np.concatenate(dr)
        paired.append(dict(stratum="MACRO", metric=metric, arm=arm, ref=ref, n_conditions=len(all_d), n=len(all_d),
                           arm_level=np.mean([r["arm_level"] for d, r in by_bench.values()]),
                           ref_level=np.mean([r["ref_level"] for d, r in by_bench.values()]),
                           mean=np.mean([d.mean() for d in dr]), lo=np.quantile(samples, .025), hi=np.quantile(samples, .975),
                           frac_boot_gt0=(samples > 0).mean(), frac_units_gt0=(all_d > 0).mean()))
    return levels, paired, per_unit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("store", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--summary-only", action="store_true", help="reuse the existing per-condition eval.csv.gz")
    a = parser.parse_args()
    manifest = read(a.store / "manifest.json")
    mode, units = manifest["mode"], manifest["cases"]
    if a.summary_only:
        frame, cal = pd.read_csv(a.out / "eval.csv.gz"), []
    else:
        thr, cal = ({}, []) if mode == "real" else calibrate(a.store, units)
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            batches = pool.map(evaluate_unit, [(a.store, u, mode, thr.get(u["unit"])) for u in units])
            frame = pd.DataFrame(r for rows in batches for r in rows)
    assert not frame.duplicated(["unit", "arm", "condition"]).any()
    level, pairs, individual = summarize(frame, mode)
    a.out.mkdir(parents=True, exist_ok=True)
    if not a.summary_only:
        frame.to_csv(a.out / "eval.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    for name, data in (("levels.csv", level), ("paired.csv", pairs), ("paired_units.csv.gz", individual),
                       ("calibration.csv", cal)):
        if data:
            pd.DataFrame(data).to_csv(a.out / name, index=False,
                                      compression={"method": "gzip", "mtime": 0} if name.endswith(".gz") else None)
    print(mode, len(frame), "eval rows;", len(pairs), "paired summaries")


if __name__ == "__main__":
    main()

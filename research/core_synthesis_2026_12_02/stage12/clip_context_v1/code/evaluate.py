"""clip_context_v1 evaluation core and synthetic scoring (agent C).

Library (imported by evaluate_u.py, aggregate.py, test_eval.py):
  seal verification, prediction replay checks, author / one-to-one event counts, covered / exact by
  width bin, event transitions, matched K, fixed-segment peak swap, synthetic M scores.

CLI (run on the original machine, CPU only, never with -O):
  evaluate.py seal  --stage {dev,confirm,U}            verify SEAL.json (no truth is read)
  evaluate.py ksel  --stage {dev,confirm,U}            freeze matched-K order from sealed predictions only
  evaluate.py synth --stage {dev,confirm} [--procs N]  D: official metrics + per-file risk/events/matched-K/swap
  evaluate.py mech  --stage {dev,confirm}              M: per query x method x layer rows
Outputs go to private/eval/<stage> under $WORK (never public).
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import sys
import time
import warnings
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ["CUDA_VISIBLE_DEVICES"] = ""

HERE = Path(__file__).resolve().parent
for _p in (os.environ.get("NF_DRIVER"), os.environ.get("TSB_SRC"), str(HERE)):
    if _p and _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import pandas as pd

import nf  # pinned edfcc627: smooth / q / runs / count (no truth inside)

METHODS = ("N0", "ctx_center", "ctx_flank", "ctx_swap")
LETTER = {"N0": "N0", "ctx_center": "G", "ctx_flank": "C", "ctx_swap": "S"}
DIRS = ("F", "Bi")
ALPHAS = ("0.1", "0.01", "0.001")
BINS = ("one", "two60", "long")
SUMBINS = BINS + ("short", "all")          # short = 1..60 summary, all = every event
TIE = 1e-7
# Paired comparisons (left, right) inside one direction. Only C-N0 Bi is primary.
PAIRS = (("ctx_center", "N0"), ("ctx_flank", "N0"), ("ctx_swap", "N0"),
         ("ctx_flank", "ctx_center"), ("ctx_flank", "ctx_swap"))
RISK_KEYS = ("events alerts TP FP FN covered exact repeated tp11 fp11 fn11 inside outside normal_points "
             "missed_all empty pure_normal pure_normal_alerted pure_normal_FP split_events long_split "
             "merged_alarms shared_events pulses_N pulses_hit").split() + \
    [f"{b}_{c}" for b in SUMBINS for c in ("N", "C", "E")]
TRANS_KEYS = [f"{b}_{k}" for b in SUMBINS for k in (
    "cov_both", "cov_new", "cov_lost", "cov_neither", "ex_both", "ex_new", "ex_lost", "ex_neither",
    "ex_lost_no_alarm", "ex_lost_peak_moved")]


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha_file(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def array_sha(a):
    return sha_bytes(np.ascontiguousarray(a).tobytes())


def work():
    return Path(os.environ["WORK"]).resolve()


def atomic_write(path, data: bytes):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_csv(df, path):
    """UTF-8, header, full float precision (repr), deterministic gzip (mtime 0)."""
    s = io.StringIO()
    df.to_csv(s, index=False, lineterminator="\n", float_format=None)
    raw = s.getvalue().encode()
    if str(path).endswith(".gz"):
        raw = gzip.compress(raw, mtime=0)
    atomic_write(path, raw)


def dump_json(obj, path):
    atomic_write(path, (json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False, allow_nan=False,
                                   default=_jsonable) + "\n").encode())


def _jsonable(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(type(x))


def width_bin(w):
    check(w >= 1, "event width")
    return "one" if w == 1 else ("two60" if w <= 60 else "long")


# ----------------------------------------------------------------------------- seal
def seal_files(seal):
    """Return {relative path: sha256} from a SEAL.json (accept the documented key names)."""
    for k in ("files", "sha256", "file_sha256", "digests"):
        v = seal.get(k)
        if isinstance(v, dict) and v and all(isinstance(x, str) and len(x) == 64 for x in v.values()):
            return v
        if isinstance(v, list) and v and isinstance(v[0], dict):
            name = next(n for n in ("path", "file", "name") if n in v[0])
            return {r[name]: r["sha256"] for r in v}
    raise ValueError("SEAL.json has no per-file digest map")


def verify_seal(pred_dir, diag_dir=None):
    """Verify every listed digest and that no unlisted pred/diag file exists. Return (seal, files).

    FORMATS.md: SEAL.json "files" maps a path relative to $WORK/private ("pred/<stage>/...",
    "diag/<stage>/...") to its SHA-256. A bare name is taken relative to the prediction directory.
    """
    pred_dir = Path(pred_dir)
    seal_path = pred_dir / "SEAL.json"
    check(seal_path.is_file(), f"no SEAL.json in {pred_dir.name}")
    seal = json.loads(seal_path.read_bytes())
    files = seal_files(seal)
    priv = pred_dir.parent.parent
    resolved = {}
    for rel, digest in files.items():
        check(not Path(rel).is_absolute() and ".." not in Path(rel).parts, f"bad sealed path {rel}")
        hit = (priv / rel) if Path(rel).parts[0] in ("pred", "diag") else (pred_dir / rel)
        check(hit.is_file(), f"sealed file missing: {rel}")
        check(sha_file(hit) == digest, f"sealed digest differs: {rel}")
        resolved[rel] = hit
    listed = {p.resolve() for p in resolved.values()}
    dirs = [pred_dir] + ([Path(diag_dir)] if diag_dir and Path(diag_dir).is_dir() else [])
    stray = [p for d in dirs for p in d.rglob("*") if p.is_file() and p.name != "SEAL.json"
             and p.suffix in (".npz", ".npy", ".csv", ".gz") and p.resolve() not in listed]
    check(not stray, f"unsealed prediction files: {[p.name for p in stray[:5]]}")
    return seal, resolved


# ----------------------------------------------------------------------------- predictions
def pred_names(method, d=None, a=None):
    if d is None:
        return f"a__{method}"
    if a is None:
        return f"H__{method}__{d}"
    return f"thr__{method}__{d}__{a}", f"seg__{method}__{d}__{a}", f"peak__{method}__{d}__{a}"


def load_pred(path, T=None, replay=True):
    """Load one sealed prediction npz and check it against the alarm rule (EVALUATION §2).

    Returns (pred, issues): pred[m]["a"], pred[m]["H"][d], pred[m]["seg"][d,a] int64[n,2],
    pred[m]["peak"][d,a] int64[n], pred[m]["thr"][d,a]. issues lists replay mismatches (empty = OK).
    """
    issues = []
    out = {}
    with np.load(path, allow_pickle=False) as z:
        TT = int(z["T"])
        if T is not None:
            check(TT == T, f"T differs {path}")
        for m in METHODS:
            a = np.asarray(z[pred_names(m)])
            check(a.dtype == np.float64 and a.shape == (TT,) and np.isfinite(a).all(), f"a {m} {path}")
            rec = dict(a=a, H={}, seg={}, peak={}, thr={})
            for d in DIRS:
                H = np.asarray(z[pred_names(m, d)])
                check(H.dtype == np.float64 and H.shape == (TT,) and np.isfinite(H).all(), f"H {m} {d} {path}")
                rec["H"][d] = H
                if replay and not np.array_equal(nf.smooth(a, d), H):
                    issues.append(f"H_replay {m} {d}")
                for al in ALPHAS:
                    nt, ns, npk = pred_names(m, d, al)
                    thr = float(z[nt])
                    seg = np.asarray(z[ns], dtype=np.int64).reshape(-1, 2)
                    pk = np.asarray(z[npk], dtype=np.int64).reshape(-1)
                    check(len(pk) == len(seg), f"peak count {m} {d} {al}")
                    if len(seg):
                        check(bool((seg[:, 0] >= 0).all() and (seg[:, 1] <= TT).all()
                                   and (seg[:, 0] < seg[:, 1]).all()
                                   and (seg[1:, 0] > seg[:-1, 1]).all()), f"segments {m} {d} {al}")
                        check(bool(((seg[:, 0] <= pk) & (pk < seg[:, 1])).all()), f"peaks {m} {d} {al}")
                    if replay:
                        if thr != nf.q(H, float(al)):
                            issues.append(f"thr_replay {m} {d} {al}")
                        if [tuple(r) for r in seg.tolist()] != nf.runs(H > thr):
                            issues.append(f"seg_replay {m} {d} {al}")
                        if pk.tolist() != [int(s + np.argmax(a[s:e])) for s, e in seg.tolist()]:
                            issues.append(f"peak_replay {m} {d} {al}")
                    rec["seg"][d, al], rec["peak"][d, al], rec["thr"][d, al] = seg, pk, thr
            out[m] = rec
    return out, issues


def count_pred_keys(pred):
    """(method-file keys, curves, thresholds) of one loaded prediction."""
    return (len(pred), sum(len(r["H"]) for r in pred.values()), sum(len(r["thr"]) for r in pred.values()))


def mask_from(seg, T):
    m = np.zeros(T, dtype=np.int64)
    for s, e in np.asarray(seg).reshape(-1, 2).tolist():
        m[s:e] = 1
    return m


def peaks_for(seg, loc):
    """Earliest highest point of the unsmoothed locator inside each half-open segment."""
    return np.array([int(s + np.argmax(loc[s:e])) for s, e in np.asarray(seg).reshape(-1, 2).tolist()],
                    dtype=np.int64)


# ----------------------------------------------------------------------------- events
def truth_events(y):
    y = np.asarray(y)
    check(y.ndim == 1 and set(np.unique(y).tolist()) <= {0, 1}, "labels must be binary 1-D")
    return [(int(s), int(e)) for s, e in nf.runs(y.astype(np.int8))]


def measure(y, seg, peaks, pulses=None, truth=None):
    """Per-file counts and per-event flags for one alarm set.

    Author: one TP per intersecting (alarm, event) pair, FP = alarms touching no event,
    FN = events touched by no alarm. One-to-one: maximum matching. exact = some assigned peak
    lies inside the event (zero tolerance). pulses: D0 normal pulse supports [(s,e)].
    """
    y = np.asarray(y)
    T = len(y)
    truth = truth_events(y) if truth is None else truth
    seg = np.asarray(seg, dtype=np.int64).reshape(-1, 2)
    peaks = np.asarray(peaks, dtype=np.int64).reshape(-1)
    n, k = len(truth), len(seg)
    check(len(peaks) == k, "peaks/segments")
    if k:
        check(bool((seg[:, 0] >= 0).all() and (seg[:, 1] <= T).all() and (seg[:, 0] < seg[:, 1]).all()
                   and (seg[1:, 0] >= seg[:-1, 1]).all()), "segments sorted, disjoint, in range")
        check(bool(((seg[:, 0] <= peaks) & (peaks < seg[:, 1])).all()), "peak inside segment")
    a0, a1 = seg[:, 0], seg[:, 1]
    graph = []
    for s, t in truth:
        lo = int(np.searchsorted(a1, s, side="right"))   # first alarm with end > s
        hi = int(np.searchsorted(a0, t, side="left"))    # alarms with start < t
        graph.append(list(range(lo, max(lo, hi))))
    deg = np.zeros(k, dtype=np.int64)
    for g in graph:
        deg[g] += 1
    tp = int(deg.sum())
    fp = int((deg == 0).sum())
    fn = sum(1 for g in graph if not g)
    tp_, fp_, fn_, m11 = nf.count([tuple(r) for r in seg.tolist()], truth)
    check((tp_, fp_, fn_) == (tp, fp, fn), "nf.count parity")
    width = np.array([t - s for s, t in truth], dtype=np.int64)
    covered = np.array([bool(g) for g in graph], dtype=bool)
    exact = np.zeros(n, dtype=bool)
    dist = np.full(n, -1, dtype=np.int64)
    for j, (s, t) in enumerate(truth):
        if k:
            i = int(np.searchsorted(peaks, s, side="left"))
            exact[j] = i < k and peaks[i] < t
            cand = []
            if i < k:
                cand.append(0 if peaks[i] < t else int(peaks[i] - (t - 1)))
            if i > 0:
                cand.append(int(s - peaks[i - 1]))
            dist[j] = min(cand)
    nalarm = np.array([len(g) for g in graph], dtype=np.int64)
    shared = np.array([any(deg[i] > 1 for i in g) for g in graph], dtype=bool)
    inside = int(sum(int(y[s:e].sum()) for s, e in seg.tolist()))
    outside = int((a1 - a0).sum()) - inside
    row = dict(events=n, alerts=k, TP=tp, FP=fp, FN=fn, covered=int(covered.sum()), exact=int(exact.sum()),
               repeated=tp - int(covered.sum()), tp11=int(m11), fp11=k - int(m11), fn11=n - int(m11),
               inside=inside, outside=outside, normal_points=int(T - int(y.sum())),
               missed_all=int(n > 0 and not covered.any()), empty=int(k == 0), pure_normal=int(n == 0),
               pure_normal_alerted=int(n == 0 and k > 0), pure_normal_FP=fp if n == 0 else 0,
               split_events=int((nalarm > 1).sum()), long_split=int(((nalarm > 1) & (width > 60)).sum()),
               merged_alarms=int((deg > 1).sum()), shared_events=int(shared.sum()))
    pul = [] if pulses is None else [(int(s), int(e)) for s, e in pulses]
    hit = 0
    for s, t in pul:
        lo = int(np.searchsorted(a1, s, side="right"))
        hit += int(lo < k and a0[lo] < t)
    row.update(pulses_N=len(pul), pulses_hit=hit)
    bins = np.array([width_bin(int(w)) for w in width], dtype=object) if n else np.array([], dtype=object)
    for b in SUMBINS:
        sel = (bins == b) if b in BINS else ((width <= 60) if b == "short" else np.ones(n, dtype=bool))
        row.update({f"{b}_N": int(sel.sum()), f"{b}_C": int(covered[sel].sum()), f"{b}_E": int(exact[sel].sum())})
    check(row["exact"] <= row["covered"] <= n and row["FN"] == n - row["covered"], "risk identities")
    check(row["tp11"] <= min(row["covered"], k) and row["exact"] <= row["tp11"] + row["repeated"] + n, "matching")
    ev = dict(width=width, bin=bins, covered=covered, exact=exact, n_alarms=nalarm, dist=dist, shared=shared)
    return row, ev


def transitions(ev, ref):
    """Per-event covered/exact transitions of ev against the reference (same file, same events)."""
    check(np.array_equal(ev["width"], ref["width"]), "event alignment")
    n = len(ev["width"])
    cov = np.where(ev["covered"] & ref["covered"], "both", np.where(ev["covered"], "new",
                   np.where(ref["covered"], "lost", "neither"))) if n else np.array([], dtype=object)
    ex = np.where(ev["exact"] & ref["exact"], "both", np.where(ev["exact"], "new",
                  np.where(ref["exact"], "lost", "neither"))) if n else np.array([], dtype=object)
    reason = np.where(ex == "lost", np.where(ev["covered"], "peak_moved", "no_alarm"), "") if n else \
        np.array([], dtype=object)
    summ = {}
    for b in SUMBINS:
        sel = (ev["bin"] == b) if b in BINS else ((ev["width"] <= 60) if b == "short" else np.ones(n, bool))
        for name, arr in (("cov", cov), ("ex", ex)):
            for k in ("both", "new", "lost", "neither"):
                summ[f"{b}_{name}_{k}"] = int((arr[sel] == k).sum())
        summ[f"{b}_ex_lost_no_alarm"] = int((reason[sel] == "no_alarm").sum())
        summ[f"{b}_ex_lost_peak_moved"] = int((reason[sel] == "peak_moved").sum())
        check(summ[f"{b}_ex_lost_no_alarm"] + summ[f"{b}_ex_lost_peak_moved"] == summ[f"{b}_ex_lost"], "lost split")
        e_new = int(ev["exact"][sel].sum())
        e_ref = int(ref["exact"][sel].sum())
        check(summ[f"{b}_ex_new"] - summ[f"{b}_ex_lost"] == e_new - e_ref, "exact transition identity")
        c_new = int(ev["covered"][sel].sum())
        c_ref = int(ref["covered"][sel].sum())
        check(summ[f"{b}_cov_new"] - summ[f"{b}_cov_lost"] == c_new - c_ref, "cover transition identity")
    return cov, ex, reason, summ


# ----------------------------------------------------------------------------- matched K / swap
def k_keep(seg, H, K):
    """Indices (in time order) of the K segments with highest max(H[start:end]); ties -> earlier start."""
    seg = np.asarray(seg, dtype=np.int64).reshape(-1, 2)
    check(0 <= K <= len(seg), "K range")
    score = [float(np.max(H[s:e])) for s, e in seg.tolist()]
    order = sorted(range(len(seg)), key=lambda i: (-score[i], int(seg[i, 0])))
    return np.array(sorted(order[:K]), dtype=np.int64)


def k_selection(pred):
    """Matched-K selection for every (method != N0, direction) against same-direction N0 at alpha 0.1.

    Uses predictions only (no truth); the caller freezes the result before any label is read.
    """
    out = {}
    for m in METHODS[1:]:
        for d in DIRS:
            sm, sr = pred[m]["seg"][d, "0.1"], pred["N0"]["seg"][d, "0.1"]
            K = min(len(sm), len(sr))
            out[f"{m}|{d}"] = dict(K=K, n_method=len(sm), n_ref=len(sr),
                                   keep_method=k_keep(sm, pred[m]["H"][d], K).tolist(),
                                   keep_ref=k_keep(sr, pred["N0"]["H"][d], K).tolist())
    return out


def swap_sets(pred, d="Bi", al="0.1", seg_src=("N0", "ctx_flank"), peak_src=("N0", "ctx_flank")):
    """Fixed-segment peak swap: {(seg_method, peak_method): (seg, peaks)} with identity checks."""
    out = {}
    for sm in seg_src:
        seg = pred[sm]["seg"][d, al]
        for pm in peak_src:
            pk = peaks_for(seg, pred[pm]["a"])
            if pm == sm:
                check(np.array_equal(pk, pred[sm]["peak"][d, al]), f"swap identity {sm}")
            out[sm, pm] = (seg, pk)
    return out


# ----------------------------------------------------------------------------- official metrics
def score_official(method, y, w, H, segs_by_alpha):
    """33 long-form rows from the extended scorer copy (tsb_score_ctx)."""
    import tsb_score_ctx as tsb
    T = len(y)
    masks = {float(a): mask_from(segs_by_alpha[a], T) for a in ALPHAS}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rows = tsb.score_series(method, np.asarray(y, dtype=np.int64), int(w), H, masks)
    for r in rows:
        r["alpha"] = "" if r["alpha"] is None else {float(a): a for a in ALPHAS}[r["alpha"]]
        r["n_predicted"] = int(masks[float(r["alpha"])].sum()) if r["alpha"] else ""
    check(len(rows) == 33, "33 official rows")
    return rows


# ----------------------------------------------------------------------------- synthetic M
def m_score(delta, tie=TIE):
    """1 if delta > tie, 0 if delta < -tie, else 0.5 (ends included in the tie)."""
    delta = np.asarray(delta, dtype=np.float64)
    return np.where(delta > tie, 1.0, np.where(delta < -tie, 0.0, 0.5))


# ----------------------------------------------------------------------------- per-series evaluation
def series_eval(key, y, pred, ksel, pulses=None, extra=None):
    """All per-file risk rows, per-event rows, matched-K rows and swap rows for one series."""
    truth = truth_events(y)
    extra = extra or {}
    risk, events, mk, sw = [], [], [], []
    evs = {}
    for m in METHODS:
        for d in DIRS:
            for al in ALPHAS:
                row, ev = measure(y, pred[m]["seg"][d, al], pred[m]["peak"][d, al], pulses, truth)
                evs[m, d, al] = ev
                risk.append(dict(key=key, **extra, method=m, direction=d, alpha=al, **row))
    for r in risk:
        ev, ref = evs[r["method"], r["direction"], r["alpha"]], evs["N0", r["direction"], r["alpha"]]
        cov, ex, reason, summ = transitions(ev, ref)
        r.update(summ)
        for j in range(len(ev["width"])):
            events.append(dict(key=key, **extra, event_id=j, method=r["method"], direction=r["direction"],
                               alpha=r["alpha"], width=int(ev["width"][j]), width_bin=ev["bin"][j],
                               covered=int(ev["covered"][j]), exact=int(ev["exact"][j]),
                               n_alarms=int(ev["n_alarms"][j]), shared=int(ev["shared"][j]),
                               peak_distance=int(ev["dist"][j]) if ev["dist"][j] >= 0 else "",
                               ref_covered=int(ref["covered"][j]), ref_exact=int(ref["exact"][j]),
                               cover_transition=cov[j], exact_transition=ex[j], lost_reason=reason[j]))
    for m in METHODS[1:]:
        for d in DIRS:
            sel = ksel[f"{m}|{d}"]
            K = sel["K"]
            check(sel["n_method"] == len(pred[m]["seg"][d, "0.1"]) and sel["n_ref"] == len(pred["N0"]["seg"][d, "0.1"]),
                  "ksel counts")
            for side, src, keep in (("method", m, sel["keep_method"]), ("ref", "N0", sel["keep_ref"])):
                seg = pred[src]["seg"][d, "0.1"]
                keep = np.asarray(keep, dtype=np.int64)
                row, _ = measure(y, seg[keep] if len(keep) else seg[:0], pred[src]["peak"][d, "0.1"][keep]
                                 if len(keep) else np.zeros(0, np.int64), pulses, truth)
                mk.append(dict(key=key, **extra, method=m, ref_method="N0", direction=d, alpha="0.1", side=side,
                               scored=src, n_orig=len(seg), K=K, dropped=len(seg) - K, K_zero=int(K == 0),
                               asym_orig=sel["n_method"] - sel["n_ref"], **row))
    sets = swap_sets(pred)
    base_ev = {}
    for (sm, pm), (seg, pk) in sets.items():
        row, ev = measure(y, seg, pk, pulses, truth)
        base_ev[sm, pm] = (row, ev)
    for (sm, pm), (seg, pk) in sets.items():
        row, ev = base_ev[sm, pm]
        row0, ev0 = base_ev[sm, sm]
        for c in ("FP", "FN", "covered", "TP", "outside", "tp11", "alerts"):
            check(row[c] == row0[c], f"swap changed {c}")
        _, _, _, summ = transitions(ev, ev0)
        other = sets[[x for x in ("N0", "ctx_flank") if x != sm][0], pm][0]
        common = len({tuple(r) for r in seg.tolist()} & {tuple(r) for r in other.tolist()})
        lens = (seg[:, 1] - seg[:, 0]) if len(seg) else np.zeros(0, np.int64)
        changed = int((pk != sets[sm, sm][1]).sum())
        sw.append(dict(key=key, **extra, direction="Bi", alpha="0.1", segments_from=sm, peaks_from=pm,
                       mask_sha256=array_sha(mask_from(seg, len(y)).astype(np.int8)), n_segments=len(seg),
                       segment_points=int(lens.sum()), common_segments=common, peaks_changed=changed,
                       dist_sum=int(ev["dist"][ev["dist"] >= 0].sum()), dist_none=int((ev["dist"] < 0).sum()),
                       **row, **{k: v for k, v in summ.items() if "_ex_" in k}))
    return risk, events, mk, sw


# ----------------------------------------------------------------------------- synthetic CLI
def stage_dirs(stage):
    W = work()
    return dict(pred=W / "private" / "pred" / stage, diag=W / "private" / "diag" / stage,
                synth=W / "private" / "synth" / stage, pub=W / "inputs" / "synth" / stage,
                out=W / "private" / "eval" / stage)


def _seal_cmd(stage):
    p = stage_dirs(stage)
    seal, files = verify_seal(p["pred"], p["diag"])
    rec = dict(stage=stage, utc=utc(), n_files=len(files), seal_sha256=sha_file(p["pred"] / "SEAL.json"),
               seal_utc=seal.get("utc") or seal.get("UTC"), counts=seal.get("counts"))
    dump_json(rec, p["out"] / "seal_check.json")
    print("SEAL_OK", stage, len(files))
    return rec


def d_keys(stage):
    p = stage_dirs(stage)
    if stage == "U":
        return [f"u{i:04d}" for i in range(1, 351)]
    return [k for k in (p["pub"] / "keys_D.txt").read_text().split()]


def _ksel_cmd(stage):
    """Freeze matched-K selection before any truth is opened (prediction files only)."""
    p = stage_dirs(stage)
    rec = json.loads((p["out"] / "seal_check.json").read_bytes())
    check(rec["seal_sha256"] == sha_file(p["pred"] / "SEAL.json"), "seal changed since check")
    sel = {}
    for k in d_keys(stage):
        pred, issues = load_pred(p["pred"] / f"{k}.npz", replay=False)
        sel[k] = k_selection(pred)
    raw = (json.dumps(sel, sort_keys=True) + "\n").encode()
    atomic_write(p["out"] / "ksel.json", raw)
    atomic_write(p["out"] / "ksel.sha256", (sha_bytes(raw) + "\n").encode())
    print("KSEL", stage, len(sel), sha_bytes(raw))


def _synth_one(job):
    stage, key = job
    p = stage_dirs(stage)
    from tsb_score_ctx import window_for
    x = np.load(p["pub"] / "D" / f"{key}.npy", allow_pickle=False)
    y = np.load(p["synth"] / "truth_D" / f"{key}.npy", allow_pickle=False).astype(np.int64)
    check(x.shape == y.shape, "x/y length " + key)
    w = window_for(x)
    pred, issues = load_pred(p["pred"] / f"{key}.npz", T=len(y))
    t0 = time.time()
    off = []
    for m in METHODS:
        for d in DIRS:
            for r in score_official(m, y, w, pred[m]["H"][d], {a: pred[m]["seg"][d, a] for a in ALPHAS}):
                off.append(dict(key=key, method=m, direction=d, w=w, **r))
    return key, w, issues, off, time.time() - t0


def _synth_cmd(stage, procs):
    import multiprocessing as mp
    p = stage_dirs(stage)
    rec = json.loads((p["out"] / "seal_check.json").read_bytes())
    check(rec["seal_sha256"] == sha_file(p["pred"] / "SEAL.json"), "seal changed since check")
    ksel_raw = (p["out"] / "ksel.json").read_bytes()
    check(sha_bytes(ksel_raw) == (p["out"] / "ksel.sha256").read_text().strip(), "ksel digest")
    ksel = json.loads(ksel_raw)
    keys = d_keys(stage)
    first_read = utc()
    man = pd.read_csv(p["synth"] / "manifest.csv", dtype=str, keep_default_na=False)
    man = man[man["module"].isin(["D", "1"])].set_index("key")
    check(sorted(man.index) == sorted(keys), "manifest D keys")
    ev_csv = pd.read_csv(p["synth"] / "events_D.csv", dtype={"key": str}, keep_default_na=False)
    pulses = pd.read_csv(p["synth"] / "d0_pulses.csv", dtype={"key": str}, keep_default_na=False)
    pul = {k: list(zip(g["start"].astype(int), g["end"].astype(int))) for k, g in pulses.groupby("key")}
    risk, events, mk, sw, off, info, errs = [], [], [], [], [], [], []
    with mp.get_context("fork").Pool(procs) as pool:
        for key, w, issues, rows, sec in pool.imap_unordered(_synth_one, [(stage, k) for k in keys]):
            off.extend(rows)
            info.append(dict(key=key, w=w, replay_issues=";".join(issues), score_seconds=round(sec, 3)))
            errs.extend(dict(stage=stage, key=key, step="replay", detail=i) for i in issues)
    winfo = {r["key"]: r for r in info}
    for key in keys:
        y = np.load(p["synth"] / "truth_D" / f"{key}.npy", allow_pickle=False).astype(np.int64)
        truth = truth_events(y)
        mine = ev_csv[ev_csv["key"] == key].sort_values("start")
        if [(int(a), int(b)) for a, b in zip(mine["start"], mine["end"])] != truth:
            errs.append(dict(stage=stage, key=key, step="events_D", detail="events_D.csv != runs(y)"))
        pred, _ = load_pred(p["pred"] / f"{key}.npz", T=len(y), replay=False)
        mrow = man.loc[key]
        extra = dict(family=mrow.get("family_name", ""), family_index=int(mrow["family_index"]),
                     base_index=int(mrow["base_index"]), variant=mrow["variant"], T=len(y), w=winfo[key]["w"])
        r, e, k_, s_ = series_eval(key, y, pred, ksel[key], pul.get(key), extra)
        risk += r
        events += e
        mk += k_
        sw += s_
    off = pd.DataFrame(off)
    meta = pd.DataFrame(info).set_index("key")
    o = p["out"]
    write_csv(off, o / "official.csv.gz")
    write_csv(pd.DataFrame(risk), o / "risk_file.csv.gz")
    write_csv(pd.DataFrame(events), o / "events_file.csv.gz")
    write_csv(pd.DataFrame(mk), o / "matched_k_file.csv.gz")
    write_csv(pd.DataFrame(sw), o / "swap_file.csv.gz")
    write_csv(meta.reset_index(), o / "series_info.csv")
    write_csv(pd.DataFrame(errs, columns=["stage", "key", "step", "detail"]), o / "errors.csv")
    dump_json(dict(stage=stage, first_truth_read_utc=first_read, done_utc=utc(), keys=len(keys),
                   official_rows=len(off), errors=len(errs), procs=procs), o / "synth_done.json")
    print("SYNTH_D", stage, len(keys), "errors", len(errs))


# M ------------------------------------------------------------------------------------------
def load_m_pred(pred_dir):
    """FORMATS.md M table: one row per (mkey, query_idx, bank, method). z = pre-mix new-branch (N0: P) column-7
    mean, mixed_col7 = mixed-P column-7 mean (empty for N0), r1..3/k1..3/cost1..3 selections at j=7."""
    pred_dir = Path(pred_dir)
    f = next((pred_dir / n for n in ("M.csv", "M.csv.gz") if (pred_dir / n).is_file()), None)
    if f is not None:
        df = pd.read_csv(f, keep_default_na=False, dtype={"mkey": str, "bank": str, "method": str})
    else:
        parts = sorted((pred_dir / "M").glob("*.csv"))
        check(parts, "no M predictions")
        df = pd.concat([pd.read_csv(p, keep_default_na=False, dtype={"mkey": str}) for p in parts], ignore_index=True)
    df = df.rename(columns={"z": "z_new", "mixed_col7": "z_mixed"})
    for c in ("mkey", "query_idx", "bank", "method", "z_new", "z_mixed"):
        check(c in df, f"M column {c}")
    df["query_idx"] = df["query_idx"].astype(int)
    df["z_new"] = pd.to_numeric(df["z_new"])
    df["z_mixed"] = pd.to_numeric(df["z_mixed"].replace("", np.nan))
    check(not df.duplicated(["mkey", "query_idx", "bank", "method"]).any(), "duplicate M prediction rows")
    check(set(df["method"]) == set(METHODS) and set(df["bank"]) == {"bank0", "bank1"}, "M methods/banks")
    check(df.loc[df["method"] == "N0", "z_mixed"].isna().all(), "N0 has no mixed layer")
    check(df.loc[df["method"] != "N0", "z_mixed"].notna().all(), "mixed layer missing")
    return df


def normalise_answers(ans):
    """answers_M.csv -> (query rows, bank-position rows). Query rows: mkey, query_idx, background, has_pulse,
    width, anomalous_bank (bank0/bank1), normal_bank, direction (extra/missing)."""
    if "row_type" in ans:
        q = ans[ans["row_type"] == "query"].copy()
        bank = ans[ans["row_type"] == "bank"].copy()
    else:
        q, bank = ans.copy(), ans.iloc[0:0].copy()
    q = q.rename(columns={"expected_anomalous_bank": "anomalous_bank", "expected_normal_bank": "normal_bank"})
    for c in ("mkey", "query_idx", "anomalous_bank", "direction", "background", "has_pulse", "width"):
        check(c in q, f"answers_M column {c}")
    q["query_idx"] = q["query_idx"].astype(int)
    q["has_pulse"] = q["has_pulse"].astype(int)
    check(q["anomalous_bank"].isin(["bank0", "bank1"]).all(), "anomalous bank values")
    if "normal_bank" in q:
        check((q["normal_bank"] != q["anomalous_bank"]).all(), "normal bank differs from anomalous bank")
    check(q["direction"].isin(["extra", "missing"]).all(), "direction values")
    check((q["direction"] == np.where(q["has_pulse"] == 1, "extra", "missing")).all(), "direction vs pulse")
    # answers must flip: X with pulse -> anomalous differs from Y with pulse within one mkey (SYNTH §1)
    for mk, g in q.groupby("mkey"):
        t = {(r.background, r.has_pulse): r.anomalous_bank for r in g.itertuples()}
        check(len(t) == 4 and t["X", 1] != t["Y", 1] and t["X", 0] != t["X", 1] and t["Y", 0] != t["Y", 1],
              f"answer flip {mk}")
    keep = [c for c in ("mkey", "query_idx", "canonical_query", "background", "has_pulse", "width", "anomalous_bank",
                        "normal_bank", "direction", "bank0_name", "bank1_name") if c in q]
    if len(bank):
        bank["position"] = bank["position"].astype(int)
        bank["has_pulse"] = bank["has_pulse"].astype(int)
    return q[keep].reset_index(drop=True), bank


def neighbor_table(mpred, bank, ans):
    """M part of neighbors.csv.gz: every selected (r, k) per query x bank x method at j=7, with the bank
    position's background / pulse, the query's background, k offset and all recorded distances."""
    info = {(r.mkey, r.bank, int(r.position)): (r.background, int(r.has_pulse)) for r in bank.itertuples()}
    qbg = {(r.mkey, int(r.query_idx)): r.background for r in ans.itertuples()}
    rows = []
    for r in mpred[mpred["method"] != "N0"].to_dict("records"):
        for t in (1, 2, 3):
            pos = r.get(f"r{t}", "")
            if pos in ("", None) or (isinstance(pos, float) and np.isnan(pos)):
                continue
            pos = int(pos)
            bg, hp = info.get((r["mkey"], r["bank"], pos), ("", -1))
            rec = dict(mkey=r["mkey"], query_idx=int(r["query_idx"]), bank=r["bank"], method=r["method"], j=7,
                       selection=t, r=pos, k=int(r[f"k{t}"]), k_offset=int(r[f"k{t}"]) - 7,
                       kprime=r.get(f"kprime{t}", ""), cost=r.get(f"cost{t}", ""), centre=r.get(f"centre{t}", ""),
                       read=r.get(f"read{t}", ""), ref_background=bg, ref_has_pulse=hp,
                       query_background=qbg.get((r["mkey"], int(r["query_idx"])), ""))
            for u in ("m2", "m1", "p1", "p2"):
                rec[f"flank_{u}"] = r.get(f"flank{t}_{u}", "")
            rec["same_background"] = int(rec["ref_background"] == rec["query_background"])
            rows.append(rec)
    return pd.DataFrame(rows)


def mech_rows(answers, mpred, neighbors=None):
    """One row per query x method x layer: z(anomalous bank) - z(normal bank) and the 1/0/0.5 score, with the
    bank pairing, query identity across banks, centre multiset equality and neighbour summaries."""
    ans = answers.copy()
    piv = {(r["mkey"], int(r["query_idx"]), r["bank"], r["method"]): r for r in mpred.to_dict("records")}
    nb = {}
    if neighbors is not None and len(neighbors):
        for kk, g in neighbors.groupby(["mkey", "query_idx", "bank", "method"]):
            nb[kk] = (g["same_background"].mean(), (g["ref_has_pulse"] == 1).mean(), g["k_offset"].mean(),
                      g["k_offset"].abs().mean())
    rows = []
    for a in ans.itertuples(index=False):
        anom, norm = a.anomalous_bank, ("bank1" if a.anomalous_bank == "bank0" else "bank0")
        for m in METHODS:
            ra, rn = piv.get((a.mkey, a.query_idx, anom, m)), piv.get((a.mkey, a.query_idx, norm, m))
            check(ra is not None and rn is not None, f"M prediction missing {a.mkey} {a.query_idx} {m}")
            same_q = all(ra.get(c, "") == rn.get(c, "") for c in ("query_img_sha256", "query_tok_sha256"))
            ctr = (ra.get("bank_centre_multiset_sha256", "") == rn.get("bank_centre_multiset_sha256", ""))
            layers = (("P", "z_new"),) if m == "N0" else (("new", "z_new"), ("mixed", "z_mixed"))
            for layer, col in layers:
                za, zn = float(ra[col]), float(rn[col])
                d = za - zn
                rec = dict(mkey=a.mkey, query_idx=a.query_idx, method=m, layer=layer, anomalous_bank=anom,
                           normal_bank=norm, z_anomalous=za, z_normal=zn, delta=d, tie=int(abs(d) <= TIE),
                           score=float(m_score(d)), query_identical_across_banks=int(same_q),
                           centre_multiset_equal=int(ctr),
                           p_n0_col7_anomalous=ra.get("p_n0_col7", ""), p_n0_col7_normal=rn.get("p_n0_col7", ""))
                for side, bk in (("anomalous", anom), ("normal", norm)):
                    s = nb.get((a.mkey, a.query_idx, bk, m))
                    rec[f"same_bg_rate_{side}"] = s[0] if s else ""
                    rec[f"centre_pulse_rate_{side}"] = s[1] if s else ""
                    rec[f"k_offset_mean_{side}"] = s[2] if s else ""
                    rec[f"k_offset_abs_mean_{side}"] = s[3] if s else ""
                rows.append(rec)
    out = pd.DataFrame(rows)
    return out.merge(ans.drop(columns=["anomalous_bank", "normal_bank"], errors="ignore"),
                     on=["mkey", "query_idx"], how="left", validate="many_to_one")


M_GATE_VERSION = "v1.1"
M_GATE_DEFINITION = (
    "M gate v1.1 (pre-confirmation revision; replaces v1 acc_C>acc_G and acc_C>acc_S): layer = pre-mix new branch. "
    "Per split and method m in {ctx_center, ctx_flank, ctx_swap}: s_m = median of z_m(normal bank) over all query rows "
    "(both directions, both widths, all queries). delta_m = z_m(anomalous bank) - z_m(normal bank); std delta_m = "
    "delta_m / s_m. Aggregate like v1 accuracy: within base, equal-weight mean over 2 backgrounds x 2 widths per "
    "direction (extra, missing), then equal-weight mean over bases. Pass per direction (both required): acc_C > 0.5; "
    "mean(std delta_C - std delta_G) > 0; mean(std delta_C - std delta_S) > 0 (point estimates, strict). Intervals "
    "(base within family, PCG64 6122103, 10,000 draws, linear 2.5/97.5), drop-one family, family/width breakdowns "
    "and the v1 accuracy quantities are reported only. N0 has no new branch and is not part of the gate.")
M_GATE_REASON = (
    "On DEV the v1 accuracy comparisons were saturated (acc C = G = N0 = 100% in both directions), so acc_C > acc_G "
    "could only fail by a tie. This was seen on DEV before any CONFIRM data existed; the plan allows versioned design "
    "changes before the first confirmation.")
STD_METHODS = ("ctx_center", "ctx_flank", "ctx_swap")


def std_margins(rows):
    """Add `scale` (s_m: median z_normal over all query rows of method m, new layer, this split) and
    `delta_std` = delta / s_m to the new-layer rows of G/C/S; NaN elsewhere. Returns (rows, {method: s_m})."""
    rows = rows.copy()
    rows["scale"] = np.nan
    rows["delta_std"] = np.nan
    scales = {}
    for m in STD_METHODS:
        sel = (rows["method"] == m) & (rows["layer"] == "new")
        check(sel.any(), f"no new-layer M rows for {m}")
        s = float(np.median(rows.loc[sel, "z_normal"].astype(float)))
        check(np.isfinite(s) and s > 0, f"scale for {m} must be finite and > 0 (got {s})")
        scales[m] = s
        rows.loc[sel, "scale"] = s
        rows.loc[sel, "delta_std"] = rows.loc[sel, "delta"].astype(float) / s
    return rows, scales


def _mech_cmd(stage):
    p = stage_dirs(stage)
    rec = json.loads((p["out"] / "seal_check.json").read_bytes())
    check(rec["seal_sha256"] == sha_file(p["pred"] / "SEAL.json"), "seal changed since check")
    mpred = load_m_pred(p["pred"])
    mkeys = (p["pub"] / "keys_M.txt").read_text().split()
    check(sorted(set(mpred["mkey"])) == sorted(mkeys), "M prediction keys")
    first_read = utc()
    ans, bank = normalise_answers(pd.read_csv(p["synth"] / "answers_M.csv", keep_default_na=False,
                                              dtype={"mkey": str}))
    check(sorted(set(ans["mkey"])) == sorted(mkeys), "M answer keys")
    nbr = neighbor_table(mpred, bank, ans)
    rows, scales = std_margins(mech_rows(ans, mpred, nbr))
    write_csv(rows, p["out"] / "mech_rows.csv.gz")
    write_csv(nbr, p["out"] / "mech_neighbors.csv.gz")
    dump_json(dict(stage=stage, first_truth_read_utc=first_read, done_utc=utc(), rows=len(rows),
                   queries=int(ans.shape[0]), mkeys=len(mkeys), gate_version=M_GATE_VERSION, scales=scales,
                   query_identity_failures=int((rows["query_identical_across_banks"] == 0).sum()),
                   centre_multiset_failures=int((rows["centre_multiset_equal"] == 0).sum())),
              p["out"] / "mech_done.json")
    print("SYNTH_M", stage, len(rows))


# D stage diagnostics -------------------------------------------------------------------------
def normalize_like_encode(x):
    """Literal copy of the pinned encode.normalize: scipy detrend, then min-max (0 if constant)."""
    from scipy.signal import detrend
    z = detrend(np.array(x, dtype=float))
    return (z - z.min()) / np.ptp(z) if np.ptp(z) else np.zeros_like(z)


def _maxdiff(a, b):
    d = np.abs(np.asarray(a, float) - np.asarray(b, float))
    d = d[np.isfinite(d)]
    return float(d.max()) if d.size else np.nan


def _stage_base(job):
    """All window and event diagnostic rows for one base: D1..D7 against D0 (same length, same windows)."""
    stage, d0, others, extra = job
    p = stage_dirs(stage)
    load = lambda k: (np.load(p["pub"] / "D" / f"{k}.npy"), np.load(p["synth"] / "truth_D" / f"{k}.npy").astype(np.int64),
                      dict(np.load(p["diag"] / f"{k}.npz", allow_pickle=False)), load_pred(p["pred"] / f"{k}.npz", replay=False)[0])
    x0, y0, g0, r0 = load(d0)
    z0 = normalize_like_encode(x0)
    win, evr, nbr = [], [], []
    for key, variant in others:
        x, y, g, r = load(key)
        if len(x) != len(x0):
            continue
        z = normalize_like_encode(x)
        truth = truth_events(y)
        starts = g["starts"]
        rescaled = int(not np.array_equal(z[y == 0], z0[y == 0]))
        for w, s in enumerate(starts.tolist()):
            rec = dict(key=key, d0_key=d0, variant=variant, **extra, kind="window", window=w, window_start=s,
                       raw_equal=int(np.array_equal(x[s:s + 240], x0[s:s + 240])),
                       norm_equal=int(np.array_equal(z[s:s + 240], z0[s:s + 240])), global_rescale=rescaled,
                       has_event=int(y[s:s + 240].any()), fallback=int(g["fallback"][w]), fallback_d0=int(g0["fallback"][w]),
                       n_refs=int(g["n_refs"][w]), p_maxdiff=_maxdiff(g["p"][w], g0["p"][w]))
            for m in METHODS[1:]:
                rec[f"Pnew_maxdiff_{LETTER[m]}"] = _maxdiff(g[f"P_new__{m}"][w], g0[f"P_new__{m}"][w])
                rec[f"Pmix_maxdiff_{LETTER[m]}"] = _maxdiff(g[f"P_mix__{m}"][w], g0[f"P_mix__{m}"][w])
            for m in METHODS:
                rec[f"a_maxdiff_{LETTER[m]}"] = _maxdiff(r[m]["a"][s:s + 240], r0[m]["a"][s:s + 240])
                for d in DIRS:
                    rec[f"H_maxdiff_{LETTER[m]}_{d}"] = _maxdiff(r[m]["H"][d][s:s + 240], r0[m]["H"][d][s:s + 240])
            win.append(rec)
        for m in METHODS:
            for d in DIRS:
                for al in ALPHAS:
                    win.append(dict(key=key, d0_key=d0, variant=variant, **extra, kind="threshold", method=m,
                                    direction=d, alpha=al, thr=r[m]["thr"][d, al], thr_d0=r0[m]["thr"][d, al],
                                    thr_diff=r[m]["thr"][d, al] - r0[m]["thr"][d, al],
                                    n_seg=len(r[m]["seg"][d, al]), n_seg_d0=len(r0[m]["seg"][d, al])))
        meas = {m: measure(y, r[m]["seg"]["Bi", "0.1"], r[m]["peak"]["Bi", "0.1"], truth=truth)[1] for m in METHODS}
        for j, (es, ee) in enumerate(truth):
            c = (es + ee - 1) / 2
            cover = [w for w, s in enumerate(starts.tolist()) if s <= c < s + 240]
            cols = {w: int((c - starts[w]) // 16) for w in cover}
            others_ev = [(a, b) for i, (a, b) in enumerate(truth) if i != j]
            rec = dict(key=key, d0_key=d0, variant=variant, **extra, kind="event", event_id=j, width=ee - es,
                       width_bin=width_bin(ee - es), n_windows=len(cover),
                       fallback_all=int(bool(cover) and all(g["fallback"][w] for w in cover)),
                       fallback_any=int(any(g["fallback"][w] for w in cover)),
                       edge_only=int(bool(cover) and all(cols[w] < 2 or cols[w] > 12 for w in cover)))
            touch = {"G": 0, "C": 0}
            for w in cover:
                jj = cols[w]
                if not 2 <= jj <= 12 or g["fallback"][w]:
                    continue
                for L in ("G", "C"):
                    for t in range(3):
                        rs, k = int(g[f"sel__{L}__start"][w, jj - 2, t]), int(g[f"sel__{L}__k"][w, jj - 2, t])
                        if rs < 0:
                            continue
                        lo, hi = rs + 16 * k, rs + 16 * k + 16
                        hit = int(any(a < hi and lo < b for a, b in others_ev))
                        touch[L] |= hit
                        sample = (j % 4 == 0)
                        if sample or meas["ctx_flank"]["exact"][j] != meas["N0"]["exact"][j] \
                                or meas["ctx_flank"]["covered"][j] != meas["N0"]["covered"][j]:
                            nbr.append(dict(key=key, variant=variant, **extra, event_id=j, width=ee - es, window=w,
                                            column=jj, method=L, selection=t + 1, ref_offset=rs - int(starts[w]),
                                            k=k, cost=float(g[f"sel__{L}__cost"][w, jj - 2, t]),
                                            kprime=int(g["sel__S__kprime"][w, jj - 2, t]) if L == "C" else "",
                                            ref_touches_other_event=hit, fixed_sample=int(sample),
                                            reason="sample" if sample else "C_vs_N0_changed"))
            rec["refs_touch_other_event_G"], rec["refs_touch_other_event_C"] = touch["G"], touch["C"]
            for m in METHODS:
                L = LETTER[m]
                ev = meas[m]
                a_in = float(r[m]["a"][es:ee].max())
                rec[f"covered_{L}"], rec[f"exact_{L}"] = int(ev["covered"][j]), int(ev["exact"][j])
                rec[f"peak_dist_{L}"] = int(ev["dist"][j]) if ev["dist"][j] >= 0 else ""
                rec[f"shared_segment_{L}"] = int(ev["shared"][j])
                rec[f"a_resp_{L}"] = a_in - float(r0[m]["a"][es:ee].max())
                rec[f"H_over_thr_{L}"] = int((r[m]["H"]["Bi"][es:ee] > r[m]["thr"]["Bi", "0.1"]).any())
                rec[f"a_rank_{L}"] = float((r[m]["a"] > a_in).mean())
                if m != "N0":
                    resp = [float(np.nanmean(g[f"P_mix__{m}"][w].reshape(15, 15)[:, cols[w]]) -
                                  np.nanmean(g0[f"P_mix__{m}"][w].reshape(15, 15)[:, cols[w]])) for w in cover]
                else:
                    resp = [float(np.mean(g["p"][w].reshape(15, 15)[:, cols[w]]) -
                                  np.mean(g0["p"][w].reshape(15, 15)[:, cols[w]])) for w in cover]
                rec[f"P_resp_max_{L}"] = max(resp) if resp else np.nan
                rec[f"lost_after_smoothing_{L}"] = int(rec[f"a_resp_{L}"] > 0 and not rec[f"H_over_thr_{L}"])
            rec["C_vs_N0_cover"] = {(1, 1): "both", (1, 0): "new", (0, 1): "lost", (0, 0): "neither"}[
                (rec["covered_C"], rec["covered_N0"])]
            rec["C_vs_N0_exact"] = {(1, 1): "both", (1, 0): "new", (0, 1): "lost", (0, 0): "neither"}[
                (rec["exact_C"], rec["exact_N0"])]
            evr.append(rec)
        # D0 normal pulses touched (in D0) are in risk tables; here keep D0 itself out.
    return win, evr, nbr


def _stages_cmd(stage, procs):
    import multiprocessing as mp
    p = stage_dirs(stage)
    check((p["out"] / "synth_done.json").is_file(), "run synth first")
    man = pd.read_csv(p["synth"] / "manifest.csv", dtype=str, keep_default_na=False)
    man = man[man["module"] == "D"]
    jobs = []
    for (f, b), g in man.groupby(["family_index", "base_index"]):
        v = dict(zip(g["variant"], g["key"]))
        extra = dict(family=g["family_name"].iloc[0], family_index=int(f), base_index=int(b))
        jobs.append((stage, v["D0"], [(v[x], x) for x in ("D1", "D2", "D3", "D4", "D5", "D6", "D7") if x in v], extra))
    win, evr, nbr = [], [], []
    with mp.get_context("fork").Pool(procs) as pool:
        for a, b_, c in pool.imap(_stage_base, jobs):
            win += a
            evr += b_
            nbr += c
    write_csv(pd.concat([pd.DataFrame(win), pd.DataFrame(evr)], ignore_index=True, sort=False).assign(stage=stage),
              p["out"] / "stages.csv.gz")
    write_csv(pd.DataFrame(nbr).assign(stage=stage), p["out"] / "d_neighbors.csv.gz")
    print("STAGES", stage, len(win), len(evr), len(nbr))


N_BINS = (("0", 0, 0), ("1", 1, 1), ("2", 2, 2), ("3", 3, 3), ("4-16", 4, 16), (">16", 17, 10 ** 9))


def _ref_one(job):
    """Per-key reference statistics from diag only (no truth)."""
    stage, key = job
    p = stage_dirs(stage)
    g = dict(np.load(p["diag"] / f"{key}.npz", allow_pickle=False))
    n, fb = g["n_refs"], g["fallback"].astype(bool)
    W = int(g["W"])
    rec = dict(key=key, T=int(g["T"]), windows=W, fallback_windows=int(fb.sum()), fallback_rate=float(fb.mean()) if W else np.nan,
               zero_vectors=int(g["zero_vectors"]), token_sha256=str(g["token_sha256"]))
    for name, lo, hi in N_BINS:
        rec[f"n_refs_{name}"] = int(((n >= lo) & (n <= hi)).sum())
    rec["three_window_rate"] = float((n == 3).mean()) if W else np.nan
    ok = ~fb
    if ok.any():
        sg, sc = g["sel__G__start"][ok], g["sel__C__start"][ok]
        kg, kc = g["sel__G__k"][ok], g["sel__C__k"][ok]
        same = [set(zip(sg[w, j], kg[w, j])) == set(zip(sc[w, j], kc[w, j])) for w in range(len(sg)) for j in range(11)]
        rec["G_C_same_selection_rate"] = float(np.mean(same))
        kp = g["sel__S__kprime"][ok]
        rec["S_column_map_ok"] = int(np.array_equal(kp, 2 + ((kc - 2 + 5) % 11)))
        rec["valid_cell_share"] = float(ok.sum() * 11 / (W * 15))
        rec["S_same_window_as_C"] = 1   # S has no own selection: diag stores only k' for C's (r, k)
    else:
        rec.update(G_C_same_selection_rate=np.nan, S_column_map_ok="", valid_cell_share=0.0, S_same_window_as_C="")
    lv = g["quantile_levels"]
    for m in METHODS:
        for nm, arr in (("a", g[f"q_a__{m}"]), ("P", g[f"q_P__{m}"])):
            for lvl, v in zip(lv.tolist(), arr.tolist()):
                if lvl in (0.01, 0.5, 0.99):
                    rec[f"q{lvl:g}_{nm}_{LETTER[m]}"] = v
    return rec


def _references_cmd(stage, procs):
    import multiprocessing as mp
    p = stage_dirs(stage)
    rec = json.loads((p["out"] / "seal_check.json").read_bytes())
    check(rec["seal_sha256"] == sha_file(p["pred"] / "SEAL.json"), "seal changed since check")
    keys = d_keys(stage)
    with mp.get_context("fork").Pool(procs) as pool:
        rows = pool.map(_ref_one, [(stage, k) for k in keys if (p["diag"] / f"{k}.npz").is_file()])
    df = pd.DataFrame(rows)
    df.insert(0, "stage", stage)
    write_csv(df, p["out"] / "references.csv")
    print("REFERENCES", stage, len(df))


def main():
    if not __debug__:
        raise RuntimeError("run without -O")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("seal", "ksel", "synth", "mech", "stages", "references"))
    ap.add_argument("--stage", required=True, choices=("dev", "confirm", "U"))
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    os.umask(0o077)
    if a.cmd == "seal":
        _seal_cmd(a.stage)
    elif a.cmd == "ksel":
        _ksel_cmd(a.stage)
    elif a.cmd == "references":
        _references_cmd(a.stage, a.procs)
    else:
        check(a.stage in ("dev", "confirm"), "synthetic stage only")
        {"synth": lambda: _synth_cmd(a.stage, a.procs), "mech": lambda: _mech_cmd(a.stage),
         "stages": lambda: _stages_cmd(a.stage, a.procs)}[a.cmd]()


if __name__ == "__main__":
    main()

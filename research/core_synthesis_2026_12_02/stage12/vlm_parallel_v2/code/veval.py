"""vlm_parallel_v1 evaluation core and synthetic scoring (agent VE). CPU only, never with -O.

Library (imported by veval_u.py, vaggregate.py, vassemble.py, test_veval.py):
  seal verification, prediction replay, R tile-effect audit, author / one-to-one event counts, covered / exact by
  width bin, event transitions, matched K, rank effects, V veto table, P marks / ceilings / layer losses,
  fixed-question (FR, FP) scoring, technical-failure denominators.
  Functions copied from the CLIP line's frozen evaluate.py are marked "copied"; nothing there is imported.

CLI (run on the original machine; $VWORK/env.sh loaded):
  veval.py seal  --stage {dev,confirm,U}     verify private/pred/<stage>/SEAL.json (no truth is read)
  veval.py ksel  --stage {dev,confirm,U}     freeze matched-K order from sealed predictions only
  veval.py tech  --stage {dev,confirm,U}     technical-failure / denominator table (answers + queue; synthetic kind from sealed-stage truth)
  veval.py fixed --stage {dev,confirm}       fixed R / P questions (SYNTH §2) -> private/eval/<stage>/fixed_*.csv
  veval.py synth --stage {dev,confirm} [--procs N]   full sequences (SYNTH §3) -> private/eval/<stage>/*_file.csv.gz
Outputs go to $VWORK~V1~sprivate/eval/<stage> (never public).
"""
import argparse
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

METHODS = ("N0", "R", "R_down", "R_up", "R_vit", "R_perm")      # continuous arms (new curves)
FAR_METHODS = ("R_near", "R_far")                                # synthetic fixed subset only
P_METHODS = ("P", "P_all", "P_same", "P_count")                  # extra marks on N0 Bi 0.1, no new curves
V_SETS = ("protected", "unprotected", "ctrl")
DIRS = ("F", "Bi")
ALPHAS = ("0.1", "0.01", "0.001")
BINS = ("one", "two60", "long")
SUMBINS = BINS + ("short", "all")          # short = 1..60 summary, all = every event
TILE = 60
RAMP = 8
LAMBDA = 0.5
SALT = 62101
P_MAXDIST, P_MINDIST, P_MAXC = 96, 2, 3
# paired comparisons (left, right) inside one direction; R - N0 Bi is the only primary one
PAIRS = (("R", "N0"), ("R_down", "N0"), ("R_up", "N0"), ("R_vit", "N0"), ("R_perm", "N0"),
         ("R", "R_vit"), ("R", "R_perm"))
TECH_OK = ("ok", "abstain_valid")           # anything else (invalid, no_http, timeout, other, missing) = technical failure
RISK_KEYS = ("events alerts TP FP FN covered exact repeated TP_minus_tp11 tp11 fp11 fn11 inside outside normal_points "
             "missed_all empty pure_normal pure_normal_alerted pure_normal_FP split_events long_split "
             "merged_alarms shared_events").split() + [f"{b}_{c}" for b in SUMBINS for c in ("N", "C", "E")]
TRANS_KEYS = [f"{b}_{k}" for b in SUMBINS for k in (
    "cov_both", "cov_new", "cov_lost", "cov_neither", "ex_both", "ex_new", "ex_lost", "ex_neither",
    "ex_lost_no_alarm", "ex_lost_peak_moved")]


# ----------------------------------------------------------------------------- utilities (copied)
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
    return Path(os.environ["VWORK"]).resolve()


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
    """UTF-8, header, full float precision, deterministic gzip (mtime 0)."""
    s = io.StringIO()
    df.to_csv(s, index=False, lineterminator="\n", float_format=None)
    raw = s.getvalue().encode()
    if str(path).endswith(".gz"):
        raw = gzip.compress(raw, mtime=0)
    atomic_write(path, raw)


def read_csv(path, **kw):
    return pd.read_csv(path, keep_default_na=False, low_memory=False, float_precision="round_trip",
                       dtype={"key": str, "alpha": str, "question_id": str, "qid": str}, **kw)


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
    if isinstance(x, float) and not np.isfinite(x):
        return None
    raise TypeError(type(x))


def clean(obj):
    """Replace non-finite floats by None recursively (json allow_nan=False)."""
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    return obj


def width_bin(w):
    check(w >= 1, "event width")
    return "one" if w == 1 else ("two60" if w <= 60 else "long")


def stage_dirs(stage):
    W = work()
    st = stage
    return dict(pred=W / "private" / "pred" / st, n0=W / "private" / "n0" / st, queue=W / "private" / "queue" / st,
                answers=W / "private" / "answers" / st, synth=W / "private" / "synth" / st,
                inp=W / "inputs" / "synth" / st, out=W / "private" / "eval" / st)


# ----------------------------------------------------------------------------- seal (adapted copy)
def seal_files(seal):
    """{relative path: sha256} from a SEAL.json (documented key names accepted)."""
    for k in ("files", "sha256", "file_sha256", "digests"):
        v = seal.get(k)
        if isinstance(v, dict) and v and all(isinstance(x, str) and len(x) == 64 for x in v.values()):
            return v
        if isinstance(v, list) and v and isinstance(v[0], dict):
            name = next(n for n in ("path", "file", "name") if n in v[0])
            return {r[name]: r["sha256"] for r in v}
    raise ValueError("SEAL.json has no per-file digest map")


PRIV_PREFIX = ("pred", "n0", "queue", "answers", "render", "diag")


def verify_seal(pred_dir, filename="SEAL.json"):
    """Verify every listed digest and that no unlisted prediction file exists under pred_dir (incl. far/).

    A sealed path whose first part is one of PRIV_PREFIX is relative to $VWORK/private; any other path is
    relative to the prediction directory. Returns (seal, {rel: path})."""
    pred_dir = Path(pred_dir)
    seal_path = pred_dir / filename
    check(seal_path.is_file(), f"no SEAL.json in {pred_dir.name}")
    seal = json.loads(seal_path.read_bytes())
    files = seal_files(seal)
    priv = pred_dir.parent.parent
    resolved = {}
    for rel, digest in files.items():
        check(not Path(rel).is_absolute() and ".." not in Path(rel).parts, f"bad sealed path {rel}")
        hit = (priv / rel) if Path(rel).parts[0] in PRIV_PREFIX else (pred_dir / rel)
        check(hit.resolve().is_relative_to(pred_dir.resolve()), "sealed file outside stage")
        check(hit.is_file(), f"sealed file missing: {rel}")
        check(sha_file(hit) == digest, f"sealed digest differs: {rel}")
        resolved[rel] = hit
    listed = {p.resolve() for p in resolved.values()}
    stray = [p for p in pred_dir.rglob("*") if p.is_file() and p.name != "SEAL.json"
             and p.suffix in (".npz", ".npy", ".csv", ".gz") and p.resolve() not in listed]
    check(not stray, f"unsealed prediction files: {[p.name for p in stray[:5]]}")
    return seal, resolved


def seal_ok(stage):
    p = stage_dirs(stage)
    rec = json.loads((p["out"] / "seal_check.json").read_bytes())
    check(rec["seal_sha256"] == sha_file(p["pred"] / "SEAL.json"), "seal changed since check")
    return rec


def answer_files(stage):
    p = stage_dirs(stage)
    return sorted(f for f in p["answers"].glob("*") if f.is_file() and f.suffix in (".jsonl", ".csv"))


def stage_tasks(stage, requested=None):
    if stage == "U":
        import veval_u
        rel = veval_u.released()
        tasks = tuple(t for t in ("P", "R") if rel[t])
        check(tasks, "no U task released")
    else:
        tasks = ("P", "R")
    if requested is not None:
        check(tuple(sorted(requested.split(","))) == tasks, "requested tasks differ from release")
    return tasks


def stage_methods(tasks):
    return METHODS if "R" in tasks else ("N0",)


def validate_seals(stage):
    p = stage_dirs(stage)
    tasks = stage_tasks(stage)
    methods = stage_methods(tasks) + (P_METHODS if "P" in tasks else ())
    seal, files = verify_seal(p["pred"])
    ns, nf_files = verify_seal(p["n0"])
    qs, qfiles = verify_seal(p["queue"], "QUEUE_SEAL.json")
    for obj in (ns, qs, seal):
        check(obj["stage"] == stage and obj["plan"] == "b88c0550", "wrong plan/stage")
    check(tuple(seal["tasks"]) == tuple(qs["tasks"]) == tasks and tuple(seal["methods"]) == methods,
          "sealed methods/tasks differ from release")
    check(seal["n0_seal_sha256"] == qs["n0_seal_sha256"] == sha_file(p["n0"] / "SEAL.json") and
          seal["queue_seal_sha256"] == sha_file(p["queue"] / "QUEUE_SEAL.json") and
          seal["answers_index_sha256"] == sha_file(p["answers"] / "answers_index.csv"), "broken seal chain")
    keys = t_keys(stage)
    check(len(keys) == len(set(keys)) == (350 if stage == "U" else 128 if stage == "dev" else 512), "stage roster")
    expected = {f"{k}.npz" for k in keys}
    check({f.name for f in nf_files.values() if f.suffix==".npz"} == expected, "N0 roster")
    if stage != "U":
        expected |= {"far/"+x for x in expected}
    else:
        check(ns["history"]["all_identical"] and "n0/U/n0_history.csv" in nf_files, "N0 history")
    expected |= {f"actions_{t}.csv" for t in tasks}
    if "R" in tasks:
        expected |= {"flips.csv", "veto.csv"}
    check(set(files) == expected, "prediction roster")
    want = {f"{t}.jsonl" for t in tasks} | {"pool.csv"}
    if "R" in tasks:
        want.add("R_far.jsonl")
    check(set(qfiles) == want, "queue roster")
    if stage != "U":
        for task,count in (("FR",72 if stage=="dev" else 256),("FP",44 if stage=="dev" else 128)):
            ids=(p["inp"]/f"keys_{task}.txt").read_text().split()
            check(len(ids)==len(set(ids))==count,"fixed roster")
    if stage == "U":
        idx = answers_index(stage)
        check(set(idx.task) <= set(tasks) and set(idx.variant) <= {"main"} and not queue_records(stage,"R_far"),
              "unreleased or diagnostic U requests")
    return seal, files


def _seal_cmd(stage):
    p = stage_dirs(stage)
    seal, files = validate_seals(stage)
    sealed_abs = {f.resolve() for f in files.values()}
    sealed_abs.update([p["answers"] / "answers_index.csv", p["queue"] / "QUEUE_SEAL.json"])
    sealed_abs.update(p["queue"] / f for f in json.loads((p["queue"] / "QUEUE_SEAL.json").read_bytes())["files"])
    side = {}
    for d in (p["answers"], p["queue"]):
        if d.is_dir():
            for f in sorted(d.rglob("*")):
                if f.is_file():
                    side[str(f.relative_to(work() / "private"))] = dict(sha256=sha_file(f),
                                                                     in_seal=f.resolve() in sealed_abs)
    rec = dict(stage=stage, utc=utc(), n_files=len(files), tasks=seal["tasks"], methods=seal["methods"],
               n0_verified=True, n0_seal_sha256=seal["n0_seal_sha256"], queue_seal_sha256=seal["queue_seal_sha256"], seal_sha256=sha_file(p["pred"] / "SEAL.json"),
               seal_utc=seal.get("utc") or seal.get("UTC"), counts=seal.get("counts"), side_files=side,
               side_not_sealed=sorted(k for k, v in side.items() if not v["in_seal"]))
    dest = p["out"] / "seal_check.json"
    if dest.exists():
        return side_unchanged(stage)
    dump_json(rec, dest)
    print("SEAL_OK", stage, len(files), "side_not_sealed", len(rec["side_not_sealed"]))
    return rec


def side_unchanged(stage):
    """Answers / queue files must still have the digests recorded by `seal` (checked before truth is read)."""
    rec = seal_ok(stage)
    validate_seals(stage)
    p=stage_dirs(stage)
    check({str(f.relative_to(work()/"private")) for d in (p["answers"],p["queue"]) for f in d.rglob("*") if f.is_file()}==set(rec["side_files"]),"side inventory changed")
    bad = [k for k, v in rec.get("side_files", {}).items()
           if not (work() / "private" / k).is_file() or sha_file(work() / "private" / k) != v["sha256"]]
    check(not bad, f"answers/queue changed since seal check: {bad[:5]}")
    return rec


# ----------------------------------------------------------------------------- predictions
def load_n0(path):
    """private/n0/<stage>/<key>.npz -> dict(a, T, H[d], thr[d,al], seg[d,al], peak[d,al])."""
    with np.load(path, allow_pickle=False) as z:
        a = np.asarray(z["a"])
        T = int(z["T"]) if "T" in z else len(a)
        out = dict(a=a, T=T, H={}, thr={}, seg={}, peak={})
        for d in DIRS:
            out["H"][d] = np.asarray(z[f"H__{d}"])
            for al in ALPHAS:
                out["thr"][d, al] = float(z[f"thr__{d}__{al}"])
                out["seg"][d, al] = np.asarray(z[f"seg__{d}__{al}"], dtype=np.int64).reshape(-1, 2)
                out["peak"][d, al] = np.asarray(z[f"peak__{d}__{al}"], dtype=np.int64).reshape(-1)
    check(a.dtype == np.float64 and a.shape == (T,) and np.isfinite(a).all(), f"n0 a {path}")
    return out


def _seg_ok(seg, pk, T):
    if not len(seg):
        return True
    return bool((seg[:, 0] >= 0).all() and (seg[:, 1] <= T).all() and (seg[:, 0] < seg[:, 1]).all()
                and (seg[1:, 0] > seg[:-1, 1]).all() and ((seg[:, 0] <= pk) & (pk < seg[:, 1])).all())


def load_pred(path, a, methods=METHODS, n0=None, replay=True):
    """One sealed prediction npz (FORMATS.md: H__<m>__<d>, thr/seg/peak__<m>__<d>__<al>) checked against the
    alarm rule with the original unsmoothed A `a`. Returns (pred, issues); pred[m] = dict(a, H, seg, peak, thr)."""
    issues, out = [], {}
    T = len(a)
    with np.load(path, allow_pickle=False) as z:
        names = set(z.files)
        extra = {k: np.asarray(z[k]) for k in names if k.startswith(("veto", "peaks__", "e__", "tiles_", "padd__", "reviewed", "perm_no_discrimination"))}
        check(int(z["T"]) == T and ("N0" not in methods or np.array_equal(a,z["a"])), "prediction A/T mismatch")
        check({k.split("__")[1] for k in names if k.startswith("H__")} == set(methods), "curve methods mismatch")
        for m in methods:
            rec = dict(a=a, H={}, seg={}, peak={}, thr={})
            for d in DIRS:
                H = np.asarray(z[f"H__{m}__{d}"])
                check(H.dtype == np.float64 and H.shape == (T,) and np.isfinite(H).all(), f"H {m} {d} {path}")
                rec["H"][d] = H
                if replay and m == "N0" and not np.array_equal(nf.smooth(a, d), H):
                    issues.append(f"H_replay {m} {d}")
                if replay and m == "N0" and n0 is not None and not np.array_equal(n0["H"][d], H):
                    issues.append(f"H_vs_n0 {d}")
                for al in ALPHAS:
                    thr = float(z[f"thr__{m}__{d}__{al}"])
                    seg = np.asarray(z[f"seg__{m}__{d}__{al}"], dtype=np.int64).reshape(-1, 2)
                    pk = np.asarray(z[f"peak__{m}__{d}__{al}"], dtype=np.int64).reshape(-1)
                    check(len(pk) == len(seg) and _seg_ok(seg, pk, T), f"segments/peaks {m} {d} {al} {path}")
                    if replay:
                        if thr != nf.q(H, float(al)):
                            issues.append(f"thr_replay {m} {d} {al}")
                        if [tuple(r) for r in seg.tolist()] != nf.runs(H > thr):
                            issues.append(f"seg_replay {m} {d} {al}")
                        if pk.tolist() != [int(s + np.argmax(a[s:e])) for s, e in seg.tolist()]:
                            issues.append(f"peak_replay {m} {d} {al}")
                        if m == "N0" and n0 is not None and not (
                                thr == n0["thr"][d, al] and np.array_equal(seg, n0["seg"][d, al])
                                and np.array_equal(pk, n0["peak"][d, al])):
                            issues.append(f"alarms_vs_n0 {d} {al}")
                    rec["seg"][d, al], rec["peak"][d, al], rec["thr"][d, al] = seg, pk, thr
            out[m] = rec
    return out, issues, extra


def count_pred_keys(pred):
    return (len(pred), sum(len(r["H"]) for r in pred.values()), sum(len(r["thr"]) for r in pred.values()))


def mask_from(seg, T):
    m = np.zeros(T, dtype=np.int64)
    for s, e in np.asarray(seg).reshape(-1, 2).tolist():
        m[s:e] = 1
    return m


def peaks_for(seg, loc):
    return np.array([int(s + np.argmax(loc[s:e])) for s, e in np.asarray(seg).reshape(-1, 2).tolist()],
                    dtype=np.int64)


# ----------------------------------------------------------------------------- R tile audit
def ramp():
    l = np.arange(TILE, dtype=np.float64)
    return np.minimum(1.0, np.minimum((l + 1) / RAMP, (TILE - l) / RAMP))


def tile_effects(Hm, H0, lam=LAMBDA):
    """Recover the per-tile evidence e_j from H_m - H_N0 and check RUN §2: changes only inside complete
    60-point tiles, H_m = H + lam*s*w*e with s = std(H_N0, ddof=0), everything else bit-identical.
    Returns (e: {j: +1/-1}, issues)."""
    T = len(H0)
    s = float(np.std(H0))
    diff = Hm - H0
    nz = np.flatnonzero(diff != 0)
    issues, e = [], {}
    if not len(nz):
        return e, issues
    if s == 0:
        issues.append("changed_with_zero_scale")
    w = ramp()
    for j in np.unique(nz // TILE).tolist():
        a, b = TILE * j, TILE * j + TILE
        if b > T:
            issues.append(f"partial_tile_changed {j}")
            continue
        dj = diff[a:b]
        sg = np.sign(dj[dj != 0])
        if not (len(sg) and (sg == sg[0]).all()):
            issues.append(f"mixed_sign_tile {j}")
            continue
        ej = int(sg[0])
        want = Hm[a:b] - (H0[a:b] + lam * s * w * ej)
        if not np.allclose(want, 0.0, rtol=0, atol=1e-12 * max(1.0, abs(s))):
            issues.append(f"ramp_mismatch {j}")
        e[j] = ej
    return e, issues


# ----------------------------------------------------------------------------- events (copied, pulses removed)
def truth_events(y):
    y = np.asarray(y)
    check(y.ndim == 1 and set(np.unique(y).tolist()) <= {0, 1}, "labels must be binary 1-D")
    return [(int(s), int(e)) for s, e in nf.runs(y.astype(np.int8))]


def measure(y, seg, peaks, truth=None):
    """Per-file counts and per-event flags for one alarm set. Author: one TP per intersecting (alarm, event)
    pair, FP = alarms touching no event, FN = events touched by no alarm. One-to-one: maximum matching.
    exact = some assigned peak lies inside the event (zero tolerance)."""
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
        lo = int(np.searchsorted(a1, s, side="right"))
        hi = int(np.searchsorted(a0, t, side="left"))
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
               repeated=tp - int(covered.sum()), TP_minus_tp11=tp-int(m11), tp11=int(m11), fp11=k - int(m11), fn11=n - int(m11),
               inside=inside, outside=outside, normal_points=int(T - int(y.sum())),
               missed_all=int(n > 0 and not covered.any()), empty=int(k == 0), pure_normal=int(n == 0),
               pure_normal_alerted=int(n == 0 and k > 0), pure_normal_FP=fp if n == 0 else 0,
               split_events=int((nalarm > 1).sum()), long_split=int(((nalarm > 1) & (width > 60)).sum()),
               merged_alarms=int((deg > 1).sum()), shared_events=int(shared.sum()))
    bins = np.array([width_bin(int(w)) for w in width], dtype=object) if n else np.array([], dtype=object)
    for b in SUMBINS:
        sel = (bins == b) if b in BINS else ((width <= 60) if b == "short" else np.ones(n, dtype=bool))
        row.update({f"{b}_N": int(sel.sum()), f"{b}_C": int(covered[sel].sum()), f"{b}_E": int(exact[sel].sum())})
    check(row["exact"] <= row["covered"] <= n and row["FN"] == n - row["covered"], "risk identities")
    ev = dict(width=width, bin=bins, covered=covered, exact=exact, n_alarms=nalarm, dist=dist, shared=shared,
              graph=graph, deg=deg)
    return row, ev


def transitions(ev, ref):
    """Per-event covered/exact transitions of ev against the reference (copied)."""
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
        check(summ[f"{b}_ex_new"] - summ[f"{b}_ex_lost"] == int(ev["exact"][sel].sum()) - int(ref["exact"][sel].sum()),
              "exact transition identity")
        check(summ[f"{b}_cov_new"] - summ[f"{b}_cov_lost"] == int(ev["covered"][sel].sum()) - int(ref["covered"][sel].sum()),
              "cover transition identity")
    return cov, ex, reason, summ


def mark_exact(truth, marks):
    """exact flag per event for an arbitrary set of marked points (P arms)."""
    marks = np.sort(np.asarray(marks, dtype=np.int64).reshape(-1))
    out = np.zeros(len(truth), dtype=bool)
    for j, (s, t) in enumerate(truth):
        i = int(np.searchsorted(marks, s, side="left"))
        out[j] = i < len(marks) and marks[i] < t
    return out


# ----------------------------------------------------------------------------- matched K (copied)
def k_keep(seg, H, K):
    seg = np.asarray(seg, dtype=np.int64).reshape(-1, 2)
    check(0 <= K <= len(seg), "K range")
    score = [float(np.max(H[s:e])) for s, e in seg.tolist()]
    order = sorted(range(len(seg)), key=lambda i: (-score[i], int(seg[i, 0])))
    return np.array(sorted(order[:K]), dtype=np.int64)


def k_selection(pred, methods=METHODS):
    out = {}
    for m in methods[1:]:
        for d in DIRS:
            sm, sr = pred[m]["seg"][d, "0.1"], pred["N0"]["seg"][d, "0.1"]
            K = min(len(sm), len(sr))
            out[f"{m}|{d}"] = dict(K=K, n_method=len(sm), n_ref=len(sr),
                                   keep_method=k_keep(sm, pred[m]["H"][d], K).tolist(),
                                   keep_ref=k_keep(sr, pred["N0"]["H"][d], K).tolist())
    return out


# ----------------------------------------------------------------------------- official metrics (copied)
def score_official(method, y, w, H, segs_by_alpha):
    """33 long-form rows from the isolated scorer copy (tsb_score_vlm)."""
    import tsb_score_vlm as tsb
    T = len(y)
    masks = {float(a): mask_from(segs_by_alpha[a], T) for a in ALPHAS}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rows = tsb.score_series(method, np.asarray(y, dtype=np.int64), int(w), H, masks)
    for r in rows:
        r["warnings"] = "|".join(sorted({w.category.__name__ for w in caught}))
        r["alpha"] = "" if r["alpha"] is None else {float(a): a for a in ALPHAS}[r["alpha"]]
        r["n_predicted"] = int(masks[float(r["alpha"])].sum()) if r["alpha"] else ""
    check(len(rows) == 33, "33 official rows")
    return rows


# ----------------------------------------------------------------------------- P candidates and ceilings
def local_maxima(a, s, e):
    """Local maxima of A inside [s, e): plateaus keep the earliest point, neighbours outside the segment = -inf."""
    x = a[s:e]
    out, i, n = [], 0, len(x)
    while i < n:
        j = i
        while j + 1 < n and x[j + 1] == x[i]:
            j += 1
        left = x[i - 1] if i > 0 else -np.inf
        right = x[j + 1] if j + 1 < n else -np.inf
        if left < x[i] and right < x[i]:
            out.append(s + i)
        i = j + 1
    return out


def p_candidates(a, s, e, p):
    """RUN §4.1: local maxima other than p, |t-p| <= 96, greedy by height desc / time asc with distance >= 2 from p
    and from already chosen points, at most three (distance filter applied before the greedy pass)."""
    loc = [t for t in local_maxima(a, s, e) if t != p and abs(t - p) <= P_MAXDIST]
    loc.sort(key=lambda t: (-a[t], t))
    chosen = []
    for t in loc:
        if abs(t - p) >= P_MINDIST and all(abs(t - c) >= P_MINDIST for c in chosen):
            chosen.append(t)
        if len(chosen) == P_MAXC:
            break
    return sorted(chosen)


def max_matching(edges, n_left):
    """Maximum bipartite matching (Kuhn). edges[i] = list of right nodes for left node i."""
    match_r = {}

    def aug(i, seen):
        for r in edges[i]:
            if r in seen:
                continue
            seen.add(r)
            if r not in match_r or aug(match_r[r], seen):
                match_r[r] = i
                return True
        return False
    return sum(1 for i in range(n_left) if aug(i, set()))


def p_ceilings(truth, seg, anchors, cands, sent, sel):
    """RUN §4.3 for the events selected by boolean `sel` (one bin, or all short events jointly).
    Events already exact by an anchor are excluded; each segment adds at most one, each event counts once.
    any_position: all N0 Bi 0.1 segments, edge if the segment intersects the event; all_candidates: segments with
    a candidate inside the event; after_budget: sent segments only. Value = original hits + maximum matching."""
    orig = mark_exact(truth, anchors)
    rest = [j for j in range(len(truth)) if sel[j] and not orig[j]]
    res = dict(original=int((orig & sel).sum()))
    for name in ("any_position", "all_candidates", "after_budget"):
        edges = []
        for i, (s, e) in enumerate(np.asarray(seg).reshape(-1, 2).tolist()):
            row = []
            for j in rest:
                es, ee = truth[j]
                if name == "any_position":
                    ok = es < e and s < ee
                else:
                    ok = (name == "all_candidates" or sent[i]) and any(es <= c < ee for c in cands[i])
                if ok:
                    row.append(j)
            edges.append(row)
        res[name] = res["original"] + max_matching(edges, len(edges))
    return res


# ----------------------------------------------------------------------------- answers / queue adapters
def read_jsonl(path):
    out = []
    if Path(path).is_file():
        for line in Path(path).read_text().splitlines():
            if line.strip():
                out.append(json.loads(line))
    return out


def _first(rec, *names, default=None):
    for n in names:
        if n in rec and rec[n] not in (None, ""):
            return rec[n]
    return default


def answers_index(stage):
    """answers_index.csv (FORMATS.md, agent VM): one primary row per (question_id, variant) with status and the
    parsed object (column `parsed` as JSON, or columns b1/b2/extra/choice/recovery). Returns a DataFrame with
    question_id, variant, status, b1, b2, extra, choice, recovery, chosen_pos."""
    p = stage_dirs(stage)["answers"] / "answers_index.csv"
    if not p.is_file():
        return None
    t = read_csv(p)
    for c in ("question_id", "variant", "status"):
        check(c in t, f"answers_index column {c}")
    fields = ("b1", "b2", "extra", "choice", "recovery")
    if "parsed" in t:
        objs = [json.loads(x) if x not in ("", "null", None) else {} for x in t["parsed"]]
        for f in fields:
            if f not in t:
                t[f] = [o.get(f, "") if isinstance(o, dict) else "" for o in objs]
    if "add_t" in t and "chosen_pos" not in t:
        t["chosen_pos"] = t["add_t"]
    for f in fields + ("chosen_pos",):
        if f not in t:
            t[f] = ""
    check(not t.duplicated(["question_id", "variant"]).any(), "answers_index duplicate (question_id, variant)")
    return t


def e_from(b1, b2, extra):
    if (b1, b2, extra) == ("match", "match", "no"):
        return -1
    if (b1, b2, extra) == ("mismatch", "mismatch", "yes"):
        return 1
    return 0


def answer_class(row, task):
    """(technical_failure, abstain, e or add). R: abstain = valid with e = 0. P: abstain = choice unsure."""
    st = row["status"] if row is not None else "missing"
    if st not in TECH_OK:
        return dict(status=st, tech_fail=1, abstain=0, e=0, add=0, choice="", recovery="")
    if task == "R":
        e = e_from(row["b1"], row["b2"], row["extra"])
        incons = int((row["b1"], row["b2"]) in (("match", "match"), ("mismatch", "mismatch")) and e == 0 and
                     row["extra"] != "unsure")
        return dict(status=st, tech_fail=0, abstain=int(e == 0), e=e, inconsistent=incons,
                    b1=row["b1"], b2=row["b2"], extra=row["extra"])
    ch, rc = row["choice"], row["recovery"]
    add = int(ch not in ("none", "unsure", "") and rc == "yes")
    return dict(status=st, tech_fail=0, abstain=int(ch == "unsure" or rc == "unsure"), add=add, choice=ch, recovery=rc,
                chosen_pos=row.get("chosen_pos", ""))


def id_map_sha(key, alarm_id, positions):
    """PROMPTS §2 P ID rule: sort SHA256("id|key|alarm_id|t|62101") ascending -> b1, b2, b3."""
    order = sorted(positions, key=lambda t: (hashlib.sha256(f"id|{key}|{alarm_id}|{int(t)}|{SALT}".encode()).hexdigest(), t))
    return {f"b{i + 1}": int(t) for i, t in enumerate(order)}


# ----------------------------------------------------------------------------- technical failures (no truth)
def queue_records(stage, task):
    return read_jsonl(stage_dirs(stage)["queue"] / f"{task}.jsonl")


SMOKE_CAP = 32       # protocol smoke_and_pollution_cap_per_task_dev


def fixed_kinds(stage):
    """{qid: kind} from answers_FR.csv / answers_FP.csv (main / pollution / normal_peak / all_wrong / missing_edge).
    Private generator file: read only after the prediction seal has been verified (`seal`)."""
    p = stage_dirs(stage)
    out = {}
    for task, f in (("R", "answers_FR.csv"), ("P", "answers_FP.csv")):
        if (p["synth"] / f).is_file():
            t = read_csv(p["synth"] / f)
            out.update({q: (task, k) for q, k in zip(t["qid"], t["kind"])})
            ids=(p["inp"]/f"keys_F{task}.txt").read_text().split()
            n=16 if stage=="dev" else 64
            check(sorted(ids)==sorted(t.qid) and int((t.kind=="main").sum())==n*(4 if task=="R" else 2),"fixed kind roster")
    return out


def tech_table(stage, kinds=None):
    """Per task and denominator: questions needing a main call, technical failures (after the single allowed retry),
    valid abstentions, rate (limit 2%). Denominators: `fixed` = main fixed questions (kind == main), `full_sequence`
    = queue questions; dev controls (`fixed_control`, pollution / P extra controls) and smoke calls are listed
    separately and counted against the dev smoke+pollution cap of 32 per task (`smoke_pollution_budget`)."""
    p = stage_dirs(stage)
    idx = answers_index(stage)
    look = {} if idx is None else {(r["question_id"], r["variant"]): r for r in idx.to_dict("records")}
    rows, groups = [], []
    if stage != "U":
        kinds = fixed_kinds(stage) if kinds is None else kinds
        for task, kind in (("R", "FR"), ("P", "FP")):
            f = p["inp"] / f"keys_{kind}.txt"
            if f.is_file():
                qs = f.read_text().split()
                check(all(q in kinds for q in qs), f"{kind} keys without a kind in answers_{kind}.csv")
                groups.append((task, "fixed", [q for q in qs if kinds[q][1] == "main"]))
                groups.append((task, "fixed_control", [q for q in qs if kinds[q][1] != "main"]))
    for task in ("R", "P"):
        if (p["queue"] / f"{task}.jsonl").is_file():
            q = queue_records(stage, task)
            groups.append((task, "full_sequence", [r["question_id"] for r in q]))
    if stage!="U":
        groups.append(("R","far",[r["question_id"] for r in queue_records(stage,"R_far")]))
    for task, den, qids in groups:
        check(len(qids)==len(set(qids)),"duplicate question")
        cls = [answer_class(look.get((q, "far" if den=="far" else "main")), task) for q in qids]
        if den=="full_sequence":
            actions=read_csv(p["pred"]/f"actions_{task}.csv")
            check(sorted(actions.question_id)==sorted(qids),"actions vs queue")
            invalid=set(actions.loc[actions.status=="invalid_schema","question_id"])
            for q,c in zip(qids,cls):
                if q in invalid: c.update(tech_fail=1,status="invalid_schema")
        n = len(qids)
        tf = sum(c["tech_fail"] for c in cls)
        ab = sum(c["status"] == "abstain_valid" for c in cls)
        st = pd.Series([c["status"] for c in cls]).value_counts().to_dict() if n else {}
        gate = den in ("fixed", "full_sequence")
        rows.append(dict(stage=stage, task=task, denominator=den, n_main=n, tech_fail=tf, abstain_valid=ab,
                         answered=n - tf, rate=(tf / n) if n else np.nan, limit=0.02 if gate else "",
                         ok=bool(n > 0 and tf / n <= 0.02) if gate else "",
                         status_counts=json.dumps(st, sort_keys=True), answers_present=int(idx is not None)))
    if stage == "dev" and idx is not None:
        for task in ("R", "P"):
            ctrl = next((len(q) for t, d, q in groups if t == task and d == "fixed_control"), 0)
            smoke = int(((idx["variant"] == "smoke") & idx["task"].isin([task,"smoke"+task])).sum())
            rows.append(dict(stage=stage, task=task, denominator="smoke_pollution_budget", n_main=ctrl + smoke,
                             tech_fail=0, abstain_valid=0, answered=0, rate=np.nan, limit=SMOKE_CAP,
                             ok=bool(ctrl + smoke <= SMOKE_CAP),
                             status_counts=json.dumps(dict(controls=ctrl, smoke=smoke)), answers_present=1))
    return pd.DataFrame(rows)


def _tech_cmd(stage):
    side_unchanged(stage)
    if stage!="U":
        note=stage_dirs(stage)["out"]/"truth_opened.json"
        if not note.exists(): dump_json(dict(utc=utc(),step="tech"),note)
    t = tech_table(stage)
    write_csv(t, stage_dirs(stage)["out"] / "tech.csv")
    print("TECH", stage, t[["task", "denominator", "n_main", "tech_fail", "rate"]].to_dict("records"))


# ----------------------------------------------------------------------------- fixed questions (SYNTH §2)
JIA = {"甲", "jia", "A", "a", "with_pulse", "pulse"}


def _norm_version(v):
    return "甲" if str(v) in JIA else "乙"


def fixed_r(stage, ans, truth):
    """R pairs. One row per question, one row per pair: d = e(should be anomalous) - e(should reproduce).
    Expected anomalous version: has_peak -> 乙 (backgrounds without the pulse), no peak -> 甲. Failures count as e=0."""
    look = {r["question_id"]: r for r in ans[ans["variant"] == "main"].to_dict("records")} if ans is not None else {}
    q = truth.copy()
    given = q["expected_anomalous"].astype(str) if "expected_anomalous" in q else None
    q["version_n"] = q["version"]
    q["has_peak"] = q["has_peak"].astype(int)
    q["expected_anomalous"] = np.where(q["has_peak"] == 1, q["version_n"] == "乙", q["version_n"] == "甲").astype(int)
    role = q[next((c for c in ("kind", "role", "control") if c in q), "version")].astype(str)
    q["pollution"] = role.str.contains("pollut").astype(int)
    if given is not None:
        m = q["pollution"] == 0
        check((given[m].astype(int).to_numpy() == q.loc[m, "expected_anomalous"].to_numpy()).all(),
              "answers_FR expected_anomalous disagrees with the SYNTH §2 rule")
    qrows = []
    for r in q.to_dict("records"):
        c = answer_class(look.get(r["qid"]), "R")
        qrows.append(dict(stage=stage, qid=r["qid"], family=r["family"], base=r["base"], has_peak=r["has_peak"],
                          kind=r["kind"], pair_id=r["pair_id"], version=r["version_n"], expected_anomalous="" if r["pollution"] else r["expected_anomalous"], pollution=r["pollution"],
                          **{k: c.get(k, "") for k in ("status", "tech_fail", "abstain", "e", "inconsistent",
                                                      "b1", "b2", "extra")}))
    Q = pd.DataFrame(qrows)
    main = Q[Q["pollution"] == 0]
    pid = "pair_id" if "pair_id" in q else None
    prow = []
    grp = main.groupby(pid)
    for _, g in grp:
        check(len(g) == 2 and set(g["expected_anomalous"]) == {0, 1}, "R pair must hold one anomalous + one reproduce")
        an = g[g["expected_anomalous"] == 1].iloc[0]
        rp = g[g["expected_anomalous"] == 0].iloc[0]
        with np.load(stage_dirs(stage)["inp"] / "FR" / (an["qid"]+".npz")) as za, np.load(
                stage_dirs(stage)["inp"] / "FR" / (rp["qid"]+".npz")) as zr:
            check(array_sha(za["q"]) == array_sha(zr["q"]), "fixed R query changed")
        d = int(an["e"]) - int(rp["e"])
        prow.append(dict(stage=stage, family=an["family"], base=an["base"], unit=f"{an['family']}:{an['base']}",
                         direction="extra" if int(an["has_peak"]) == 1 else "missing",
                         q_equal=1, qid_anomalous=an["qid"], qid_reproduce=rp["qid"], e_anomalous=int(an["e"]),
                         e_reproduce=int(rp["e"]), d=d, score=1.0 if d > 0 else (0.5 if d == 0 else 0.0),
                         positive=int(d > 0), tie=int(d == 0), negative=int(d < 0),
                         both_correct=int(an["e"] == 1 and rp["e"] == -1),
                         both_definite=int(an["e"] != 0 and rp["e"] != 0),
                         abstain_any=int(an["abstain"] == 1 or rp["abstain"] == 1),
                         fail_any=int(an["tech_fail"] == 1 or rp["tech_fail"] == 1)))
    pol = Q[Q["pollution"] == 1]
    return Q, pd.DataFrame(prow), pol


def _pos(v):
    v = str(v).strip()
    return int(float(v)) if v not in ("", "nan", "none", "None") else None


def fixed_p(stage, ans, truth):
    """P questions (answers_FP.csv, agent VG). Main pairs: the recovery version should add the second peak with
    recovery=yes; the persistent version should answer choice=none with recovery=no. Controls (dev only:
    normal_peak, all_wrong, missing_edge) are reported per question. The added coordinate is VM's add_t (the
    question's recorded id_map); the SHA rule with key = question id, alarm_id = 0 is the fallback."""
    look = {r["question_id"]: r for r in ans[ans["variant"] == "main"].to_dict("records")} if ans is not None else {}
    inp = stage_dirs(stage)["inp"] / "FP"
    qrows = []
    for r in truth.to_dict("records"):
        c = answer_class(look.get(r["qid"]), "P")
        pos = None
        if c["add"]:
            pos = _pos(c.get("chosen_pos", ""))
            if look[r["qid"]].get("id_map"):
                with np.load(inp / f"{r['qid']}.npz",allow_pickle=False) as z:
                    ids=id_map_sha(r["qid"],0,z["cands"].tolist())
                check(json.loads(look[r["qid"]]["id_map"])==ids and ids[c["choice"]]==pos,"fixed P ID lookup mismatch")
            if pos is None:
                with np.load(inp / f"{r['qid']}.npz", allow_pickle=False) as z:
                    pos = id_map_sha(r["qid"], 0, z["cands"].tolist()).get(c["choice"])
        corr = _pos(r["correct_pos"])
        exp_none = str(r["expected_choice_pos"]).strip() in ("none", "")
        version = str(r["version"])
        cat = ("failure" if c["tech_fail"] else "abstain" if c["abstain"] else
               "keep" if not c["add"] else
               "extra_in_persistent" if version == "persistent" and pos == corr else
               "correct_add" if (not exp_none and corr is not None and pos == corr) else
               "wrong_position" if version == "persistent" else
               "wrong_position" if not exp_none else "extra_add")
        qrows.append(dict(stage=stage, qid=r["qid"], kind=r["kind"], family=r["family"], base=r["base"],
                          unit=f"{r['family']}:{r['base']}", pair_id=r["pair_id"], gap=int(r["gap"]), version=version,
                          expected_choice="none" if exp_none else "candidate", expected_recovery=r["expected_recovery"],
                          status=c["status"], tech_fail=c["tech_fail"], abstain=c["abstain"], choice=c["choice"],
                          recovery=c["recovery"], add=c["add"], category=cat,
                          explicit_none_no=int(c["choice"] == "none" and c["recovery"] == "no"),
                          correct=int(cat == "correct_add" if not exp_none else
                                      (c["choice"] == "none" and c["recovery"] == "no"))))
    Q = pd.DataFrame(qrows)
    main = Q[Q["kind"] == "main"]
    prow = []
    for _, g in main.groupby("pair_id"):
        check(len(g) == 2 and set(g["version"]) == {"recovery", "persistent"}, "P pair = recovery + persistent")
        rv = g[g["version"] == "recovery"].iloc[0]
        pv = g[g["version"] == "persistent"].iloc[0]
        prow.append(dict(stage=stage, family=rv["family"], base=rv["base"], unit=rv["unit"], gap=int(rv["gap"]),
                         qid_recovery=rv["qid"], qid_persistent=pv["qid"], recovery_category=rv["category"],
                         persistent_category=pv["category"], recovery_correct_add=int(rv["category"] == "correct_add"),
                         persistent_wrong_add=int(pv["add"] == 1),
                         pair_success=int(rv["category"] == "correct_add" and pv["explicit_none_no"] == 1)))
    return Q, pd.DataFrame(prow)


def _fixed_cmd(stage):
    p = stage_dirs(stage)
    side_unchanged(stage)
    ans = answers_index(stage)
    check(ans is not None, "answers_index.csv missing")
    note=p["out"]/"truth_opened.json"
    if not note.exists(): dump_json(dict(utc=utc(),step="fixed"),note)
    first=json.loads(note.read_bytes())["utc"]
    fixed_kinds(stage)
    out = {}
    fr = p["synth"] / "answers_FR.csv"
    if fr.is_file():
        Q, P, pol = fixed_r(stage, ans, read_csv(fr))
        write_csv(Q, p["out"] / "fixed_R_questions.csv")
        write_csv(P, p["out"] / "fixed_R_pairs.csv")
        out["R"] = dict(questions=len(Q), pairs=len(P), pollution=len(pol),
                        false_strong_veto=int((pol["e"] == -1).sum()) if len(pol) else None)
    fp = p["synth"] / "answers_FP.csv"
    if fp.is_file():
        Q, P = fixed_p(stage, ans, read_csv(fp))
        write_csv(Q, p["out"] / "fixed_P_questions.csv")
        write_csv(P, p["out"] / "fixed_P_pairs.csv")
        out["P"] = dict(questions=len(Q), pairs=len(P), pair_success=int(P["pair_success"].sum()) if len(P) else 0)
    dump_json(dict(stage=stage, first_truth_read_utc=first, done_utc=utc(), **out), p["out"] / "fixed_done.json")
    print("FIXED", stage, out)


# ----------------------------------------------------------------------------- per-series evaluation
def p_marks_info(pred_extra, a, seg, anchors, queue_p, key):
    """P inputs for one series (no truth): candidates per N0 Bi 0.1 segment (queue when present, else RUN §4.1
    recomputed), sent flags, marks of every P arm. Returns (info, issues)."""
    issues = []
    cands, sent, qmap = [], [], {}
    for r in queue_p:
        aid = int(_first(r, "alarm_id", "alarm"))
        qmap[aid] = r
    for i, (s, e) in enumerate(seg.tolist()):
        mine = p_candidates(a, s, e, int(anchors[i]))
        r = qmap.get(i)
        if r is not None:
            qc = sorted(int(t) for t in _first(r, "candidates", "cands", default=[]))
            if qc != mine:
                issues.append(f"P_candidates_differ alarm {i}")
            mine = qc
            qs = _first(r, "segment", "seg")
            if qs is not None and [int(qs[0]), int(qs[1])] != [s, e]:
                issues.append(f"P_segment_differs alarm {i}")
            qa = _first(r, "anchor", "p")
            if qa is not None and int(qa) != int(anchors[i]):
                issues.append(f"P_anchor_differs alarm {i}")
        cands.append(mine)
        sent.append(r is not None)
    marks = {}
    for m in P_METHODS:
        k = f"peaks__{m}"
        if k in pred_extra:
            mk = np.sort(np.asarray(pred_extra[k], dtype=np.int64).reshape(-1))
            marks[m] = mk
            if not set(anchors.tolist()) <= set(mk.tolist()):
                issues.append(f"{m}_anchor_missing")
            per = []
            for i, (s, e) in enumerate(seg.tolist()):
                inside = mk[(mk >= s) & (mk < e)]
                extra = [t for t in inside.tolist() if t != anchors[i]]
                per.append(len(extra))
                if len(extra) > 1:
                    issues.append(f"{m}_more_than_one_addition alarm {i}")
                if extra and extra[0] not in cands[i]:
                    issues.append(f"{m}_addition_not_a_candidate alarm {i}")
            outside = len(mk) - sum(int(((mk >= s) & (mk < e)).sum()) for s, e in seg.tolist())
            if outside:
                issues.append(f"{m}_marks_outside_segments")
            marks[m + "__per_segment"] = per
    if "P" in marks and "P_same" in marks and marks["P__per_segment"] != marks["P_same__per_segment"]:
        issues.append("P_same_per_segment_count_differs")
    if "P" in marks and "P_count" in marks and sum(marks["P__per_segment"]) != sum(marks["P_count__per_segment"]):
        issues.append("P_count_total_differs")
    budget=sorted([i for i,c in enumerate(cands) if c],key=lambda i:(sha_bytes(f"P|{key}|{i}|{SALT}".encode()),i))[:4]
    if sorted(budget)!=sorted(qmap) or len(queue_p)!=len(qmap): issues.append("P_queue_budget")
    best={i:min(cands[i], key=lambda t:(-a[t],t)) for i in budget}
    added=np.flatnonzero(pred_extra["padd__P"]>=0).tolist()
    controls={"P_all":budget,"P_same":added,"P_count":sorted(budget,key=lambda i:(-a[best[i]],i))[:len(added)]}
    for m in P_METHODS:
        v=pred_extra["padd__"+m]
        if m in controls and v.tolist()!=[best.get(i,-1) if i in controls[m] else -1 for i in range(len(seg))]:
            issues.append(m+" control differs")
        if sorted(anchors.tolist()+v[v>=0].tolist())!=marks[m].tolist() or not set(np.flatnonzero(v>=0))<=set(budget):
            issues.append(m+" marks/budget differ")
    return dict(cands=cands, sent=sent, marks=marks), issues


def series_eval(key, y, pred, ksel, extra, pinfo=None, vinfo=None, changes=None, methods=METHODS):
    """Per-file rows: risk, events, matched K, rank effects, veto, peaks (P), ceiling (P), layer (T4/T5)."""
    truth = truth_events(y)
    T = len(y)
    risk, events, mk, rk, veto, peaks, ceil, layer = [], [], [], [], [], [], [], []
    evs = {}
    for m in methods:
        for d in DIRS:
            for al in ALPHAS:
                row, ev = measure(y, pred[m]["seg"][d, al], pred[m]["peak"][d, al], truth)
                evs[m, d, al] = ev
                risk.append(dict(key=key, **extra, method=m, direction=d, alpha=al, **row))
    tiles = {}
    for m in methods[1:]:
        for d in DIRS:
            tiles[m, d] = tile_effects(pred[m]["H"][d], pred["N0"]["H"][d])[0]
    for r in risk:
        ev, ref = evs[r["method"], r["direction"], r["alpha"]], evs["N0", r["direction"], r["alpha"]]
        cov, ex, reason, summ = transitions(ev, ref)
        r.update(summ)
        up = tiles.get((r["method"], r["direction"]), {})
        for j in range(len(ev["width"])):
            es, ee = truth[j]
            hit_up = int(any(e_ > 0 and TILE * t < ee and es < TILE * t + TILE for t, e_ in up.items()))
            hit_dn = int(any(e_ < 0 and TILE * t < ee and es < TILE * t + TILE for t, e_ in up.items()))
            events.append(dict(key=key, **extra, event_id=j, method=r["method"], direction=r["direction"],
                               alpha=r["alpha"], width=int(ev["width"][j]), width_bin=ev["bin"][j],
                               covered=int(ev["covered"][j]), exact=int(ev["exact"][j]),
                               n_alarms=int(ev["n_alarms"][j]), shared=int(ev["shared"][j]),
                               peak_distance=int(ev["dist"][j]) if ev["dist"][j] >= 0 else "",
                               ref_covered=int(ref["covered"][j]), ref_exact=int(ref["exact"][j]),
                               cover_transition=cov[j], exact_transition=ex[j], lost_reason=reason[j],
                               up_tile_intersects=hit_up, down_tile_intersects=hit_dn))
    base_events=[r for r in events if r["method"]=="N0" and r["direction"]=="Bi" and r["alpha"]=="0.1"]
    # matched K
    for m in methods[1:]:
        for d in DIRS:
            sel = ksel[f"{m}|{d}"]
            K = sel["K"]
            check(sel["n_method"] == len(pred[m]["seg"][d, "0.1"]) and sel["n_ref"] == len(pred["N0"]["seg"][d, "0.1"]),
                  "ksel counts")
            for side, src, keep in (("method", m, sel["keep_method"]), ("ref", "N0", sel["keep_ref"])):
                seg = pred[src]["seg"][d, "0.1"]
                keep = np.asarray(keep, dtype=np.int64)
                row, _ = measure(y, seg[keep] if len(keep) else seg[:0],
                                 pred[src]["peak"][d, "0.1"][keep] if len(keep) else np.zeros(0, np.int64), truth)
                mk.append(dict(key=key, **extra, method=m, ref_method="N0", direction=d, alpha="0.1", side=side,
                               scored=src, n_orig=len(seg), K=K, dropped=len(seg) - K, K_zero=int(K == 0),
                               asym_orig=sel["n_method"] - sel["n_ref"], **row))
    # rank effects: tiles, threshold drift, mask flips inside / outside changed tiles, old-q replay
    for m in methods[1:]:
        for d in DIRS:
            e = tiles[m, d]
            inside = np.zeros(T, dtype=bool)
            for j in e:
                inside[TILE * j: TILE * j + TILE] = True
            queued=np.zeros(T,bool)
            for j in pred["N0"]["tiles_sendable"]: queued[TILE*j:TILE*(j+1)]=True
            alarm0=mask_from(pred["N0"]["seg"][d,"0.1"],T).astype(bool)
            for al in ALPHAS:
                m_new = mask_from(pred[m]["seg"][d, al], T).astype(bool)
                m_old = mask_from(pred["N0"]["seg"][d, al], T).astype(bool)
                q0 = pred["N0"]["thr"][d, al]
                oldq = [tuple(x) for x in nf.runs(pred[m]["H"][d] > q0)]
                oseg = np.array(oldq, dtype=np.int64).reshape(-1, 2)
                oq=mask_from(oseg,T).astype(bool)
                orow, oev = measure(y, oseg, peaks_for(oseg, pred[m]["a"]), truth)
                ev, ref = evs[m, d, al], evs["N0", d, al]
                newcov = ev["covered"] & ~ref["covered"]
                ups = [j for j, v in e.items() if v > 0]
                direct = [any(TILE * t < truth[i][1] and truth[i][0] < TILE * t + TILE for t in ups)
                          for i in np.flatnonzero(newcov)]
                rk.append(dict(key=key, **extra, method=m, direction=d, alpha=al, tiles_up=sum(v > 0 for v in e.values()),
                               tiles_down=sum(v < 0 for v in e.values()), points_in_changed_tiles=int(inside.sum()),
                               thr_new=pred[m]["thr"][d, al], thr_N0=q0, thr_drift=pred[m]["thr"][d, al] - q0,
                               flips_on_inside=int((m_new & ~m_old & inside).sum()),
                               flips_off_inside=int((~m_new & m_old & inside).sum()),
                               flips_on_outside=int((m_new & ~m_old & ~inside).sum()),
                               flips_off_outside=int((~m_new & m_old & ~inside).sum()),
                               flips_on_unqueued=int((m_new & ~m_old & ~queued).sum()),
                               flips_off_unqueued=int((~m_new & m_old & ~queued).sum()),
                               queued_points=int(queued.sum()),queued_in_N0_01=int((queued & alarm0).sum()),
                               queued_fraction_in_N0_01=float(alarm0[queued].mean()) if queued.any() else "",
                               oldq_on_in=int((oq & ~m_old & inside).sum()), oldq_off_in=int((~oq & m_old & inside).sum()),
                               oldq_on_out=int((oq & ~m_old & ~inside).sum()), oldq_off_out=int((~oq & m_old & ~inside).sum()),
                               alerts_new=len(pred[m]["seg"][d, al]), alerts_N0=len(pred["N0"]["seg"][d, al]),
                               oldq_alerts=orow["alerts"], oldq_FP=orow["FP"], oldq_FN=orow["FN"],
                               oldq_outside=orow["outside"], oldq_short_E=orow["short_E"],
                               new_covered_events=int(newcov.sum()), new_covered_up_tile_direct=int(sum(direct)),
                               new_covered_no_up_tile=int(len(direct) - sum(direct))))
    # V veto on N0 Bi 0.1
    if vinfo is not None:
        seg0, pk0 = pred["N0"]["seg"]["Bi", "0.1"], pred["N0"]["peak"]["Bi", "0.1"]
        base_row, base_ev = measure(y, seg0, pk0, truth)
        for name in V_SETS:
            dele = np.asarray(vinfo.get(name, []), dtype=np.int64).reshape(-1)
            keep = np.setdiff1d(np.arange(len(seg0)), dele)
            row, ev = measure(y, seg0[keep], pk0[keep], truth)
            true_del = int(sum(1 for i in dele.tolist() if base_ev["deg"][i] > 0))
            lost_cov = base_ev["covered"] & ~ev["covered"]
            lost_ex = base_ev["exact"] & ~ev["exact"]
            for j,r in enumerate(base_events):
                r["V_"+name+"_last_cover_lost"]=int(lost_cov[j])
                r["V_"+name+"_exact_lost"]=int(lost_ex[j])
            veto.append(dict(key=key, **extra, set=name, deleted=len(dele), deleted_FP=len(dele) - true_del,
                             TP=row["TP"], tp11=row["tp11"], alerts=row["alerts"],inside=row["inside"],
                             normal_points=row["normal_points"],covered=row["covered"],exact=row["exact"],
                             author_F1=nf.f1(row["TP"],row["FP"],row["FN"]),
                             match_F1=nf.f1(row["tp11"],row["fp11"],row["fn11"]),
                             deleted_true=true_del, FP=row["FP"], FP_N0=base_row["FP"], outside=row["outside"],
                             outside_N0=base_row["outside"], FN=row["FN"], FN_N0=base_row["FN"],
                             lost_last_cover=int(lost_cov.sum()), lost_exact=int(lost_ex.sum()),
                             **{f"{b}_lost_cover": int(lost_cov[base_ev["bin"] == b].sum()) for b in BINS},
                             **{f"{b}_lost_exact": int(lost_ex[base_ev["bin"] == b].sum()) for b in BINS}))
    # P marks, ceilings, layer losses
    if pinfo is not None and pinfo["marks"]:
        seg0, anchors = pred["N0"]["seg"]["Bi", "0.1"], pred["N0"]["peak"]["Bi", "0.1"]
        cov0 = measure(y, seg0, anchors, truth)[1]["covered"]
        width = np.array([t - s for s, t in truth], dtype=np.int64)
        bins = np.array([width_bin(int(w)) for w in width], dtype=object)
        ex0 = mark_exact(truth, anchors)
        for m in ("N0",) + P_METHODS:
            if m != "N0" and m not in pinfo["marks"]:
                continue
            mk_ = anchors if m == "N0" else pinfo["marks"][m]
            added = np.setdiff1d(mk_, anchors)
            exm = mark_exact(truth, mk_)
            in_event = np.zeros(len(added), dtype=int)
            hits = [None] * len(added)
            for i_, t in enumerate(added.tolist()):
                for j, (s, e) in enumerate(truth):
                    if s <= t < e:
                        in_event[i_], hits[i_] = 1, j
                        break
            new_ev, dup = set(), 0
            classes=[]
            for h in hits:
                classes.append("wasted" if h is None else "anchor_hit" if ex0[h] else "repeat_add" if h in new_ev else "new_event")
                if h is None:
                    continue
                if ex0[h] or h in new_ev:
                    dup += 1
                else:
                    new_ev.add(h)
            row = dict(key=key, **extra, method=m, anchors=len(anchors), marks=len(mk_), added=len(added),
                       added_in_event=int(in_event.sum()), wasted=int(len(added) - in_event.sum()), duplicate=dup,
                       anchor_hit=classes.count("anchor_hit"), repeat_add=classes.count("repeat_add"),
                       addition_classes="|".join(classes),
                       new_per_100=100*len(new_ev)/len(added) if len(added) else "",
                       new_distinct_events=len(new_ev),
                       new_distinct_short=int(sum(1 for h in new_ev if width[h] <= 60)),
                       anchor_exact_lost=int((ex0 & ~exm).sum()))
            for b in SUMBINS:
                sel = (bins == b) if b in BINS else ((width <= 60) if b == "short" else np.ones(len(truth), bool))
                row[f"{b}_N"] = int(sel.sum())
                row[f"{b}_E"] = int(exm[sel].sum())
                row[f"{b}_E_N0"] = int(ex0[sel].sum())
                row[f"{b}_C"] = int(cov0[sel].sum())
            check(len(added)==row["wasted"]+dup+len(new_ev) and row["anchor_exact_lost"]==0, "P identity")
            row["short_per_100"]=100*row["new_distinct_short"]/len(added) if len(added) else ""
            peaks.append(row)
            if m != "N0":
                for j,r in enumerate(base_events):
                    r[m+"_exact"]=int(exm[j])
                    r[m+"_transition"]="both" if ex0[j] else "new" if exm[j] else "neither"
        for b in ("one", "two60", "short"):
            sel = (bins == b) if b in BINS else (width <= 60)
            c = p_ceilings(truth, seg0, anchors, pinfo["cands"], pinfo["sent"], sel)
            new = int(mark_exact(truth, pinfo["marks"]["P"])[sel].sum()) if "P" in pinfo["marks"] else ""
            covered = int(cov0[sel].sum())
            chain = (new == "" or c["original"] <= new <= c["after_budget"]) and \
                c["after_budget"] <= c["all_candidates"] <= c["any_position"] <= covered
            check(chain and all(c["original"]<=r[b+"_E"]<=c["after_budget"] for r in peaks), "P ceiling chain")
            ceil.append(dict(key=key, **extra, bin=b, N=int(sel.sum()), original=c["original"], P_new=new,
                             after_budget=c["after_budget"], all_candidates=c["all_candidates"],
                             any_position=c["any_position"], covered=covered, chain_ok=int(bool(chain)),
                             segments=len(seg0), sendable=int(sum(1 for x in pinfo["cands"] if x)),
                             sent=int(sum(pinfo["sent"])), single_candidate=int(sum(1 for x in pinfo["cands"] if len(x) == 1)),
                             sent_single_candidate=int(sum(1 for x, s_ in zip(pinfo["cands"], pinfo["sent"]) if s_ and len(x) == 1))))
        if changes:
            exP = mark_exact(truth, pinfo["marks"].get("P", anchors))
            addP = np.setdiff1d(pinfo["marks"].get("P", anchors), anchors)
            for ci, (c1, c2) in enumerate(changes):
                seg_ids = [[i for i, (s, e) in enumerate(seg0.tolist()) if s < cc[1] and cc[0] < e] for cc in (c1, c2)]
                same = [i for i in seg_ids[0] if i in seg_ids[1]]
                L = dict(key=key, **extra, pair=ci, both_alarmed=int(bool(seg_ids[0] and seg_ids[1])), same_segment=0,
                         in_candidates=0, sent=0, chosen=0, extra_exact=0, duplicate_same_event=0)
                if same:
                    i = same[0]
                    p_ = int(anchors[i])
                    targets = [cc for cc in (c1, c2) if not (cc[0] <= p_ < cc[1])]
                    L["same_segment"] = 1
                    L["in_candidates"] = int(any(cc[0] <= t < cc[1] for cc in targets for t in pinfo["cands"][i]))
                    L["sent"] = int(L["in_candidates"] and pinfo["sent"][i])
                    s, e = seg0[i]
                    ad = [t for t in addP.tolist() if s <= t < e]
                    L["chosen"] = int(L["sent"] and any(cc[0] <= t < cc[1] for cc in targets for t in ad))
                    if L["chosen"]:
                        hit = [j for j, (es, ee) in enumerate(truth) if any(es <= t < ee for t in ad)]
                        L["extra_exact"] = int(any(exP[j] and not ex0[j] for j in hit))
                        L["duplicate_same_event"] = int(any(ex0[j] for j in hit))
                layer.append(L)
    return risk, events, mk, rk, veto, peaks, ceil, layer


# ----------------------------------------------------------------------------- synthetic CLI
def t_keys(stage):
    if stage == "U":
        return [f"u{i:04d}" for i in range(1, 351)]
    return (stage_dirs(stage)["inp"] / "keys_T.txt").read_text().split()


def _ksel_cmd(stage):
    p = stage_dirs(stage)
    rec = side_unchanged(stage)
    methods = stage_methods(rec["tasks"])
    sel = {}
    for k in t_keys(stage):
        n0 = load_n0(p["n0"] / f"{k}.npz")
        pred, _, _ = load_pred(p["pred"] / f"{k}.npz", n0["a"], methods=methods, replay=False)
        sel[k] = k_selection(pred,methods)
    raw = (json.dumps(sel, sort_keys=True) + "\n").encode()
    if (p["out"] / "ksel.json").exists():
        check((p["out"] / "ksel.json").read_bytes() == raw, "K changed")
    atomic_write(p["out"] / "ksel.json", raw)
    atomic_write(p["out"] / "ksel.sha256", (sha_bytes(raw) + "\n").encode())
    print("KSEL", stage, len(sel), sha_bytes(raw))


def synth_manifest(stage):
    """Full-sequence roster from the private manifest: key, family, base, unit, variant."""
    p = stage_dirs(stage)
    man = read_csv(p["synth"] / "manifest.csv")
    keys = t_keys(stage)
    man = man[man["key"].isin(keys)].copy()
    check(sorted(man["key"]) == sorted(keys), "manifest T keys")
    if "type" in man:
        check((man["type"] == "T").all(), "manifest type T")
    fam = next(c for c in ("family_index", "family") if c in man)
    base = next(c for c in ("base_index", "base") if c in man)
    man["family"] = man[fam].astype(str)
    man["base"] = man[base].astype(str)
    man["unit"] = man["family"] + ":" + man["base"]
    check(man["variant"].isin([f"T{i}" for i in range(8)]).all(), "variants T0..T7")
    check(not man.duplicated(["unit","variant"]).any() and (man.groupby("unit").size()==8).all()
          and man.family.nunique()==4 and (man.groupby("family").size()==len(keys)//4).all(),"synthetic base roster")
    return man


def t45_changes(stage):
    """{key: [((s1,e1),(s2,e2)), ...]}: the two injected changes of each T4/T5 double-peak pair. From events_T.csv
    (agent VG): T4 events of kind recovery_peak grouped by injection id; T5 shares base, positions and peaks with
    T4 (SYNTH §3), so a T5 key gets the T4 supports of the same family and base."""
    t = read_csv(stage_dirs(stage)["synth"] / "events_T.csv")
    t4 = t[(t["variant"] == "T4") & (t["kind"] == "recovery_peak")]
    by_base, out = {}, {}
    for (k, fam, base), g in t4.groupby(["key", "family", "base"]):
        pairs = []
        for inj, h in g.groupby("injection_ids"):
            h = h.sort_values("start")
            check(len(h) == 2, "two recovery peaks per T4 pair")
            pairs.append(tuple((int(r.start), int(r.end)) for r in h.itertuples()))
        pairs.sort()
        out[k] = pairs
        by_base[str(fam), str(base)] = pairs
    t5 = t[t["variant"] == "T5"]
    for (k, fam, base), g in t5.groupby(["key", "family", "base"]):
        pairs = by_base[str(fam), str(base)]
        ev = [(int(r.start), int(r.end)) for r in g.itertuples()]
        check(all(any(s <= c1[0] and c2[1] <= e for s, e in ev) for c1, c2 in pairs), "T5 event contains both peaks")
        out[k] = pairs
    return out


def replay_r(pred, extra, methods, allowed):
    issues=[]
    for m in methods:
        e=extra["e__"+m]
        if not set(np.unique(e)) <= {-1,0,1} or not set(np.flatnonzero(e)) <= set(allowed):
            issues.append(f"{m} illegal evidence")
        for d in DIRS:
            H=pred["N0"]["H"][d]
            expect=H.copy()
            for j in np.flatnonzero(e):
                expect[j*TILE:(j+1)*TILE] += LAMBDA*np.std(H)*ramp()*e[j]
            if not np.array_equal(expect,pred[m]["H"][d]):
                issues.append(f"{m} {d} evidence ramp replay")
    return issues


def check_branches(pred,extra,tasks):
    check({k[7:] for k in extra if k.startswith("peaks__")} == (set(P_METHODS) if "P" in tasks else set()),
          "P branch predictions differ from release")
    if "R" not in tasks:
        check(not any(k.startswith(("e__","veto","tiles_")) for k in extra),"R predictions without release")
        return []
    pred["N0"]["tiles_sendable"]=extra["tiles_sendable"]
    pred["N0"]["reviewed"]=extra["reviewed"]
    issues=replay_r(pred,extra,METHODS,extra["tiles_sendable"])
    import apply
    base=pred["N0"]
    v=apply.veto({"a":base["a"],"H__Bi":base["H"]["Bi"],"thr__Bi__0.01":base["thr"]["Bi","0.01"],
                  "seg__Bi__0.1":base["seg"]["Bi","0.1"]},extra["e__R"],extra["reviewed"])
    for k,want in zip(("veto__protected","veto__unprotected","veto_ctrl"),v):
        if not np.array_equal(extra[k],want): issues.append(k+" mismatch")
    return issues


def _synth_one(job):
    stage, key, extra, ksel, changes = job
    p = stage_dirs(stage)
    from tsb_score_vlm import window_for
    x = np.load(p["inp"] / "T" / f"{key}.npy", allow_pickle=False)
    y = np.load(p["synth"] / "truth_T" / f"{key}.npy", allow_pickle=False).astype(np.int64)
    check(x.shape == y.shape and array_sha(x)==extra.pop("input_sha256"), "input identity " + key)
    check(bool(y.min()!=y.max()) == (extra["variant"]!="T0"), "class eligibility")
    w = window_for(x)
    n0 = load_n0(p["n0"] / f"{key}.npz")
    check(n0["T"] == len(y), "T " + key)
    pred, issues, pex = load_pred(p["pred"] / f"{key}.npz", n0["a"], n0=n0)
    issues += check_branches(pred,pex,("R","P"))
    far = None
    fpath = p["pred"] / "far" / f"{key}.npz"
    if fpath.is_file():
        far, iss, fex = load_pred(fpath, n0["a"], methods=FAR_METHODS)
        js=sorted(r["j"] for r in queue_records(stage,"R_far") if r["key"]==key)
        check(fex["tiles_far"].tolist()==js and set(js)<=set(pex["tiles_sendable"]), "far subset differs")
        check(np.array_equal(fex["e__R_near"][js],pex["e__R"][js]), "near evidence differs")
        iss += replay_r({**pred, **far},fex,FAR_METHODS,js)
        if not js: far=None
        issues += [f"far {i}" for i in iss]
    t0 = time.time()
    off = []
    for m in METHODS:
        for d in DIRS:
            for r in score_official(m, y, w, pred[m]["H"][d], {a: pred[m]["seg"][d, a] for a in ALPHAS}):
                off.append(dict(key=key, method=m, direction=d, w=w, subset="all", far_active="", **r))
    if far is not None:
        for m in FAR_METHODS:
            for d in DIRS:
                for r in score_official(m, y, w, far[m]["H"][d], {a: far[m]["seg"][d, a] for a in ALPHAS}):
                    off.append(dict(key=key, method=m, direction=d, w=w, subset="far", far_active=1, **r))
    else:
        # Both arms are byte-identical to N0 on files outside the subset (verified above).
        base=[r for r in off if r["method"]=="N0"]
        off.extend(dict(r,method=m,subset="far",far_active=0) for m in FAR_METHODS for r in base)
    sec = time.time() - t0
    qp = [r for r in queue_records(stage, "P") if r.get("key") == key and _first(r, "variant", default="main") == "main"]
    seg0, anc = pred["N0"]["seg"]["Bi", "0.1"], pred["N0"]["peak"]["Bi", "0.1"]
    pinfo, piss = p_marks_info(pex, n0["a"], seg0, anc, qp, key)
    issues += piss
    vinfo = {n: pex[f"veto__{n}" if n != "ctrl" else "veto_ctrl"] for n in V_SETS
             if (f"veto__{n}" if n != "ctrl" else "veto_ctrl") in pex}
    if vinfo and len(vinfo.get("ctrl", [])) != len(vinfo.get("protected", [])):
        issues.append("veto_ctrl_count_differs")
    ext = dict(extra, T=len(y), w=w)
    res = series_eval(key, y, pred, ksel, ext, pinfo, vinfo or None, changes)
    return key, w, issues, off, sec, res


TABLES = ("risk", "events", "matched_k", "rank_effects", "veto", "peaks", "ceiling", "layer")


def _synth_cmd(stage, procs):
    import multiprocessing as mp
    p = stage_dirs(stage)
    side_unchanged(stage)
    ksel_raw = (p["out"] / "ksel.json").read_bytes()
    check(sha_bytes(ksel_raw) == (p["out"] / "ksel.sha256").read_text().strip(), "ksel digest")
    ksel = json.loads(ksel_raw)
    first_read = utc()
    man = synth_manifest(stage)
    changes = t45_changes(stage)
    inputs=json.loads((p["n0"]/"SEAL.json").read_bytes())["counts"]["inputs"]
    jobs = [(stage, r["key"], dict(input_sha256=inputs[r["key"]],family=r["family"], base=r["base"], unit=r["unit"], variant=r["variant"]),
             ksel[r["key"]], changes.get(r["key"])) for r in man.to_dict("records")]
    out = {t: [] for t in TABLES}
    off, info, errs = [], [], []
    with mp.get_context("fork").Pool(procs) as pool:
        for key, w, issues, rows, sec, res in pool.imap(_synth_one, jobs):
            off.extend(rows)
            info.append(dict(key=key, w=w, replay_issues=";".join(issues), score_seconds=round(sec, 3)))
            errs.extend(dict(stage=stage, key=key, step="replay", detail=i) for i in issues)
            for t, r in zip(TABLES, res):
                out[t].extend(r)
    o = p["out"]
    write_csv(pd.DataFrame(off), o / "official.csv.gz")
    for t in TABLES:
        write_csv(pd.DataFrame(out[t]), o / f"{t}_file.csv.gz")
    write_csv(pd.DataFrame(info).sort_values("key"), o / "series_info.csv")
    write_csv(pd.DataFrame(errs, columns=["stage", "key", "step", "detail"]), o / "errors.csv")
    dump_json(dict(stage=stage, first_truth_read_utc=first_read, done_utc=utc(), keys=len(jobs),
                   official_rows=len(off), errors=len(errs), procs=procs), o / "synth_done.json")
    print("SYNTH", stage, len(jobs), "errors", len(errs))


def main():
    if not __debug__:
        raise RuntimeError("run without -O")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("seal", "ksel", "tech", "fixed", "synth"))
    ap.add_argument("--stage", required=True, choices=("dev", "confirm", "U"))
    ap.add_argument("--tasks", choices=("P","R","R,P"))
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    os.umask(0o077)
    stage_tasks(a.stage, a.tasks)
    if a.cmd == "seal":
        _seal_cmd(a.stage)
    elif a.cmd == "ksel":
        _ksel_cmd(a.stage)
    elif a.cmd == "tech":
        _tech_cmd(a.stage)
    else:
        check(a.stage in ("dev", "confirm"), "synthetic stage only")
        {"fixed": lambda: _fixed_cmd(a.stage), "synth": lambda: _synth_cmd(a.stage, a.procs)}[a.cmd]()


if __name__ == "__main__":
    main()

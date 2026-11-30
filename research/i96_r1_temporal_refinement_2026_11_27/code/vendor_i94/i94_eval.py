"""i94_eval.py -- shared evaluator for Issue #94 (ViT4TS weak-anomaly rescue).  Pure numpy / scikit-learn.

Everything here operates on a stitched point-score vector (length T) and a label dict.  No model, no encoder.

Label schema (``labels``):
    {"T": 1440,
     "kind": "anomalous" | "normal" | "benign",          # normal/benign => no events
     "events": [{"id": "w0", "cls": "weak"|"strong", "start": int, "end": int}, ...]}   # [start, end) half-open

Metric families (all tie-aware where an AP is involved: sklearn.metrics.average_precision_score)
    ap_all               every event point is positive, all other points negative  (standard whole-series point AP)
    ap_weak_masked       R3 contract: positives = weak-event points; negatives exclude +-buffer around EVERY event
                         (weak and strong).  buffer=16 reproduces R3 `neg_mask`.   [R3-comparable]
    ap_strong_masked     mirror image for the strong class (strong guard under coexistence)
    ap_weak_local / ap_strong_local   positives = class points, negatives = points within `halo`(240) of that class outside +-buffer of any
                         event (localisation against the event's own neighbourhood)
    ap_weak_halo / ap_strong_halo   as above but the OTHER class (and mask_spans) is removed with margin `halo`=240 (one window): a
                         strong event lights up every point of every window overlapping it, so +-16 leaves that halo among the negatives
    ap_weak_masked_b0 / ap_strong_masked_b0   same with buffer=0 (only the event spans themselves are removed)
    vus_pr_all           TSB-AD 1.5 VUS-PR (vendored basic_metrics, sha256 pinned) on all events, buffer window `vus_window`
    er_diag_weak         R3 'event rank' (DIAGNOSTIC ONLY, not a recall; iid expectation k/(k+1), see R3 erratum B)
Threshold-based (need `calib_scores`: LEGITIMATE normal calibration only, see `calibrate_threshold`)
    recall_weak@far / recall_strong@far / recall_all@far / joint_recall@far
        event-level: an event is detected iff max(score[start-tol : end+tol]) > tau.   tau from normal calibration.
    cover_weak@far / cover_strong@far   fraction of event points with score > tau (coverage, descriptive)
    far_point@far        fraction of NON-event points (outside every event +-tol) with score > tau
    fa_episodes@far      number of alarm episodes (runs of score>tau, gaps <= merge_gap merged) that touch no event +-tol
    fa_ep_per_1k@far     fa_episodes per 1000 points
    far_point_halo@far / fa_episodes_halo@far   same but only counting alarms farther than `halo` (240) from every event
                         (an event's own halo -- windows overlapping it -- is excluded)
For kind in {"normal","benign"} the same far_point / fa_episodes are reported on the whole series.

Statistics: base-level paired bootstrap (`paired_bootstrap`, `boot_mean_ci`).  Time points are never resampled.
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

VERSION = "i94_eval/1.0"
HERE = Path(__file__).resolve().parent

# --------------------------------------------------------------------------------------- TSB-AD (pinned)
TSBAD_VERSION = "TSB-AD==1.5 (PyPI wheel sha256 4db218b330e8daf845447a714e5367d934d41b67bba4d2310dc41225d962127f)"
TSBAD_FILE_SHA256 = "1fcddedf5ada1d5221f39ee568c7fddb9e7181bd7e1c19636c2cbecf40c97707"   # TSB_AD/evaluation/basic_metrics.py
_TSBAD_MOD = None


def _load_tsbad():
    """Load the vendored TSB-AD basic_metrics.py (Apache-2.0) after verifying its sha256.  Search order: env
    I94_TSBAD_FILE, then ``tsbad_basic_metrics_v1_5.py`` next to this file."""
    global _TSBAD_MOD
    if _TSBAD_MOD is not None:
        return _TSBAD_MOD
    cands = [os.environ.get("I94_TSBAD_FILE"), str(HERE / "tsbad_basic_metrics_v1_5.py")]
    for p in cands:
        if p and Path(p).exists():
            h = hashlib.sha256(Path(p).read_bytes()).hexdigest()
            if h != TSBAD_FILE_SHA256:
                raise RuntimeError(f"TSB-AD basic_metrics sha256 mismatch: {h} != {TSBAD_FILE_SHA256}")
            spec = importlib.util.spec_from_file_location("tsbad_basic_metrics_v1_5", p)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
            _TSBAD_MOD = mod
            return mod
    raise FileNotFoundError("tsbad_basic_metrics_v1_5.py not found (set I94_TSBAD_FILE)")


def vus_pr(labels01, scores, window: int = 16, thre: int = 250) -> float:
    """TSB-AD VUS-PR ('opt' version).  Buffer extension = window//2 each side of every event (TSB-AD semantics:
    NOT a +-window metric; window=16 -> +-8).  Returns nan if no positive."""
    y = np.asarray(labels01).astype(int)
    if y.sum() == 0 or y.sum() == len(y):
        return float("nan")
    mod = _load_tsbad()
    _, _, _, _, _, _, _vus_roc, vus_p = mod.generate_curve(y, np.asarray(scores, float), int(window), "opt", thre)
    return float(vus_p)


# --------------------------------------------------------------------------------------- APs
def ap_tieaware(y_true, scores) -> float:
    """Standard threshold-based AP (sklearn).  Cross-label ties are handled by the threshold grouping.  nan if no positive."""
    y = np.asarray(y_true).astype(int)
    if y.sum() == 0:
        return float("nan")
    return float(average_precision_score(y, np.asarray(scores, float)))


def ap_r3_legacy(vec, span, neg) -> float:
    """VERBATIM sealed R3 r3_metrics.ap (stable mergesort => ties favour positives).  Replay/regression only."""
    pos = vec[span[0]:span[1]]
    s = np.concatenate([pos, vec[neg]])
    y = np.concatenate([np.ones(len(pos)), np.zeros(int(neg.sum()))])
    o = np.argsort(-s, kind="mergesort")
    y = y[o]
    tp = np.cumsum(y)
    prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / y.sum())


def er_r3(vec, span, neg) -> float:
    """R3 event rank (diagnostic only; verbatim sealed `er`).  Not a recall."""
    mx = vec[max(0, span[0] - 8):span[1] + 8].max()
    v = vec[neg]
    return float((v < mx).mean() + 0.5 * (v == mx).mean())


def r3_neg_mask(T: int, weak_span, strong_span=None, buffer: int = 16) -> np.ndarray:
    """R3 `neg_mask` generalised: remove +-buffer around the weak span and (if given) the strong span.
    R3 passes strong span (ts-2, ts+2) and buffer 16; identical result."""
    m = np.ones(T, bool)
    m[max(0, weak_span[0] - buffer):weak_span[1] + buffer] = False
    if strong_span is not None:
        m[max(0, strong_span[0] - buffer):strong_span[1] + buffer] = False
    return m


def r3_masked_weak_ap(vec, weak_span, strong_span=None, buffer: int = 16) -> float:
    """R3 masked weak-event AP with the standard tie-aware AP (the erratum-corrected value)."""
    vec = np.asarray(vec, float)
    neg = r3_neg_mask(len(vec), weak_span, strong_span, buffer)
    pos = vec[weak_span[0]:weak_span[1]]
    y = np.concatenate([np.ones(len(pos)), np.zeros(int(neg.sum()))])
    return ap_tieaware(y, np.concatenate([pos, vec[neg]]))


# --------------------------------------------------------------------------------------- label helpers
def make_labels(T, events, kind=None):
    """events: iterable of (cls, start, end[, id]).  kind inferred if None."""
    ev = []
    for i, e in enumerate(events):
        cls, s, t = e[0], int(e[1]), int(e[2])
        assert cls in ("weak", "strong") and 0 <= s < t <= T, e
        ev.append({"id": e[3] if len(e) > 3 else f"{cls[0]}{i}", "cls": cls, "start": s, "end": t})
    if kind is None:
        kind = "anomalous" if ev else "normal"
    if kind in ("normal", "benign") and ev:
        raise ValueError("normal/benign series must not carry events")
    return {"T": int(T), "kind": kind, "events": ev}


def _spans(labels, cls=None):
    return [(e["start"], e["end"]) for e in labels["events"] if cls is None or e["cls"] == cls]


def _point_mask(T, spans, pad=0):
    m = np.zeros(T, bool)
    for s, t in spans:
        m[max(0, s - pad):min(T, t + pad)] = True
    return m


def _masked_ap(scores, labels, pos_cls, buffer, extra_spans=()):
    """positives = points of class pos_cls; negatives = points not within +-buffer of ANY event (or of an `extra_spans`
    span: R3 evaluates the weak-only series W with the Neg set of its paired WS, i.e. with the strong band removed)."""
    T = labels["T"]
    pos = _point_mask(T, _spans(labels, pos_cls))
    if not pos.any():
        return float("nan")
    excl = _point_mask(T, _spans(labels) + list(extra_spans), buffer)
    neg = ~excl
    sel = pos | neg
    return ap_tieaware(pos[sel].astype(int), scores[sel])


def _halo_ap(scores, labels, pos_cls, buffer, halo, extra_spans=()):
    """Like _masked_ap but the OTHER class (and extra spans) is removed with a wide margin `halo` (default = window 240): a strong
    event raises the stitched score of every point of every window that overlaps it, so +-16 leaves its halo among the negatives.
    Isolates 'is the weak event still ranked above ordinary normal regions' from 'does the strong event light up its neighbourhood'."""
    T = labels["T"]
    pos = _point_mask(T, _spans(labels, pos_cls))
    if not pos.any():
        return float("nan")
    other = "strong" if pos_cls == "weak" else "weak"
    excl = _point_mask(T, _spans(labels, pos_cls), buffer) | _point_mask(T, _spans(labels, other) + list(extra_spans), halo)
    neg = ~excl
    sel = pos | neg
    return ap_tieaware(pos[sel].astype(int), scores[sel])


def _local_ap(scores, labels, pos_cls, buffer, radius, extra_spans=()):
    """positives = points of class pos_cls; negatives = points within `radius` of that class's spans but outside +-buffer of ANY event.
    'Is the event localised against its own neighbourhood' -- unaffected by distant events, and (unlike the halo AP) does not let an
    event that rides on a neighbour's halo look easy."""
    T = labels["T"]
    pos = _point_mask(T, _spans(labels, pos_cls))
    if not pos.any():
        return float("nan")
    near = _point_mask(T, _spans(labels, pos_cls), radius)
    neg = near & ~_point_mask(T, _spans(labels) + list(extra_spans), buffer)
    sel = pos | neg
    return ap_tieaware(pos[sel].astype(int), scores[sel])


# --------------------------------------------------------------------------------------- calibration / thresholds
class IllegitimateCalibration(ValueError):
    pass


CALIB_SOURCES = ("pure_normal", "same_base_normal", "pooled_other_bases_normal")


def calibrate_threshold(calib_scores, far: float) -> dict:
    """tau such that the fraction of calibration POINTS with score > tau is <= far (pooled over all calibration series;
    alarm rule is strict '>').  Returns {tau, realised_far, n_points}."""
    arrs = [np.asarray(a, float).ravel() for a in calib_scores]
    v = np.concatenate(arrs)
    n = len(v)
    k = int(np.floor(far * n))                  # number of points allowed above tau
    srt = np.sort(v)[::-1]
    tau = float(srt[k]) if k < n else float("-inf")
    return {"tau": tau, "realised_far": float((v > tau).mean()), "n_points": int(n)}


def check_calibration(calib_scores, calib_labels, calib_source, scores=None):
    """Legitimacy gate.  Calibration data must be normal-only (no events), labelled as one of CALIB_SOURCES, and must
    not be the evaluated series itself."""
    if calib_source not in CALIB_SOURCES:
        raise IllegitimateCalibration(f"calib_source {calib_source!r} not in {CALIB_SOURCES}")
    if calib_labels is not None:
        for lb in calib_labels:
            if lb["kind"] != "normal" or lb["events"]:
                raise IllegitimateCalibration("calibration series must be kind='normal' with no events "
                                              "(benign/anomalous series are not legitimate calibration)")
    if scores is not None:
        for a in calib_scores:
            a = np.asarray(a, float)
            if a.shape == np.shape(scores) and np.array_equal(a, scores):
                raise IllegitimateCalibration("calibration series identical to the evaluated series")


def alarm_episodes(alarm: np.ndarray, merge_gap: int = 8):
    """Runs of True in `alarm`; runs separated by <= merge_gap False points are merged.  Returns list[(start,end))."""
    idx = np.flatnonzero(alarm)
    if len(idx) == 0:
        return []
    eps, s, p = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - p - 1 > merge_gap:
            eps.append((int(s), int(p) + 1))
            s = i
        p = i
    eps.append((int(s), int(p) + 1))
    return eps


def _event_hit(scores, s, t, tau, tol):
    T = len(scores)
    return bool(scores[max(0, s - tol):min(T, t + tol)].max() > tau)


# --------------------------------------------------------------------------------------- evaluate
def evaluate(scores, labels, calib_scores=None, *, calib_labels=None, calib_source=None, far=(0.005, 0.01, 0.02),
             tol: int = 8, buffer: int = 16, merge_gap: int = 8, vus_window: int | None = 16, compute_vus: bool = True,
             thresholds: dict | None = None, mask_spans=(), halo: int = 240) -> dict:
    """Evaluate one score vector.  Returns a flat dict (see module docstring).

    calib_scores : list of 1-D arrays from LEGITIMATE normal series scored by the SAME method (same normaliser/arm).
                   Required for any `@far` key unless `thresholds` ({far: tau}) is given.  `calib_source` must then name
                   the provenance (CALIB_SOURCES); `calib_labels` (optional) is checked to contain no events.
    tol          : event-level tolerance in points (an event is hit iff max score on [start-tol, end+tol) > tau).
    buffer       : negatives of the masked APs exclude +-buffer around every event (16 = R3).
    vus_window   : TSB-AD window (extension = window//2 per side); None -> skip.
    halo         : margin used by the *_halo APs for the other class / mask_spans (240 = one window).
    mask_spans   : extra [start,end) spans removed (+-buffer) from the negatives of the masked APs only (use the paired WS strong
                   span when evaluating a weak-only series W, as R3 does, so W and WS share the same Neg set).
    """
    s = np.asarray(scores, float)
    T = labels["T"]
    if s.shape != (T,):
        raise ValueError(f"scores shape {s.shape} != ({T},)")
    if not np.isfinite(s).all():
        raise ValueError("non-finite scores")
    out = {"kind": labels["kind"], "n_weak": len(_spans(labels, "weak")), "n_strong": len(_spans(labels, "strong")),
           "tol": tol, "buffer": buffer}
    ev_all = _spans(labels)
    if ev_all:
        y_all = _point_mask(T, ev_all).astype(int)
        out["ap_all"] = ap_tieaware(y_all, s)
        out["ap_weak_masked"] = _masked_ap(s, labels, "weak", buffer, mask_spans)
        out["ap_strong_masked"] = _masked_ap(s, labels, "strong", buffer, mask_spans)
        out["ap_weak_masked_b0"] = _masked_ap(s, labels, "weak", 0, mask_spans)
        out["ap_strong_masked_b0"] = _masked_ap(s, labels, "strong", 0, mask_spans)
        out["ap_weak_halo"] = _halo_ap(s, labels, "weak", buffer, halo, mask_spans)
        out["ap_strong_halo"] = _halo_ap(s, labels, "strong", buffer, halo, mask_spans)
        out["ap_weak_local"] = _local_ap(s, labels, "weak", buffer, halo, mask_spans)
        out["ap_strong_local"] = _local_ap(s, labels, "strong", buffer, halo, mask_spans)
        out["vus_pr_all"] = vus_pr(y_all, s, vus_window) if (compute_vus and vus_window) else float("nan")
        # R3 diagnostic ER for the (first) weak event
        if out["n_weak"]:
            ws = _spans(labels, "weak")[0]
            neg = r3_neg_mask(T, ws, None, buffer)
            for (a, b) in _spans(labels, "strong") + list(mask_spans):
                neg[max(0, a - buffer):b + buffer] = False
            out["er_diag_weak"] = er_r3(s, ws, neg)

    if thresholds is None and calib_scores is not None:
        check_calibration(calib_scores, calib_labels, calib_source, s)
        thresholds = {f: calibrate_threshold(calib_scores, f)["tau"] for f in far}
        out["calib_n_points"] = int(sum(np.size(a) for a in calib_scores))
        out["calib_source"] = calib_source
    if thresholds:
        evmask = _point_mask(T, ev_all, tol)
        for f, tau in thresholds.items():
            tag = f"@{f:g}"
            out[f"tau{tag}"] = tau
            alarm = s > tau
            hits = {}
            for cls in ("weak", "strong"):
                sp = _spans(labels, cls)
                h = [_event_hit(s, a, b, tau, tol) for a, b in sp]
                hits[cls] = h
                out[f"recall_{cls}{tag}"] = float(np.mean(h)) if h else float("nan")
                out[f"cover_{cls}{tag}"] = (float(np.mean([alarm[a:b].mean() for a, b in sp])) if sp else float("nan"))
            allh = hits["weak"] + hits["strong"]
            out[f"recall_all{tag}"] = float(np.mean(allh)) if allh else float("nan")
            out[f"joint_recall{tag}"] = (float(all(allh)) if (hits["weak"] and hits["strong"]) else float("nan"))
            nonev = ~evmask
            out[f"far_point{tag}"] = float(alarm[nonev].mean()) if nonev.any() else float("nan")
            eps = alarm_episodes(alarm, merge_gap)
            false_eps = [(a, b) for a, b in eps if not evmask[a:b].any()]
            out[f"fa_episodes{tag}"] = len(false_eps)
            out[f"fa_ep_per_1k{tag}"] = 1000.0 * len(false_eps) / T
            out[f"n_episodes{tag}"] = len(eps)
            # false alarms AWAY from every event (margin `halo`): separates 'strong event lights up its windows' from genuine background FA
            far_m = _point_mask(T, ev_all, halo)
            out[f"far_point_halo{tag}"] = float(alarm[~far_m].mean()) if (~far_m).any() else float("nan")
            out[f"fa_episodes_halo{tag}"] = len([1 for a, b in eps if not far_m[a:b].any()])
    return out


# --------------------------------------------------------------------------------------- statistics (base = unit)
BOOT_B = 2000


def boot_mean_ci(x, level=0.95, seed=202611260999, B=BOOT_B):
    """R3-compatible: rng(seed).integers(0,n,(B,n)) resample of the per-base values, percentile CI of the mean.
    With defaults this reproduces r3_metrics.boot exactly."""
    x = np.asarray(x, float)
    r = np.random.default_rng(seed)
    idx = r.integers(0, len(x), size=(B, len(x)))
    m = x[idx].mean(1)
    a = (1 - level) / 2
    return float(x.mean()), float(np.quantile(m, a)), float(np.quantile(m, 1 - a))


def by_base(rows, value, base_key="base", filt=None):
    """rows: list of dict.  Returns {base: mean(value over the rows of that base)} (NaN values dropped; bases with no
    finite value are dropped).  Within-base conditions are averaged so the base is the unit."""
    acc = {}
    for r in rows:
        if filt is not None and not filt(r):
            continue
        v = r.get(value, np.nan)
        if v is None or not np.isfinite(v):
            continue
        acc.setdefault(r[base_key], []).append(v)
    return {k: float(np.mean(v)) for k, v in acc.items()}


def paired_bootstrap(a: dict, b: dict | None = None, *, level=0.95, B=BOOT_B, seed=202612990001) -> dict:
    """Paired difference a-b over the INTERSECTION of bases (b=None: CI of the mean of a).  Resamples bases with
    replacement.  Returns mean, lo, hi, n_bases, frac_boot_gt0."""
    keys = sorted(a if b is None else (set(a) & set(b)))
    if not keys:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "n_bases": 0, "frac_gt0": float("nan")}
    d = np.array([a[k] - (0 if b is None else b[k]) for k in keys], float)
    r = np.random.default_rng(seed)
    idx = r.integers(0, len(d), size=(B, len(d)))
    m = d[idx].mean(1)
    al = (1 - level) / 2
    return {"mean": float(d.mean()), "lo": float(np.quantile(m, al)), "hi": float(np.quantile(m, 1 - al)),
            "n_bases": len(d), "frac_gt0": float((m > 0).mean())}


def summarise(rows, value, group_keys, base_key="base", ref=None, **bk):
    """Group rows by group_keys (tuple of column names), aggregate per base, report bootstrap CI.  If ref=(col, level)
    each group is paired against the group that differs only in col==level."""
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in group_keys), []).append(r)
    out = []
    for g, R in groups.items():
        a = by_base(R, value, base_key)
        row = dict(zip(group_keys, g))
        row.update({"metric": value, **paired_bootstrap(a, None, **bk)})
        if ref is not None:
            col, lvl = ref
            gk = list(group_keys)
            ci = gk.index(col)
            rg = list(g)
            rg[ci] = lvl
            if tuple(rg) in groups and tuple(rg) != g:
                b = by_base(groups[tuple(rg)], value, base_key)
                pb = paired_bootstrap(a, b, **bk)
                row.update({f"d_{k}": v for k, v in pb.items()})
        out.append(row)
    return out

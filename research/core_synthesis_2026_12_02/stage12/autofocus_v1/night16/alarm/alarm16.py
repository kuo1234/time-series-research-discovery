"""Post-seal alarm readouts. score() is an in-memory function, also used on synthetic cases."""
from pathlib import Path
import sys

import numpy as np
from scipy.special import ndtri

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT/"night16_plan"), str(ROOT/"night13")]
from base16 import old as r
from rank16 import NAMES as ARMS
import evidence16
import alarm13 as old

MODES = ("Bi", "CAP240")
ALPHAS = ("0.1", "0.01", "0.001")
POLICIES = (*ALPHAS, "points", "boxes_points", "fixed_cut", "fixed_boxes")
REFS = ("M2", "J14", "R_FLOOR")
STEPS = (1., .5, .25, .125, .0625, 0.)
STAGES = ("raw", "smooth", "fixed_cut", "threshold", "recut", "peak")


def threshold(x, alpha=.1):
    return x.mean()+ndtri(1.-alpha)*x.std()


def compare(t, ref, q):
    d = t.compare(ref, q)
    g = t.group["long"]
    both = g & q["hit"] & ref["hit"]
    length = t.length[g]
    diff = q["covered"][g]-ref["covered"][g]
    change = diff/length
    starts = np.clip(q["peaks"]-30, 0, max(0, len(t.y)-61))
    d.update(shift61_single=np.count_nonzero(starts.searchsorted(t.singles+1) >
                                             starts.searchsorted(t.singles-60)),
             common_long=both.sum(), single_box_full_long=((q["covered"][g] == length) &
                                                          (q["pieces"][g] == 1)).sum(),
             increase_points_long=np.maximum(diff, 0).sum(),
             more_long=(diff > 0).sum(), drop_le25=((change < 0) & (change >= -.25)).sum(),
             drop_25_50=((change < -.25) & (change >= -.5)).sum(), drop_gt50=(change < -.5).sum(),
             max_gap_increase_long=(q["gap"][g]-ref["gap"][g]).max(initial=0),
             max_iou_drop_long=(ref["iou"][g]-q["iou"][g]).max(initial=0),
             lost_files_peak_long=int(d["lost_peak_long"] > 0),
             repeat_peaks=d["peak_hits"]-d["peak_short"]-d["peak_long"])
    for side in ("start", "end"):
        d["common_"+side+"_abs_long"] = np.abs(q[side][both]).sum()
        d["old_common_"+side+"_abs_long"] = np.abs(ref[side][both]).sum()
        d[side+"_signed_long"] = q[side][g].sum()
    return d


def fallback(curves, weight):
    """Audit the sealed single-curve choice, including both failure reasons at each rejected step."""
    base, proposal = curves["M2"], curves["R16"]
    initial = [r.alarm(base, cap) for cap in (False, True)]
    audit = {}
    accepted = False
    for i, w in enumerate(STEPS):
        bad = [False, False]
        tried = not accepted
        if tried:
            v = proposal if w == 1 else base if not w else base+w*(proposal-base)
            if w:
                bad = [r.lost_possible(m, r.alarm(v, cap)) for cap, m in enumerate(initial)]
            if not any(bad):
                if w != weight or not np.array_equal(v, curves["R_SAFE16"]):
                    raise ValueError("sealed protection step drift")
                accepted = True
        audit.update({f"try{i}": int(tried), f"bi{i}": int(bad[0]), f"cap{i}": int(bad[1]),
                      f"both{i}": int(all(bad)), f"take{i}": int(tried and accepted)})
    return dict(audit, no_increment=int(np.array_equal(curves["R_SAFE16"], base)))


def touched(t, mask):
    pos = np.flatnonzero(mask)
    return pos.searchsorted(t.hi) > pos.searchsorted(t.lo)


def first_loss(t, baseline, candidate, fixed):
    """First paired stage deficit among final losses. Earlier deficits can be temporary."""
    out = {}
    for kind, stop in (("contact", 5), ("peak", 6)):
        old = t.group["long"] & baseline[stop-1]
        lost = old & ~candidate[stop-1]
        pending = lost.copy()
        recovered = np.zeros_like(old)
        for name, left, right in zip(STAGES[:stop], baseline, candidate):
            recovered |= lost & ~pending & right
            first = pending & left & ~right
            out[f"{kind}_{name}"] = first.sum()
            pending &= ~first
        if pending.any() or out[f"{kind}_recut"]:
            raise ValueError("recut changed threshold support")
        out[kind+"_recovered_then_lost"] = recovered.sum()
        out[kind+"_old"] = old.sum()
    peak_lost = t.group["long"] & baseline[-1] & ~candidate[-1]
    out.update(peak_lost_no_contact=(peak_lost & ~candidate[-2]).sum(),
               peak_lost_still_hit=(peak_lost & candidate[-2]).sum(),
               peak_lost_kept_in_fixed_boxes=(peak_lost & fixed).sum())
    return out


def score(y, curves, d0, weight, original=None):
    if (len(y) < 61 or any(k not in curves or curves[k].shape != y.shape or
                           not np.isfinite(curves[k]).all() for k in ARMS)):
        raise ValueError("curve alignment")
    t = old.Truth(y, d0)
    audit = fallback(curves, weight)
    rows = {}
    for mode in MODES:
        views = {a: r.smooth(curves[a], mode == "CAP240") for a in ARMS}
        base = views["M2"]
        cut = threshold(base)
        initial = base > cut
        b = int(initial.sum())
        count = len(r.runs(initial))
        if mode == "Bi" and ((original is not None and not np.array_equal(original, r.runs(initial)))
                             or not initial[np.asarray(d0, dtype=int)].all()):
            raise ValueError("M2 baseline geometry")
        def measure(name):
            v = views[name]
            q = {p: t.measure(v, v > threshold(v, float(p))) for p in ALPHAS}
            top = old.top(v, b)
            blend, mask, w = old.equal_boxes(base, v, top, b, count)
            if (top.sum() != b or mask.sum() != b or len(r.runs(mask)) != count or
                    (name == "M2" and not np.array_equal(top, initial))):
                raise ValueError("readout budget")
            q.update(points=t.measure(v, top), boxes_points=t.measure(blend, mask),
                     fixed_cut=t.measure(v, v > cut), fixed_boxes=t.measure(v, initial))
            current = q["0.1"]
            sequence = (touched(t, old.top(curves[name], b)), q["points"]["hit"], q["fixed_cut"]["hit"],
                        touched(t, current["mask"]), current["hit"], current["exact"])
            if not np.array_equal(sequence[3], sequence[4]):
                raise ValueError("recut changed support")
            return q, sequence, w

        refs = {ref: measure(ref) for ref in REFS}
        for arm in ARMS:
            measures, stages, w = refs[arm] if arm in REFS else measure(arm)
            for ref, (before, history, _) in refs.items():
                for policy, item in measures.items():
                    row = compare(t, before[policy], item)
                    row["identical"] = int(not row["changed"] and
                                           np.array_equal(item["peaks"], before[policy]["peaks"]))
                    row["weight"] = w if policy == "boxes_points" else 1.
                    if policy == "0.1":
                        row.update(first_loss(t, history, stages, measures["fixed_boxes"]["exact"]))
                        lower = views[arm].std() < views[ref].std()
                        more = item["points"] > before[policy]["points"]
                        row.update(std_down=int(lower), mean_down=int(views[arm].mean() < views[ref].mean()),
                                   cut_down=int(threshold(views[arm]) < threshold(views[ref])),
                                   points_up=int(more), std_down_points_up=int(lower and more),
                                   cut_extra_points=item["points"]-measures["fixed_cut"]["points"],
                                   possible_loss=int(r.lost_possible(before[policy]["mask"], item["mask"])))
                        if arm == "R_SAFE16" and ref == "M2":
                            if row["possible_loss"] or row["lost_long"]:
                                raise ValueError("R_SAFE16 guarantee")
                            row.update(audit)
                    rows[f"{mode}/{policy}/{arm}/{ref}"] = row
    return rows

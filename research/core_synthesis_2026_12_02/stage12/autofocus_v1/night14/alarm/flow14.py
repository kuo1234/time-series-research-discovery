"""Within-file event joins. Only counters and binned margins leave this module."""
from collections import Counter, defaultdict
import numpy as np
from curves14 import threshold
from verify_alarm import FAMILIES, GAPS, SIZES, POLICIES

BREAKDOWN = ("events", "old", "kept", "gain", "lost", "peak_old", "peak_kept",
             "peak_gain", "peak_lost", "merged", "split", "repeat")
FLOW_GROUPS = (*SIZES, "outside_single", "inside_miss_single", "d0_single")
MARGIN_BINS = ("le_-1", "-1_to_-.1", "-.1_to_0", "0_to_.1", ".1_to_1", "gt_1")


def ranks(x, p):
    """One-based position in stable top-B order, including ties."""
    if not len(p):
        return np.empty(0, int)
    order = np.argsort(-x, kind="stable")
    inv = np.empty_like(order)
    inv[order] = np.arange(1, len(x)+1)
    return inv[p]


def paired(old, new):
    return old, old & new, ~old & new, old & ~new


class Diagnostics:
    def __init__(self, audit=None):
        self.audit = audit
        self.gaps = defaultdict(lambda: np.zeros((len(SIZES)*len(GAPS), len(BREAKDOWN)), np.int64))
        self.flow = defaultdict(Counter)
        self.margins = Counter()

    def begin(self, t, mode, curves, views, meta, original_hit, gates):
        self.t, self.mode, self.views = t, mode, views
        self.pool, self.snapshots = {}, {}
        self.groups = dict(single=t.group["single"], short2=t.group["short2"], long=t.group["long"],
                           outside_single=t.group["single"] & ~original_hit,
                           inside_miss_single=t.group["single"] & original_hit & ~t.d0,
                           d0_single=t.group["single"] & t.d0)
        for parent, child, name, which in FAMILIES:
            p = np.asarray(meta["short"]["ranked"][which], dtype=int)
            h = curves[child]-curves[parent]
            if (len(p) > 25 or np.any(p < 0) or np.any(p >= len(h))
                    or np.any(np.diff(np.sort(p)) < 2) or np.any(h < 0)
                    or not np.isin(np.flatnonzero(h), p).all()):
                raise ValueError("sealed short candidate mismatch")
            ids = t.lo.searchsorted(p, side="right")-1
            ids[~t.y[p]] = -1
            scale = float(np.ptp(curves["W2"])) * .05
            shared = dict(pts=p, ids=ids, parent=parent, h=h[p], scale=scale, gates=gates.get(which),
                          raw_before=ranks(curves[parent], p), raw_after=ranks(curves[child], p))
            for arm in (parent, child, name+"_KEEP", name+"_ROLL"):
                self.pool[arm] = shared

    def compare(self, key, ref, q):
        t = self.t
        if not t.lo.size:
            return
        arr = self.gaps[key]
        values = (np.ones(len(t.lo), int), *paired(ref["hit"], q["hit"]),
                  *paired(ref["exact"], q["exact"]), q["merged"], q["pieces"] > 1, q["repeat"])
        for i, v in enumerate(values):
            arr[:, i] += np.bincount(t.strata, weights=v, minlength=len(arr)).astype(int)
        if self.audit:
            less = t.group["long"] & (ref["covered"] > q["covered"])
            if key[1] == "veto":
                less |= (ref["hit"] & ~q["hit"]) | (ref["exact"] & ~q["exact"])
            for j in np.flatnonzero(less):
                self.audit(dict(comparison=key, event=j, length=t.length[j],
                                old=ref["covered"][j], new=q["covered"][j],
                                old_peak=ref["exact"][j], new_peak=q["exact"][j],
                                old_pieces=ref["pieces"][j], new_pieces=q["pieces"][j]))

    def view(self, policy, arm, q, score):
        if arm not in self.pool:
            return
        a = self.pool[arm]
        p, ids = a["pts"], a["ids"]
        parent = self.views[a["parent"]]
        alpha = float(policy[1:]) if policy.startswith("a0") else .1
        # boxes_points uses its actual interpolated scores. The two cut tests
        # remain counterfactual for that policy, not extra gates on its top-B.
        pc = score[p]-threshold(parent, alpha)
        nc = score[p]-threshold(score, alpha)
        inside, peak = q["mask"][p], np.isin(p, q["peaks"])
        def event(passed):
            result = np.zeros(len(self.t.lo), bool)
            result[ids[passed & (ids >= 0)]] = True
            return result
        rank_key = ("ranks", arm, policy == "boxes_points")
        if rank_key not in self.snapshots:
            self.snapshots[rank_key] = ranks(score, p)
        rank = self.snapshots[rank_key]
        self.snapshots[policy, arm] = dict(
            rank=rank, mask=inside, peak=peak, pc=pc, nc=nc, value=score[p], sd=score.std(),
            events=dict(hit=q["hit"], exact=q["exact"], parent_cut=event(pc > 0),
                        own_cut=event(nc > 0), in_box=event(inside), issued_peak=event(peak)))
        if self.audit and len(p):
            self.audit(dict(view=(self.mode, policy, arm), points=p, event=ids,
                            H=a["h"], raw_parent_rank=a["raw_before"], raw_child_rank=a["raw_after"],
                            read_rank=rank, parent_margin=pc, own_margin=nc, inside=inside, peak=peak))

    def finish(self):
        if not len(self.t.lo):
            return
        for parent, child, name, _ in FAMILIES:
            for arm in (child, name+"_KEEP", name+"_ROLL"):
                fixed = ("m2_mask", "original_mask") if self.mode == "CAP240" else ("m2_mask",)
                for policy in (*POLICIES, "parent_cut", "parent_mask", *fixed):
                    self.join(policy, arm, parent, "a0.1" if policy.startswith("parent_") else policy)
                    if arm != child:
                        self.join(policy, arm, child, policy)

    def join(self, policy, arm, ref, old_policy):
        key = self.mode, policy, arm, ref
        a = self.pool[arm]
        ids, p = a["ids"], a["pts"]
        before, after = self.snapshots[old_policy, ref], self.snapshots[policy, arm]
        issued = np.zeros(len(self.t.lo), bool)
        issued[ids[ids >= 0]] = True
        valid = ids >= 0
        def best_rank(values):
            out = np.full(len(issued), len(self.t.y)+1)
            np.minimum.at(out, ids[valid], values[valid])
            return out
        old_rank, new_rank = best_rank(before["rank"]), best_rank(after["rank"])
        h = np.zeros(len(issued))
        np.maximum.at(h, ids[valid], a["h"][valid])
        # Selection is fixed even for ROLL. Test the original issued points;
        # rolled H does not redefine the set of true events being followed.
        groups = self.groups
        for group, subset in groups.items():
            d = self.flow[key+(group,)]
            d["events"] += int(subset.sum())
            d["issued"] += int((subset & issued).sum())
            d["unissued"] += int((subset & ~issued).sum())
            selected = subset & issued
            if a["gates"] is not None:
                eligible, kept = a["gates"]
                d["gate_rejected"] += int((subset & ~eligible).sum())
                d["spacing_rejected"] += int((subset & eligible & ~kept).sum())
                d["quota_rejected"] += int((subset & kept & ~issued).sum())
            d["zero_increment"] += int((selected & (h == 0)).sum())
            d["rank_better"] += int((selected & (old_rank > new_rank)).sum())
            d["rank_worse"] += int((selected & (old_rank < new_rank)).sum())
            d["rank_tied"] += int((selected & (old_rank == new_rank)).sum())
            d["sum_rank_before"] += int(old_rank[selected].sum())
            d["sum_rank_after"] += int(new_rank[selected].sum())
            for metric, old in before["events"].items():
                new = after["events"][metric]
                counts = [int(np.count_nonzero(subset & v)) for v in paired(old, new)]
                for tag, value in zip(("before", "both", "gain", "lost"), counts):
                    d[tag+"_"+metric] += value
                d["after_"+metric] += counts[1]+counts[2]
            for phase, snap in (("before", before), ("after", after)):
                hits = snap["events"]
                for tag, flags in (("excluded", issued & ~hits["in_box"]),
                                   ("competition", hits["in_box"] & ~hits["issued_peak"]),
                                   ("success", hits["issued_peak"]),
                                   ("parent_only", hits["parent_cut"] & ~hits["own_cut"]),
                                   ("own_only", ~hits["parent_cut"] & hits["own_cut"]),
                                   ("both_cuts", hits["parent_cut"] & hits["own_cut"])):
                    d[phase+"_"+tag] += int((subset & flags).sum())
        if not len(p):
            return
        base = self.views[a["parent"]]
        # Counts in bins only. Zero-scale vectors have zero standardized margin
        # at their own cut; use a separate bin for any undefined normalization.
        binned = {}
        for label, diff, den in (
            ("parent_margin_sd", after["pc"], base.std()), ("own_margin_sd", after["nc"], after["sd"]),
            ("H_over_scale", a["h"], a["scale"]),
            ("read_increment_over_scale", after["value"]-base[p], a["scale"])):
            binned[label] = (np.searchsorted([-1, -.1, 0, .1, 1], diff/den)
                             if den else np.full(len(p), len(MARGIN_BINS)))
        labels = (*MARGIN_BINS, "zero_scale")
        for j, event in enumerate(ids):
            group = "normal" if event < 0 else SIZES[self.t.strata[event]//len(GAPS)]
            for label, bins in binned.items():
                self.margins[key+(group, label, labels[bins[j]])] += 1
            for label, old, new in (("raw_parent_child", a["raw_before"], a["raw_after"]),
                                    ("read_rank", before["rank"], after["rank"])):
                direction = "better" if old[j] > new[j] else "worse" if old[j] < new[j] else "tie"
                self.margins[key+(group, label, direction)] += 1
            for phase, snap in (("before", before), ("after", after)):
                stage = "peak" if snap["peak"][j] else "in_box" if snap["mask"][j] else "excluded"
                self.margins[key+(group, phase+"_stage", stage)] += 1

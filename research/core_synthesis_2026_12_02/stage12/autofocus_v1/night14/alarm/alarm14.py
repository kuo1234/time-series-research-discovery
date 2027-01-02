"""NIGHT14 alarm scoring, run only after opening. Tests use score_file directly.

From ~/night14: bash run.sh alarm/alarm14.py
For independent shards set ALARM_PART=0/2, 1/2 and finally merge/2.
Only alarm_pub contains anonymous output. Keep alarm_private on the host.
"""
import gzip
import json
import os
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
HOME = HERE.parent
ROOT = HOME.parent
sys.path[:0] = [str(p) for p in (HERE, HOME, ROOT/"night14_plan", ROOT/"night13",
                                 ROOT/"night11", ROOT/"night12", ROOT/"night09", ROOT/"scorecache02")]
from curves14 import (RANK, LONG, FUSED, r, alarm_views, threshold, old, weak, vetoes,
                      priority, merge_orders, greedy)
from deps14 import io13
import alarm13
from flow14 import Diagnostics
import stats14
from verify_alarm import MODES, ALPHA, POLICIES, VETOS, FAMILIES, EXTRA, references, keys


class Truth(alarm13.Truth):
    def __init__(self, y, d0=()):
        super().__init__(y, d0)
        gaps = self.lo[1:] - self.hi[:-1]
        self.gaps = np.full(len(self.lo), 4)
        if gaps.size:
            nearest = np.minimum(np.r_[len(y), gaps], np.r_[gaps, len(y)])
            self.gaps = np.searchsorted([1, 5, 60], nearest)
        self.strata = self.gaps + 5*(self.group["short2"] + 2*self.group["long"])


def measure(t, b, mask):
    """Augment the original event vectors with best box boundaries (earliest IoU tie)."""
    q = t.measure(b, mask)
    lo, hi = r.runs(mask).T
    q["repeat"] = q["peaks"].searchsorted(t.hi) - q["peaks"].searchsorted(t.lo) - q["exact"]
    cumulative = np.r_[0, (q["degree"] > 1).cumsum()]
    q["merged"] = cumulative[q["stop"]] > cumulative[q["first"]]
    start, end = q["start"].copy(), q["end"].copy()
    for j in np.flatnonzero(t.group["long"] & (q["pieces"] > 1)):
        sl = slice(q["first"][j], q["stop"][j])
        overlap = np.minimum(t.hi[j], hi[sl]) - np.maximum(t.lo[j], lo[sl])
        iou = overlap/(t.length[j] + hi[sl] - lo[sl] - overlap)
        best = q["first"][j] + iou.argmax()
        start[j], end[j] = lo[best] - t.lo[j], hi[best] - t.hi[j]
    q.update(best_start=start, best_end=end)
    return q


def compare(t, ref, q):
    d = t.compare(ref, q)
    common = t.group["long"] & q["hit"] & ref["hit"]
    d.update(common_long=common.sum(), repeat_peaks=q["repeat"].sum(),
             repeated_events=(q["repeat"] > 0).sum(), project5_single=d["within2_single"],
             project61_single=d["within30_single"], all_points=int(q["mask"].all()),
             added_peaks=np.setdiff1d(q["peaks"], ref["peaks"], assume_unique=True).size,
             removed_peaks=np.setdiff1d(ref["peaks"], q["peaks"], assume_unique=True).size)
    for field in ("start", "end", "best_start", "best_end"):
        d[field+"_abs_long"] = np.abs(q[field][t.group["long"]]).sum()
        d["common_"+field+"_abs_long"] = np.abs(q[field][common]).sum()
        d["old_common_"+field+"_abs_long"] = np.abs(ref[field][common]).sum()
    for name, group in t.group.items():
        d["lost_only_contact_"+name] = (group & ~q["hit"] & (ref["pieces"] == 1)).sum()
        d["lost_only_peak_"+name] = (group & ~q["exact"] & ref["exact"] & (ref["repeat"] == 0)).sum()
    drops = (ref["covered"] - q["covered"])[t.group["long"]]
    changes = drops / t.length[t.group["long"]]
    d.update(drop_le25=((changes > 0) & (changes <= .25)).sum(),
             drop_25_50=((changes > .25) & (changes <= .50)).sum(),
             drop_gt50=(changes > .50).sum(), increase_points_long=np.maximum(-drops, 0).sum())
    return d


def flags(curves, arm, q, w):
    """Distinguish arithmetic smoothing from a proposal used only to order scores."""
    original = {"P0_KEEP": "C_JOINT", "P0_ROLL": "C_JOINT",
                "J14_KEEP": "J14", "J14_ROLL": "J14"}.get(arm, arm)
    if arm in VETOS:
        original = "M2"
    internal = original in ("LOCAL", "CAP240", *LONG, *FUSED, *EXTRA)
    proposal = original in ("PERM", "C_LONG", "C_JOINT", "C_SHORT")
    parent = "P1_CORE" if original in FUSED else "LOCAL" if original in EXTRA[2:] else original
    ancestor = curves[parent]
    changed = (internal or proposal) and not np.array_equal(
        curves["PERM"] if proposal else ancestor, curves["W2"])
    return dict(internal=int(internal), proposal=int(proposal), internal_changed=int(changed),
                external=1, bypass_increment=int(arm.endswith(("_KEEP", "_ROLL"))),
                two_stage=int(internal), fallback=int(w < 1), partial_fallback=int(0 < w < 1),
                full_fallback=int(w == 0), weight=float(w), abstained=int(not len(q["peaks"])))


def veto_masks(views, original, drops):
    b = views["M2"]
    short = [(int(l), int(h)) for l, h in r.runs(original) if h-l <= 60]
    cutoff = b.mean() + 1.6*b.std()
    shallow = [(l, h) for l, h in short if b[l:h].max() < cutoff]
    other = views["J14"] > threshold(views["J14"])
    veto = [tuple(v) for v in drops["P0_VETO"]]
    n = len(veto)
    if (set(drops) != set(VETOS) or len(set(veto)) != n or not set(veto) <= set(shallow)
            or any(other[l:h].any() for l, h in veto)):
        raise ValueError("invalid sealed veto geometry or support")
    controls = dict(P0_WIDTH=sorted(short, key=lambda p: (p[1]-p[0], p[0]))[:n],
                    P0_HEIGHT=sorted(shallow, key=lambda p: (b[slice(*p)].max(), p[0]))[:n])
    for arm in VETOS:
        pairs = [tuple(v) for v in drops[arm]]
        if arm in controls and pairs != controls[arm]:
            raise ValueError("unmatched veto control")
        mask = original.copy()
        for l, h in pairs:
            mask[l:h] = False
        yield arm, mask


VETO_REASONS = ("drop_supported", "drop_unsupported", "drop_unknown", "drop_j14",
                "drop_q", "drop_fine", "drop_strong", "drop_strict", "drop_tall",
                "drop_d0", "drop_with_long", "drop_with_short", "drop_with_single")


def withdrawal(t, views, d0, drops, protection):
    """Why a control box would be protected; these reasons can overlap."""
    out = dict.fromkeys(VETO_REASONS, 0)
    if not drops:
        return out
    b = views["M2"]
    tall = b.mean()+1.6*b.std()
    j14 = views["J14"] > threshold(views["J14"])
    for l, h in drops:
        reasons = dict(drop_j14=j14[l:h].any(), drop_tall=b[l:h].max() >= tall)
        for key, mask in protection.items():
            reasons[key] = bool(mask[l:h].any())
        for key, flag in reasons.items():
            out[key] += int(flag)
        status = "drop_supported" if any(reasons.values()) else (
                 "drop_unsupported" if protection else "drop_unknown")
        out[status] += 1
        out["drop_d0"] += int(any(l <= p < h for p in d0))
        for name in ("long", "short", "single"):
            out["drop_with_"+name] += int(((t.lo < h) & (t.hi > l) & t.group[name]).any())
    return out


def score_file(y, curves, meta, d0, diagnostics=None, blind=None):
    if (set(curves) not in (set(RANK), set(RANK+EXTRA)) or y.shape != (meta["short"]["n"],)
            or any(x.shape != y.shape or not np.isfinite(x).all() for x in curves.values())):
        raise ValueError("incomplete or invalid aligned curves")
    t = Truth(y, d0)
    rows = {}
    gates, protection = {}, {}
    if blind is not None:
        s, active, fine = old.singleton(blind)
        u, valid = weak(blind["ink"])
        gated = valid & (u >= .995) & (old.s.strength(blind["ink"]) >= 3.)
        support = np.minimum.reduce([r.midrank(blind[k]) for k in ("c", "c2", "deep")])
        protection = dict(drop_q=support >= .7, drop_fine=fine >= .975, drop_strong=active, drop_strict=gated)
        strong = priority(s, active)
        low = valid & (fine < .90)
        for name, eligible, order in (("strong", active, strong),
                ("mix", active | low, merge_orders(strong, priority(u, low)))):
            kept = greedy(order, 2)
            if kept[:25] != meta["short"]["ranked"][name]:
                raise ValueError("sealed selection mismatch")
            def observed(points):
                p = np.sort(points)
                return p.searchsorted(t.hi) > p.searchsorted(t.lo)
            gates[name] = observed(np.flatnonzero(eligible)), observed(kept)
    for mode in MODES:
        views = alarm_views(curves, mode)  # includes EWM identity and unsmoothed KEEP / ROLL
        if blind is not None and vetoes(views, support, fine, active, gated) != meta["veto"][mode]:
            raise ValueError("sealed VETO support drift")
        b = views["M2"]
        original = b > threshold(b)
        k, count = int(original.sum()), len(r.runs(original))
        if mode == "Bi":
            if r.runs(original).tolist() != meta["boxes"] or not original[d0].all():
                raise ValueError("M2/D0 regression")
            initial = measure(t, b, original)
        if diagnostics:
            diagnostics.begin(t, mode, curves, views, meta, initial["hit"], gates)

        def record(policy, arm, q, ref_name, ref, weight=1.):
            key = mode, policy, arm, ref_name
            d = rows[key] = compare(t, ref, q)
            d.update(flags(curves, arm, q, weight))
            d.update(reasons[arm] if arm in VETOS else dict.fromkeys(VETO_REASONS, 0))
            if diagnostics:
                diagnostics.compare(key, ref, q)

        fixed = {}
        for policy in POLICIES:
            current = {}
            weights = {}
            for arm, v in views.items():
                score, w = v, 1.
                if policy in ALPHA:
                    mask = v > threshold(v, float(policy[1:]))
                else:
                    mask = alarm13.top(v, k)
                    if policy == "boxes_points":
                        score, mask, w = alarm13.equal_boxes(b, v, mask, k, count)
                    if mask.sum() != k or (arm == "M2" and not np.array_equal(mask, original)):
                        raise ValueError("alarm budget mismatch")
                q = current[arm] = measure(t, score, mask)
                weights[arm] = w
                if diagnostics:
                    diagnostics.view(policy, arm, q, score)
            for arm, q in current.items():
                for ref in references(arm):
                    record(policy, arm, q, ref, current[ref], weights[arm])
            if policy == "a0.1":
                fixed = {a: current[a] for a in ("M2", "C_LONG", "P1_CORE")}
        for parent, child, name, _ in FAMILIES:
            if diagnostics:
                diagnostics.view("m2_mask", parent, measure(t, views[parent], original), views[parent])
                if mode == "CAP240":
                    diagnostics.view("original_mask", parent, measure(t, views[parent], initial["mask"]), views[parent])
            for arm in (child, name+"_KEEP", name+"_ROLL"):
                v = views[arm]
                for policy, ref, mask in (("parent_cut", parent, v > threshold(views[parent])),
                                          ("parent_mask", parent, fixed[parent]["mask"]),
                                          ("m2_mask", "M2", original)):
                    q = measure(t, v, mask)
                    record(policy, arm, q, ref, fixed[ref])
                    if diagnostics:
                        diagnostics.view(policy, arm, q, v)
                if mode == "CAP240":
                    q = measure(t, v, initial["mask"])
                    record("original_mask", arm, q, "M2_Bi", initial)
                    if diagnostics:
                        diagnostics.view("original_mask", arm, q, v)
        veto, reasons = {}, {}
        for arm, mask in veto_masks(views, original, meta["veto"][mode]):
            reasons[arm] = withdrawal(t, views, d0, meta["veto"][mode][arm], protection)
            q = veto[arm] = measure(t, b, mask)
            ref = fixed["M2"]
            if not np.array_equal(ref["peaks"][mask[ref["peaks"]]], q["peaks"]):
                raise ValueError("veto altered retained peaks")
            record("veto", arm, q, "M2", ref)
        for ref in VETOS[:2]:
            record("veto", "P0_VETO", veto["P0_VETO"], ref, veto[ref])
        if diagnostics:
            diagnostics.finish()
    return rows


def signature():
    scripts = [*HERE.glob("*.py"), ROOT/"night13/alarm13.py", ROOT/"night13/alarm13_stats.py",
               ROOT/"night11/metrics11.py", ROOT/"night14_plan/curves14.py"]
    return {p.name: io13.sha(p) for p in scripts}


def shard(private, pin, book, api, part, count):
    out = private/f"{part}-of-{count}"
    out.mkdir(mode=0o700)
    code = signature()
    audit_path = out/"audit.jsonl.gz"
    records = []
    fields = None
    with gzip.open(audit_path, "xt", encoding="utf8", compresslevel=3) as audit:
        def record(d):
            audit.write(json.dumps(dict(d, case=i), default=lambda v:v.tolist(), allow_nan=False)+"\n")
        trace = Diagnostics(record)
        for i, (k, prior, y, meta, d0, _) in enumerate(api.cases(book)):
            if i % count != part:
                continue
            item = book["rows"][k]
            z = api.curves(book, k)
            if "extra" in item:
                extra = api.supplement(book, k)
                if set(extra) != set(EXTRA):
                    raise ValueError("supplement schema")
                z.update(extra)
            x = api.blind(book, k) if "blind" in item else None
            if (len(y) != item["n"] or bool(y.any()) == bool(prior["clean"])
                    or (not prior["clean"] and prior["source"] != item["source"])):
                raise ValueError("panel mismatch")
            cols, rows = stats14.pack(score_file(y, z, meta, d0, trace, x))
            if fields is not None and cols != fields:
                raise ValueError("score schema changed")
            fields = cols
            target = out/f"{i}.npy"
            with target.open("xb") as f:
                np.save(f, rows, allow_pickle=False)
            records.append(dict(i=i, key=k, sha=io13.sha(target), source=prior.get("source"),
                                **{s: bool(prior.get(s)) for s in ("pilot", "outside", "clean")}))
            if len(records) % 25 == 0:
                print("ALARM SCORED", part, len(records), flush=True)
    stats_path = out/"details.json.gz"
    with gzip.open(stats_path, "xt", encoding="utf8") as f:
        json.dump({s: list(getattr(trace, s).items()) for s in ("flow", "gaps", "margins")},
                  f, default=lambda v:v.tolist(), allow_nan=False)
    if not records or code != signature():
        raise ValueError("empty shard or code drift")
    receipt = io13.write(out/"receipt.json", dict(pin=pin, code=code, part=part, count=count,
                         fields=fields, records=records, details=io13.sha(stats_path), audit=io13.sha(audit_path)))
    print("ALARM SHARD", part, len(records), receipt, flush=True)


def combine(private, pin, book, count):
    code = signature()
    trace = Diagnostics()
    n = len(book["rows"])
    cases = [None]*n
    seen = set()
    data = None
    for part in range(count):
        root = private/f"{part}-of-{count}"
        rec = json.loads((root/"receipt.json").read_bytes())
        if (rec["pin"], rec["code"], rec["part"], rec["count"]) != (pin, code, part, count):
            raise ValueError("unmatched alarm receipts")
        io13.check(root/"audit.jsonl.gz", rec["audit"])
        with gzip.open(io13.check(root/"details.json.gz", rec["details"]), "rt", encoding="utf8") as f:
            details = json.load(f)
        for key, arr in details["gaps"]:
            trace.gaps[tuple(key)] += np.asarray(arr, int)
        for key, values in details["flow"]:
            trace.flow[tuple(key)].update(values)
        for key, v in details["margins"]:
            trace.margins[tuple(key)] += v
        if data is None:
            fields = rec["fields"]
            extra = "extra" in next(iter(book["rows"].values()))
            data = np.empty((n, len(list(keys(extra))), len(fields)))
        if rec["fields"] != fields:
            raise ValueError("unmatched columns")
        for row in rec["records"]:
            i, k = row["i"], row["key"]
            if (not 0 <= i < n or i % count != part or cases[i] is not None or k in seen
                    or k not in book["rows"] or any(row[s] != book["rows"][k][s] for s in ("source", "clean"))):
                raise ValueError("unmatched or duplicate case")
            seen.add(k)
            cases[i] = row
            values = np.load(io13.check(root/f"{i}.npy", row["sha"]), allow_pickle=False)
            if values.shape != data.shape[1:] or not np.isfinite(values).all():
                raise ValueError("incomplete counts")
            data[i] = values
    if seen != book["rows"].keys():
        raise ValueError("incomplete shards")
    return cases, data, fields, trace


def main(pin):
    if not __debug__ or Path.cwd().resolve() != HOME:
        raise ValueError("run from night14 with assertions")
    import opening14
    import verify_alarm
    os.umask(0o077)
    private, public = HOME/"alarm_private", HOME/"alarm_pub"
    if public.exists():
        raise FileExistsError("alarm_pub already exists")
    selector = os.environ.get("ALARM_PART")
    task, parts = (selector or "0/1").split("/")
    count = int(parts)
    if not 1 <= count <= 366 or (task != "merge" and not 0 <= int(task) < count):
        raise ValueError("ALARM_PART needs i/n (zero-based) or merge/n")
    book = opening14.load(pin)
    private.mkdir(mode=0o700, exist_ok=True)
    if task != "merge":
        shard(private, pin, book, opening14, int(task), count)
        if selector:
            return
    cases, data, fields, trace = combine(private, pin, book, count)
    stage = private/"public_staging"
    stage.mkdir(mode=0o700)
    stats14.publish(stage, cases, data, fields, trace)
    verify_alarm.verify(stage)
    receipt = io13.write(private/"verified.json", dict(pin=pin,
        shards=[io13.sha(private/f"{i}-of-{count}/receipt.json") for i in range(count)],
        public={p.name:io13.sha(p) for p in stage.iterdir()}))
    stage.rename(public)
    print("ALARM VERIFIED", len(cases), receipt, flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("bash run.sh alarm/alarm14.py <book_sha>")
    main(sys.argv[1])

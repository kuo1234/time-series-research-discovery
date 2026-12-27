"""Blind pilot controls, then per-file metrics for use after opening both arms."""
from collections import Counter
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching


def controls(centers, d, chosen, rng):
    """Call before opening, in sorted file order, RAW then AGREE with one PCG64(4218427)."""
    keep = [i for i, c in enumerate(centers) if chosen[c] is not None]
    for c in centers:
        p = chosen[c]
        if not 2 <= c < len(d)-2 or (p is not None and (type(p) is not int or abs(p-c) > 2)):
            raise ValueError("invalid five-point choice")
    maximum = [c-2+int(np.argmax(d[c-2:c+3])) for c in centers]
    random = (np.asarray(centers, dtype=int) + rng.integers(-2, 3, (100, len(centers)))).tolist()
    arms = dict(center=[centers], maximum=[maximum], random=random)
    accepted = {"accepted_"+k: [[row[i] for i in keep] for row in rows] for k, rows in arms.items()}
    return dict(arms, **accepted, vlm=[[chosen[centers[i]] for i in keep]],
                fallback=[[c if chosen[c] is None else chosen[c] for c in centers]],
                quota_center=[centers[:len(keep)]])


def score(arms, boxes, events):
    """Half-open intervals. Exclude entire events touched anywhere by the original boxes."""
    centers, = arms["center"]
    events = sorted(events)
    if any(a >= b for a, b in events) or any(b >= c for (_, b), (c, _) in zip(events, events[1:])):
        raise ValueError("expected separate, nonempty event runs")
    miss = {i for i, (a, b) in enumerate(events) if not any(a < r and l < b for l, r in boxes)}
    groups = dict(single=set(), two60=set(), long=set())
    ids = {}
    for i, (a, b) in enumerate(events):
        if i in miss:
            groups["single" if b-a == 1 else "two60" if b-a <= 60 else "long"].add(i)
        ids.update(dict.fromkeys(range(a, b), i))
    groups["short"] = groups["single"] | groups["two60"]
    windows = [{ids[p] for p in range(c-2, c+3) if p in ids} for c in centers]
    full = bool(events) and len(miss) == len(events)
    summary = dict(files=1, full_miss=int(full), normal_files=int(not events), windows=len(centers),
                   empty=sum(not w for w in windows), rejected=len(centers)-len(arms["vlm"][0]),
                   normal_exposed=sum(p not in ids for c in centers for p in range(c-2, c+3)))
    for name, eligible in dict(groups, all=miss).items():
        touched = set().union(*windows) & eligible
        edges = [[int(i in w) for i in sorted(touched)] for w in windows]
        matching = maximum_bipartite_matching(csr_matrix(edges, dtype=int), perm_type="column") if touched else []
        summary[name+"_miss"] = len(eligible)
        summary[name+"_touch"] = len(touched)
        summary[name+"_ceiling"] = sum(int(j >= 0) for j in matching)
    summary["files_touch"] = int(bool(summary["all_touch"]))
    summary["full_touch"] = int(full and bool(summary["all_touch"]))
    base = {ids.get(p) for p in centers} & miss

    def metrics(points):
        hits = [ids[p] for p in points if p in ids]
        eligible = [i for i in hits if i in miss]
        found = set(eligible)
        normal = len(points)-len(hits)
        row = dict(points=len(points), normal=normal, already=len(hits)-len(eligible),
                   duplicate=len(eligible)-len(found), normal_file_points=normal if not events else 0,
                   rescued=len(found), files_rescued=int(bool(found)), full_rescue=int(full and bool(found)))
        for name, group in groups.items():
            row[name] = len(found & group)
            row[name+"_gain"] = len((found-base) & group)
            row[name+"_lost"] = len((base-found) & group)
        return row

    result = {"windows": summary}
    for name, rows in arms.items():
        total = Counter()
        for row in rows:
            total.update(metrics(row))
        result[name] = dict(total) if len(rows) == 1 else {k: v/len(rows) for k, v in total.items()}
    return result


def verdict(totals):
    """Apply to summed RAW metrics only. AGREE stays exploratory."""
    if not totals["windows"]["all_touch"]:
        return "INSUFFICIENT"
    v, c, q = (totals[k] for k in ("vlm", "center", "quota_center"))
    if v["points"] != q["points"]:
        raise ValueError("unequal quota")
    if v["long_lost"] or v["short"] < c["short"] or v["normal"] >= c["normal"]:
        return "STOP"
    changes = (v["short"]-q["short"], v["long"]-q["long"], q["normal"]-v["normal"])
    return "EXPLORE" if min(changes) >= 0 and max(changes) > 0 else "STOP"

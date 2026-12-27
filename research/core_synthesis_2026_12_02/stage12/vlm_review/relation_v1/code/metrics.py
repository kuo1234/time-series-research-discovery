"""Scoring side only. All indices zero based, ranges half open."""
from collections import Counter
from protocol import boxes_ok, require


def events(y):
    require(len(y) > 0 and all(t in (0, 1) for t in y), "bad labels")
    ids, lengths = [], Counter()
    current = prev = 0
    for v in y:
        if v and not prev:
            current += 1
        ids.append(current if v else 0)
        if v:
            lengths[current] += 1
        prev = v
    return ids, lengths


def band(n):
    return "single" if n == 1 else "two60" if n <= 60 else "long"


def matching(edges, cap=None):
    """One point per parent, one credit per event. Across all available slots."""
    owner = {}
    def augment(i, visited):
        for e in sorted(edges[i]):
            if e == 0 or e in visited:
                continue
            visited.add(e)
            if e not in owner or augment(owner[e], visited):
                owner[e] = i
                return True
        return False
    for i in sorted(edges):
        if cap is not None and len(owner) >= cap:
            break
        augment(i, set())
    return owner


def capacity(ids, lengths, parents, starts, cap):
    primary = {ids[p] for _, _, p in parents} | {0}
    edges = {}
    for i, grids in starts.items():
        l, r, p = parents[i]
        require(all(l <= a and a+5 <= r and not a <= p < a+5 for a in grids), "illegal grid")
        edges[i] = {e for a in grids for e in ids[a:a+5]} - primary
    out = {"all": len(matching(edges, cap))}
    for g in ("single", "two60", "short", "long"):
        sub = {i: {e for e in es if (lengths[e] <= 60 if g == "short" else band(lengths[e]) == g)}
               for i, es in edges.items()}
        out[g] = len(matching(sub, cap))
    return out, edges


def score(ids, lengths, parents, marks):
    boxes_ok(len(ids), parents)
    primary = {ids[p] for _, _, p in parents} - {0}
    hit = set(primary)
    # Parent-specific long hits, including protected P0.
    guard = {(i, ids[p]) for i, (_, _, p) in enumerate(parents) if lengths[ids[p]] > 60}
    c = Counter(extra=len(marks), normal=0, repeat=0, repair=0, second=0)
    for i, x in sorted(marks.items()):
        require(type(i) is int and 0 <= i < len(parents), "unknown parent")
        l, r, p = parents[i]
        require(type(x) is int and l <= x < r and x != p, "bad placement")
        e = ids[x]
        if lengths[e] > 60:
            guard.add((i, e))
        if not e:
            c["normal"] += 1
        elif e in hit:
            c["repeat"] += 1
            c["repeat_primary" if e in primary else "repeat_extra"] += 1
        else:
            c["second" if ids[p] else "repair"] += 1
            hit.add(e)
    c["new"] = len(hit - primary)
    c["hits"] = len(hit)
    require(c["normal"] + c["repeat"] + c["new"] == len(marks), "accounting")
    for e in hit:
        c[band(lengths[e])] += 1
    return c, hit, guard


def compare(ids, lengths, parents, ref, test):
    require(len(ref) == len(test), "unequal file budget")
    a, old, old_guard = score(ids, lengths, parents, ref)
    b, new, new_guard = score(ids, lengths, parents, test)
    c = Counter(normal_delta=b["normal"]-a["normal"], repeat_delta=b["repeat"]-a["repeat"],
                lost_parent_long=len(old_guard-new_guard))
    for label, group in (("gain", new-old), ("loss", old-new)):
        for e in group:
            c[label+"_"+band(lengths[e])] += 1
    return c


def protected_short(ids, lengths, parents, starts, ref):
    """Exact K=len(ref), one extra per parent. Preserve each reference parent-long hit.

    A required long event consumes its parent's one slot unless that parent's own
    P0 already hits it. Such a slot cannot also touch a short event. For the other
    parents a maximum matching for newly hit short events can always be padded
    to exact K with any legal points on unused parents. Requires disjoint parents.
    """
    boxes_ok(len(ids), parents)
    k = len(ref)
    _, _, ref_guard = score(ids, lengths, parents, ref)
    _, _, primary_guard = score(ids, lengths, parents, {})
    available = {i: gs for i, gs in starts.items() if gs}
    _, edges = capacity(ids, lengths, parents, available, k)
    fixed = {}
    for i, e in sorted(ref_guard - primary_guard):
        eligible = [x for a in available.get(i, []) for x in range(a, a+5) if ids[x] == e]
        if not eligible:
            return {"status": "infeasible", "missing_parent": i}
        fixed[i] = min(eligible)
    if len(available) < k:
        return {"status": "infeasible", "reason": "capacity"}
    graph = {i: {e for e in es if lengths[e] <= 60} for i, es in edges.items() if i not in fixed}
    owners = matching(graph, k-len(fixed))
    witness = dict(fixed)
    for e, i in owners.items():
        witness[i] = next(x for a in available[i] for x in range(a, a+5) if ids[x] == e)
    for i in sorted(available):
        if len(witness) == k:
            break
        witness.setdefault(i, available[i][0])
    _, reached, guard = score(ids, lengths, parents, witness)
    _, p0, _ = score(ids, lengths, parents, {})
    require(len(witness) == k and ref_guard <= guard, "preservation failed")
    require(sum(lengths[e] <= 60 for e in reached-p0) == len(owners), "incorrect witness")
    return dict(status="optimal", new_short=len(owners), forced=len(fixed), witness=witness)

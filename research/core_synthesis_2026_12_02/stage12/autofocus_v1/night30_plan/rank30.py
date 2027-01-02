"""Blind ranking and shadow transactions. No event or label input."""
import numpy as np
from visual30 import vec, array, tracks, intervals, check

LISTS = ("floor", "ceil", "late_floor", "late_ceil", "half", "double")


def ledger(base):
    x = vec(base)
    n = len(x)
    t = np.arange(n)
    early = np.lexsort((t, -x))
    late = np.lexsort((-t, -x))
    one = (n+99)//100
    k = (n//100, one, n//100, one, (n+199)//200, (n+49)//50)
    code = np.zeros(n, np.uint8)
    fixed = x == x.max()
    for i, a in enumerate(k):
        order = late if i in (2, 3) else early
        code[order[:a]] |= 1 << i
        if 0 < a < n and x[order[a-1]] == x[order[a]]:
            fixed |= x == x[order[a]]
    return code, fixed


def requests(n, d, l):
    """Sort out overlapping domains before reading any scores."""
    check(len(d) <= 4, "at most four seats")
    windows = []
    seen = set()
    for a, b, t, _ in array(d, (len(d), 4), "i"):
        if (a, b, t) == (-1, -1, -1):
            continue
        check(0 <= a <= t < b <= n, "D target")
        check(t not in seen, "duplicate D center")
        seen.add(t)
        windows.append((int(a), int(b), int(t)))
    for a, b in array(l, (len(l), 2), "iu"):
        check(0 <= a < b <= n, "L support")
        windows.append((max(0, int(a)-16), min(n, int(b)+16), -1))
    return sorted(windows)


def rerank(base, lock, d, l, freq, freeze=True, random=None):
    """D swap and L permutation. A non-None random is a paired-control Generator."""
    x = vec(base)
    n = len(x)
    guard = array(lock, (n,), "b")
    f = tracks(freq, (2, n)).min(0)
    code, fixed = ledger(x)
    if not freeze:
        fixed = (x == x.max())
    fixed |= guard
    labels = code if freeze else np.zeros(n, np.uint8)
    out = x.copy()
    windows = requests(n, d, l)
    changes = np.zeros(n+1, np.int32)
    for a, b, _ in windows:
        changes[a] += 1
        changes[b] -= 1
    overlap = changes.cumsum() > 1
    log = dict(requests=len(windows), conflicts=0, no_change=0, actions=0, rollback=0)
    for a, b, t in windows:
        if overlap[a:b].any():
            log["conflicts"] += 1
            continue
        ids = a + np.flatnonzero(~fixed[a:b])
        if t >= 0:
            ids = ids[labels[ids] == labels[t]]
            if not fixed[t] and len(ids):
                src = ids[x[ids].argmax()]
                if x[src] > x[t]:
                    if random is not None:
                        choices = ids[x[ids] < x[src]]
                        t = random.choice(choices)
                    out[t], out[src] = x[src], x[t]
        else:
            ids = ids[np.isfinite(f[ids])]
            for k in np.unique(labels[ids]):
                part = ids[labels[ids] == k]
                order = part[np.lexsort((part, -x[part], -f[part]))]
                proposal = np.sort(x[part])[::-1]
                if random is not None:
                    # Same original score multiset. Report realized tie-related differences.
                    mobile = proposal != x[order]
                    proposal[mobile] = random.permutation(proposal[mobile])
                out[order] = proposal
        log["actions" if np.any(x[a:b] != out[a:b]) else "no_change"] += 1
    check(np.array_equal(x[fixed], out[fixed]), "lock violated")
    check(np.array_equal(np.sort(x), np.sort(out)), "multiset violated")
    after = ledger(out)[0]
    log["changed_memberships"] = int((after != code).sum())
    if freeze and log["changed_memberships"]:
        log["rollback"] = 1
        out = x.copy()
    log["changed_points"] = int((x != out).sum())
    return out, log


def exchange(base, lock, parent, d, l, which="floor"):
    """One same-file shadow deal. No curve mutation. Reject a run increase."""
    x = vec(base)
    n = len(x)
    fixed = array(lock, (n,), "b") | (x == x.max())
    forbidden = fixed | array(parent, (n,), "b")
    mask = (ledger(x)[0] & (1 << LISTS.index(which))) != 0
    for a, b, _ in requests(n, d, l):
        forbidden[a:b] = True
    paid = []
    runs = intervals(mask)
    for a, b in runs:
        keep = x[a:b].max()
        paid.extend(int(j) for j in (a, b-1) if not forbidden[j] and x[j] < keep)
    if not paid:
        return mask, (-1, -1, "no_donor")
    src = min(paid, key=lambda j: (x[j], -j))
    for _, _, t, _ in d:
        if t >= 0 and not fixed[t] and not mask[t]:
            z = mask.copy()
            z[src], z[t] = False, True
            if len(intervals(z)) <= len(runs):
                check(z.sum() == mask.sum() and np.array_equal(z[fixed], mask[fixed]), "deal")
                return z, (int(t), src, "paid")
            return mask, (-1, -1, "run_increase")
    return mask, (-1, -1, "no_entry")

"""Isolated evaluation only. Keep ALL inputs and event outputs private."""
import numpy as np
from visual30 import array, check, intervals

OLD = ("W_RX", "WIDE_RX", "RES_RX", "S", "U_ONLY", "J14")
NEG = ("G_SAME G_SHIFT G_WRONG G_WIDE_WRONG F_SHIFT F_SHUFFLE FIELD_SHIFT "
       "FIELD_SHUFFLE MICRO_RANDOM EDGE_COMMON_RANDOM EDGE_COMMON_SHIFT").split()
CORE = ("G_E4", "G_E8", "G_E12", "G_ENERGY", "F_FREQ", "F29_DIRECT", "G_WIDE_ENERGY")


def per_event(y, masks):
    """One file, event order fixed by original labels, no matching by nearest peak."""
    y = array(y, (len(y),), "b")
    l, r = intervals(y).T
    length = r-l
    def count(m):
        p = np.r_[0, array(m, y.shape, "b").cumsum(dtype=np.int64)]
        return p[r]-p[l], np.where(length >= 61, p[np.maximum(0, r-30)]-p[np.minimum(len(y), l+30)], 0)
    cover = [count(m) for m in masks]
    return length, np.stack([a for a, _ in cover]), np.stack([b for _, b in cover])


def replay(y, book):
    names = set(book)
    check(len(book) == 49 and names >= set(OLD + CORE + tuple(NEG)), "49 legacy masks")
    check(all(np.count_nonzero(v) == len(y)//100 for v in book.values()), "floor per file")
    ordered = list(OLD + CORE) + sorted(names-set(OLD+CORE))
    length, counts, _ = per_event(y, (book[k] for k in ordered))
    hits = dict(zip(ordered, counts > 0))
    old = np.logical_or.reduce([hits[k] for k in OLD])
    pos = np.logical_or.reduce([hits[k] for k in ordered[6:] if k not in NEG])
    ctrl = np.logical_or.reduce([hits[k] for k in NEG])
    bits = sum(hits[k].astype(np.int64) << j for j, k in enumerate(CORE))
    # Codes 0..127, 128=old, 256=any retained arm, 512=any designated control.
    key = bits + 128*old + 256*pos + 512*ctrl
    band = np.searchsorted([1, 15, 60, 240, 960], length, side="left")
    return np.bincount(1024*band+key, minlength=6144).reshape(6, 1024)


def compare(y, before, after):
    n = len(y)
    y = array(y, (n,), "b")
    length, c, inner = per_event(y, (before, after))
    hit, new = c > 0
    long = length >= 61
    normal = after & ~y
    l, r = intervals(y).T
    pairs = (length[:-1] <= 60) & (length[1:] <= 60) & (l[1:]-r[:-1] < 240)
    def both(v):
        return pairs & v[:-1] & v[1:]
    return {k: int(v) for k, v in dict(
        total=len(length), old=hit.sum(), kept=(hit & new).sum(), hit=new.sum(),
        gain=(new & ~hit).sum(), lost=(hit & ~new).sum(),
        decline=(long & (c[1] < c[0])).sum(), inner_delta=(inner[1]-inner[0]).sum(),
        inner_lost=(inner[1] < inner[0]).sum(), dense_lost=(both(hit) & ~both(new)).sum(),
        k=after.sum(), distinct=new.sum(), duplicate=c[1].sum()-new.sum(),
        normal=normal.sum(), runs=len(intervals(normal))).items()}


def paired(delta_sum, files):
    """Use common sorted private source order. Arrays are sums of per-file deltas and counts."""
    a = array(delta_sum, (23,))
    n = array(files, (23,), "iu")
    check((n > 0).all() and n.sum() == 870, "All870 source sizes")
    w = np.random.Generator(np.random.PCG64(16)).multinomial(23, [1/23]*23, 10000)
    d = a.sum()/n.sum()
    dist = (w @ a)/(w @ n)
    eq = w @ (a/n)/23
    exceed = int((np.abs(dist-d) >= abs(d)).sum())
    return dict(delta=d, interval=np.quantile(dist, [.025, .975], method="linear"),
                equal=(a/n).mean(), equal_interval=np.quantile(eq, [.025, .975], method="linear"),
                exceed=exceed, p=(exceed+1)/10001)


def same_cell_bound(y, pool, centers, pair_picks):
    """Private Z-C oracle only. Common legal, disjoint historical centers, no budget transfers."""
    from zoom30 import geometry
    n = len(y)
    y = array(y, (n,), "b")
    pool = array(pool, (n,), "b")
    centers = array(centers, (len(centers),), "i")
    picks = array(pair_picks, centers.shape, "i")
    check(len(centers) <= 4 and np.all(np.diff(np.sort(centers)) >= 64), "G26F spacing")
    a, b = intervals(y).T
    single = np.zeros(n, bool)
    single[a[b-a == 1]] = True
    out = dict(centers=len(centers), empty=0, eligible=0, exact=0, same_cell_gain=0,
               other_cell_only=0, blocked_only=0)
    for center, pick in zip(centers, picks):
        _, ids, columns = geometry(n, int(center))
        legal = ~pool[ids]
        candidates = single[ids] & legal
        out["eligible"] += int(candidates.any())
        out["blocked_only"] += int(single[ids].any() and not candidates.any())
        if not legal.any():
            check(pick == -1, "must abstain")
            out["empty"] += 1
            continue
        check(pick in ids[legal], "invalid PAIR pick")
        if single[pick]:
            out["exact"] += 1
            continue
        # Physical signature uses offset 0 and 2, rows 0 and 2 in OFFSETS.
        pair = columns[[0, 2]]
        same = (pair == pair[:, ids == pick]).all(axis=0)
        if (candidates & same).any():
            # A distinct point in a two-position cell is adjacent to the singleton.
            # It must be normal. This move cannot lose another exact contact.
            check(not y[pick] and same.sum() <= 2, "unexpected cell")
            out["same_cell_gain"] += 1
        elif candidates.any():
            out["other_cell_only"] += 1
    check(out["eligible"] == out["exact"]+out["same_cell_gain"]+out["other_cell_only"],
          "opportunity accounting")
    return out

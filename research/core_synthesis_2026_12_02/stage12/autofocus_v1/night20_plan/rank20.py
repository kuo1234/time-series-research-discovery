"""NIGHT20 blind prototype. Feed ONLY an anonymous J14 vector and NIGHT19 CLS arrays."""
import numpy as np

WIDTHS = (60, 240, 960)
ARMS = ("R20", "C20", "R_BREAK", "C_BREAK", "R_SHIFT", "C_SHIFT")
EPS = 1e-10


def _require(test, msg):
    if not test:
        raise ValueError(msg)


def _unit(z):
    x = np.asarray(z, dtype=np.float64)
    length = np.linalg.norm(x, axis=1)
    _require((length > 0).all(), "zero CLS")
    return x / length[:, None]


def geometry(m):
    """Eight sectors, at most 32 complete non-overlapping reference triples each."""
    _require(m >= 48, "small grid")
    ends = np.arange(9)*m//8
    sector = np.repeat(np.arange(8), np.diff(ends))
    anchors = []
    for lo, hi in zip(ends[:-1], ends[1:]):
        b = (hi-lo)//3
        k = min(32, b)
        anchors.append(lo+1+3*(((2*np.arange(k)+1)*b)//(2*k)))
    return sector, anchors


def retrieve(z, q, sector, anchors):
    """L8 flanks ONLY. Each winning sector contributes one center. No center lookup here."""
    picks, costs, broken, remote = [], [], [], []
    for group, a in enumerate(anchors):
        d = 1 - .5*(z[q-1] @ z[a-1].T + z[q+1] @ z[a+1].T)
        # Quantize insignificant cosine round-off before comparing ties.
        d = np.clip(d.round(12), 0, 2)
        remote.append(np.where(np.abs(sector[q, None]-group) >= 2, d, np.nan))
        i = np.argmin(d, axis=1)
        picks.append(a[i])
        costs.append(d[np.arange(len(q)), i])
        broken.append(a[(i+len(a)//2) % len(a)])
    dist = np.stack(costs, axis=1)
    bad = np.abs(sector[q, None]-np.arange(8)) < 2
    dist[bad] = np.inf
    top = np.argsort(dist, axis=1, kind="stable")[:, :4]
    def gather(v):
        return np.take_along_axis(v, top, axis=1)
    chosen = gather(np.stack(picks, axis=1))
    placebo = gather(np.stack(broken, axis=1))
    # Require the nearest four sectors to beat a typical remote anchor.
    typical = np.nanmedian(np.concatenate(remote, axis=1), axis=1)
    fourth = gather(dist)[:, -1]
    trust = (typical > EPS) & (fourth <= .75*typical)
    return chosen, placebo, trust, fourth, typical


def classify(z, q, refs, high, trust):
    """L12 center compared to held-out centers and their internal dispersion."""
    v = z[refs]
    qc = np.clip(1 - np.einsum("id,ikd->ik", z[q], v), 0, 2)
    i, k = np.triu_indices(4, 1)
    pairs = np.clip(1 - np.einsum("ikd,ild->ikl", v, v)[:, i, k], 0, 2)
    shared = (qc <= np.median(pairs, axis=1)[:, None] + EPS) & high[refs]
    repeat = trust & high[q] & (shared.sum(axis=1) >= 3)
    unusual = trust & (qc.min(axis=1) > pairs.max(axis=1) + EPS)
    return repeat, unusual


def masks(j, w, context, center):
    m = len(j)//w
    sector, anchors = geometry(m)
    q = np.arange(1, m-1)
    peaks = j[:m*w].reshape(m, w).max(axis=1)
    high = peaks > np.median(peaks)
    a, b = _unit(context[::2]), _unit(center[::2])
    _require(len(a) == len(b) == m, "frame grid")
    # Columns are R, C, R_BREAK, C_BREAK. Use only non-overlapping frames.
    flags = np.zeros((m, 4), bool)
    detail = []
    for start in range(0, len(q), 128):
        t = q[start:start+128]
        refs, alt, good, fourth, typical = retrieve(a, t, sector, anchors)
        flags[t, :2] = np.column_stack(classify(b, t, refs, high, good))
        flags[t, 2:] = np.column_stack(classify(b, t, alt, high, good))
        detail.append((refs, alt, good, fourth, typical))
    record = dict(zip(("ref", "rewired", "trust", "fourth", "typical"),
                      (np.concatenate(x) for x in zip(*detail))))
    record.update(flags=flags, high=high)
    return record


def edit(j, active, sign):
    """Move selected empirical ranks toward one tail, then return to J14 units."""
    y = j.copy()
    if not active.any() or len(j) == 1 or np.ptp(j) == 0:
        return y
    ordered = np.sort(j)
    x = j[active]
    lo = np.searchsorted(ordered, x, side="left")
    hi = np.searchsorted(ordered, x, side="right") - 1
    p = (lo+hi)/(2.*(len(j)-1))
    idx = np.clip((p + sign*.2*p*(1-p))*(len(j)-1), 0, len(j)-1)
    y[active] = np.interp(idx, np.arange(len(j)), ordered)
    return y


def predict(j14, frames):
    """Matches blind19.features output. Cache/axis hashes must be checked by the host."""
    j = np.asarray(j14, dtype=np.float64)
    _require(j.ndim == 1 and j.size and np.isfinite(j).all(), "J14")
    _require(set(frames) == {4, 8, 12}, "layers")
    widths = {w: (len(j)-w)//(w//2)+1 for w in WIDTHS if len(j) >= w+23*(w//2)}
    for bank in frames.values():
        _require(bank.keys() == widths.keys(), "widths")
        for w, n in widths.items():
            z = bank[w]
            _require(z.dtype == np.float32 and z.shape == (n, 896) and np.isfinite(z).all(), "CLS")
            _require(np.any(z != 0, axis=1).all(), "zero CLS")
    flags = np.zeros((4, len(j)), bool)
    records = {}
    for w in widths:
        if len(j)//w < 48:
            continue
        rec = records[w] = masks(j, w, frames[8][w], frames[12][w])
        u = np.repeat(rec["flags"].T, w, axis=1)
        flags[:, :u.shape[1]] |= u
    # Shift the union to keep the EXACT count; controls may enter the margins.
    masks_by_arm = dict(zip(ARMS, [*flags, *np.roll(flags[:2], len(j)//2, axis=1)]))
    curves = {a: edit(j, masks_by_arm[a], -1 if a[0] == "R" else 1) for a in ARMS}
    return curves, masks_by_arm, records

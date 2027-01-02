"""D24 crop geometry and measurement controls. No labels or scored outputs."""
import numpy as np
from path24 import need
from inverse24 import cover, inverse

OFFSETS = {60: (0, 1, 2, 3), 30: (0, 1), 15: (0,)}


def plan():
    return [(w, p, t) for w, offsets in OFFSETS.items() for p in offsets
            for t in range(p, 121-w, w)]


def masked(images, first):
    """Mask central 9 of 15 consecutive columns. Input is a regular monochrome grid."""
    x = np.asarray(images)
    need(x.ndim == 3 and x.shape[1:] == (240, 240) and x.dtype.kind == "f"
         and np.all((0 <= x) & (x <= 1)) and 0 <= first <= 15*len(x)-15,
         "image or query")
    out = x.copy()
    for c in range(first+3, first+12):
        row, col = divmod(c, 15)
        out[row, :, col*16:(col+1)*16] = 1.
    return out


def observations(bank, widths=(60, 30, 15), hold=None):
    """bank[(w,offset,start)] = [15,30] FP32 g21; start relative to 120 crop."""
    need(hold is None or hold in OFFSETS[60], "held phase")
    need(widths in ((60,), (60, 30), (60, 30, 15)), "widths")
    coords, meta, raw = [], [], []
    for w, p, t in plan():
        if w not in widths:
            continue
        x = np.asarray(bank[w, p, t], float)
        need(x.shape == (15, 30) and np.isfinite(x).all(), "zoom descriptor")
        col = np.minimum(14, 240*np.arange(w)//(w-1)//16)
        for j in range(15):
            pts = np.flatnonzero(col == j)
            if len(pts):
                coords.append(t+pts)
                meta.append((w, p))
                raw.append(np.sqrt(np.mean(x[j, :15]**2)))
    a = cover(coords, 0, 120)
    wv, pv = np.asarray(meta).T
    test = (wv == 60) & (pv == (-1 if hold is None else hold))
    x = np.asarray(raw)
    y = np.zeros_like(x)
    for w in widths:
        ix = wv == w
        u = np.sort(x[ix & ~test])
        if np.ptp(u):
            y[ix] = (np.searchsorted(u, x[ix])+np.searchsorted(u, x[ix], "right"))/(2*len(u))
    return a[~test], y[~test], a[test], y[test]


def decode(bank, hold=None, widths=(60, 30, 15), steps=600):
    a, y, held, target = observations(bank, widths, hold)
    s, b = inverse(a, y, steps=steps)
    exposure = a.sum(0)
    direct = np.divide(a.T @ y, exposure, out=np.zeros(120), where=exposure > 0)
    return dict(spike=s, sustained=b, direct=direct, exposure=exposure,
                target=target, reconstructed=held @ (s+b), baseline=held @ direct)


def proposals(legal, f, start, crop_bank, mode="inverse"):
    """One original window. Supply the pinned public legal module, no file I/O.
    Return a priority list to pass to legal.choose after all windows are complete.
    """
    need(mode in ("inverse", "direct_gated", "direct") and start in f.starts,
         "readout")
    origin = min(max(0, start-30), f.length-120)
    complete = decode(crop_bank)
    hold = decode(crop_bank, hold=3)
    target = hold["target"]
    if not target.size:
        return []
    diff = np.abs(hold["reconstructed"]-target).mean()
    direct_diff = np.abs(hold["baseline"]-target).mean()
    if mode != "direct" and not diff < direct_diff:
        return []
    pick = "spike" if mode == "inverse" else "direct"
    sl = slice(start-origin, start-origin+61)
    s, h = complete[pick][sl], hold[pick][sl]
    b = complete["sustained"][sl]
    if not np.ptp(s):
        return []
    donors = {}
    for edit, bad, _ in legal.trace(f, start, s.tolist(), far=True):
        if not bad and edit.r is not None:
            donors.setdefault(edit.p, []).append(edit)
    selected = []
    for p in sorted(donors, key=lambda t: (-s[t-start], t)):
        if all(abs(p-e.p) >= 3 for e in selected):
            selected.append(min(donors[p], key=lambda e: (
                b[e.d-start], s[e.d-start], e.d)))
        if len(selected) == 2:
            break
    full_a = observations(crop_bank)[0]
    held_a = observations(crop_bank, hold=3)[0]
    approved = []
    for e in selected:
        i, j = e.p-start, e.d-start
        if not (s[i] > s[j] and h[i] > h[j] and b[j] <= np.median(b)):
            continue
        if any(np.count_nonzero(np.all(a[:, sl] == a[:, [e.p-origin]], axis=0)) != 1
               for a in (full_a, held_a)):
            continue
        approved.append(e)
    return approved

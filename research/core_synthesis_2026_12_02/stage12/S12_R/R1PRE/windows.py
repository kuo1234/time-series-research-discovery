"""Pure score-to-window rules. Each selection stores (absolute start, branch)."""
import numpy as np


def area(picks):
    gaps = np.diff(np.sort(picks[:, 0]))
    return 240 + int(np.minimum(gaps, 240).sum()), 1 + int((gaps > 240).sum())


def select(B, O, cut, tie="early", events=None):
    starts = np.arange(cut, len(B)//60*60 - 239, 60)
    if not len(starts) or B.ndim != 1 or O.shape != B.shape or cut <= 0:
        raise ValueError("invalid streams or empty candidate grid")
    k = (len(starts)+99)//100
    keys = (starts,)
    if tie == "late":
        keys = (-starts,)
    elif tie == "adverse":
        overlaps = (np.searchsorted(events[:, 0], starts+240)
                    - np.searchsorted(events[:, 1], starts, side="right"))
        keys = (starts, overlaps)
    elif tie != "early":
        raise ValueError(tie)
    prefix = O[:cut].astype(float)
    prefix = prefix[np.isfinite(prefix)]
    if len(prefix) and np.ptp(prefix):
        scale = np.ptp(np.quantile(prefix, [.25, .75])) or prefix.std() or 1.
        O = (O.astype(float)-np.median(prefix))/scale
    orders, masks = [], []
    for x in (B, O):
        values = np.lib.stride_tricks.sliding_window_view(x, 240)[starts].mean(1, dtype=float)
        valid = np.isfinite(values)
        order = np.lexsort((*keys, -values))
        orders.append(order[valid[order]])
        masks.append(valid)

    def allocate(n, gap, alternate=False):
        streams = list(map(iter, orders))
        blocked = np.zeros(len(starts), bool)
        out = []
        for j in range(n):
            first = j % 2
            for branch in ((first, 1-first) if alternate else (0,)):
                i = next((t for t in streams[branch] if not blocked[t]), None)
                if i is not None:
                    out.append((starts[i], branch))
                    blocked[max(0, i-gap+1):i+gap] = True
                    break
            else:
                raise ValueError("insufficient legal windows")
        return np.array(out)

    base = allocate(k, 2)
    u, r = area(base)
    picks = dict(B0=base, R1=allocate(k, 2, True), Q1=allocate(u//240, 8))
    for name in ("R1", "Q1"):
        a, b = area(picks[name])
        picks[name+"UR"] = picks[name] if a <= u and b <= r else base
    return picks, np.stack(masks)

"""V4 operators. CPU ranking uses float64 means on the actual point scores."""

import numpy as np

from design import candidates, require


def gray(z, starts, arm):
    windows = z[np.asarray(starts)[:, None] + np.arange(240)]
    values = np.floor(255 * np.clip(windows, 0, 1) + 0.5).astype(np.uint8)
    if arm == "V1":
        return np.broadcast_to(values[:, None, :], (len(values), 240, 240)).copy()
    require(arm in ("V4", "V4mask"), "grayscale arm")
    planes = np.concatenate(
        [values[:, None, :], values.reshape(-1, 4, 60).repeat(4, axis=2)], axis=1
    )
    if arm == "V4mask":
        planes[:, 0] = 128
    return planes.repeat(48, axis=1)


def render(z, starts, arm, xlib):
    if arm == "B0":
        yield from xlib.render(z, 240, starts)
        return
    if arm == "V3":
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        fig = Figure(figsize=(2.4, 0.48), dpi=100)
        canvas = FigureCanvasAgg(fig)
        ax = fig.add_axes([0, 0, 1, 1])
        (line,) = ax.plot(
            [],
            [],
            linestyle="-",
            linewidth=1,
            marker="*",
            markersize=0.1,
            color="black",
        )
        ax.set(ylim=(0, 1), xticks=[], yticks=[])
        ax.set_axis_off()
    for j in range(0, len(starts), 32):
        batch = starts[j : j + 32]
        if arm == "V3":
            im = np.empty((len(batch), 240, 240, 3), dtype=np.uint8)
            for i, s in enumerate(batch):
                for k, offset in enumerate([0, 0, 60, 120, 180]):
                    a = s + offset
                    b = a + (60 if k else 240)
                    line.set_data(np.arange(a, b, dtype=float), z[a:b])
                    ax.set_xlim(a, b - 1)
                    canvas.draw()
                    im[i, 48 * k : 48 * (k + 1)] = np.asarray(canvas.buffer_rgba())[
                        :, :, :3
                    ]
        else:
            im = gray(z, batch, arm)[:, :, :, None].repeat(3, axis=3)
        yield j, np.ascontiguousarray(im.transpose(0, 3, 1, 2), dtype=np.float32) / 255


def readout(grids, arm, device):
    """Same interpolation and row fraction as S7, with four independent strips."""
    import torch
    import torch.nn.functional as F

    require(arm in ("B0", "V1", "V3", "V4", "V4mask", "pano"), "readout")
    out = []
    for i in range(0, len(grids), 128):
        g = torch.as_tensor(
            grids[i : i + 128], device=device, dtype=torch.float32
        ).reshape(-1, 15, 15)
        if arm == "pano":
            g = g[:, :3]
        elif arm not in ("B0", "V1"):
            g = g[:, 3:].reshape(-1, 3, 15)
        height = g.shape[1] * 16
        image = F.interpolate(
            g[:, None], size=(height, 240), mode="bilinear", align_corners=False
        )[:, 0]
        v = torch.topk(image, height // 4, dim=1).values.mean(dim=1)
        if arm not in ("B0", "V1", "pano"):
            v = v.reshape(-1, 60, 4).mean(dim=2)
        out.append(v.reshape(-1, 240).cpu().numpy())
    return np.concatenate(out)


def stitch(v, t):
    """Covered region and upstream slope tail. v may be a diagnostic perturbation."""
    require(v.shape == (t // 60 - 3, 240), "stitch dimensions")
    y = np.zeros(t, dtype=np.float64)
    w = np.zeros(t, dtype=int)
    for i, values in enumerate(v):
        y[60 * i : 60 * i + 240] += values
        w[60 * i : 60 * i + 240] += 1
    end = t // 60 * 60
    y[:end] /= w[:end]
    y[end:] = y[end - 1] + (y[end - 1] - y[end - 2]) * np.arange(1, t - end + 1)
    return y


def transform(v, op, phase=0):
    bands = v.astype(float).reshape(-1, 4, 60)
    if op == "reverse":
        return bands[:, :, ::-1].reshape(-1, 240)
    if op == "swap":
        return np.roll(bands, -1, axis=1).reshape(-1, 240)
    if op == "split":
        require(0 <= phase < 60, "phase")
        for a, b in [(0, phase), (phase, 60)]:
            if b > a:
                bands[:, :, a:b] = bands[:, :, a:b].mean(axis=2, keepdims=True)
        return bands.reshape(-1, 240)
    require(op in (4, 12, 16, 20, 60), "coarsening")
    return bands.reshape(-1, 240 // op, op).mean(2).repeat(op, axis=1)


def select(y, cut, gap=120, grid=None):
    """Return candidate starts, scores, 1-based raw ranks, picks and blocker index.

    The blocker is the first selected candidate conflicting with this candidate.
    A lower rank with no blocker (-1) after filling the quota was never examined.
    """
    s = candidates(len(y), cut) if grid is None else np.asarray(grid)
    n = len(s)
    require(
        n > 0 and np.all(s >= cut) and s[-1] + 240 <= len(y) // 60 * 60,
        "candidate support",
    )
    k = (n + 99) // 100
    score = np.array([y[j : j + 240].mean(dtype=np.float64) for j in s])
    finite = np.isfinite(score)
    rank = np.zeros(n, dtype=int)
    order = np.lexsort((s, -np.where(finite, score, -np.inf)))[: finite.sum()]
    rank[order] = np.arange(1, len(order) + 1)
    block = np.full(n, -1, dtype=int)
    chosen = []
    for j in order:
        if len(chosen) == k:
            break
        for prev in chosen:
            if abs(s[prev] - s[j]) < gap:
                block[j] = prev
                break
        else:
            chosen.append(int(j))
    return s, score, rank, np.array(chosen, dtype=int), block


def union(starts):
    intervals = []
    for s in sorted(starts):
        if intervals and s <= intervals[-1][1]:
            intervals[-1][1] = s + 240
        else:
            intervals.append([s, s + 240])
    return intervals


def event_metrics(intervals, a, b):
    mid = (a + b - 1) // 2
    covered = sum(max(0, min(b, v) - max(a, u)) for u, v in intervals)
    return (
        int(covered > 0),
        int(any(u <= mid < v for u, v in intervals)),
        int(2 * covered >= b - a),
        covered / (b - a),
    )


def peak(y, a, b, cut):
    """Local maximum, nearest-event distance and tie count. Clip to test."""
    lo = max(cut, a - 120)
    values = y[lo : min(len(y), b + 120)]
    require(np.isfinite(values).all(), "peak support")
    t = lo + int(values.argmax())
    return t, max(a - t, 0, t - b + 1), int(np.sum(values == values.max()))


def trace_event(selection, a, b):
    """Use zero-based window indices, one-based ranks and seats. None = absent."""
    starts, _score, rank, picks, block = selection
    mid = (a + b - 1) // 2
    hits = (starts <= mid) & (mid < starts + 240)
    eligible = np.flatnonzero(hits & (rank > 0))
    order = eligible[np.argsort(rank[eligible])]
    seats = np.flatnonzero(hits[picks])
    best = int(order[0]) if len(order) else None
    conflicts = [(int(j), int(block[j])) for j in order if block[j] >= 0]
    return {
        "reachable": bool(hits.any()),
        "best": best,
        "raw_rank": int(rank[best]) if best is not None else None,
        "first_seat": int(seats[0]) + 1 if len(seats) else None,
        "conflicts": conflicts,
        "hit": bool(len(seats)),
    }


def trace_pair(y, cut, events):
    """Counterfactual on a single point series. Event order follows injection time."""
    require(len(events) == 2, "two intervals needed")
    result = {}
    for gap in (0, 120, 480):
        sel = select(y, cut, gap)
        starts = sel[0][sel[3]]
        require(len(starts) == 2, "pair needs two seats")
        traces = [trace_event(sel, a, b) for a, b in events]
        seat = [t["first_seat"] for t in traces]
        result[gap] = {
            "starts": starts.tolist(),
            "events": traces,
            "both": None not in seat,
            "shared_first": seat == [1, 1],
            "second_adds": int(seat.count(2)),
            "split": 1 in seat and 2 in seat,
        }
    for gap in (120, 480):
        for t, no_gap in zip(result[gap]["events"], result[0]["events"]):
            t["gap_delta"] = int(t["hit"]) - int(no_gap["hit"])
            if t["gap_delta"] < 0:
                require(t["conflicts"], "unexplained two-seat exclusion")
    return result

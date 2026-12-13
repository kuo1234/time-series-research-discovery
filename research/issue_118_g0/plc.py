"""DAYPSCI event-time pilot. No column associated with fault status is a feature."""

from bisect import bisect_right
from math import ceil

from common import SIGNALS
from graph import audit, edge_rows


def rises(x, col):
    return x.index[x[col].diff() == 1].tolist()


def calibrate(x):
    limits = {}
    for cmd, sensor in SIGNALS:
        starts, ends = rises(x, cmd), rises(x, sensor)
        assert len(starts) == len(ends) == 25 and all(j > i for i, j in zip(starts, ends))
        dt = [int(x.t[j] - x.t[i]) for i, j in zip(starts, ends)]
        limits[cmd] = 10 * ceil(max(dt) * 1.10 / 10)
    return limits


def episodes(starts, ends, reverse, target_high, t, limit):
    """Ignore already satisfied commands and censored tails.
    Collapse same-direction retries before response/expiry. Opposite actuation
    cancels a still outstanding request. Intervals end inclusively.
    """
    active = []
    skipped = {"high": 0, "cancelled": 0, "retry": 0, "tail": 0}
    for i in starts:
        if target_high[i]:
            skipped["high"] += 1
            continue
        deadline = t[i] + limit
        if active and t[i] <= t[active[-1]] + limit:
            p = active[-1]
            if bisect_right(ends, i) == bisect_right(ends, p) and bisect_right(
                reverse, i
            ) == bisect_right(reverse, p):
                skipped["retry"] += 1
                continue
        rev, end = bisect_right(reverse, i), bisect_right(ends, i)
        if (
            rev < len(reverse)
            and t[reverse[rev]] <= deadline
            and (end == len(ends) or reverse[rev] < ends[end])
        ):
            skipped["cancelled"] += 1
        elif deadline > t[-1]:
            skipped["tail"] += 1
        else:
            active.append(i)
    return active, skipped


def evaluate_inputs(x, limits, scale=1):
    res, t = [], x.t.tolist()
    for cmd, sensor in SIGNALS:
        limit = int(limits[cmd] * scale)
        starts, ends = rises(x, cmd), rises(x, sensor)
        reverse = rises(x, cmd[:-1] + ("m" if cmd[-1] == "p" else "p"))
        # If a sensor flips from low to high in the command's own scan,
        # ordering is ambiguous; treat the command as already satisfied.
        active, skipped = episodes(starts, ends, reverse, x[sensor].tolist(), t, limit)
        obs = [t[i] for i in ends]
        raw = [(t[i], t[i] + limit) for i in starts if t[i] + limit <= t[-1]]
        rawstats = audit(raw, obs, edge_rows(raw, obs))
        windows = [(t[i], t[i] + limit) for i in active]
        rows = edge_rows(windows, obs, lambda i, j, ends=ends, active=active: ends[j] > active[i])
        stat = audit(windows, obs, rows)
        res.append(
            {
                "cmd": cmd,
                "sensor": sensor,
                "limit": limit,
                "attempts": len(starts),
                "raw": rawstats,
                "skipped": skipped,
                "stats": stat,
                "ops": [
                    {
                        "row": i,
                        "begin": t[i],
                        "deadline": t[i] + limit,
                        "response": [obs[j] for j in row],
                    }
                    for i, row in zip(active, rows)
                ],
            }
        )
    return res

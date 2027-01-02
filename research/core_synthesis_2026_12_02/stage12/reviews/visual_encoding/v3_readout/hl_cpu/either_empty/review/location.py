"""Error-distance diagnostic inside original intervals. No changes to hit definitions."""

import numpy as np
import pandas as pd
from scipy.special import ndtri

from points import (
    EE,
    args_for_run,
    ew,
    intervals,
    load_archive,
    method,
    peaks,
    standard,
)


def evaluate(args):
    rows = []
    for m, p, y, _, _ in load_archive(args.archive, args.points, args.data):
        f = len(y) // 100
        h, l, o, b = [p[k] for k in ("H", "L", "ORIG", "B0")]
        s = ew(h, f)
        ix = intervals(standard(s) > ndtri(0.9))
        keep = method.select(ix, s, h, l)[0][EE]
        orig = intervals(standard(ew(o, f)) > ndtri(0.9))
        mix = standard(ew(o, f) + ew(o[::-1], f)[::-1]) + standard(
            ew(b, f) + ew(b[::-1], f)[::-1]
        )
        fused = intervals(standard(mix) > ndtri(0.9))
        truth = intervals(y)
        for name, edges, vec in [
            ("ORIG_raw", orig, o),
            ("P", ix, l),
            (EE, ix[keep], l),
            ("both_ORIG+B0_mark_B0", fused, b),
        ]:
            marks = peaks(vec, edges)
            left, right = edges.T
            for a, z in truth:
                if z - a > 60:
                    continue
                same = marks[(left < z) & (a < right)]
                gap = min((max(a - i, i - z + 1, 0) for i in same), default=np.inf)
                rows.append(
                    [
                        m["cohort"],
                        m["source"],
                        name,
                        "one" if z - a == 1 else "two60",
                        int(len(same) > 0),
                        *[int(gap <= k) for k in (0, 1, 4, 8, 16, 60)],
                    ]
                )
    df = pd.DataFrame(
        rows,
        columns=[
            "cohort",
            "source",
            "method",
            "scope",
            "covered",
            "exact",
            "d1",
            "d4",
            "d8",
            "d16",
            "d60",
        ],
    )
    df.groupby(["cohort", "source", "method", "scope"]).sum().to_csv(
        args.out / "distance.csv"
    )
    print(df.groupby(["cohort", "scope", "method"]).sum(numeric_only=True).to_string())


if __name__ == "__main__":
    evaluate(args_for_run())

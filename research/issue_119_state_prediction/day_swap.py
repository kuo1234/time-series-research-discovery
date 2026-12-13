"""Post hoc order probe. Swap existing feature vectors, never PLC signals or labels.

Create every adjacent counterfactual before applying eligibility by part. Each
swap starts from the unmodified batch. Cases share observations, so they are
descriptive probes and not independent physical trials.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from io_data import day_files, motions, read_day
from model import ALL, ARMS, Bank, thresholds


def probe():
    paths = day_files()
    train = motions(read_day(paths[0]))[0]
    bank = Bank(train[:100], 6, 0.05)
    q = thresholds(bank.predict(train)["score"][100:])
    batches = []
    for batch, path in enumerate(paths[1:], 2):
        x, rows, _ = motions(read_day(path))
        original = bank.predict(x)["score"]
        values = []
        # Exclude the reset step itself and require a next step to measure spillover.
        for i in range(1, len(x) - 2):
            y = x.copy()
            y[[i, i + 1]] = x[[i + 1, i]]
            changed = bank.predict(y)["score"][i : i + 3]
            before = original[i : i + 3]
            np.testing.assert_allclose(changed[:, 3], before[[1, 0, 2], 3], rtol=0, atol=1e-12)
            values.append((i, before > q, changed > q))
        batches.append((batch, path, rows, values))
    return batches


def evaluate(batches, dest):
    records = []
    for batch, path, rows, values in batches:
        df = read_day(path, True)
        part = df.part_id.to_numpy()[rows]
        codes = df.groupby("part_id").anomaly.max()
        for i, regular, swap in values:
            # Uninjected workpieces only. Keep both endpoints and recovery
            # within the same workpiece. No fault label enters the scores.
            p = part[i]
            if not (p > 0 and codes[p] == 0 and (part[i : i + 3] == p).all()):
                continue
            for j, m in enumerate(ALL):
                old = regular[:2, j].any()
                new = swap[:2, j].any()
                records.append(
                    {
                        "batch": batch,
                        "part": p,
                        "model": m,
                        "base": old,
                        "swap": new,
                        "new_hit": (not old and new),
                        "lost_hit": (old and not new),
                        "extra_next": (not regular[2, j] and swap[2, j]),
                    }
                )
    r = pd.DataFrame(records)
    totals = r.groupby("model").agg(
        pairs=("base", "size"),
        base=("base", "sum"),
        swap=("swap", "sum"),
        new_hit=("new_hit", "sum"),
        lost_hit=("lost_hit", "sum"),
        extra_next=("extra_next", "sum"),
    )
    totals["parts"] = len(r[["batch", "part"]].drop_duplicates())
    totals.loc["shuffle_mean"] = totals.loc[ALL[len(ARMS) :]].mean()
    dest.mkdir(parents=True, exist_ok=True)
    totals.to_csv(dest / "day_counterfactual.csv", float_format="%.5f")
    print(totals.to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dest", type=Path, default=Path("out119/results"))
    evaluate(probe(), p.parse_args().dest)

"""Cross view and index on subsets with both token caches. Audit spot scoring."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from spot import selected
from verify import cohort, ev, sg, trial


def main(a):
    eu = trial.load_eu(a.evaluator)
    import multiscale as ms

    def items():
        for m, _, y in selected():
            yield m, y, sg.read(a.spot, m)

    tables, detail = ev.tables(items(), eu, {"spot": cohort.FAMILIES})
    assert len(detail) == 48 * 20 * 3
    source = pd.read_csv(a.sample / "source_scores.csv").set_index(["source", "arm"])
    ref = tables["by_source"].set_index(["source", "arm"])
    keys = source.index.intersection(ref.index)
    assert len(keys) >= 4 * 12
    np.testing.assert_allclose(
        source.loc[keys, "F1max"], ref.loc[keys, "F1max"], atol=1e-9
    )
    print("Checked 2880 spot settings against the original evaluator")

    rows = []
    for scope, src, cache in [
        ("spot", items(), a.spot),
        ("pilot", ev.real_items(a.data, a.archive, a.vectors, sg.PILOT), a.pilot),
    ]:
        for m, y, v in src:
            truth = trial.intervals(y)
            u = ms.run(cache / (m["key"] + "_full.npy"), m, "full", eu)
            for arm, score in [
                ("A", v["A"]),
                ("A_cpu", u["full_MS"]),
                ("A00", u["full_zero"]),
                ("B", v["B"]),
                ("B00", v["B00"]),
            ]:
                for alpha, bounds, counts, _ in ev.detect(eu, score, truth):
                    rows.append([scope, m["source"], arm, alpha, *counts])
    keys = ["scope", "source", "arm", "alpha"]
    d = pd.DataFrame(rows, columns=keys + ["TP", "FP", "FN"])
    assert len(d) == (48 + 11) * 5 * 3
    scores = trial.score(d.groupby(keys, as_index=False).sum())
    trial.save(scores, a.output)
    print(scores.groupby(keys[:-1]).F1.max().groupby(["scope", "arm"]).mean())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in [
        "evaluator",
        "spot",
        "sample",
        "data",
        "archive",
        "vectors",
        "pilot",
        "output",
    ]:
        p.add_argument(k, type=Path)
    main(p.parse_args())

"""Additional offline, post-hoc CPU checks. Never move a detection to credit a mark."""

import argparse
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri

from verify import ALPHA, ROOT, ZIP_SHA, digest, packed


def detect(score, alpha):
    raw = pd.Series(score, dtype=float)
    span = max(1, int(len(raw) * 0.01))
    smooth = raw.ewm(span=span).mean().to_numpy()
    thresh = smooth.mean() + ndtri(1 - alpha) * smooth.std()
    edges = np.flatnonzero(np.diff(np.r_[0, (smooth > thresh).astype(int), 0])).reshape(
        -1, 2
    )
    reverse = raw.iloc[::-1].ewm(span=span).mean().to_numpy()[::-1]
    return edges, smooth, (smooth + reverse) * 0.5, span


def counts(truth, edges, marks):
    a, b = truth.T
    u, v = edges.T
    # All arrays in this file use right-open coordinates.
    pairs = (a[:, None] < v) & (b[:, None] > u)
    hit = pairs.any(axis=1)
    totals = {
        "TP": int(pairs.sum()),
        "FP": int((~pairs.any(axis=0)).sum()),
        "FN": int((~hit).sum()),
    }
    flags = {}
    for k, p in marks.items():
        p = np.asarray(p, dtype=int)
        assert (u <= p).all() and (p < v).all() and len(p) == len(u)
        flags[k] = ((a[:, None] <= p) & (b[:, None] > p)).any(1)
        assert (flags[k] <= hit).all()
    return totals, hit, flags


def inspect(header, truth, signals, alpha):
    data, diagnostics, individual = [], [], []
    a, b = truth.T
    w = b - a
    for arm, vec in signals.items():
        edges, smooth, sym, span = detect(vec, alpha)
        choices = {
            k: []
            for k in ["ewma", "raw", "raw16", "local", "local16", "symmetric", "lag"]
        }
        for l, r in edges:
            p = l + np.argmax(smooth[l:r])
            u, v = max(l, p - 16), min(r, p + 17)
            choices["ewma"].append(p)
            choices["raw"].append(l + np.argmax(vec[l:r]))
            choices["raw16"].append(u + np.argmax(vec[u:v]))
            choices["local"].append(l + np.argmax(signals["L"][l:r]))
            choices["local16"].append(u + np.argmax(signals["L"][u:v]))
            choices["symmetric"].append(l + np.argmax(sym[l:r]))
            choices["lag"].append(max(l, p - (span - 1) // 2))
        totals, hit, flags = counts(truth, edges, choices)
        info = {**header, "arm": arm, "alpha": alpha}
        data.append({**info, **totals})
        for i in range(len(w)):
            individual.append(
                {**info, "event": i, "hit": int(hit[i]), "peak": int(flags["ewma"][i])}
            )
        for name, mask in [
            ("one", w == 1),
            ("two60", (w > 1) & (w <= 60)),
            ("long", w > 60),
        ]:
            if not mask.any():
                continue
            for method, found in flags.items():
                standard = flags["ewma"]
                diagnostics.append(
                    {
                        **info,
                        "scope": name,
                        "mark": method,
                        "events": mask.sum(),
                        "hit": (mask & hit).sum(),
                        "exact": (mask & found).sum(),
                        "lost": (mask & ~found & standard).sum(),
                        "gained": (mask & found & ~standard).sum(),
                    }
                )
    return data, diagnostics, individual


def development(root):
    pack = packed(root)
    for cohort in ["random40", "pilot16"]:
        folder = pack / cohort
        records = json.loads((folder / "sample.json").read_text())
        if cohort == "random40":
            events = json.loads((folder / "events.json").read_text())
        else:
            records = sorted(records, key=lambda r: r["views"])
        for i, r in enumerate(records, 1):
            key = digest(r["id"].encode())[:24]
            stem = key if cohort == "random40" else f"pilot_{i:02d}"
            x = np.load(folder / "points" / (stem + "_V3.npy"), allow_pickle=False)
            assert x.shape == (r["T"],) and np.isfinite(x).all()
            ev = (
                events[r["id"]]["events"]
                if cohort == "random40"
                else [(r["a"], r["b"])]
            )
            ix = np.asarray(ev, dtype=int).reshape(-1, 2) - r["cut"]
            score = x[r["cut"] :]
            assert (
                (ix >= 0).all()
                and (ix[:, 1] <= len(score)).all()
                and (ix[:, 1] > ix[:, 0]).all()
            )
            yield {"key": key, "dataset": cohort}, ix, {"L": score}


def lab(base, work):
    base, work = base.resolve(), work.resolve()
    sys.path[:0] = [str(base / "pin"), str(base)]
    sys.path.insert(0, str(ROOT))
    import inventory as src
    from lab_run import cached, truth_for

    z = work / "v3_readout.zip"
    assert digest(z.read_bytes()) == ZIP_SHA
    with zipfile.ZipFile(z) as bundle:
        m = json.loads(bundle.read("manifest.json"))
        hashes = pd.read_csv(io.BytesIO(bundle.read("hashes.csv"))).set_index("key")
    for name, value in m["design"]["inputs"].items():
        assert digest((base / name).read_bytes()) == value
    assert digest(Path(src.gp.__file__).read_bytes()) == m["design"]["label_code"]
    inv = pd.read_csv(base / "inventory.csv")
    old = pd.read_csv(base / "series.csv").set_index(["series", "arm"])
    inv["key"] = inv.series.map(lambda s: digest(s.encode())[:24])
    for r in inv.itertuples():
        p, receipt = cached(work, r, old)
        assert receipt["sha"] == hashes.at[r.key, "sha"]
        truth = np.asarray(truth_for(r, src), dtype=int).reshape(-1, 2) + [0, 1]
        # Extra blends of saved points, not the original pre-stitch operation.
        for ratio in [0.25, 0.5, 0.75]:
            p["post" + str(int(100 * ratio))] = (
                (1 - ratio) * p["L"].astype(float) + ratio * p["G"].astype(float)
            ).astype("f")
        yield {"key": r.key, "dataset": r.dataset}, truth, p


def check_lab(work, rows, bits):
    with zipfile.ZipFile(work / "v3_readout.zip") as z:
        s = pd.read_csv(io.BytesIO(z.read("series.csv")))
        e = pd.read_csv(io.BytesIO(z.read("events.csv")))
    for arm in "LGHS":
        a, b = [
            v[v.arm == arm].set_index(["key", "alpha"]).sort_index() for v in [rows, s]
        ]
        for k in ["TP", "FP", "FN"]:
            pd.testing.assert_series_equal(a[k], b[k], check_dtype=False)
        x = bits[bits.arm == arm].set_index(["key", "alpha", "event"]).sort_index()
        y = e.set_index(["key", "alpha", "event"]).sort_index()
        for k in ["hit", "peak"]:
            pd.testing.assert_series_equal(
                x[k], y[arm + "_" + k], check_names=False, check_dtype=False
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dev", type=Path)
    mode.add_argument("--lab", nargs=2, type=Path, metavar=("PAPER", "WORK"))
    args = parser.parse_args()
    series, marks, bits = [], [], []
    for meta, truth, signals in development(args.dev) if args.dev else lab(*args.lab):
        for alpha in ALPHA:
            s, m, b = inspect(meta, truth, signals, alpha)
            series.extend(s)
            marks.extend(m)
            bits.extend(b)
    series, marks = pd.DataFrame(series), pd.DataFrame(marks)
    if args.lab:
        check_lab(args.lab[1], series, pd.DataFrame(bits))
    else:
        assert series.key.nunique() == 56 and len(bits) == (1723 + 16) * 3
    grouping = ["dataset", "arm", "alpha", "scope", "mark"]
    reduced = marks.groupby(grouping, as_index=False)[
        ["events", "hit", "exact", "gained", "lost"]
    ].sum()
    args.out.mkdir(exist_ok=False)
    reduced.to_csv(args.out / "peaks.csv", index=False)
    if args.lab:
        series.to_csv(args.out / "counts.csv", index=False)
        marks.to_csv(args.out / "paired_marks.csv", index=False)
    else:
        # Count series that improve or worsen, to identify concentrated effects.
        ids = marks.assign(
            better=marks.gained > marks.lost, worse=marks.gained < marks.lost
        )
        ids.groupby(grouping)[["better", "worse"]].sum().assign(
            ids=marks.groupby(grouping).size()
        ).to_csv(args.out / "series.csv")
    print("verified", series.key.nunique(), "series")


if __name__ == "__main__":
    assert __debug__
    main()

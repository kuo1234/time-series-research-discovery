"""Rebuild ViT4TS event metrics and check the separate PAPER11 point-mark return."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

DIGESTS = {
    "series.csv": "93d91dea05ae0cb705ec28c8c92ebe599890c44acaae0225c64dfbbec8e8e934",
    "matches.csv": "9095cfb8f99ff20963439cddbad1072ab0b51d564dbcee90094cfcca974d8a8b",
    "inventory.csv": "c9cbfce4481ae77c1614cf75ed9f4e41c42460cb7e27ba08080ed2964dfac11c",
    "alpha.csv": "94dfe75b92b5ed61c9144da5b1822374b02d97e98d66c5030eb2490c208027c3",
    "contrasts.csv": "23319622cc6a88206853fd2208c473043cec9bb08dc6d5eba03201c08fbf26e8",
    "paper_refine.csv": "87dccfa0251ad5bf35a65b48881e4a1e9b8140c2faca8a4eef7ea92c6a75c742",
}
ARMS = ["ORIG", "B0", "V3"]
ALPHAS = [0.1, 0.01, 0.001]
COUNTS = ["TP", "FP", "FN"]
YAHOO = ["A1", "A2", "A3", "A4"]


def read(path, usecols=None):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGESTS[path.name]:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return pd.read_csv(path, usecols=usecols, float_precision="round_trip")


def verify_marks(r, inv, matches):
    # Validate the complete return before restricting analysis to B0 and V3.
    assert len(inv) == inv.series.nunique() == inv.key.nunique() == 492
    assert len(matches) == 71 and matches <= set(inv.series)
    idx = ["key", "policy", "arm", "scope"]
    expected = pd.MultiIndex.from_product(
        [inv.key, ["mean", "excess"], ["B0", "V3", "V4"], ["one", "two60", "short"]],
        names=idx,
    )
    actual = r.set_index(idx, verify_integrity=True)
    assert actual.index.sort_values().equals(expected.sort_values())
    ref = inv.set_index("key").loc[r.key].reset_index()
    assert r.dataset.equals(ref.dataset)
    assert r.overlap.eq(ref.series.isin(matches).astype(int)).all()
    fields = ["exact", "near", "seen", "events"]
    counts = r[fields].to_numpy()
    assert counts.dtype.kind == "i" and (counts >= 0).all()
    assert (np.diff(counts, axis=1) >= 0).all() and r.events.le(ref.events).all()
    assert r.groupby(["key", "scope"]).events.nunique().eq(1).all()
    assert r.groupby(["key", "policy", "scope"]).seen.nunique().eq(1).all()
    by_width = actual[fields].unstack("scope").swaplevel(axis=1)
    pd.testing.assert_frame_equal(
        by_width["short"], by_width["one"] + by_width["two60"]
    )


def marks(r):
    a, b = [
        r[r.arm == arm].set_index(["key", "policy", "scope"]).sort_index()
        for arm in ["B0", "V3"]
    ]
    t = a[["dataset", "overlap", "events", "seen"]].copy()
    for field in ["exact", "near"]:
        t["B0_" + field] = a[field]
        t["refined_" + field] = b[field]
        t["ids_gain_" + field] = (b[field] > a[field]).astype(int)
        t["ids_loss_" + field] = (b[field] < a[field]).astype(int)
    t = t[t.events > 0].reset_index()
    t["ids"] = 1
    cols = t.columns.difference(
        ["key", "policy", "scope", "dataset", "overlap"], sort=False
    ).tolist()
    groups = {
        "all": t,
        "known": t[t.overlap == 1],
        "unmatched": t[t.overlap == 0],
        "non_Yahoo": t[~t.dataset.isin(YAHOO)],
        "exA2": t[t.dataset != "A2"],
    }
    for ds, g in t.groupby("dataset"):
        groups[ds] = g
    return pd.concat(
        {key: q.groupby(["policy", "scope"])[cols].sum() for key, q in groups.items()},
        names=["subset"],
    ).reset_index()


def f1(counts):
    tp, fp, fn = np.moveaxis(counts, -1, 0)
    den = 2 * tp + fp + fn
    return np.divide(2 * tp, den, out=np.zeros_like(den, dtype=float), where=den > 0)


def counts_by_id(base, inv):
    cols = [c + str(i) for i in range(3) for c in COUNTS]
    s = read(base / "series.csv", ["dataset", "series", "arm", "events", *cols])
    ix = pd.MultiIndex.from_product([inv.series, ARMS], names=["series", "arm"])
    s = s.set_index(["series", "arm"], verify_integrity=True).loc[ix]
    for col in ["dataset", "events"]:
        np.testing.assert_array_equal(s[col], np.repeat(inv[col], len(ARMS)))
    x = s[cols].to_numpy().reshape(len(inv), len(ARMS), 3, 3)
    assert x.dtype.kind == "i" and (x >= 0).all()
    events = inv.events.to_numpy()[:, None, None]
    assert (x[..., 2] <= events).all() and (x[..., 0] + x[..., 2] >= events).all()
    return x


def by_alpha(x, inv):
    rows = []
    for ds, g in inv.groupby("dataset", sort=False):
        raw = x[g.index]
        totals = raw.sum(axis=0)
        values = f1(totals)
        for i, arm in enumerate(ARMS):
            for j, alpha in enumerate(ALPHAS):
                tp, fp, fn = totals[i, j]
                rows.append(
                    {
                        "dataset": ds,
                        "arm": arm,
                        "alpha": alpha,
                        "TP": tp,
                        "FP": fp,
                        "FN": fn,
                        "precision": tp / (tp + fp) if tp + fp else np.nan,
                        "recall": tp / (tp + fn),
                        "F1": values[i, j],
                        "best_F1": (j == values[i].argmax()),
                    }
                )
    return pd.DataFrame(rows)


def compare(a, base, inv):
    ref = read(base / "alpha.csv")
    ref = ref.loc[ref.arm.isin(ARMS), a.columns.intersection(ref.columns)]
    keys = ["dataset", "arm", "alpha"]
    pd.testing.assert_frame_equal(
        a[ref.columns].set_index(keys).sort_index(),
        ref.set_index(keys).sort_index(),
        atol=1e-14,
        rtol=0,
    )
    pub = pd.read_csv(Path(__file__).with_name("published.csv"))
    best = pub.groupby("dataset").paper_F1.max()
    np.testing.assert_allclose(best.loc[inv.dataset], inv.paper, atol=0, rtol=0)
    data = a[a.arm == "ORIG"].merge(pub, on=["dataset", "alpha"], validate="1:1")
    assert len(data) == 33
    for k in ["precision", "recall", "F1"]:
        data[k + "_match"] = (data[k] - data["paper_" + k]).abs() <= 0.0005 + 1e-14
    ok = data[["precision_match", "recall_match", "F1_match"]].to_numpy()
    assert (ok == (data.dataset != "A4").to_numpy()[:, None]).all()
    return data


def errors(x, inv):
    """Disentangle changes in matched labels from repeated overlap pairs."""
    rows = []
    subsets = [(ds, g) for ds, g in inv.groupby("dataset", sort=False)]
    subsets += [("ALL", inv), ("exA3", inv[inv.dataset != "A3"])]
    for ds, g in subsets:
        for j, alpha in enumerate(ALPHAS):
            c = x[g.index, :, j, :]
            v3 = c[:, 2]
            for i in [0, 1]:
                fp_diff = v3[:, 1] - c[:, i, 1]
                tp, fp, fn = (v3 - c[:, i]).sum(axis=0)
                rows.append(
                    {
                        "dataset": ds,
                        "alpha": alpha,
                        "right": ARMS[i],
                        "ids": len(g),
                        "more_FP": int((fp_diff > 0).sum()),
                        "less_FP": int((fp_diff < 0).sum()),
                        "delta_TP": tp,
                        "delta_FP": fp,
                        "delta_FN": fn,
                        "delta_matched": -fn,
                        "delta_extra_pairs": tp + fn,
                    }
                )
    return pd.DataFrame(rows)


def sensitivity(x, inv, known):
    rng = np.random.default_rng(20261219)
    groups = {}
    for ds, g in inv.groupby("dataset", sort=False):
        n = len(g)
        picks = rng.integers(n, size=(10000, n))
        weights = np.zeros((10001, n), dtype=np.int64)
        weights[0] = 1
        np.add.at(weights[1:], (np.arange(10000)[:, None], picks), 1)
        total = weights @ x[g.index].reshape(n, -1)
        groups[ds] = f1(total.reshape(len(weights), len(ARMS), 3, 3)).max(axis=2)
    parts = {
        "ALL": list(groups),
        "exA4": [k for k in groups if k != "A4"],
        "Yahoo": YAHOO,
        "non_Yahoo": [k for k in groups if k not in YAHOO],
        "non_Yahoo_exArt": [k for k in groups if k not in YAHOO + ["Art"]],
    }
    scores = {
        k: np.mean([groups[d] for d in datasets], axis=0)
        for k, datasets in parts.items()
    }
    # Same F1 estimand after removing known matches. No independence claim.
    rest = inv[~inv.series.isin(known)]
    assert len(rest) == 421 and rest.dataset.nunique() == 11
    for label, part in [
        ("unmatched", rest),
        ("unmatched_exArt", rest[rest.dataset != "Art"]),
    ]:
        scores[label] = np.mean(
            [
                f1(x[g.index].sum(axis=0)).max(axis=1)
                for _, g in part.groupby("dataset")
            ],
            axis=0,
        )[None, :]
    rows = []
    for subset, v in {**groups, **scores}.items():
        for i in [0, 1]:
            d = v[:, 2] - v[:, i]
            lo, hi = (
                np.quantile(d[1:], [0.025, 0.975]) if len(d) > 1 else [np.nan, np.nan]
            )
            rows.append(
                {
                    "dataset": subset,
                    "right": ARMS[i],
                    "V3": v[0, 2],
                    "baseline": v[0, i],
                    "delta": d[0],
                    "lo": lo,
                    "hi": hi,
                }
            )
    return pd.DataFrame(rows)


def verify_deltas(results, base):
    ref = read(base / "contrasts.csv")
    ref = ref[(ref.left == "V3") & (ref.metric == "F1")]
    check = ref.merge(results, on=["dataset", "right"], validate="1:1")
    assert len(check) == 26
    for k in ["delta", "lo", "hi"]:
        np.testing.assert_allclose(check[k + "_x"], check[k + "_y"], atol=1e-13, rtol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paper11", type=Path)
    parser.add_argument("return_csv", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    base = args.paper11
    inv = read(base / "inventory.csv")
    inv["key"] = inv.series.map(lambda s: hashlib.sha256(s.encode()).hexdigest()[:24])
    known = set(read(base / "matches.csv").series)
    r = read(args.return_csv)
    verify_marks(r, inv, known)
    x = counts_by_id(base, inv)
    a = by_alpha(x, inv)
    cross = compare(a, base, inv)
    deltas = sensitivity(x, inv, known)
    verify_deltas(deltas, base)
    best = a[a.best_F1].groupby("arm").F1.agg(["mean", lambda v: v.std(ddof=0)])
    best.columns = ["F1_max", "sd"]
    fixed = a.groupby(["arm", "alpha"])
    by_threshold = fixed[["precision", "recall", "F1"]].mean().join(fixed[COUNTS].sum())
    by_threshold["n_precision"] = fixed.precision.count()
    outputs = {
        "per_alpha": a,
        "paper_check": cross,
        "f1_max": best.reset_index(),
        "fixed_alpha": by_threshold.reset_index(),
        "contrasts": deltas,
        "marks": marks(r),
        "errors": errors(x, inv),
    }
    args.out.mkdir(parents=True, exist_ok=False)
    for name, frame in outputs.items():
        frame.to_csv(args.out / (name + ".csv"), index=False, float_format="%.10f")
    print(f"Verified {len(r)} rows, {len(a)} threshold groups and 26 contrasts.")
    print(best)
    print(cross.filter(like="_match").sum())


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    main()

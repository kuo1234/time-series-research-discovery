"""Rebuild aggregate statistics, not raw PAPER11 predictions."""

import json

import numpy as np
import pandas as pd

from replay import STAGE, args, cost, interval, read

RATES = ["mid", "cross", "U", "R"]
ARMS = ["ORIG", "B0", "V3", "V4"]
ROOT = STAGE.parents[1] / "vlm4ts_o1_temporal_scale"


def ratio(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b != 0)


def check_orig(d):
    old = pd.concat(
        [
            read(ROOT / name)
            for name in [
                "baseline_audit/results/paper_f1_pooled_per_alpha.csv",
                "e_expand/results/ex_pooled_per_alpha.csv",
            ]
        ]
    )
    orig = d[d.arm == "ORIG"]
    for dataset, q in orig.groupby("name"):
        for j, a in enumerate([0.1, 0.01, 0.001]):
            r = old[
                (old.dataset == dataset) & (old.method == "ORIG") & (old.alpha == a)
            ]
            assert len(r)
            assert (
                r[["repo_tp", "repo_fp", "repo_fn"]].to_numpy()
                == q[[f"TP{j}", f"FP{j}", f"FN{j}"]].sum().to_numpy()
            ).all()
    one = read(ROOT / "e_confirm/results/ec_per_series.csv")
    two = read(ROOT / "e_expand/results/ex_per_series.csv")
    old = pd.concat(
        [
            one.set_index("series")["VUS|ORIG|raw"],
            two[two.group == "P"].set_index("series")["VUS|ORIG"],
        ]
    )
    np.testing.assert_allclose(
        orig.vus, old.loc[orig.series], atol=0.00000501, rtol=0, equal_nan=True
    )


def validate(p, inv, d, r):
    assert len(d) == 1968 and len(r) == 5904 and len(inv) == inv.series.nunique() == 492
    assert inv.events.sum() == 2349 and (inv.events == 0).sum() == 4
    assert (
        not d.duplicated(["series", "arm"]).any()
        and not r.duplicated(["series", "method"]).any()
    )
    meta = inv.set_index("series")
    for table in (d, r):
        for z in table.itertuples():
            t = meta.at[z.series, "T"]
            k = (t // 60 - 3 + 99) // 100
            picks = np.array(json.loads(z.starts))
            assert (
                len(picks) == k == z.K
                and np.all(picks % 60 == 0)
                and picks.min() >= 0
                and picks.max() + 240 <= t
            )
            assert (np.diff(np.sort(picks)) >= 120).all() and cost(picks) == (z.U, z.R)
            assert (
                0
                <= z.mid_hits
                <= z.cross_hits
                <= z.events
                == meta.at[z.series, "events"]
            )
            if z.events:
                np.testing.assert_allclose(
                    [z.mid, z.cross],
                    np.array([z.mid_hits, z.cross_hits]) / z.events,
                    atol=1e-12,
                )
            else:
                assert np.isnan(z.mid) and np.isnan(z.cross)
    assert (d.cut == 0).all() and (d.events.eq(0) == d.vus.isna()).all()
    base = d.set_index(["series", "arm"])
    for a in ARMS:
        m = r[r.method == a + "+mean"].set_index("series")
        b = base.xs(a, level=1).loc[m.index]
        for j in ["mid_hits", "cross_hits", "U", "R"]:
            np.testing.assert_array_equal(b[j], m[j])
        assert b.starts.map(json.loads).tolist() == m.starts.map(json.loads).tolist()
    check_orig(d)


def frame(q, w, counts):
    metrics = (["vus"] if counts else []) + RATES
    vals = q[metrics].to_numpy()
    means = w @ np.nan_to_num(vals) / (w @ np.isfinite(vals).astype(float))
    record = dict(zip(metrics, means.T))
    if counts:
        tp, fp, fn = (
            q[[f"{key}{j}" for j in range(3)]].to_numpy(float)
            for key in ["TP", "FP", "FN"]
        )
        den = 2 * tp + fp + fn
        F = ratio(2 * (w @ tp), w @ den)
        record["F1"] = F.max(1)
        record["F1eq"] = ((w @ ratio(2 * tp, den)) / len(q)).max(1)
        for k in range(3):
            record[f"alpha{k}"] = F[:, k]
        # Diagnostic only. Hold FP and FN fixed, count each covered truth just once.
        unique = q.events.to_numpy()[:, None] - fn
        assert (unique >= 0).all() and (tp >= unique).all()
        record["unique_proxy"] = ratio(
            2 * (w @ unique), w @ (2 * unique + fp + fn)
        ).max(1)
        record["surplus"] = (tp - unique).sum(0)[F[0].argmax()] + np.zeros(len(w))
    return record


def evaluate(table, col, meta, rng, boot=True):
    data = {}
    for ds, g in meta.groupby("dataset", sort=False):
        n = len(g)
        w = np.ones((10001 if boot else 1, n))
        if boot:
            idx = rng.integers(n, size=(10000, n))
            w[1:] = np.stack([np.bincount(a, minlength=n) for a in idx])
        for method, f in table[table.dataset == ds].groupby(col):
            q = f.set_index("series").loc[g.series]
            for metric, values in frame(q, w, col == "arm").items():
                data[ds, method, metric] = values
    for method, metric in {(k[1], k[2]) for k in data}:
        for scope in ["ALL", "exA4"]:
            data[scope, method, metric] = np.mean(
                [
                    data[d, method, metric]
                    for d in meta.dataset.unique()
                    if scope == "ALL" or d != "A4"
                ],
                axis=0,
            )
    return data


def check_summary(p, data, prefix):
    for r in read(p / (prefix + "estimates.csv")).to_dict("records"):
        ds = r.pop("dataset")
        arm = r.pop("method" if prefix else "arm")
        for k, v in r.items():
            np.testing.assert_allclose(data[ds, arm, k][0], v, atol=1e-10)
    dif = read(p / (prefix + "contrasts.csv"))
    for v in dif.itertuples():
        delta = data[v.dataset, v.left, v.metric] - data[v.dataset, v.right, v.metric]
        np.testing.assert_allclose(
            np.r_[delta[0], interval(delta[1:])], [v.delta, v.lo, v.hi], atol=1e-10
        )
    print("checked", prefix or "base", len(dif), "estimates with paired intervals")


def run(root, z, out):
    p = z / "paper11"
    d = read(p / "series.csv")
    meta = read(p / "inventory.csv")
    r = read(p / "rank_series.csv")
    validate(p, meta, d, r)
    matches = read(p / "matches.csv")
    assert set(d[d.dev.notna()].series) == set(matches.series)
    assert matches.dev.nunique() == 69 and matches.series.nunique() == 71
    a = evaluate(d, "arm", meta, np.random.default_rng(20261219))
    b = evaluate(r, "method", meta, np.random.default_rng(20261219))
    check_summary(p, a, "")
    check_summary(p, b, "rank_")
    groups = meta.dataset.unique()
    clean = meta[~meta.series.isin(matches.series)]
    assert clean.dataset.nunique() == 11
    reduced = evaluate(d, "arm", clean, None, False)
    unique = evaluate(d, "arm", meta.drop_duplicates("input_sha"), None, False)
    # Deterministic whole-ID fallback from excess/core25 when U or R would increase.
    base = r[r.method == "B0+mean"].set_index("series")
    for k in ["excess", "core25"]:
        s = r[r.method == "B0+" + k].set_index("series")
        m = base.loc[s.index]
        revert = (s.U > m.U) | (s.R > m.R)
        s.loc[revert, :] = m.loc[revert, :]
        s["method"] = k + "_cap"
        r = pd.concat([r, s.reset_index()])
        print(k, "revert", revert.sum(), "U,R totals", s.U.sum(), s.R.sum())
    b = evaluate(r, "method", meta, np.random.default_rng(20261219))
    br = evaluate(r, "method", clean, None, False)
    result = []
    pairs = [("B0", "ORIG"), ("V3", "B0"), ("V4", "B0"), ("V4", "V3"), ("V4", "ORIG")]
    for left, right in pairs + [
        ("B0+excess", "B0+mean"),
        ("B0+core25", "B0+mean"),
        ("excess_cap", "B0+mean"),
        ("core25_cap", "B0+mean"),
        ("B0+excess", "ORIG+excess"),
        ("V4+excess", "B0+excess"),
    ]:
        raw = left in ARMS
        full = a if raw else b
        subset = reduced if raw else br
        for metric in (
            ["F1", "F1eq", "vus", "unique_proxy", "alpha0", "alpha1", "alpha2"]
            if raw
            else []
        ) + RATES:
            factor = 1 if metric in ("U", "R") else 100

            def delta(db, g, left=left, right=right, metric=metric, factor=factor):
                return (db[g, left, metric] - db[g, right, metric]) * factor

            val = delta(full, "ALL")
            vec = np.array([delta(full, s)[0] for s in groups])
            result.append(
                {
                    "left": left,
                    "right": right,
                    "metric": metric,
                    "delta": val[0],
                    "low": interval(val[1:])[0],
                    "high": interval(val[1:])[1],
                    "wins": int(sum(vec > 1e-10)),
                    "losses": int(sum(vec < -1e-10)),
                    "no_match": delta(subset, "ALL")[0],
                    "no_duplicates": delta(unique, "ALL")[0] if raw else np.nan,
                    "no_art": np.mean(vec[groups != "Art"]),
                    "no_a4": delta(full, "exA4")[0],
                    "no_art_a4": np.mean(vec[~np.isin(groups, ["Art", "A4"])]),
                    "min_loo": (vec.sum() - vec.max()) / 10,
                    "max_loo": (vec.sum() - vec.min()) / 10,
                    "family": np.mean(
                        [
                            np.mean(vec[np.isin(groups, f)])
                            for f in [
                                ["A1", "A2", "A3", "A4"],
                                ["Traffic", "Art", "AWS", "AdEx", "Tweets"],
                                ["SMAP"],
                                ["MSL"],
                            ]
                        ]
                    ),
                }
            )
    table = pd.DataFrame(result)
    print(
        table.query(
            "(left=='B0' or metric in ['mid','vus','F1']) and metric not in ['U','R']"
        )
        .round(3)
        .to_string(index=False)
    )
    table.to_csv(out / "paper_sensitivity.csv", index=False)
    print(
        "Excess pairs among selected pooled alpha",
        [(j, int(sum(a[g, j, "surplus"][0] for g in groups))) for j in ARMS],
    )
    print(
        "exact SHA unique",
        meta.input_sha.nunique(),
        "remaining",
        len(clean),
        "with event",
        (clean.events > 0).sum(),
    )
    print("K1", int((d.K == 1).sum() / 4))


if __name__ == "__main__":
    assert __debug__
    run(*args())

"""Paired point-level diagnosis for the exploratory 16 and 40. No data pooling."""

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from replay import args, choose, cohort, cost, hit, read, report, scores, sha, values


def ap(y, label):
    order = np.argsort(-y, kind="stable")
    stop = np.r_[np.flatnonzero(np.diff(y[order])), len(order) - 1]
    tp = label[order].cumsum()[stop]
    return (np.diff(np.r_[0, tp]) * tp / (stop + 1)).sum() / tp[-1]


def trials(root, z, out):
    index, truth = cohort()
    pilot = json.loads((z / "pilot16/sample.json").read_text())
    random = json.loads((z / "random40/sample.json").read_text())
    exclude = {r["id"] for r in pilot}
    eligible = index[(index["T"] // 60 - 3 <= 3000) & ~index.index.isin(exclude)].copy()
    eligible["order"] = [sha(("V4PILOT-R|" + s).encode()) for s in eligible.index]
    assert eligible.sort_values("order").drop_duplicates("group").index[
        :40
    ].tolist() == [r["id"] for r in random]
    replay = read(z / "rank_replay/per_id.csv").set_index(["id", "method"])
    details = []
    ids = []
    for name, sample in [("pilot16", pilot), ("random40", random)]:
        rand = name == "random40"
        sub = "random40" if rand else "fixA"
        per = read(z / sub / "per_id.csv").set_index(["id", "arm"])
        extra = read(z / "pilot16/per_id.csv").set_index(["id", "arm"])
        old = read(z / sub / "per_event.csv").set_index(["id", "arm", "event"])
        for pos, r in enumerate(sorted(sample, key=lambda e: e["views"]), 1):
            i = r["id"]
            row = index.loc[i]
            cut = row.train_end
            t = row["T"]
            key = sha(i.encode())[:24]
            ev = truth[i]
            a, b = ev.T
            n = len(ev)
            assert (t, cut, row.group) == (r["T"], r["cut"], r["group"])
            label = np.zeros(t, bool)
            for left, right in ev:
                label[left:right] = 1
            y0 = scores(root, i, row)
            expected = choose(*avg(y0, cut))
            original = {}
            for arm in (
                ["B0", "V3", "V4", "V3L", "V4L"]
                if rand
                else ["B0", "V3", "V4", "V1", "V3L", "V4L", "V4R", "V4Lw"]
            ):
                if rand or arm.endswith(("L", "R", "w")):
                    path = z / sub / "points" / f"{key}_{arm}.npy"
                else:
                    path = z / "pilot16/points" / f"pilot_{pos:02d}_{arm}.npy"
                x = np.load(path, allow_pickle=False)
                assert x.dtype == np.float32 and len(x) == t and np.isfinite(x).all()
                x = x.astype(float)
                original[arm] = x
                ix, f = values(x, cut)
                p = choose(ix, f["mean"])
                if arm == "B0":
                    np.testing.assert_array_equal(expected, p)
                ref = extra.loc[i, arm] if arm == "V1" else per.loc[i, arm]
                assert p.tolist() == json.loads(ref.starts)
                if not rand and arm in ["B0", "V3", "V4"]:
                    assert p.tolist() == json.loads(extra.loc[i, arm].starts)
                u, rr = cost(p)
                assert (u, rr) == (ref.U, ref.R)
                mid, over = hit(p, ev)
                local = arm in ["V3L", "V4L", "V4Lw", "V4R"]
                xref = original[arm[:2] if local else "B0"]
                xt = x[cut:]
                srt = np.sort(xt)
                thresh = np.quantile(x[:cut], 0.99)
                fp = ((xt > thresh) & ~label[cut:]).sum()
                assert fp == ref.fp
                rec = {
                    "sample": name,
                    "id": i,
                    "group": row.group,
                    "arm": arm,
                    "K": len(p),
                    "n": len(ix),
                    "events": n,
                    "U": u,
                    "R": rr,
                    "fp": fp,
                    "normal": ref.normal_windows,
                    "mid": mid.mean() * 100,
                    "over": over.mean() * 100,
                    "ap": ap(xt, label[cut:]) * 100,
                    "rho": spearmanr(xt, xref[cut:]).statistic,
                    "delta": np.abs(x - xref).max(),
                    "old": np.max(np.abs(y0 - x)) if arm == "B0" else np.nan,
                }
                for h in ["mean", "excess", "core25"]:
                    picks = choose(ix, f[h])
                    m, c = hit(picks, ev)
                    if arm in ["B0", "V3", "V4"]:
                        prior = replay.loc[i, arm + "+" + h]
                        assert json.loads(prior.starts) == picks.tolist() and (
                            m.sum(),
                            c.sum(),
                        ) == (prior.mid, prior.cross)
                    rec[h] = 100 * m.mean()
                ids.append(rec)
                rank = np.argsort(np.argsort(-f["mean"], kind="stable")) + 1
                assigned = np.zeros(t, bool)
                for s in p:
                    assigned[s : s + 240] = True
                for j, (l, h) in enumerate(ev):
                    low = max(l - 120, cut)
                    high = min(h + 120, t)
                    peak = low + np.argmax(x[low:high])
                    dist = max(l - peak, 0, peak - h + 1)
                    center = (l + h - 1) // 2
                    inside = (ix <= center) & (ix + 240 > center)
                    best = rank[inside].min() if inside.any() else np.nan
                    if arm != "V1":
                        test = old.loc[i, arm, j]
                        assert (peak, dist, mid[j], over[j]) == (
                            test.peak,
                            test.peak_to_event,
                            test.mid_hit,
                            test.overlap_hit,
                        )
                        np.testing.assert_allclose(best, test["rank"], equal_nan=True)
                    details.append(
                        {
                            "sample": name,
                            "id": i,
                            "arm": arm,
                            "j": j,
                            "width": h - l,
                            "mid": mid[j] * 100,
                            "over": over[j] * 100,
                            "half": 100 * (2 * assigned[l:h].sum() >= h - l),
                            "isolated": (np.sum((a < high) & (b > low)) == 1),
                            "seam": l // 60 != (h - 1) // 60,
                            "tail": high > t // 60 * 60,
                            "dist": dist,
                            "within4": 100 * int(dist <= 4),
                            "pct": 100
                            * np.searchsorted(srt, x[l:h].max(), side="right")
                            / len(xt),
                            "raw": best,
                            "rawpct": 100 * (best - 1) / len(ix),
                            "topk": 100 * int(best <= len(p)),
                            "K": len(p),
                        }
                    )
    table = pd.DataFrame(ids)
    events = pd.DataFrame(details)
    table.to_csv(out / "pilot_id.csv", index=False)
    events.to_csv(out / "pilot_event.csv", index=False)
    print("B0 point max abs", table.groupby("sample").old.max().to_dict())
    print(
        table.groupby(["sample", "arm"])[
            ["mid", "over", "ap", "mean", "excess", "core25", "rho"]
        ]
        .mean()
        .round(4)
    )
    report_pilots(table, events, out)


def avg(y, cut):
    s, f = values(y, cut)
    return s, f["mean"]


def report_pilots(t, events, out):
    result = []
    for name, q in events.groupby("sample"):
        for sub, subset in [
            ("all", q),
            ("short", q[q.width <= 60]),
            ("one", q[q.width == 1]),
            ("two60", q[q.width.between(2, 60)]),
            ("isolated60", q[q.isolated & (q.width <= 60)]),
            ("long", q[q.width > 240]),
            ("medium", q[q.width.between(61, 240)]),
            ("K1", q[q.K == 1]),
            ("K2+", q[q.K >= 2]),
            ("short_clean", q[(q.width <= 60) & q.isolated & ~q["tail"]]),
            ("no_big2", q[~q.id.str.startswith(("TSBADU::258_", "TSBADU::151_"))]),
        ]:
            if subset.empty:
                continue
            for arm, f in subset.groupby("arm"):
                v = f.groupby("id")[
                    ["mid", "over", "half", "dist", "pct", "rawpct", "topk", "within4"]
                ].mean()
                a = (
                    t[(t["sample"] == name) & (t.arm == arm)]
                    .set_index("id")
                    .loc[v.index]
                )
                v["ap"] = a.ap
                if arm == "B0":
                    base = v
                    flags = f.mid.to_numpy()
                d = v - base
                rec = {
                    "sample": name,
                    "scope": sub,
                    "arm": arm,
                    "ids": len(v),
                    "events": len(f),
                    "save": ((f.mid.to_numpy() == 100) & (flags == 0)).sum(),
                    "loss": ((f.mid.to_numpy() == 0) & (flags == 100)).sum(),
                    "up": (d.mid > 0).sum(),
                    "down": (d.mid < 0).sum(),
                    "U": a.U.sum(),
                    "R": a.R.sum(),
                    "fp": a.fp.sum(),
                    "normal": a.normal.sum(),
                }
                for metric in v.columns:
                    m, lo, hi = (
                        report(d[metric].dropna())
                        if d[metric].notna().any()
                        else (np.nan,) * 3
                    )
                    rec.update(
                        {
                            metric: v[metric].mean(),
                            metric + "_d": m,
                            metric + "_lo": lo,
                            metric + "_hi": hi,
                        }
                    )
                result.append(rec)
    tab = pd.DataFrame(result)
    tab.to_csv(out / "pilot_summary.csv", index=False)
    print(
        tab[(tab["sample"] == "random40") & tab.arm.isin(["V4", "V3"])][
            [
                "scope",
                "arm",
                "ids",
                "events",
                "save",
                "loss",
                "up",
                "down",
                "mid_d",
                "mid_lo",
                "mid_hi",
                "dist_d",
                "dist_lo",
                "dist_hi",
                "pct_d",
                "rawpct_d",
                "topk_d",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    assert __debug__
    trials(*args())

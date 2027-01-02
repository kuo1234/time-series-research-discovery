"""Post hoc mechanism probes. These do not change the original RANK or V4 decisions."""

import json

import numpy as np
import pandas as pd

from replay import args, choose, cohort, cost, hit, read, report, scores, sha, values


def shift(ix, score, base):
    """Translate each initial connected component by at most one stride, once, left to right."""
    p = np.sort(base.copy())
    for group in np.split(np.arange(len(p)), np.flatnonzero(np.diff(p) > 240) + 1):
        low = p[group[0] - 1] + 300 if group[0] else ix.min()
        high = p[group[-1] + 1] - 300 if group[-1] + 1 < len(p) else ix.max()
        pos = p[group]
        choices = [
            pos + h for h in [0, -60, 60] if pos[0] + h >= low and pos[-1] + h <= high
        ]
        p[group] = max(choices, key=lambda s: score[(s - ix[0]) // 60].sum())
    assert cost(p) == cost(base) and len(p) == len(base) and np.all(np.diff(p) >= 120)
    return p


def mechanism(root, z, out):
    meta, truth = cohort()
    raw = []
    for sid, row in meta.iterrows():
        ev = truth.get(sid, np.empty((0, 2), int))
        a, b = ev.T
        x = scores(root, sid, row)
        ix, f = values(x, row.train_end)
        base = choose(ix, f["mean"])
        excess = choose(ix, f["excess"])
        moved = shift(ix, f["excess"], base)
        # Symmetric edge-reward control, and a component translation using mean alone.
        w = np.lib.stride_tricks.sliding_window_view(x, 240)[ix]
        c = w[:, 60:180].max(1)
        e = np.maximum(w[:, :60].max(1), w[:, 180:].max(1))
        flips = choose(ix, f["mean"] + 0.25 * np.maximum(e - c, 0))
        old, _ = hit(base, ev)
        for name, p in [
            ("mean", base),
            ("excess", excess),
            ("edge", flips),
            ("translate", moved),
            ("translate_mean", shift(ix, f["mean"], base)),
        ]:
            m, over = hit(p, ev)
            u, r = cost(p)
            central = (
                np.minimum(
                    (a + b - 1) // 2 - p[:, None], p[:, None] + 239 - (a + b - 1) // 2
                )
                >= 60
            ).any(0)
            assert np.all(central <= m)
            normal = (
                np.searchsorted(a, p + 240) == np.searchsorted(b, p, side="right")
            ).sum()
            rec = {
                "id": sid,
                "group": row.group,
                "arm": name,
                "U": u,
                "R": r,
                "normal": normal,
                "changed": int(set(base) != set(p)),
                "K": len(p),
                "saves": (m & ~old).sum(),
                "losses": (old & ~m).sum(),
            }
            for metric, flag in [
                ("mid", m),
                ("cross", over),
                ("central", central),
                ("edge_hit", m & ~central),
            ]:
                rec[metric] = 100 * flag.mean() if len(m) else np.nan
            for label, mask in [("short", b - a <= 60), ("long", b - a > 240)]:
                rec[label] = 100 * m[mask].mean() if mask.any() else np.nan
            raw.append(rec)
    t = pd.DataFrame(raw)
    ref = t[t.arm == "mean"].set_index("id")
    reports = []
    for name, table in t.groupby("arm"):
        q = table.set_index("id")
        rec = dict(
            arm=name,
            **q[["U", "R", "normal", "changed", "saves", "losses"]].sum().to_dict(),
        )
        for metric in [
            "mid",
            "cross",
            "short",
            "long",
            "central",
            "edge_hit",
            "K1",
            "K2+",
        ]:
            key = metric if metric not in ["K1", "K2+"] else "mid"
            d = q[key] - ref[key]
            if metric == "K1":
                d = d[q.K == 1]
            if metric == "K2+":
                d = d[q.K > 1]
            v = d.groupby(q.group).mean().dropna()
            rec[metric], rec[metric + "_lo"], rec[metric + "_hi"] = report(v)
        reports.append(rec)
    table = pd.DataFrame(reports)
    print(
        table[
            [
                "arm",
                "U",
                "R",
                "normal",
                "changed",
                "saves",
                "losses",
                "mid",
                "mid_lo",
                "mid_hi",
                "cross",
                "short",
                "long",
                "central",
                "edge_hit",
                "K1",
                "K2+",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    table.to_csv(out / "geometry.csv", index=False)


def paper(z, out):
    d = read(z / "paper11/series.csv")
    mix = read(z / "paper11/rank_series.csv")
    ref = d[d.arm == "B0"].set_index("series")
    inv = read(z / "paper11/inventory.csv")
    v = pd.DataFrame(index=ref.index)
    for metric, left, right in [
        ("vus", "B0", "ORIG"),
        ("mid", "B0", "ORIG"),
        ("mid", "V4", "B0"),
        ("mid", "B0+excess", "B0+mean"),
        ("mid", "B0+core25", "B0+mean"),
    ]:
        mat = (
            mix.pivot(index="series", columns="method", values=metric)
            if "+" in left
            else d.pivot(index="series", columns="arm", values=metric)
        )
        v[metric + "_" + left] = 100 * (mat[left] - mat[right])
    for k in ["excess", "core25"]:
        new = mix[mix.method == "B0+" + k].set_index("series").loc[ref.index]
        v[k + "_cap"] = v["mid_B0+" + k].where((new.U <= ref.U) & (new.R <= ref.R), 0.0)
    v = v.dropna(how="all")
    assert v.notna().all().all()
    items = []
    by = []
    for name, part in [
        ("all", v),
        ("unmatched", v[ref.dev.reindex(v.index).isna()]),
        ("matched", v[ref.dev.reindex(v.index).notna()]),
    ]:
        rng = np.random.default_rng(20261219)
        estimates = []
        for dataset in inv.dataset.unique():
            q = part[ref.dataset.reindex(part.index) == dataset].sort_index()
            n = len(q)
            assert n > 0
            idx = rng.integers(n, size=(10000, n))
            each = q.to_numpy()
            estimates.append(
                np.column_stack([np.r_[a.mean(), a[idx].mean(1)] for a in each.T])
            )
            by.append(dict(scope=name, dataset=dataset, ids=n, **q.mean().to_dict()))
        average = np.mean(estimates, axis=0)
        for k, vals in zip(part.columns, average.T):
            items.append(
                {
                    "scope": name,
                    "metric": k,
                    "ids": len(part),
                    "mean": vals[0],
                    "lo": np.quantile(vals[1:], 0.025),
                    "hi": np.quantile(vals[1:], 0.975),
                }
            )
    table = pd.DataFrame(items)
    print(table.round(3).to_string(index=False))
    table.to_csv(out / "overlap.csv", index=False)
    pd.DataFrame(by).to_csv(out / "overlap_by_dataset.csv", index=False)


def random_controls(z, out):
    records = []
    for row in json.loads((z / "random40/sample.json").read_text()):
        sid = row["id"]
        cut = row["cut"]
        for arm in ["B0", "V3", "V4"]:
            y = np.load(
                z / "random40/points" / (sha(sid.encode())[:24] + "_" + arm + ".npy")
            ).astype(float)
            s, f = values(y, cut)
            p = choose(s, f["mean"])
            ev = np.array(
                json.loads((z / "random40/events.json").read_text())[sid]["events"]
            )
            rec = {"id": sid, "arm": arm, "K": len(p)}
            for g in [0, 120, 480]:
                m, _ = hit(choose(s, f["mean"], g), ev)
                rec[f"g{g}"] = 100 * m.mean()
                rec[f"U{g}"], rec[f"R{g}"] = cost(choose(s, f["mean"], g))
            rec["increment"] = rec["g120"] - rec["g0"]
            rec["window_peak"] = (
                np.mean([np.argmax(y[j : j + 240]) in range(60, 180) for j in p]) * 100
            )
            rec["tail"] = len(y) % 60
            rec["ap_no_tail"] = ap_trim(y, cut, ev)
            records.append(rec)
    df = pd.DataFrame(records)
    print(df.groupby(["arm", df.K == 1]).mean(numeric_only=True).round(2).to_string())
    df.to_csv(out / "random_controls.csv", index=False)
    base = df[df.arm == "B0"].set_index("id").sort_index()
    detail = []
    for arm in ["V3", "V4"]:
        t = df[df.arm == arm].set_index("id").sort_index()
        for s, q in [("all", t), ("K2+", t[t.K > 1])]:
            for g in [0, 120, 480]:
                m = "g" + str(g)
                other = base.loc[q.index]
                diff = q[m] - other[m]
                val, lo, hi = report(diff)
                detail.append(
                    {
                        "scope": s,
                        "arm": arm,
                        "gap": g,
                        "n": len(q),
                        "B0": other[m].mean(),
                        "test": q[m].mean(),
                        "delta": val,
                        "lo": lo,
                        "hi": hi,
                        "win": (diff > 0).sum(),
                        "lose": (diff < 0).sum(),
                        "baseU": other[f"U{g}"].sum(),
                        "U": q[f"U{g}"].sum(),
                        "baseR": other[f"R{g}"].sum(),
                        "R": q[f"R{g}"].sum(),
                    }
                )
    table = pd.DataFrame(detail)
    print(table.round(3).to_string(index=False))
    table.to_csv(out / "pressure.csv", index=False)


def ap_trim(y, cut, ev):
    from pilot import ap

    label = np.zeros(len(y), bool)
    for a, b in ev:
        label[a:b] = True
    sl = slice(cut, len(y) // 60 * 60)
    return 100 * ap(y[sl], label[sl]) if label[sl].any() else np.nan


if __name__ == "__main__":
    assert __debug__
    root, z, out = args()
    paper(z, out)
    random_controls(z, out)
    mechanism(root, z, out)

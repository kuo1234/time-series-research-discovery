"""CPU audit for PR 123. Use the published point files and already exposed events only."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STAGE = HERE.parents[2]
METHODS = ["mean", "top60", "contrast", "mix25", "tent", "core25", "excess"]
SEED = 202712161000


def args():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path, help="parent of the three extracted packs")
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    return a.root, a.root / "pack_explore_20261219", a.out


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def cohort():
    meta = read(STAGE / "S12_R/R01/index.csv").set_index("id")
    raw = read(STAGE / "S12_TAXONOMY/full/events.csv")
    ev = {s: g[["start", "end"]].to_numpy(int) for s, g in raw.groupby("id")}
    assert len(meta) == 559 and len(ev) == 558 and len(raw) == 15054
    return meta, ev


def scores(root, sid, r):
    d = (
        "stage12_pack_20261218/e0_scores"
        if r.E == 0
        else "stage12_pack_20261218_v2/owner_v2/e1"
    )
    path = root / d / (sha(sid.encode())[:24] + ".npz")
    assert sha(path.read_bytes()) == r.point_sha, sid
    with np.load(path, allow_pickle=False) as f:
        assert f["id"].item() == sid
        x = f["L12_B0"]
    assert x.dtype == np.float32 and x.shape == (r["T"],) and np.isfinite(x).all()
    return x.astype(float)


def values(x, cut):
    ix = np.arange(cut, len(x) // 60 * 60 - 239, 60)
    w = np.lib.stride_tricks.sliding_window_view(x, 240)[ix].astype(float)
    m = w.mean(1)
    c = w[:, 60:180].max(1)
    e = np.maximum(w[:, :60].max(1), w[:, 180:].max(1))
    p = np.maximum(e, c)
    t = np.r_[1:121, 120:0:-1]
    return ix, {
        "mean": m,
        "top60": np.sort(w, axis=1)[:, -60:].mean(1),
        "contrast": p - np.median(w, axis=1),
        "mix25": 0.75 * m + 0.25 * p,
        "tent": (w * t).sum(1) / t.sum(),
        "core25": 0.75 * m + 0.25 * c,
        "excess": m + 0.25 * np.maximum(0, c - e),
    }


def choose(ix, score, gap=120):
    k = (len(ix) + 99) // 100
    used = np.zeros(len(ix), bool)
    l = []
    for j in np.argsort(-score, kind="stable"):
        if used[j]:
            continue
        l.append(ix[j])
        if len(l) == k:
            break
        if gap:
            used[max(0, j - gap // 60 + 1) : j + gap // 60] = True
    assert len(l) == k
    return np.array(l)


def cost(p):
    diff = np.diff(np.sort(p))
    return int(240 + np.minimum(diff, 240).sum()), int(1 + (diff > 240).sum())


def hit(p, ev):
    a, b = ev.T
    mid = (a + b - 1) // 2
    s = np.sort(p)
    j = np.searchsorted(s, mid, side="right") - 1
    k = np.searchsorted(s, b) - 1
    return (j >= 0) & (s[j] + 240 > mid), (k >= 0) & (s[k] + 240 > a)


def draw(n, seed=SEED):
    return np.random.default_rng(seed).integers(n, size=(10000, n))


def interval(x):
    return np.quantile(x, [0.025, 0.975], axis=0)


def report(v):
    v = np.asarray(v)
    return np.r_[v.mean(), interval(v[draw(len(v))].mean(1))]


def rank(root, z, out):
    meta, ev = cohort()
    prior = read(z / "rank559/ids.csv").set_index(["id", "arm"])
    old = read(STAGE / "S12_R/R01/series.csv").query("system=='B0'").set_index("id")
    assert len(prior) == 3913
    groups = {k: g for k, g in read(z / "rank559/events.csv").groupby("id")}
    rows = []
    for sid, r in meta.iterrows():
        events = ev.get(sid, np.empty((0, 2), int))
        if len(events):
            np.testing.assert_array_equal(
                events, groups[sid][["start", "end"]].to_numpy()
            )
        a, b = events.T
        width = b - a
        cut = r.train_end
        x = scores(root, sid, r)
        ix, functions = values(x, cut)
        assert len(ix) == r.candidates
        masks = {
            "all": width > 0,
            "short": width <= 60,
            "one": width == 1,
            "two60": (width >= 2) & (width <= 60),
            "middle": (width > 60) & (width <= 240),
            "long": width > 240,
        }
        base = choose(ix, functions["mean"])
        u0, r0 = cost(base)
        assert base.tolist() == json.loads(old.loc[sid, "starts"])
        assert hit(base, events)[1].sum() == old.loc[sid, "event_hits"]
        policy = {k: choose(ix, f) for k, f in functions.items()}
        for k in ["mean", "core25", "excess", "tent"]:
            f = functions[k]
            for g in (0, 480):
                policy[f"{k}_g{g}"] = choose(ix, f, g)
            if k != "mean":
                u, rr = cost(policy[k])
                policy[k + "_cap"] = base if u > u0 or rr > r0 else policy[k]
        for method, p in policy.items():
            u, rr = cost(p)
            mid, anyhit = hit(p, events)
            if method in METHODS:
                ref = prior.loc[sid, method]
                assert json.loads(ref.starts) == p.tolist() and (u, rr) == (
                    ref.U,
                    ref.R,
                )
                assert (mid.sum(), anyhit.sum()) == (ref.mid_hits, ref.any_hits)
                if len(events):
                    for k, val in [("mid", mid), ("any", anyhit)]:
                        np.testing.assert_array_equal(
                            val, groups[sid][f"{method}_{k}"].to_numpy()
                        )
            normal = int(
                (
                    np.searchsorted(a, p + 240) == np.searchsorted(b, p, side="right")
                ).sum()
            )
            row = {
                "id": sid,
                "group": r.group,
                "arm": method,
                "E": r.E,
                "stratum": r.stratum,
                "sha": r.input_sha,
                "cut": cut,
                "K": len(p),
                "U": u,
                "R": rr,
                "normal": normal,
                "events": len(width),
                "changed": int(set(base) != set(p)),
                "extra": int(u > u0 or rr > r0),
            }
            for sub, q in masks.items():
                row[sub] = mid[q].mean() * 100 if q.any() else np.nan
                row[sub + "_any"] = anyhit[q].mean() * 100 if q.any() else np.nan
            row["gain"] = int(mid.sum())
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(out / "rank_per_id.csv", index=False)
    summarize(table, z, out)


def summarize(t, z, out):
    ref = read(z / "rank559/summary.csv").set_index(["scope", "arm"])
    keep = t[t.arm == "mean"].set_index("id")
    vals = t.pivot(index="id", columns="arm", values="all")[METHODS]
    diff = (
        vals.sub(vals["mean"], axis=0)
        .groupby(keep.group)
        .mean()
        .dropna()
        .to_numpy()[:, 1:]
    )
    idx = draw(len(diff))
    boots = np.column_stack([v[idx].mean(1) for v in diff.T])
    err = boots - diff.mean(0)
    sd = boots.std(0, ddof=1)
    band = np.quantile(np.max(abs(err / sd), axis=1), 0.95) * sd
    np.testing.assert_allclose(
        np.stack([diff.mean(0) - band, diff.mean(0) + band]),
        ref.loc["all"].loc[METHODS[1:], ["mid_sim_lo", "mid_sim_hi"]].to_numpy().T,
        atol=1e-10,
    )
    output = []
    for name, q in t.groupby("arm", sort=False):
        p = q.set_index("id").loc[keep.index]
        k = name.split("_")[0]
        base = keep
        if "_g" in name:
            base = (
                t[t.arm == "mean_g" + name.split("_g")[1]]
                .set_index("id")
                .loc[keep.index]
            )
        rec = {
            "arm": name,
            "U": p.U.sum(),
            "R": p.R.sum(),
            "normal": p.normal.sum(),
            "extra": p.extra.sum(),
            "change": p.changed.sum(),
            "events_net": p.gain.sum() - base.gain.sum(),
        }
        for metric in ["all", "short", "one", "two60", "middle", "long", "all_any"]:
            a = p[metric].groupby(p.group).mean().dropna()
            rec[metric + "_abs"] = a.mean()
            d = (p[metric] - base[metric]).groupby(p.group).mean().dropna()
            mean, lo, hi = report(d)
            rec.update({metric: mean, metric + "_lo": lo, metric + "_hi": hi})
            if name in METHODS and metric in ("all", "short", "middle", "long"):
                np.testing.assert_allclose(
                    [mean, lo, hi],
                    ref.loc[(metric, k), ["mid_pp", "mid_lo", "mid_hi"]].to_numpy(
                        float
                    ),
                    atol=1e-10,
                )
        delta = p["all"] - base["all"]
        g = delta.groupby(p.group).mean().dropna()
        rec.update(
            up=(g > 0).sum(),
            down=(g < 0).sum(),
            leave_min=(g.sum() - g.max()) / (len(g) - 1),
            leave_max=(g.sum() - g.min()) / (len(g) - 1),
        )
        rec["dedup"] = (
            delta.groupby([p.group, p.sha, p.cut]).mean().groupby(level=0).mean().mean()
        )
        for col in ("stratum", "E", "K"):
            cat = p[col] if col != "K" else np.where(p.K == 1, "1", "2+")
            for s, part in delta.groupby(cat):
                rec[col + str(s)] = part.groupby(p.group).mean().mean()
        output.append(rec)
    summary = pd.DataFrame(output)
    summary.to_csv(out / "rank_summary.csv", index=False)
    print(
        "All historical selection orders, 3913 RANK rows, hit flags, six simultaneous bands and stratified CIs PASS"
    )
    print(
        summary[
            [
                "arm",
                "all",
                "all_lo",
                "all_hi",
                "all_any",
                "short",
                "one",
                "two60",
                "long",
                "U",
                "R",
                "extra",
                "normal",
                "events_net",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    assert __debug__
    rank(*args())

"""Conditional R1 bounds on v1, using only E1 first picks, subject to R0 parity."""

import argparse
import io
import json
import sys
from collections import defaultdict
from contextlib import redirect_stdout
from pathlib import Path
from statistics import fmean

import numpy as np

import pr123_review8 as rev

TARGET = "r50.OM"


def verify_r1(x, c, start, k, systems):
    from allocate import choose
    from base import signals

    sc = signals(x, c)
    ranks = {}
    for name in ["B0", "B0_max", "L6B0", "L12OM", "W6"]:
        windows = np.lib.stride_tricks.sliding_window_view(sc[name], 240)[start]
        assert np.isfinite(windows).all()
        val = windows.max(1) if name == "B0_max" else windows.mean(1, dtype=np.float64)
        ranks[name] = np.lexsort((start, -val))
    for q in (0, 1, 2):
        for short, branch in [
            ("W6", "W6"),
            ("L6", "L6B0"),
            ("OM", "L12OM"),
            ("max", "B0_max"),
        ]:
            ix = choose((ranks["B0"], ranks[branch]), k, q)
            assert [i for i, _ in ix] == systems[f"r{25 * q}.{short}" if q else "B0"]
            assert sum(b for _, b in ix) == k * q // 4


def e0(pack, rows):
    scores = defaultdict(list)
    for r in rows:
        p = pack / "e0_scores" / Path(r["file"]).name
        scores[r["input_sha256"]].append(json.loads(p.with_suffix(".json").read_text()))
    dupe = [v for v in scores.values() if len(v) > 1]
    assert all(all(x["score_sha256"] == v[0]["score_sha256"] for x in v) for v in dupe)
    print(
        "E0 unique x, duplicate clusters, IDs, clusters with different cut and identical streams",
        len(scores),
        len(dupe),
        sum(map(len, dupe)),
        sum(len({a["train_end"] for a in v}) > 1 for v in dupe),
    )
    ref = {
        (r["id"], r["system"]): r for r in rev.read(pack / "partv_results/series.csv")
    }
    for r in rows:
        p = pack / "e0_scores" / Path(r["file"]).name
        b = ref[r["id"], "B0"]
        n = int(b["events"])
        c = int(b["train_end"])
        k = int(b["K"])
        start = np.arange(c, int(r["T"]) // 60 * 60 - 239, 60)
        with np.load(pack / r["file"], allow_pickle=False) as z:
            y = z["label"].ravel()
        ev = np.flatnonzero(np.diff(np.r_[0, y[c:], 0].astype(int))).reshape(-1, 2) + c
        assert len(ev) == n
        with np.load(p, allow_pickle=False) as z:
            x = {m: z[m] for m in z if m != "id"}
        systems = rev.variants(x, c, start, k)
        verify_r1(x, c, start, k, systems)
        if not n:
            continue
        hits = {}
        for arm in rev.R1:
            pos = start[systems[arm]]
            mask = (ev[:, 0, None] < pos + 240) & (ev[:, 1, None] > pos)
            hits[arm] = mask.any(1).mean()
        assert hits["B0"] == int(b["event_hits"]) / n
        yield r, hits


def before_r0(root, pack, rows):
    prior = {
        r["id"]: r
        for r in rev.read(root / "S12_X/P0/out/arms.csv")
        if r["system"] == "B0"
    }
    meta = {r["id"]: r for r in rev.read(root / "S12_X/LAYER/pool.csv")}
    aliases = {
        r["id"]: r for r in rev.read(pack / "metadata/pr123_review6_aliases.csv")
    }
    assert len(prior) == len(aliases) == len(rows) == 109
    bygroup = defaultdict(list)
    for r in rows:
        sid = r["id"]
        p = prior[sid]
        a = aliases[sid]
        m = meta[sid]
        assert a["group"] == r["group"] == p["group_id"] == m["group_id"]
        assert a["input_sha256"] == r["input_sha256"]
        r["stratum"] = m["stratum"]
        c = int(m["train_end"])
        T = int(r["T"])
        k = int(p["K"])
        assert (
            int(a["train_end"]) == c
            and k == (len(range(c, T // 60 * 60 - 239, 60)) + 99) // 100
        )
        with np.load(pack / r["file"], allow_pickle=False) as z:
            y = z["label"].ravel()[c:]
        ev = np.flatnonzero(np.diff(np.r_[0, y, 0].astype(int))).reshape(-1, 2) + c
        assert ev.tolist() == [[int(a["a"]), int(a["b"])]]
        starts = np.array([int(t) for t in p["selected"].split()])
        assert (
            len(starts) == k
            and (starts >= c).all()
            and (starts + 240 <= T // 60 * 60).all()
        )
        t = (starts < ev[0, 1]) & (starts + 240 > ev[0, 0])
        assert int(t.any()) == int(p["hits"]) == int(a["B0"])
        bygroup[r["group"]].append(
            [k == 1, t[0], t.any(), *[int(a[x]) for x in ("W6", "B0max", "B0+W6/mean")]]
        )
        # One E1 event. All arms start with B0. If no second-reader slot,
        # the entire sequence of choices coincides with the baseline.
        bounds = {}
        for arm in rev.R1:
            q = 0 if arm == "B0" else int(arm[1:3])
            bounds[arm] = (
                (int(t[0]), 1) if q * k >= 100 else (int(t.any()), int(t.any()))
            )
        yield r, bounds
    print("E1 archived. group, N, K=1, B0 first, B0, W6, B0max, B0+W6/mean")
    grouped = []
    for g, v in sorted(bygroup.items()):
        print(g, len(v), *np.sum(v, axis=0))
        grouped.append(np.mean(v, axis=0))
    x = np.array(grouped)
    for keep in [np.ones(len(x), bool), x[:, 0] != 1]:
        subset = x[keep]
        print(
            "Groups",
            keep.sum(),
            "E1 pp W6/max/mean over B0",
            *[f"{t:.3f}" for t in 100 * (subset[:, 3:] - subset[:, [2]]).mean(0)],
        )


def limits(root, pack):
    sys.path[:0] = [
        str(root / k) for k in ("S12_R/R01", "S12_FUSE/V", "../stage4/harness")
    ]
    import tables as official

    assert Path(official.__file__).resolve() == root / "S12_R/R01/tables.py"
    assert rev.verify(pack) == 1495
    allrows = rev.read(pack / "series_index.csv")
    pool = [r for r in allrows if r["pool"] == "E1"]
    e = list(e0(pack, [r for r in allrows if r["pool"] == "E0"]))
    prior = list(before_r0(root, pack, pool))
    assert len(e) == 449
    print("R01 signals and choose matched 450 x 12 early orders")
    print(
        "Minimum train margin of r50.OM against each competitor, pp summed over groups. E0 full, E0 minus most favorable group, worst E1, guaranteed sum, minimum mean pp over 226 folds"
    )
    for a in rev.R1:
        if a == TARGET:
            continue
        d = defaultdict(list)
        for r, h in e:
            d[r["group"]].append(100 * (h[TARGET] - h[a]))
        assert len(d) == 216
        core = sum(map(fmean, d.values()))
        lower = core - max(map(fmean, d.values()))
        for r, b in prior:
            d[r["group"]].append(100 * (b[TARGET][0] - b[a][1]))
        assert len(d) == 225
        total = sum(map(fmean, d.values()))
        worst = total - max(0, max(map(fmean, d.values())))
        assert worst > 0
        print(a, *[f"{v:.4f}" for v in (core, lower, total - core, worst, worst / 224)])
    print(
        "If R0 passes. Outer-fold delta bounds, paired bootstrap at each endpoint. Stratum, groups, low mean/lo/hi, high mean/lo/hi"
    )
    for s in ["ALL", "E0", "E1", "UCR", "TSB-SINGLE", "TSB-MULTI"]:
        out = []
        for i in (0, 1):
            groups = defaultdict(list)
            if s != "E1":
                for r, h in e:
                    if s in ("ALL", "E0", r["stratum"]):
                        groups[r["group"]].append(100 * (h[TARGET] - h["B0"]))
            if s != "E0":
                for r, b in prior:
                    if s in ("ALL", "E1", r["stratum"]):
                        groups[r["group"]].append(100 * (b[TARGET][i] - b["B0"][0]))
            out.extend(official.bootstrap(groups, "group"))
        print(s, len(groups), *[f"{v:.4f}" for v in out])
    yahoo = [
        r
        for r in allrows
        if "_YAHOO_" in r["id"] and r["T"] == "1421" and r["n_label_points"] == "1"
    ]
    ids = []
    for r in yahoo:
        with np.load(pack / r["file"], allow_pickle=False) as z:
            if z["label"].ravel()[893] == 1:
                ids.append(r["id"])
    assert len(set(ids)) == 11
    for stage, source in [
        ("E0", "partv_results/series.csv"),
        ("E1", "metadata/pr123_review6_aliases.csv"),
    ]:
        rows = [r for r in rev.read(pack / source) if r["id"] in ids]
        assert all(int(r["K"]) == 1 and int(r["train_end"]) == 500 for r in rows)
        print(
            stage,
            "Yahoo matched geometry, T=1421 single at 893, cut 500 K1, n and B0/W6/mean hits",
            len({r["id"] for r in rows}),
            *[
                sum(int(r["event_hits"]) for r in rows if r["system"] == m)
                if stage == "E0"
                else sum(int(r[m]) for r in rows)
                for m in ("B0", "W6", "B0+W6_mean" if stage == "E0" else "B0+W6/mean")
            ],
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("research_stage12", type=Path)
    p.add_argument("pack", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if not __debug__:
        p.error("Do not run with -O")
    with redirect_stdout(io.StringIO()) as log:
        limits(a.research_stage12.resolve(), a.pack)
    if a.check:
        assert log.getvalue() == Path(__file__).with_suffix(".txt").read_text()
        print("Review 8 conditional bounds reproduced")
    else:
        print(log.getvalue(), end="")


if __name__ == "__main__":
    main()

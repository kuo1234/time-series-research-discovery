"""Independent CPU review. Uses only published E1/synthetic ledgers and pinned archives.
Run with python3 -B pr123_review7.py --scores FILE [--records FILE] [--check].
No encoder, benchmark, network, label-opening procedure or report writer is called.
"""

import argparse
import copy
import csv
import hashlib
import io
import json
import sys
import zipfile
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from pathlib import Path
from statistics import mean, median

import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ONLINE = ROOT / "S12_PREFIX/online"
DATA = ONLINE / "review5/data"
X = ROOT / "S12_X"
F, P = "F1_ALL", "ppp_ALL"
B, M, C, W = "B0/mean", "B0/window_max", "C10/max", "W6/OM-PERM"
SCORES_SHA = "8db52e73d3bf9a6a0773e5ae76e77e63cf523b028a559ffd8e61cfd90c173f63"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def index(rows, *keys):
    result = {tuple(r[k] for k in keys): r for r in rows}
    assert len(result) == len(rows)
    return result


aliases = read(HERE / "pr123_review6_aliases.csv")
ids = [r["id"] for r in aliases]
H = {r["id"]: r["input_sha256"] for r in aliases}
G = {r["id"]: r["group"] for r in aliases}
groups = sorted(set(G.values()), key=lambda s: (-list(G.values()).count(s), s))
meta = {r["id"]: r for r in read(DATA / "test_events.csv")}
R = index(read(DATA / "results.csv"), "id", "arm")
E = index(read(DATA / "events.csv"), "id", "arm")
manifest = json.loads((DATA / "v3_manifest.json").read_text())["completed"]


def num(i):
    return i.split("::")[1][:3]


def names(seq):
    return ",".join(sorted(map(num, seq))) or "-"


def grouped(sub, fn, labels=G):
    bins = defaultdict(list)
    for i in sub:
        bins[labels[i]].append(float(fn(i)))
    return mean(mean(v) for v in bins.values())


def arm(code, k=16):
    a, b = ("self" if ch == "s" else "cross" for ch in code)
    return f"F1_C{a}_R{b}_K{k}"


def draw(n, k):
    # run_preflight.SEED; run_online.score_target restarts the RNG at each K.
    return np.sort(np.random.default_rng(20271217).choice(n, k, replace=False))


def archive(path, kind):
    with zipfile.ZipFile(path) as z:
        contents = [p for p in z.namelist() if not p.endswith("/")]
        assert sorted(contents) == sorted(r[kind + "_path"] for r in manifest.values())
        for row in manifest.values():
            raw = z.read(row[kind + "_path"])
            assert sha(raw) == row[kind + "_sha256"]
            yield row["id"], raw


def replay(path):
    assert sha(path.read_bytes()) == SCORES_SHA
    assert len(manifest) == len(meta) == 110 and len(R) == 2530
    assert len(G) == 109 and len(set(H.values())) == 78
    assert set(G) == {i for i in meta if meta[i]["source"] == "E1"}
    for r in aliases:
        t = meta[r["id"]]
        assert (t["group"], t["train_end"], t["event_start"], t["event_stop"]) == (
            r["group"],
            r["train_end"],
            r["a"],
            r["b"],
        )
    result = {}
    nscored = narrays = windows = 0
    for i, raw in archive(path, "scores"):
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            d = dict(z)
        a, b, cut, T = (
            int(meta[i][k]) for k in ("event_start", "event_stop", "train_end", "T")
        )
        grid = np.arange(0, T - 239, 60)
        pref = grid[grid + 240 <= cut]
        s = grid[grid >= cut]
        t = s + 239
        np.testing.assert_array_equal(s, d["test_query_start"])
        np.testing.assert_array_equal(t, d["test_ready_at"])
        np.testing.assert_array_equal(t, d["test_emitted_at"])
        inside = (a <= t) & (t < b)
        overlap = (s < b) & (a <= t)
        normal = ~overlap
        before = t < a
        assert overlap.any() and normal.any()
        arms = {m for j, m in R if j == i}
        assert len(arms) == 23 and {q[:-5] for q in d if q.endswith("_test")} == {
            m for m in arms if R[i, m]["test_score_sha256"]
        }
        for m in sorted(arms):
            r = R[i, m]
            if not r["test_score_sha256"]:
                assert r["status"] == "unavailable"
                continue
            narrays += 1
            x, y = d[m + "_prefix"], d[m + "_test"]
            assert len(x) == len(pref) and len(y) == len(s)
            for k, v in [("test", y), ("prefix", x)]:
                assert sha(v.tobytes()) == r[k + "_score_sha256"]
                np.testing.assert_array_equal(np.isfinite(v), d[m + "_" + k + "_valid"])
            # Rebuild eligibility from the grid, not the runner's recorded counts.
            if m in (F, P, "fff_OFFLINE"):
                bank = grid if m == "fff_OFFLINE" else pref
                ref = bank[
                    np.linspace(0, len(bank) - 1, min(len(bank), 1500), dtype=np.int64)
                ]
            else:
                k = int(r["actual_K"])
                ref = (
                    pref[draw(len(pref), k)]
                    if r["R"] == "self"
                    else T + 240 + np.arange(k) * 240
                )
            for q, v in [(s, y), (pref, x)]:
                counts = (
                    len(ref)
                    - np.searchsorted(ref, q + 240)
                    + np.searchsorted(ref, q - 239)
                )
                np.testing.assert_array_equal(counts >= 3, np.isfinite(v))
                if v is y:
                    np.testing.assert_array_equal(counts, d[m + "_test_refs"])
                    np.testing.assert_array_equal(
                        (counts < 3).astype(int), d[m + "_test_reason"]
                    )
            xp = x[np.isfinite(x)]
            if not len(xp):
                assert r["status"] == "unavailable" and np.all(
                    d[m + "_test_alert_class"] == -1
                )
                continue
            assert r["status"] == "scored" and np.isfinite(y).all()
            med = np.median(xp)
            scale = np.ptp(np.quantile(xp, [0.25, 0.75])) or np.std(xp) or 1.0
            tau = np.quantile((xp - med) / scale, 0.99)
            np.testing.assert_allclose(
                [med, scale, tau],
                [
                    float(r[k])
                    for k in (
                        "calibration_median",
                        "calibration_scale",
                        "prefix_threshold_z",
                    )
                ],
                atol=1e-12,
                rtol=0,
            )
            alarm = (y - med) / scale > tau
            cl = np.select([~alarm, inside, overlap], [-1, 0, 1], default=2)
            np.testing.assert_array_equal(cl, d[m + "_test_alert_class"])
            nscored += 1
            windows += len(y)
            order = np.argsort(-y, kind="stable")
            budget = (len(y) + 99) // 100
            chosen = []
            for u in order:
                if all(abs(u - v) >= 2 for v in chosen):
                    chosen.append(u)
                if len(chosen) == budget:
                    break
            anyhit = bool((alarm & overlap).any())
            hit = bool((alarm & inside).any())
            ev = E[i, m]
            assert ev["status"] == ("in_event" if hit else "late" if anyhit else "miss")
            assert ev["first_emitted_at"] == (
                str(t[alarm & overlap][0]) if anyhit else ""
            )
            checks = {
                "online_in_event": hit,
                "online_late": anyhit and not hit,
                "online_miss": not anyhit,
                "online_in_event_feasible_events": inside.any(),
                "online_alerts_normal": (alarm & normal).sum(),
                "online_normal_windows": normal.sum(),
                "online_alerts": alarm.sum(),
                "p99_event_hits": anyhit,
                "top1_event_hits": overlap[order[:budget]].any(),
                "retro_nms120_top1_event_hits": overlap[chosen].any(),
            }
            for key, val in checks.items():
                assert int(r[key]) == int(val), (i, m, key, r[key], val)
            if i in G:
                result[i, m] = {
                    "x": x,
                    "y": y,
                    "t": t,
                    "before": before,
                    "over": overlap,
                    "inside": inside,
                    "normal": normal,
                    "alarm": alarm,
                }
    assert len(result) == 1760 and nscored == len(E) == 1777
    print(
        f"ZIP/manifest {len(manifest)} files | {len(R)} cells | {narrays} prefix/test pairs | {nscored} scored | {windows} test windows (arm repetitions included)"
    )
    return result


def auc(q, pos):
    # P(score on a uniformly chosen positive > score on a uniformly chosen
    # non-overlapping window of the same ID), half credit for ties.
    neg = np.sort(q["y"][q["normal"]])
    values = q["y"][q[pos]]
    return (
        float(
            np.mean(
                neg.searchsorted(values, "right") + neg.searchsorted(values, "left")
            )
            / (2 * len(neg))
        )
        if len(values)
        else np.nan
    )


def oriented(q, sign=1, keep=None):
    y = sign * q["y"]
    x = sign * q["x"]
    pref = x if keep is None else x[keep]
    alarm = y > np.nanquantile(pref, 0.99)
    if sign == 1 and keep is None:
        np.testing.assert_array_equal(alarm, q["alarm"])
    starts = alarm & ~np.r_[False, alarm[:-1]]
    normal = q["normal"]
    inside = q["inside"]
    first = bool(alarm.any() and inside[np.argmax(alarm)])
    rank = int((y[normal] >= y[inside].max()).sum()) if inside.any() else np.inf
    top = np.argsort(-y, kind="stable")[: (len(y) + 99) // 100]
    return {
        "any": int((alarm & q["over"]).any()),
        "hit": int((alarm & inside).any()),
        "onset": int((starts & inside).any()),
        "first": int(first),
        "before": int((alarm & q["before"]).sum()),
        "before_n": int(q["before"].sum()),
        "fp": int((alarm & normal).sum()),
        "n": int(normal.sum()),
        "top": int(q["over"][top].any()),
        "fpr": float(rank / normal.sum()),
        "cost": rank,
    }


def summary(rows):
    return " ".join(
        str(sum(v[k] for v in rows))
        for k in (
            "top",
            "any",
            "hit",
            "onset",
            "first",
            "before",
            "before_n",
            "fp",
            "n",
        )
    )


def online(D):
    common = [i for i in ids if (i, F) in D and (i, P) in D]
    feasible = [i for i in common if D[i, F]["inside"].any()]
    assert len(common) == 106 and len(feasible) == 71
    fixed = [i for i in common if (i, arm("ss", 256)) in D]
    print(
        "\nONLINE. Top1% overlap (no NMS), threshold overlap, timely, onset, stream first, pre-FP, pre-N, FP, N"
    )
    main = {}
    for m in (F, P, arm("ss"), arm("sc"), arm("cs"), arm("cc")):
        sign = -1 if m == arm("sc") else 1
        block = {i: oriented(D[i, m], sign) for i in common}
        main[m] = block
        rates = [
            int(sum(v["fpr"] <= cap for v in block.values()))
            for cap in (0, 0.001, 0.005, 0.01, 0.05)
        ]
        a = [auc(D[i, m], "over") for i in common]
        aa = [auc(D[i, m], "inside") for i in feasible]
        first = grouped(
            ids, lambda i, block=block: block[i]["first"] if i in block else 0
        )
        print(
            f"{m} sign={sign} {summary(block.values())} | AUC(over/in) {mean(a):.4f}/{mean(aa):.4f} | first 9-group={first:.4f} | retrospective caps 0/1/5/10/50 per 1k {rates}"
        )
    for j, group in enumerate(groups[:6], 1):
        sub = [i for i in common if G[i] == group]
        print(
            f"g{j} n={len(sub)} feasible={len(set(sub) & set(feasible))} SC-AUC={mean(auc(D[i, arm('sc')], 'over') for i in sub):.4f}"
        )
        for m in (F, P):
            print(m, summary([main[m][i] for i in sub]))
    print(
        "Discordant: ID, group, winner, then F1 and ppp [timely, onset, first, pre-FP, pre-N, FP, N, after_end, minimum normal windows tied or above best timely]"
    )
    for i in sorted(common, key=num):
        if main[F][i]["hit"] != main[P][i]["hit"]:
            detail = []
            for m in (F, P):
                r = main[m][i]
                detail.append(
                    [
                        r[k]
                        for k in (
                            "hit",
                            "onset",
                            "first",
                            "before",
                            "before_n",
                            "fp",
                            "n",
                        )
                    ]
                    + [int(E[i, m]["after_end"] or 0), r["cost"]]
                )
            print(
                num(i), groups.index(G[i]) + 1, F if main[F][i]["hit"] else P, *detail
            )
    for key in ("hit", "first", "onset"):
        a, b = ({i for i in common if main[m][i][key]} for m in (F, P))
        print(
            key,
            "ppp-only",
            names(b - a),
            "F1-only",
            names(a - b),
            "SHAs",
            len({H[i] for i in a ^ b}),
        )
    for m in (F, P):
        print(
            m,
            "largest FP",
            sorted([(main[m][i]["fp"], num(i)) for i in common], reverse=True)[:5],
        )
        print(
            "at individual F1 FP count (oracle)",
            sum(main[m][i]["cost"] <= main[F][i]["fp"] for i in common),
        )
    # Compare at a single *pooled* normal-window budget, strictly excluding ties
    # at the boundary. Prefix z excess is fixed; choosing its offset here is oracle.
    for m in (F, P, arm("sc")):
        excess = {}
        sign = -1 if m == arm("sc") else 1
        for i in common:
            q = D[i, m]
            x = sign * q["x"]
            excess[i] = (sign * q["y"] - np.nanquantile(x, 0.99)) / np.ptp(
                np.nanquantile(x, [0.25, 0.75])
            )
        normal = np.sort(np.concatenate([excess[i][D[i, m]["normal"]] for i in common]))
        for cap in (370, 740, 789, 1480):
            tau = normal[-cap - 1]
            alerts = {i: excess[i] > tau for i in common}
            hits = {i for i, z in alerts.items() if (z & D[i, m]["inside"]).any()}
            first = {
                i
                for i, z in alerts.items()
                if z.any() and D[i, m]["inside"][np.argmax(z)]
            }
            print(
                m,
                f"oracle pooled FP={int((normal > tau).sum())} excess={tau:.5f} timely={len(hits)} first={len(first)}",
            )
    print("\nCself/Rcross by K. Positive is event overlap; AUC uses raw, HIGH scores.")
    for k in (3, 16, 64, 256):
        sc, ss = arm("sc", k), arm("ss", k)
        all_sc = [i for i in ids if (i, sc) in D]
        same = [i for i in all_sc if (i, ss) in D]
        for tag, sub in [("all", all_sc), ("common4", same), ("fixed32", fixed)]:
            av = {i: auc(D[i, sc], "over") for i in sub}
            print(
                f"K={k} {tag} N={len(sub)} feasible={len(set(sub) & set(feasible))} AUC={mean(av.values()):.4f} SHA={grouped(sub, av.get, H):.4f} group={grouped(sub, av.get):.4f} below_0.5={sum(v < 0.5 for v in av.values())}"
            )
            for sign in (1, -1):
                print(sign, summary([oriented(D[i, sc], sign) for i in sub]))
        corr = []
        for i in same:
            ix = D[i, sc]["normal"]
            corr.append(
                np.corrcoef(*[rankdata(D[i, m]["y"][ix]) for m in (ss, sc)])[0, 1]
            )
        print(
            f"normal only SS vs SC Spearman median {median(corr):.4f}",
            "negative",
            sum(v < 0 for v in corr),
        )
        print(
            "fit-vs-other prefix positions, counts positive, median raw gap, median SD gap, summaries after excluding fit windows"
        )
        for code in ("ss", "sc", "cs", "cc"):
            m = arm(code, k)
            gaps = []
            replayed = []
            for i in same:
                q = D[i, m]
                x = q["x"]
                sel = np.zeros(len(x), bool)
                sel[draw(len(x), k)] = True
                valid = np.isfinite(x)
                fit, other = x[sel & valid], x[~sel & valid]
                if len(fit) < 2 or len(other) < 5:
                    continue
                delta = np.median(fit) - np.median(other)
                gaps.append((delta, delta / np.std(other)))
                replayed.append(oriented(q, 1, ~sel))
            if gaps:
                print(
                    m,
                    len(gaps),
                    sum(u > 0 for u, v in gaps),
                    "{:.6f} {:.4f}".format(*tuple(np.median(gaps, axis=0))),
                    summary(replayed),
                )
    remaining = []
    for i in common:
        x = D[i, arm("ss")]["x"]
        fitted = draw(len(x), 16)
        separate = (np.abs(np.arange(len(x))[:, None] - fitted) >= 4).all(axis=1)
        remaining.append(int(separate.sum()))
    print(
        "K16 disjoint prefix count median",
        median(remaining),
        "zero",
        remaining.count(0),
        "below 100",
        sum(v < 100 for v in remaining),
    )
    for m in (F, P):
        a = [i for i in common if main[m][i]["hit"]]
        print(
            m,
            "timely with previous FP",
            sum(main[m][i]["before"] > 0 for i in a),
            "without new onset",
            names(i for i in a if not main[m][i]["onset"]),
        )
    for pos in ("hit", "first"):
        for m in (F, P):
            flags = {i: main[m][i][pos] if i in main[m] else 0 for i in ids}
            print(
                m,
                pos,
                "all observed cuts",
                sum(all(flags[i] for i in ids if H[i] == h) for h in set(H.values())),
            )
    alt = [i for i in common if main[P][i]["hit"] and not main[F][i]["hit"]]
    print(
        "F1 first late alerts within the next release after ppp-only timely",
        sum(0 < int(E[i, F]["after_end"] or 0) <= 60 for i in alt),
        "of",
        len(alt),
    )
    extra = [i for i in common if main[arm("sc")][i]["hit"] and not main[F][i]["hit"]]
    print(
        "SC16 low-only vs F1",
        names(extra),
        "SHA",
        len({H[i] for i in extra}),
        "first",
        sum(main[arm("sc")][i]["first"] for i in extra),
    )
    print(
        "SC16+F1 union FP",
        sum(
            int(
                (
                    (
                        D[i, F]["alarm"]
                        | (
                            D[i, arm("sc")]["y"]
                            < np.nanquantile(D[i, arm("sc")]["x"], 0.01)
                        )
                    )
                    & D[i, F]["normal"]
                ).sum()
            )
            for i in common
        ),
    )


def saturation(D, path):
    print(
        "\nPPP repeated-score diagnosis. ID, run length, first/last release, normal alerts, total FP, score, threshold"
    )
    for m in (F, P):
        for i in ids:
            if (i, m) not in D:
                continue
            q = D[i, m]
            y, t = q["y"], q["t"]
            boundaries = np.r_[0, np.flatnonzero(y[:-1] != y[1:]) + 1, len(y)]
            j = np.argmax(np.diff(boundaries))
            left, r = boundaries[j : j + 2]
            if r - left >= 10:
                fp = q["alarm"] & q["normal"]
                print(
                    m,
                    num(i),
                    r - left,
                    t[left],
                    t[r - 1],
                    fp[left:r].sum(),
                    fp.sum(),
                    f"{y[left]:.8f}",
                    R[i, m]["prefix_threshold_raw"],
                )
    if path is None:
        return
    import scipy.linalg

    # Only these two E1 members are opened; do not scan any other series.
    with zipfile.ZipFile(path) as z:
        for i in sorted((j for j in ids if num(j) in ("015", "123")), key=num):
            member = (
                "AnomalyDatasets_2021/UCR_TimeSeriesAnomalyDatasets2021/FilesAreInHere/UCR_Anomaly_FullData/"
                + i.split("::")[1]
                + ".txt"
            )
            x = np.loadtxt(io.BytesIO(z.read(member)), dtype=np.float64).reshape(-1)
            assert sha(x.tobytes()) == H[i]
            cut = int(meta[i]["train_end"])
            # visual.prefix_normalize and the fixed ylim=(0,1) of visual.render.
            basis = np.column_stack((np.arange(1, len(x) + 1) / cut, np.ones(len(x))))
            v = x - basis @ scipy.linalg.lstsq(basis[:cut], x[:cut])[0]
            v = (v - v[:cut].min()) / np.ptp(v[:cut])
            q = D[i, P]
            views = np.lib.stride_tricks.sliding_window_view(v, 240)[q["t"] - 239]
            outside = (views.max(1) < 0) | (views.min(1) > 1)
            margin = np.maximum(views.min(1) - 1, -views.max(1))
            fp = q["normal"] & q["alarm"]
            print(
                num(i),
                "all samples off-scale",
                int(outside.sum()),
                "FP",
                int((outside & fp).sum()),
                "event overlap",
                int((q["over"] & outside).sum()),
                "strict margin >.01",
                int((margin > 0.01).sum()),
                "number of scores on those",
                len(np.unique(q["y"][margin > 0.01])),
            )
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            from matplotlib.figure import Figure

            fig = Figure(figsize=(2.4, 2.4), dpi=100)
            canvas = FigureCanvasAgg(fig)
            ax = fig.add_axes([0, 0, 1, 1])
            (line,) = ax.plot(
                [],
                [],
                linestyle="-",
                linewidth=1,
                marker="*",
                markersize=0.1,
                color="black",
            )
            ax.set(ylim=(0, 1), xticks=[], yticks=[])
            canvas.draw()
            empty = bytes(canvas.buffer_rgba())
            blank = []
            for t in q["t"]:
                ax.set_xlim(t - 239, t)
                line.set_data(
                    np.arange(t - 239, t + 1, dtype=float), v[t - 239 : t + 1]
                )
                canvas.draw()
                blank.append(bytes(canvas.buffer_rgba()) == empty)
            blank = np.array(blank)
            print(
                num(i),
                "local Agg pixel-identical to frame alone",
                blank.sum(),
                "FP",
                (blank & fp).sum(),
                "other FP",
                (~blank & fp).sum(),
                "overlap",
                (blank & q["over"]).sum(),
                "scores",
                len(np.unique(q["y"][blank])),
            )


def records(path):
    assert (
        sha(path.read_bytes())
        == "9aab9d980282a0f2f5c7f809fa591a555be429573ed8ac367b5bda050911b56f"
    )
    checked = 0
    banks = defaultdict(set)
    usage = defaultdict(Counter)
    positions = defaultdict(set)
    for i, raw in archive(path, "record"):
        rec = json.loads(raw)
        assert rec["id"] == i and rec["group"] == meta[i]["group"]
        if i in G:
            assert rec["target_x_sha256"] == H[i]
        T, cut = rec["T"], rec["train_end"]
        assert (T, cut) == (int(meta[i]["T"]), int(meta[i]["train_end"]))
        full = np.arange(0, T - 239, 60, dtype="<i8")
        pre = full[full + 240 <= cut]
        donors = rec["donors_by_requested_K"]
        for key, bank in donors.items():
            k = int(key)
            if k == 1500:
                assert not bank
                continue
            assert sum(len(t["selected_starts"]) for t in bank) == k
            assert len({t["group"] for t in bank}) == len(bank)
            rng = np.random.default_rng(20271217)
            for t in bank:
                sid = t["id"]
                assert (
                    G[sid] == t["group"] != rec["group"]
                    and H[sid] == t["x_sha256"] != rec["target_x_sha256"]
                )
                starts = t["selected_starts"]
                pool = np.arange(0, int(meta[sid]["train_end"]) - 239, 60)
                assert starts == sorted(rng.choice(pool, len(starts), replace=False))
                if i in G:
                    usage[k][sid] += 1
                    positions[k].update((sid, x) for x in starts)
            if i in G:
                banks[k].add(
                    tuple((t["id"], tuple(t["selected_starts"])) for t in bank)
                )
        assert len(rec["arms"]) == 23
        for m, a in rec["arms"].items():
            r = R[i, m]
            assert a["status"] == r["status"]
            for key in ("test_score_sha256", "prefix_score_sha256"):
                assert a.get(key, "") == r[key]
            if "source_ledger" not in a:
                assert not r["test_score_sha256"] or m in (F, P, "fff_OFFLINE")
                continue
            led = a["source_ledger"]
            k = a["actual_K"]
            bank = donors[str(a["requested_K"])]
            sources = [v["id"] for v in bank]
            layout = (
                ["fit_" + a["C"]]
                + (["self"] if len(pre) >= k else [])
                + (["cross"] if sources else [])
                + ["target"]
            )
            assert [v["name"] for v in led["segments"]] == layout
            offset = 0
            span = {}
            for seg in led["segments"]:
                label = seg["name"]
                name = label.removeprefix("fit_")
                if name == "cross":
                    starts = T + 240 + np.arange(k, dtype="<i8") * 240
                elif name == "self":
                    starts = pre[draw(len(pre), k)]
                else:
                    starts = full
                assert seg["source"] == (sources if name == "cross" else i)
                assert seg["offset"] == offset and seg["length"] == len(starts)
                assert seg["starts_sha256"] == sha(starts.tobytes())
                span[label] = [offset, offset + len(starts)]
                offset += len(starts)
            assert led["query_index_range"] == span["target"] and led[
                "fit_index_range"
            ] == [0, k]
            assert led["ref_" + a["R"] + "_index_range"] == span[a["R"]]
            checked += 1
    print("RECORDS files", len(manifest), "factorial ledgers", checked)
    for k in sorted(banks):
        print(
            "K",
            k,
            "banks",
            len(banks[k]),
            "unique donor windows",
            len(positions[k]),
            "donor ID:target count",
            ",".join(
                f"{num(i)}:{n}"
                for i, n in sorted(usage[k].items(), key=lambda a: num(a[0]))
            ),
        )


def offline():
    by_sha = {sha(i.encode()): i for i in ids}

    def short(name):
        rows = read(X / "SHORT" / name)
        for r in rows:
            i = by_sha[r["series_sha256"]]
            assert r["input_sha256"] == H[i] and r["group_id"] == G[i]
            r["id"] = i
        assert len(rows) == 109 * 16
        return index(rows, "id", "arm")

    scores = short("handoff_B_series_arm.csv")
    events = short("handoff_C_events.csv")
    po = index(read(X / "P0/out/events.csv"), "id", "system")
    assert len(po) == 2289

    def hit(i, m, top=False):
        r = events[i, m]
        return int(r["first_event_rank_after_nms"] == "1") if top else int(r["hit"])

    def pct(sub, fn):
        return f"{grouped(sub, fn) * 100:.2f}"

    def cases(m, top=False):
        return {i for i in ids if hit(i, m, top)}

    for i in ids:
        for m, pm in [
            (B, "B0"),
            (M, "B0max"),
            (W, "W6"),
            ("L6/native", "L6"),
            ("B0+W6/mean", "B0+W6/mean"),
        ]:
            assert hit(i, m) == int(po[i, pm]["hit"])
            assert hit(i, m, True) == int(po[i, pm]["rank_after_nms"] == "1")
        assert (
            scores[i, C]["points_score_sha256"]
            == scores[i, "C20/max"]["points_score_sha256"]
        )
    print(
        "\nOFFLINE. ID, all-cuts SHA, any-cut SHA, group%, SHA%. top=one highest-scoring candidate"
    )
    main = "B0+W6/mean"
    nonpilot = [r["id"] for r in aliases if r["pilot_wave"] == "0"]
    six = [i for i in ids if G[i] in groups[:6]]
    for tag, sub in [
        ("full", ids),
        ("nonpilot", nonpilot),
        ("no-g2", [i for i in ids if G[i] != groups[1]]),
        ("nonpilot-no-g2", [i for i in nonpilot if G[i] != groups[1]]),
        ("six", six),
    ]:
        print(tag, len(sub), len({H[i] for i in sub}))
        for m in (B, M, C, W, "L6/native", main, "G60/mean", "G120/mean"):
            out = []
            for top in [True, False]:
                v = {i: hit(i, m, top) for i in sub}
                waves = defaultdict(list)
                for i in sub:
                    waves[H[i]].append(v[i])
                out.append(
                    f"{sum(v.values())} {sum(map(min, waves.values()))} {sum(map(max, waves.values()))} {pct(sub, v.get)} {grouped(sub, v.get, H) * 100:.2f}"
                )
            print(m, "top", out[0], "K", out[1])
    for top in (True, False):
        won = cases(W, top) - cases(C, top)
        lost = cases(C, top) - cases(W, top)
        exclusive = won - cases(B, top) - cases(M, top)
        other = {H[i] for m in (B, M, C) for i in cases(m, top)}
        print(
            "top" if top else "K",
            "W6>C",
            names(won),
            "W6<C",
            names(lost),
            "W6 only vs 3",
            names(exclusive),
            "absent at all other cuts",
            names(i for i in exclusive if H[i] not in other),
        )
    gains = cases(W) - cases(B)
    for tag, sub in [("retained", gains & cases(main)), ("lost", gains - cases(main))]:
        print(
            tag,
            names(sub),
            "also max",
            names(sub & cases(M)),
            "not max",
            names(sub - cases(M)),
            "not max SHA",
            len({H[i] for i in sub - cases(M)}),
        )
    print(
        "test vs prefix B0+W6/max changed",
        names(i for i in ids if hit(i, "B0+W6/max") != int(po[i, "B0+W6/max"]["hit"])),
    )
    print(
        "SHORT. Encodes, per 1k group, point burden, one-point hits. Group delta recall pp, AP, VUS (9 vs 6 groups)"
    )
    for m in (B, M, C, W, main, "G120/mean", "G60/mean", "G60/max"):
        enc = sum(int(scores[i, m]["n_encode"]) for i in ids)
        rate = grouped(
            ids,
            lambda i, m=m: (
                1000 * int(scores[i, m]["n_encode"]) / int(scores[i, m]["T"])
            ),
        )
        fp = sum(int(scores[i, m]["p99_over_normal_points"]) for i in ids)
        single = sum(hit(i, m) for i in ids if events[i, m]["event_length"] == "1")
        ds = []
        for sub in [ids, six]:
            ds.append(pct(sub, lambda i, m=m: hit(i, m) - hit(i, B)))
            for key in ("AP", "VUS_PR"):
                ds.append(
                    f"{grouped(sub, lambda i, m=m, key=key: float(scores[i, m][key]) - float(scores[i, B][key])):.5f}"
                )
        print(
            m,
            enc,
            f"{rate:.3f}",
            fp,
            single,
            *ds,
            "vs B0 +",
            names(cases(m) - cases(B)),
            "-",
            names(cases(B) - cases(m)),
        )
    cut = index(read(X / "CUT/out/arms.csv"), "pair", "method", "config")
    assert len(cut) == 2976
    print(
        "CUT. method, outcome, number of distinct pairs changed on at least one single-factor edge [range,grid,K,cal]"
    )
    for m in sorted({m for pair, m, config in cut}):
        for key in ("top1_event", "hit"):
            d = {
                (pair, config): r[key]
                for (pair, m2, config), r in cut.items()
                if m == m2
            }
            changes = []
            for j in range(4):
                changed = {
                    (pair, config)
                    for (pair, config), v in d.items()
                    if v != d[pair, config[:j] + "A" + config[j + 1 :]]
                }
                changes.append(len({pair for pair, config in changed}))
                if j == 3 and key == "hit":
                    for pair, t in sorted(changed):
                        for u in (t[:3] + "A", t):
                            r = cut[pair, m, u]
                            print(
                                "cal",
                                pair,
                                m,
                                u,
                                *[
                                    r[k]
                                    for k in (
                                        "f_range",
                                        "f_grid",
                                        "K",
                                        "f_cal",
                                        "top1_start",
                                        "ev_post_rank",
                                        "hit",
                                    )
                                ],
                            )
            print(m, key, changes)
    single = read(X / "SINGLE/out/rank.csv")
    assert len(single) == 24 * 19
    common = [
        num(i)
        for i in ids
        if events[i, B]["event_length"] == "1"
        and not any(
            0 < int(r["post"]) <= int(r["K"]) for r in single if r["num"] == num(i)
        )
    ]
    print("SINGLE 19-arm common misses", ",".join(sorted(common)))
    print(
        "zero changed pixel on all 240 styles",
        sorted(
            n
            for n in common
            if all(
                int(r["max_pixels"]) == 0
                for r in read(X / "SINGLE/out/style.csv")
                if r["num"] == n and r["width"] == "240"
            )
        ),
    )


def synthetic():
    print(
        "\nP1a. Highest-score ties at full K=1: earliest, worst, best, tied cases, number of starts containing event among top ties vs total"
    )
    for mode in ["full", "frozen"]:
        rows = []
        for seed in range(6):
            rows += json.loads((X / "P1A_P2B/r6" / f"{seed}_{mode}.json").read_text())[
                "rows"
            ][1:13]
        assert len({r["input_sha"] for r in rows}) == 72
        for m in ("L12patch", "max"):
            counts = Counter()
            for row in rows:
                v = np.array(row["arms"][m]["values"])
                starts = 2400 + 60 * np.flatnonzero(v == v.max())
                hit = (starts < row["b"]) & (starts + 240 > row["a"])
                assert int(hit[0]) == row["arms"][m]["target"]
                counts.update(
                    {
                        "early": int(hit[0]),
                        "worst": int(hit.all()),
                        "best": int(hit.any()),
                        "ties": int(len(hit) > 1),
                        "over": int(hit.sum()),
                        "n": len(hit),
                    }
                )
            print(mode, m, dict(counts))
    print(
        "P2b. target selected, center clipped samples, total FP/normal, mean AP when defined"
    )
    for mode in ("wide", "prefix", "gap", "match"):
        batches = [
            json.loads((X / "P1A_P2B/r6" / f"{seed}_{mode}.json").read_text())["rows"]
            for seed in range(6)
        ]
        for sample in zip(*batches):
            label = sample[0]["name"]
            block = [r["arms"]["L12patch"] for r in sample]
            aps = [r["ap"] for r in block if r["ap"] is not None]
            print(
                mode,
                label,
                sum(r["target"] for r in block),
                sum(r["clip"]["center"] for r in sample),
                sum(r["fp"] for r in block),
                sum(r["normal"] for r in block),
                round(mean(aps), 4) if aps else "-",
            )
    print("P1b: activated and exact / within 10% / total")
    folder = X / "P1B_P2A"
    spacing = read(folder / "spacing.csv")
    for layer in ("6", "12"):
        for subtract in ("0", "1"):
            for layout in ("fixed", "uneven"):
                cells = [
                    r
                    for r in spacing
                    if (r["layer"], r["subtract"], r["layout"])
                    == (layer, subtract, layout)
                ]
                assert len({r["name"] for r in cells}) == len(cells) == 20
                errors = [
                    abs(int(r["lag"]) / int(r["p"]) - 1)
                    for r in cells
                    if r["active"] == "1"
                ]
                print(
                    layer,
                    subtract,
                    layout,
                    errors.count(0),
                    sum(x <= 0.1 for x in errors),
                    len(cells),
                )
    print(
        "P2a: illegal timely, stream first timely, no alert on any of matched normal/rotate/jitter AND first timely on illegal, normal arm alarms by stream"
    )
    streams = index(read(folder / "streams.csv"), "name", "layer", "arm", "case")
    assert len(streams) == 2880
    for r in streams.values():
        d = np.fromstring(r["scores"], sep=" ")
        t = np.arange(1, 24) * 240 + 239
        assert len(d) == len(t)
        alarm = t[d > float(r["threshold"])]
        assert (
            len(alarm) == int(r["alerts"])
            and (str(alarm[0]) if len(alarm) else "") == r["stream_first"]
        )
        assert int(r["timely"]) == int(
            ((alarm >= int(r["a"])) & (alarm < int(r["b"]))).any()
        )
    for layer in ("6", "12"):
        for m in ("mean", "direct", "bag"):
            illegal = [
                r
                for (key, ly, a, c), r in streams.items()
                if (ly, a, c) == (layer, m, "illegal")
            ]
            assert len({r["original_sha"] for r in illegal}) == 48
            first = np.array(
                [
                    int(r["a"]) <= int(r["stream_first"] or -1) < int(r["b"])
                    for r in illegal
                ]
            )
            ctrl = np.array(
                [
                    [
                        bool(streams[r["name"], layer, m, case]["stream_first"])
                        for case in ("original", "rotate", "jitter")
                    ]
                    for r in illegal
                ]
            )
            print(
                layer,
                m,
                sum(int(r["timely"]) for r in illegal),
                first.sum(),
                (first & ~ctrl.any(1)).sum(),
                ctrl.sum(0).tolist(),
            )


def safeguards():
    sys.path.insert(0, str(ONLINE))
    import approval

    fr_path = DATA / "review6_future_replacement.json"
    fr = json.loads(fr_path.read_text())
    stage7 = ROOT.parent / "stage7/agents/S7_P1"
    sources = approval.current_sources(include_modules=False)
    for name, path in {
        "B0": stage7 / "s7_p1.py",
        "encode_s7_tokens": stage7 / "encode_s7_tokens.py",
        "prefix": ROOT / "S12_PREFIX/prefix.py",
        "cells": ROOT / "S12_PREFIX/cells.py",
        "visual": ROOT / "S12_PERIOD/visual.py",
        "period": ROOT / "S12_PERIOD/period.py",
    }.items():
        sources["module:" + name] = sha(path.read_bytes())
    kwargs = {
        "weights_sha": "8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba",
        "sources": sources,
    }
    print(
        "\nFR approval SHA",
        approval.verify_approval(DATA / "review6_approval.json", fr_path, **kwargs),
    )
    expected = {
        i: {m for (sid, m), r in R.items() if i == sid and r["status"] == "scored"}
        for i in ids
    }
    approval.validate_future_replacement(fr, expected_scored=expected, **kwargs)
    for item in fr["targets"]:
        assert len(item["arm_status"]) == 23
        for name, entry in item["arms"].items():
            assert entry["causal"] == (name != "fff_OFFLINE")
    # Fault injections operate exclusively on copies in memory before approval.
    for defect in ("omit_F1", "misclassify_F1"):
        sample = copy.deepcopy(fr)
        for item in sample["targets"]:
            if F not in item["arms"]:
                continue
            if defect == "omit_F1":
                del item["arm_status"][F], item["arms"][F]
            else:
                item["arms"][F]["causal"] = False
                item["arms"][F]["emitted_identical"]["test"] = False
        for independent in (False, True):
            try:
                approval.validate_future_replacement(
                    sample, expected_scored=expected if independent else None, **kwargs
                )
                outcome = "ACCEPT"
            except approval.EvidenceError:
                outcome = "REJECT"
            print(
                "pre-approval probe", defect, "independent roster", independent, outcome
            )
    v = ROOT / "S12_FUSE/V"
    frozen = json.loads((v / "eval_review6.json").read_text())
    assert sha((v / "eval_part_v.py").read_bytes()) == frozen["new"]
    print(
        "Part V published label-free snapshot only",
        len(frozen["scores"]),
        len(frozen["systems"]),
        len(frozen["changes"]),
        "remaining",
        450 - len(frozen["scores"]),
    )


def geometry():
    # Small token model. Feature scales differ. Only a
    # component of the query's direction relative to the donor is changed.
    aggregate = []
    for seed in range(12):
        rng = np.random.default_rng(seed)
        k, p, d = 16, 12, 32
        fit, donor, normal, event = rng.normal(size=(4, k, p, d))
        for z in (fit, donor, normal, event):
            z[:, :, :16] *= 0.10
        shift = np.eye(d)[0] * 1.5
        bank = donor + shift

        def score(f, r, normal=normal, event=event, shift=shift):
            k, p, d = f.shape
            pos = f.mean(0)
            flat = (f - pos).reshape(-1, d)
            cov = flat.T @ flat / len(flat)
            vals, vec = np.linalg.eigh(
                0.90 * cov + 0.10 * np.eye(d) * np.trace(cov) / d
            )
            inv = (vec / np.sqrt(vals)) @ vec.T

            def transform(x):
                z = (x - pos) @ inv
                return z / np.linalg.norm(z, axis=-1, keepdims=True)

            ref = transform(r).reshape(-1, d)

            def calc(x):
                sim = transform(x).reshape(-1, d) @ ref.T
                dist = 0.5 * (1 - sim.reshape(k, p, k, p).max(axis=3))
                return np.sort(dist, axis=2)[:, :, :5].mean()

            baseline = calc(normal)
            return [
                calc(event + v) - baseline for v in (shift, np.roll(shift, 1), -shift)
            ]

        aggregate.append([score(fit, fit), score(fit, bank), score(bank, bank)])
    print(
        "Synthetic normalized cosine, event minus normal, donor-aligned/orthogonal/opposed (12 seeds)"
    )
    for name, vals in zip(["SS", "SC", "CC"], np.transpose(aggregate, (1, 0, 2))):
        print(
            name,
            np.round(vals.mean(0), 4).tolist(),
            "negative seeds",
            (vals < 0).sum(0).tolist(),
        )


def timing(D):
    print(
        "\nTiming and event margins. Grace 0/60/120/239 is a post hoc diagnostic, not prospective credit."
    )
    for m in (F, P, arm("sc"), arm("ss")):
        sub = [i for i in ids if (i, m) in D]
        delays = [
            0 if E[i, m]["status"] == "in_event" else int(E[i, m]["after_end"] or 999)
            for i in sub
        ]
        gap = min(
            np.min(
                np.abs(
                    D[i, m]["y"][D[i, m]["over"]]
                    - float(R[i, m]["prefix_threshold_raw"])
                )
            )
            for i in sub
        )
        print(
            m,
            [sum(d <= k for d in delays) for k in (0, 60, 120, 239)],
            f"min raw event margin {gap:.5g}",
        )
        for title, cohort in [
            ("without 015/123", [i for i in sub if num(i) not in ("015", "123")]),
            ("without g2", [i for i in sub if G[i] != groups[1]]),
        ]:
            print(title, summary([oriented(D[i, m]) for i in cohort]))
    for r in read(X / "P0/out/ledger.csv"):
        i = r["id"]
        if (
            r["system"] == "B0+W6/mean"
            and next(q for q in aliases if q["id"] == i)["W6"] == "1"
            and int(r["post_fused"]) > int(r["K"])
        ):
            print(
                "fusion loss",
                num(i),
                r["K"],
                *[f"{float(r['delta_' + k]):.4f}" for k in ("B0", "second", "fused")],
            )


def report(args):
    d = replay(args.scores)
    if args.records:
        records(args.records)
    online(d)
    timing(d)
    saturation(d, args.ucr)
    offline()
    synthetic()
    geometry()
    safeguards()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--records", type=Path)
    parser.add_argument(
        "--ucr", type=Path, help="optional official UCR ZIP for 015/123 frame check"
    )
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("assertions required; run without -O")
    out = io.StringIO()
    with redirect_stdout(out):
        report(args)
    result = out.getvalue()
    if args.check:
        expected = (HERE / "pr123_review7_results.txt").read_text(encoding="utf-8")
        if not args.records:
            expected = "".join(
                s
                for s in expected.splitlines(True)
                if not s.startswith(
                    (
                        "RECORDS ",
                        "K 3 banks ",
                        "K 16 banks ",
                        "K 64 banks ",
                        "K 256 banks ",
                    )
                )
            )
        if not args.ucr:
            expected = "".join(
                s
                for s in expected.splitlines(True)
                if not s.startswith(
                    ("015 all ", "123 all ", "015 local ", "123 local ")
                )
            )
        if result != expected:
            import difflib

            sys.exit(
                "".join(
                    difflib.unified_diff(
                        expected.splitlines(True), result.splitlines(True)
                    )
                )
            )
        print(
            "Review 7 replay OK",
            "records" if args.records else "no records",
            "with UCR" if args.ucr else "no UCR",
        )
    else:
        print(result, end="")


if __name__ == "__main__":
    main()

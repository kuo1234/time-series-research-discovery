"""Read-only PR 123 audit of published E1/synthetic tables at fd7aee0.
Python 3.10+ and NumPy. No benchmark loader, weights, label files or network.
Run without -O. Use --check to verify the saved text.
"""

import contextlib
import csv
import hashlib
import io
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
X = ROOT / "S12_X"
P = X / "P0"
L = X / "LAYER"
O = ROOT / "S12_PREFIX/online"
A = X / "P1A_P2B/out"
B = X / "P1B_P2A"
B0, MAX, W, F, H = "B0", "B0max", "W6", "B0+W6/mean", "B0+L6/mean"
SHOW = [B0, MAX, "L6", W, F, H]
SINGLE = [B0, MAX, "L4", "L6", "L8", "L10", "L12", "M5", W]


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def index(data, *keys):
    out = {tuple(r[k] for k in keys) if len(keys) > 1 else r[keys[0]]: r for r in data}
    assert len(data) == len(out)
    return out


def sha(b):
    return hashlib.sha256(b).hexdigest()


def short(i):
    return i.split("::")[1][:3]


def names(ids):
    return ",".join(sorted(map(short, ids))) or "-"


def bins(ids, key):
    groups = defaultdict(list)
    for i in ids:
        groups[key(i)].append(i)
    return groups


def rates(ids, fn, key):
    return {k: mean(map(fn, v)) for k, v in sorted(bins(ids, key).items())}


def pc(x):
    return f"{100 * x:.2f}"


v = index(rows(P / "out/verify.csv"), "id")
ids = sorted(v)
assert len(ids) == len(set(map(short, ids))) == 109
run = json.loads((L / "run.json").read_text())
cached = index(run["cache_records"], "id")
arms = index(rows(P / "out/arms.csv"), "id", "system")
events = index(rows(P / "out/events.csv"), "id", "system")
ledger = index(rows(P / "out/ledger.csv"), "id", "system")
layer = index(rows(L / "system_metrics.csv"), "id", "system")
gate = index(rows(P / "out/gate_signals.csv"), "id", "second")
grp = {i: v[i]["group_id"] for i in ids}
hashes = {i: cached[i]["input_sha256"] for i in ids}
peers = bins(ids, hashes.get)
pairs = [a for a in peers.values() if len(a) > 1]
groups = sorted(set(grp.values()), key=lambda g: (-list(grp.values()).count(g), g))
pilot = set(index(rows(X / "A/series.csv"), "id")).intersection(ids)
assert len(pilot) == 11
event = {i: tuple(int(events[i, B0][k]) for k in ("event_start", "event_stop")) for i in ids}
cut = {i: int(v[i]["train_end"]) for i in ids}
budget = {i: int(v[i]["K"]) for i in ids}
selected = {k: list(map(int, r["selected"].split())) for k, r in arms.items()}


def hit(i, m):
    return int(events[i, m]["hit"])


def ge(ids_, fn):
    return mean(rates(ids_, fn, grp.get).values())


def hmean(ids_, fn, group=False):
    waves = bins(ids_, hashes.get)

    def calc(x):
        return mean(map(fn, waves[x]))

    if group:
        return mean(rates(waves, calc, lambda x: grp[waves[x][0]]).values())
    return mean(map(calc, waves))


def audit():
    roster = index(rows(O / "cohort.csv"), "id")
    assert set(ids) == set(roster) == set(cached)
    assert run["runner_sha256"] == sha((L / "run_layers.py").read_bytes())
    assert run["pool_csv_sha256"] == sha((L / "pool.csv").read_bytes())
    assert run["s7_readout_sha256"] == sha((ROOT.parent / "stage7/agents/S7_P1/s7_p1.py").read_bytes())
    assert len(groups) == 9 and set(arms) == set(events)
    assert len(arms) == 109 * 21 and len(layer) == 109 * 20
    hand = index(rows(L / "handoff/B_series_arms.csv"), "series_sha256", "arm")
    offsets = json.loads((P / "out/windows_index.json").read_text())["records"]
    other = index(
        json.loads((L / "handoff/candidate_scores.index.json").read_text())["records"],
        "series_sha256",
        "arm",
    )
    changed = Counter()
    wrong_g4 = []
    for i in ids:
        r, c, t, d = v[i], cut[i], int(v[i]["T"]), sha(i.encode())
        assert roster[i]["E"] == "1" and roster[i]["group"] == grp[i]
        assert (int(roster[i]["train_end"]), int(roster[i]["T"])) == (c, t)
        assert d == r["id_sha256"] and r["runner_sha256"] == run["runner_sha256"]
        assert all(
            r[k] == "1"
            for k in (
                "input_sha_match",
                "enc_starts_sha_match",
                "cache_sha_match",
                "l12_parity_ok",
                "n_events",
            )
        )
        assert float(r["l12_vs_b0_max_abs_recomputed"]) == 0 == float(cached[i]["l12_b0_max_abs"])
        enc = np.arange(0, t - 239, 60, dtype="<i8")
        cand = np.arange(c, t // 60 * 60 - 239, 60, dtype="<i8")
        refs = np.linspace(0, len(enc) - 1, min(1500, len(enc)), dtype="<i8")
        test = enc + 240 > c
        legal = len(refs) - (
            np.searchsorted(enc[refs], enc + 240) - np.searchsorted(enc[refs], enc - 240, side="right")
        )
        assert int(r["n_cand"]) == len(cand) and budget[i] == (len(cand) + 99) // 100
        assert sha(cand.tobytes()) == r["cand_starts_sha256"]
        assert sha(enc.tobytes()) == cached[i]["starts_sha256"]
        assert int(gate[i, W]["g4_legal_min"]) == min(legal)
        if min(legal) != min(legal[test]):
            wrong_g4.append(i)
        for m in run["systems"]:
            b = hand[d, m]
            assert b["encode_starts_sha256"] == cached[i]["starts_sha256"]
            assert b["starts_sha256"] == r["cand_starts_sha256"]
            assert b["refs_sha256"] == sha(refs.tobytes())
            assert b["ref_starts_sha256"] == sha(enc[refs].tobytes())
            assert b["valid_mask_sha256"] == sha((legal[test] >= 3).astype("u1").tobytes())
        a, z = event[i]
        for m in run["systems"] + [MAX]:
            e, s, q = events[i, m], selected[i, m], arms[i, m]
            assert (int(e["event_start"]), int(e["event_stop"])) == (a, z)
            assert e["group_id"] == q["group_id"] == grp[i] and e["event_id"] == "1"
            assert len(s) == budget[i] and int(e["kth_window"]) == s[-1]
            assert all(c <= x <= cand[-1] and (x - c) % 60 == 0 for x in s)
            assert all(y - x >= 120 for x, y in zip(sorted(s), sorted(s)[1:]))
            flags = [x < z and x + 240 > a for x in s]
            assert any(flags) == hit(i, m) == int(q["hits"])
            assert len(s) - sum(flags) == int(q["fully_normal_selected"])
            if any(flags):
                assert flags.index(True) + 1 == int(e["rank_after_nms"])
            if m in SINGLE:
                alt = "B0_window_max" if m == MAX else m
                if offsets[i + "|" + m]["sha256"] != other[d, alt]["score_sha256"]:
                    changed[m] += 1
                if m != MAX:
                    assert hit(i, m) == int(layer[i, m]["event_hits"])
                    assert abs(float(q["AP"]) - float(layer[i, m]["ap"])) < 1e-12
            if m.endswith("/mean"):
                w = ledger[i, m]
                assert (
                    abs(float(w["delta_fused"]) - (float(w["delta_B0"]) + float(w["delta_second"])) / 2)
                    < 1e-9
                )
    print(
        "verified ID / groups / candidates / K / replay rows / mask records",
        len(ids),
        len(groups),
        sum(int(r["n_cand"]) for r in v.values()),
        sum(budget.values()),
        len(arms),
        len(hand),
    )
    manifest = json.loads((L / "handoff/handoff_index.json").read_text())
    for filename, rec in manifest["files"].items():
        file = L / "handoff" / filename
        if file.is_file():
            assert sha(file.read_bytes()) == rec["sha256"]
    assert not changed
    print("single score index SHA differences", dict(changed), "g4 min differences", names(wrong_g4))


def duplicates():
    print("\n[replication unit]")
    print("input multiplicities", sorted(Counter(map(len, peers.values())).items()))
    for field in ["score_cache_sha256", "baseline_sha256"]:
        assert {tuple(vs) for vs in bins(ids, lambda i, field=field: cached[i][field]).values()} == {
            tuple(vs) for vs in peers.values()
        }
    for label, f in [
        ("group", grp.get),
        ("interval", event.get),
        ("cut", cut.get),
        ("phase", lambda i: cut[i] % 60),
        ("K", budget.get),
    ]:
        print("pairs differing", label, sum(len(set(map(f, p))) > 1 for p in pairs))
    assert all(len(p) == 2 and grp[p[0]] == grp[p[1]] for p in pairs)
    for a, b in pairs:
        diff = [m for m in SHOW if hit(a, m) != hit(b, m)]
        if diff:
            print(
                "same scores, changed hits",
                short(a),
                short(b),
                event[a],
                event[b],
                (cut[a], cut[b]),
                (budget[a], budget[b]),
                *diff,
            )
    print("groups: IDs waves interval patterns B0 max L6 W6 fusion H")
    for j, g in enumerate(groups, 1):
        sub = [i for i in ids if grp[i] == g]
        print(
            "g" + str(j),
            len(sub),
            len(set(map(hashes.get, sub))),
            len(set(map(event.get, sub))),
            *[sum(hit(i, m) for i in sub) for m in SHOW],
        )
    print(
        "pilot hash aliases",
        names(i for i in ids if i not in pilot and hashes[i] in set(map(hashes.get, pilot))),
    )
    for m in SHOW:

        def f(i, m=m):
            return hit(i, m)

        print(
            m,
            "hits / ID% / wave% / group% / group-wave%",
            sum(map(f, ids)),
            *map(pc, (mean(map(f, ids)), hmean(ids, f), ge(ids, f), hmean(ids, f, True))),
        )
    for name, sub in [
        ("all", ids),
        ("no singletons", [i for i in ids if groups.index(grp[i]) < 6]),
        ("nonpilot IDs", [i for i in ids if i not in pilot]),
        ("nonpilot waves", [i for i in ids if hashes[i] not in set(map(hashes.get, pilot))]),
    ]:
        print(
            name,
            len(sub),
            len(set(map(hashes.get, sub))),
            "hits",
            *[sum(hit(i, m) for i in sub) for m in SHOW],
        )
        for m in [W, "L6", F, H]:

            def fn(i, m=m):
                return hit(i, m) - hit(i, MAX)

            print(
                m,
                "- max, +/- group-pp group-wave-pp",
                sum(fn(i) > 0 for i in sub),
                sum(fn(i) < 0 for i in sub),
                pc(ge(sub, fn)),
                pc(hmean(sub, fn, True)),
            )
    for m, n in [(F, B0), (F, W), (W, MAX), ("L6", MAX), (H, MAX), (W, "L6")]:

        def diff(i, m=m, n=n):
            return hit(i, m) - hit(i, n)

        data = list(rates(ids, diff, grp.get).values())
        draws = np.random.default_rng(0).choice(data, (10000, 9)).mean(1)
        print(
            m,
            "-",
            n,
            "wins",
            names(i for i in ids if diff(i) > 0),
            "losses",
            names(i for i in ids if diff(i) < 0),
            "group signs",
            *(sum(np.sign(x) == s for x in data) for s in (1, -1, 0)),
            "percentile pp",
            *(pc(x) for x in np.quantile(draws, [0.025, 0.975])),
        )


def exact():
    print("\n[exact group percentile, all 9^9 ordered resamples via integer convolution]")
    unit = math.lcm(*Counter(grp.values()).values())
    for m, n in [(F, B0), (W, B0), (MAX, B0), (W, MAX), ("L6", MAX), (H, MAX), (F, MAX)]:
        jumps = [
            round(unit * x) for x in rates(ids, lambda i, m=m, n=n: hit(i, m) - hit(i, n), grp.get).values()
        ]
        dist = Counter({0: 1})
        for _ in groups:
            step = Counter()
            for s, count in dist.items():
                for d in jumps:
                    step[s + d] += count
            dist = step
        total = sum(dist.values())
        assert total == 9**9

        def quantile(k, dist=dist, total=total):
            c = 0
            for x, nx in sorted(dist.items()):
                c += nx
                if 40 * c >= k * total:
                    return pc(x / (9 * unit))

        print(
            m,
            "-",
            n,
            "pp",
            pc(mean(jumps) / unit),
            quantile(1),
            quantile(39),
            "mass at zero",
            f"{dist[0] / total:.6f}",
        )


def windows(starts, limit=math.inf):
    # Build the longest rank prefix under a label-free union cap. Never skip a rank.
    covered = set()
    n = 0
    for s in starts:
        more = covered.union(range(s, s + 240))
        if len(more) > limit:
            break
        covered = more
        n += 1
    return n, covered


def lengths():
    print("\n[limits of the published arm set]")
    systems = run["systems"] + [MAX]
    assert set(systems) == {m for i, m in arms}

    def any_hit(i):
        return any(hit(i, m) for m in systems)

    failed = [i for i in ids if not any_hit(i)]
    print("never hit IDs", names(failed))
    print("never hit at any cut", [names(p) for p in peers.values() if not any(map(any_hit, p))])
    print(
        "always missed by both pooling rules, but hit by some other arm",
        [
            names(p)
            for p in peers.values()
            if not any(hit(i, m) for i in p for m in (B0, MAX)) and any(map(any_hit, p))
        ],
    )
    for i in failed:
        print(
            short(i),
            "group",
            groups.index(grp[i]) + 1,
            "K / best rank",
            budget[i],
            min(int(events[i, m]["rank_after_nms"]) for m in systems),
        )
    for lo, hi in [(1, 2), (2, 60), (60, math.inf)]:
        sub = [i for i in ids if lo <= event[i][1] - event[i][0] < hi]
        print(
            "length",
            lo,
            hi,
            "IDs / waves / B0 max L6 W6 F H / any",
            len(sub),
            len(set(map(hashes.get, sub))),
            *[sum(hit(i, m) for i in sub) for m in SHOW],
            sum(map(any_hit, sub)),
        )
    for m in SHOW:
        print(
            m,
            "top1 midpoint",
            sum(selected[i, m][0] <= (sum(event[i]) - 1) // 2 < selected[i, m][0] + 240 for i in ids),
            "new beyond B0 and max",
            names(i for i in ids if hit(i, m) and not (hit(i, B0) or hit(i, MAX))),
            "miss and first retained event score tied with K",
            names(
                i
                for i in ids
                if not hit(i, m) and events[i, m]["first_event_score"] == events[i, m]["kth_score"]
            ),
        )


def diagnostics():
    print("\n[coverage, dilution, gate]")
    for m in SHOW:
        out = Counter()
        for i in ids:
            a, b = event[i]
            n, cov = windows(selected[i, m])
            count = len(cov.intersection(range(a, b)))
            out.update(
                {
                    "total": len(cov),
                    "normal": len(cov) - count,
                    "episodes": sum(x - 1 not in cov for x in cov),
                    "half": int(2 * count >= b - a),
                    "midpoint": int((a + b - 1) // 2 in cov),
                    "rank1": int(int(events[i, m]["rank_after_nms"]) == 1),
                    "pre": int(1 <= int(events[i, m]["rank_before_nms"]) <= n),
                }
            )
        out["flip_pairs"] = sum(hit(i, m) != hit(j, m) for i, j in pairs)
        out["mean_AP_x10000"] = round(mean(float(arms[i, B0 if m == MAX else m]["AP"]) for i in ids) * 10000)
        print(m, dict(out))
    for m in [W, "L6", F, H]:
        sub = [m, MAX]
        cap = {i: min(len(windows(selected[i, j])[1]) for j in sub) for i in ids}
        for j in sub:
            hits = {}
            costs = Counter()
            for i in ids:
                a, b = event[i]
                n, cov = windows(selected[i, j], cap[i])
                c = len(cov.intersection(range(a, b)))
                hits[i] = int(c > 0)
                costs.update({"K": n, "time": len(cov), "normal": len(cov) - c})
            print(
                m,
                "vs max cap",
                sum(cap.values()),
                j,
                dict(costs),
                "hits",
                sum(hits.values()),
                pc(ge(ids, hits.get)),
                "dropped",
                names(i for i in ids if hits[i] < hit(i, j)),
            )
    for i in ids:
        if hit(i, "L6") and not hit(i, MAX) and not hit(i, B0):
            p = peers[hashes[i]]
            print(
                "797-like",
                short(i),
                "wave",
                hashes[i][:10],
                "siblings",
                [(short(j), [hit(j, m) for m in SHOW]) for j in p],
            )
    subset = [i for i in ids if grp[i] == groups[1] and cut[i] == 2046]
    print(
        "g2 cut 2046",
        len(subset),
        "B0 winner counts",
        sorted(Counter(selected[i, B0][0] for i in subset).items()),
    )
    for m in SHOW:
        print(
            m,
            "g2 cut=2046, other g2, rest",
            *[
                sum(hit(i, m) for i in ids if f(i))
                for f in (
                    lambda i: i in subset,
                    lambda i: i not in subset and grp[i] == groups[1],
                    lambda i: grp[i] != groups[1],
                )
            ],
        )
    print("rescues vs B0 also hit by max", names(i for i in ids if hit(i, F) > hit(i, B0) and hit(i, MAX)))
    print(
        "union bounds B0|W6, MAX|W6, MAX|L6, MAX|F",
        *[sum(max(hit(i, m), hit(i, n)) for i in ids) for m, n in ((B0, W), (MAX, W), (MAX, "L6"), (MAX, F))],
    )
    for i in ids:
        if hit(i, W) and not hit(i, F):
            r = ledger[i, F]
            print(
                "lost W6",
                short(i),
                "W first vs fused first and K",
                events[i, W]["first_event_window"],
                r["event_window"],
                r["kth_window"],
                *(f"{float(r[k]):+.4f}" for k in ("delta_B0", "delta_second", "delta_fused")),
            )
    for m in run["systems"]:
        if "+" in m:
            print(
                "prefix vs test flips",
                m,
                names(i for i in ids if hit(i, m) != int(layer[i, m]["event_hits"])),
            )
    for m in [F, H, "B0+W6/max"]:
        r = {i: hit(i, m) - hit(i, B0) for i in ids}
        print(
            "gate",
            m,
            "oracle",
            sum(max(hit(i, m), hit(i, B0)) for i in ids),
            "two-class training/held folds",
            *(
                sum({-1, 1}.issubset({r[i] for i in ids if (grp[i] == g) == keep}) for g in groups)
                for keep in (False, True)
            ),
        )
    sample = index(rows(P / "ln_post/sample.csv"), "id")
    ev = index(rows(P / "ln_post/out/eval.csv"), "id", "arm")
    assert len(ev) == len(sample) * 9
    for i in sample:
        meta = json.loads((P / "ln_post/out/meta" / (sha(i.encode())[:24] + ".json")).read_text())
        assert meta["ln12_identical"] and meta["ln12_vs_native_max_abs"] == 0
        assert meta["fingerprint"]["input_sha256"] == hashes[i]
        for m, n in [("X6", "L6"), ("N12", B0), ("N12max", MAX)]:
            assert int(ev[i, m]["hit"]) == hit(i, n)
    print(
        "ln_post sample IDs / waves / extra L6!=B0max only",
        len(sample),
        len(set(map(hashes.get, sample))),
        sum(r["why"] == "L6!=B0max" for r in sample.values()),
    )
    for m, n in [("LN6", "X6"), ("N12", "X12"), ("cos-LN6", "cos-X6"), ("X6", "N12")]:
        print(
            m,
            n,
            "hit flips",
            names(i for i in sample if ev[i, m]["hit"] != ev[i, n]["hit"]),
            "rank changes",
            sum(ev[i, m]["rank_after_nms"] != ev[i, n]["rank_after_nms"] for i in sample),
        )
    for m in ["X6", "LN6", "cos-X6", "cos-LN6"]:
        print(
            m,
            "797-like retained",
            names(i for i in sample if "797type" in sample[i]["why"] and ev[i, m]["hit"] == "1"),
        )


def synthetic_images():
    print("\n[P1a / P2b]")
    cases = []
    for seed in range(6):
        for mode in ("full", "F1", "prefix"):
            data = json.loads((A / f"{seed}_{mode}.json").read_text())
            assert data["manifest"] == sha((A / "manifest.json").read_bytes())
            for r in data["rows"]:
                a, b = r["a"], r["b"]
                for value in r["arms"].values():
                    arr = np.array(value["values"])
                    assert len(arr) == 100 and 2400 + 60 * arr.argmax() == value["top"]
                    assert (value["top"] < b and value["top"] + 240 > a) == value["target"]
                if mode == "full" and r["event"]:
                    arm = r["arms"]
                    scores = np.array(arm["max"]["values"])
                    ties = 2400 + 60 * np.where(scores == max(scores))[0]
                    good = (ties < b) & (ties + 240 > a)
                    cases.append((seed, r["name"], arm["L12patch"]["target"], len(ties), good.tolist()))
    for name, sub in [("all", cases)] + [
        (k, [r for r in cases if r[1].startswith(k)]) for k in ("center", "border", "edge")
    ]:
        print(
            name,
            "N, mean, max(tied, early, late, all hit, any hit, uniform expectation)",
            len(sub),
            sum(r[2] for r in sub),
            sum(r[3] > 1 for r in sub),
            sum(r[4][0] for r in sub),
            sum(r[4][-1] for r in sub),
            sum(all(r[4]) for r in sub),
            sum(any(r[4]) for r in sub),
            round(sum(mean(r[4]) for r in sub), 3),
        )
    # Rebuild the synthetic render coordinates ONLY, no scoring or real signals.
    clips = defaultdict(list)
    t = np.arange(8580)
    for seed in range(6):
        rng = np.random.default_rng(seed)
        u = t * 2 * np.pi / (37, 83, 151)[seed // 2] + rng.uniform(0, 2 * np.pi)
        x = np.sin(u) + 0.22 * np.cos(3 * u) + rng.normal(0, 0.055, len(t))
        mat = np.column_stack(((t + 1) / 2400, np.ones(len(t))))
        trend = mat @ np.linalg.lstsq(mat[:2400], x[:2400], rcond=None)[0]
        bottom, h = min((x - trend)[:2400]), max((x - trend)[:2400])
        for k, delta in [
            ("clean", 0.0),
            ("shift", 1.0),
            ("double", x[5400:5640]),
            ("drift", np.linspace(0, 0.4, 240)),
        ]:
            y = x[5400:5640] + delta - trend[5400:5640]
            clips[k].append(int(((y < bottom) | (y > h)).sum()))
    for k, ns in clips.items():
        print(k, "out-of-axis sample centers /1440", sum(ns), ns)


def synthetic_time():
    print("\n[P1b / P2a]")
    p = index(rows(B / "periods.csv"), "name", "layer", "arm")
    maps = bins(rows(B / "monitor.csv"), lambda r: (r["name"], r["layer"]))
    q = index(rows(B / "pairs.csv"), "name", "layer", "arm", "case")
    assert len(p) == 700 and len(q) == 2304
    for depth in ["6", "12"]:
        cur = [
            r for (n, k, m), r in p.items() if k == depth and m == "main" and n.startswith(("base", "harm"))
        ]
        act = [r for r in cur if r["ratio"]]
        wrong = [r for r in act if abs(float(r["ratio"]) - 1) > 0.10000001]
        print(
            depth,
            "active / right / wrong lag counts",
            len(act),
            len(act) - len(wrong),
            sorted(Counter((int(r["name"].split("_")[1]), int(r["lag"])) for r in wrong).items()),
        )
        for period in [48, 60, 120, 160, 240]:
            sub = [r for r in cur if r["name"].split("_")[1] == str(period)]
            print(
                "P, joint repeat, active /4, lags",
                period,
                math.lcm(period, 60),
                sum(int(r["active"]) for r in sub),
                *[int(r["lag"]) for r in sub],
            )
        rebounds = []
        for r in act:
            t = [(int(e["at"]), float(e["sim"])) for e in maps[r["name"], depth]]
            loss = next((at for at, y in t if at < 6000 and y < float(r["peak"]) / 2), None)
            assert loss == (int(r["lost"]) if r["lost"] else None)
            if loss:
                rebounds.append(next(at for at, y in t if at > loss and y >= float(r["peak"]) / 2))
        print(
            "first rebounds, early, range",
            len(rebounds),
            sum(x < 6000 for x in rebounds),
            min(rebounds),
            max(rebounds),
        )
        for offset in ["0", "53"]:
            block = sorted(
                n
                for n, k, m, c in q
                if k == depth and n.split("_")[1] == offset and m == "direct" and c == "illegal"
            )
            assert len(block) == 24
            for arm in ["direct", "bag"]:
                counts = Counter()
                for n in block:

                    def scores(a, c, n=n, depth=depth):
                        return np.array(q[n, depth, a, c]["scores"].split(), float)

                    inside = {}
                    for case in ["original", "rotate", "jitter", "illegal"]:
                        r = q[n, depth, arm, case]
                        a, b = int(r["a"]), int(r["b"])
                        starts = np.arange(1, 24) * 240
                        mask = (starts < b) & (starts + 240 > a)
                        z = scores(arm, case)
                        assert np.array_equal(
                            scores("bag", case),
                            np.minimum(scores("direct", case), scores("reverse", case)),
                        )
                        alerts = z > float(r["threshold"])
                        inside[case] = bool(mask[z.argmax()])
                        assert int(r["hit"]) == inside[case] and int(r["alerts"]) == sum(alerts)
                        if case == "illegal":
                            counts["hit"] += int(inside[case])
                            counts["pre"] += int(alerts[starts + 239 < a].any())
                            counts["first_timely"] += int(alerts.any() and a <= starts[alerts][0] + 239 < b)
                            counts["timely"] += int(r["timely"])
                        else:
                            counts["fp"] += int(alerts.sum())
                            counts[case] += int(alerts.any())
                    counts["only"] += int(inside["illegal"] and sum(inside.values()) == 1)
                print(depth, "offset", offset, arm, "/24, fp /1656", dict(counts))


def aliases():
    # One row per ID. Link repeated waves by full digest without concatenating ID fragments.
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(
        [
            "id",
            "other_id",
            "group",
            "input_sha256",
            "baseline_sha256",
            "score_cache_sha256",
            "pilot_wave",
            "train_end",
            "phase",
            "K",
            "a",
            "b",
            *SHOW,
            "emission_in_event",
        ]
    )
    for i in ids:
        a, b = event[i]
        j = next((x for x in peers[hashes[i]] if x != i), "")
        releases = range(((cut[i] + 59) // 60) * 60 + 239, int(v[i]["T"]), 60)
        writer.writerow(
            [
                i,
                j,
                grp[i],
                hashes[i],
                cached[i]["baseline_sha256"],
                cached[i]["score_cache_sha256"],
                int(any(x in pilot for x in peers[hashes[i]])),
                cut[i],
                cut[i] % 60,
                budget[i],
                a,
                b,
                *[hit(i, m) for m in SHOW],
                int(any(a <= t < b for t in releases)),
            ]
        )
    return stream.getvalue()


def crop():
    print("\n[fixed grid, remove earlier competitors only]")
    previous = json.loads((P / "out_archive/b_windows.json").read_text())
    offsets = json.loads((P / "out/windows_index.json").read_text())["records"]
    assert set(previous) == pilot
    for i in sorted(previous):
        f = np.array(previous[i]["arms"][B0], dtype="<f8")
        assert sha(f.tobytes()) == offsets[i + "|B0"]["sha256"]
        starts = cut[i] + 60 * np.arange(len(f))
        later = max(cut[j] for j in peers[hashes[i]])
        for c in sorted({cut[i], later}):
            take = []
            for k in starts[np.argsort(-f, kind="stable")]:
                if k >= c and all(abs(k - o) >= 120 for o in take):
                    take.append(int(k))
            if c == cut[i]:
                assert take[: budget[i]] == selected[i, B0]
            if later > cut[i]:
                a, b = event[i]
                rank = next(j + 1 for j, s in enumerate(take) if s < b and s + 240 > a)
                print(
                    short(i),
                    "min start / candidates / K / first 3 / event rank",
                    c,
                    len(starts[starts >= c]),
                    budget[i],
                    take[:3],
                    rank,
                )


def budgets():
    print("\n[rank truncation, diagnostic only]")

    def first_max(i):
        return int(events[i, MAX]["rank_after_nms"]) == 1

    def first_w(i):
        return int(events[i, W]["rank_after_nms"]) == 1

    for m in SHOW:

        def first(i, m=m):
            return int(events[i, m]["rank_after_nms"]) == 1

        # Fixed cap depends only on K and minimum NMS spacing, not on either ranking.
        keep = {i: windows(selected[i, m], 120 * (budget[i] + 1)) for i in ids}
        print(
            m,
            "rank 1 vs max +/-",
            sum(first(i) > first_max(i) for i in ids),
            sum(first(i) < first_max(i) for i in ids),
            "rank1 group%",
            pc(ge(ids, first)),
            "min-span cap K/hits",
            sum(n for n, _ in keep.values()),
            sum(bool(s.intersection(range(*event[i]))) for i, (_, s) in keep.items()),
        )
    for label, sub in [
        ("all", ids),
        ("no singletons", [i for i in ids if grp[i] in groups[:6]]),
        ("no pilot wave", [i for i in ids if hashes[i] not in set(map(hashes.get, pilot))]),
    ]:

        def fn(i):
            return first_w(i) - first_max(i)

        print(
            label,
            "first W6 / max, +/-, pp and group-wave pp",
            sum(map(first_w, sub)),
            sum(map(first_max, sub)),
            sum(fn(i) > 0 for i in sub),
            sum(fn(i) < 0 for i in sub),
            pc(ge(sub, fn)),
            pc(hmean(sub, fn, True)),
        )
    for g in [groups[1], groups[2]]:
        for i, j in pairs:
            if grp[i] == g and (hit(i, B0) != hit(j, B0) or hit(i, MAX) != hit(j, MAX)):
                print(
                    "matched",
                    short(i),
                    short(j),
                    "cut",
                    cut[i],
                    cut[j],
                    "B0",
                    selected[i, B0],
                    selected[j, B0],
                    "max",
                    selected[i, MAX],
                    selected[j, MAX],
                )
    for m in [W, "L6", F]:
        print(
            m,
            "rescued vs B0, retained beyond max across ALL observed aliases",
            [
                names(p)
                for p in peers.values()
                if all(hit(i, m) and not hit(i, B0) and not hit(i, MAX) for i in p)
            ],
        )


def online():
    sys.path.insert(0, str(O))
    import logic
    from online_contracts import source_ledger

    print("\n[online geometry only, no v3 scores]")
    feasible, cal, delay, counts = {}, {}, {}, []
    for i in ids:
        t, c = int(v[i]["T"]), cut[i]
        a, b = event[i]
        starts, pref, _, test = logic.window_layout(t, c)
        releases = starts[test] + 239
        feasible[i] = int(((a <= releases) & (releases < b)).any())
        delay[i] = int(min(releases[releases >= a]) - a) if max(releases) >= a else None
        ref = starts[np.linspace(0, len(pref) - 1, min(1500, len(pref)), dtype=int)]
        lo = np.searchsorted(ref, starts[pref] - 240, side="right")
        hi = np.searchsorted(ref, starts[pref] + 240)
        cal[i] = int((len(ref) - hi + lo >= 3).sum())
        counts.append(len(test))
        assert len(test) > 0 and len(ref) >= 3
    print(
        "release ceiling hits/group%",
        sum(feasible.values()),
        pc(ge(ids, feasible.get)),
        "no slot",
        names(i for i in ids if not feasible[i]),
    )
    print(
        "calibration unavailable",
        names(i for i in ids if not cal[i]),
        "valid prefix queries <100",
        sum(n < 100 for n in cal.values()),
        "test windows",
        sum(counts),
    )
    for g in groups:
        subset = [i for i in ids if grp[i] == g]
        print("g" + str(groups.index(g) + 1), "possible / N", sum(map(feasible.get, subset)), len(subset))
    print(
        "feasible single point IDs",
        names(i for i in ids if feasible[i] and event[i][1] - event[i][0] == 1),
    )
    missed = [i for i in ids if not any(hit(i, m) for m in run["systems"] + [MAX])]
    print("no slot among all-arm misses", sum(not feasible[i] for i in missed), "/", len(missed))
    print("no slot among recoveries vs B0")
    for m in [MAX, "L6", W, F]:
        sub = [i for i in ids if hit(i, m) > hit(i, B0)]
        print(m, sum(not feasible[i] for i in sub), "/", len(sub))
    for i in ids:
        if short(i) in {"474", "495", "797", "049", "780", "806"}:
            print(
                short(i),
                "length",
                event[i][1] - event[i][0],
                "next emission delay",
                delay[i],
                "calibration count",
                cal[i],
            )
    # The layout fix is real. Probe the independent validation with malformed but in-bounds indices.
    cross = np.arange(16) * 240 + 1661
    refs, target = logic.joint_reference_layout(16, {"cross": (None, cross)})
    assert np.array_equal(refs["cross"], np.arange(16, 32)) and target == 32
    parts = [("fit_cross", cross, "d"), ("cross", cross, "d"), ("target", np.arange(20) * 60, "t")]
    args = (parts, np.concatenate([s for _, s, _ in parts]))
    source_ledger(*args, refs, 32, 52)
    source_ledger(*args, {"cross": np.full(16, 16)}, 32, 52)
    print("cross-only K16 correct. Duplicate refs [16]*16 accepted by ledger")
    print(
        "NMS counterexample, same T, K=3, first 2 scores identical",
        *[logic.nms_top_budget(np.arange(201) * 60, np.r_[1, 2, z, np.zeros(198)]).tolist() for z in (0, 3)],
    )
    from online_contracts import group_capacities

    cs = group_capacities(rows(O / "cohort.csv"))
    v2 = [
        r
        for r in rows(O / "review5/data/v2_results.csv")
        if r["source"] == "E1" and r["C"] == r["R"] == "cross" and r["requested_K"] == "1500"
    ]
    assert {r["id"] for r in v2} == set(ids)
    print("1500 cross/cross v2 statuses", dict(Counter(r["reason"] for r in v2)))
    for fixed in (False, True):
        choices = [
            logic.source_balanced_counts(cs, cs, 1500 if fixed else min(1500, cut[i] // 60 - 3), grp[i])
            for i in ids
        ]
        print("1500 feasible allocation", "literal" if fixed else "capped", sum(map(bool, choices)))
    print("max prefix capacity", max(cs.values()))


def part_v_fixture():
    # Import selection functions only. No validation, manifests, runner, score files or labels.
    sys.path.insert(0, str(ROOT / "S12_FUSE/V"))
    import eval_part_v as part

    print("\n[synthetic selection precision]")
    raw = np.r_[np.linspace(0.25, 0.43, 600), np.full(600, 0.38)].astype("<f4").astype(float)
    signals, _ = part.systems(dict.fromkeys(part.r.REQUIRED_ARMS, raw), 600)
    st = part.grid(len(raw), 600)
    for arm in [part.MAIN, "W6", "B0"]:
        z = signals[arm]
        assert np.ptp(z[600:]) == 0
        direct = np.array([z[s : s + 240].mean() for s in st])
        cum = np.r_[0.0, np.cumsum(z)]
        diff = (cum[st + 240] - cum[st]) / 240
        assert np.ptp(direct) == 0
        print(
            arm,
            "T=1200, constant test, direct winner, evaluator winner, spread",
            st[direct.argmax()],
            part.select(z, st, "mean")[0][0],
            f"{np.ptp(diff):.3g}",
        )


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream):
        for fn in (
            audit,
            duplicates,
            exact,
            lengths,
            diagnostics,
            crop,
            budgets,
            synthetic_images,
            synthetic_time,
            online,
            part_v_fixture,
        ):
            fn()
    text = stream.getvalue()
    if sys.argv[1:] == ["--aliases"]:
        print(aliases(), end="")
    elif sys.argv[1:] == ["--check"]:
        assert aliases() == Path(__file__).with_name("pr123_review6_aliases.csv").read_text()
        assert text == Path(__file__).with_name("pr123_review6_results.txt").read_text()
        print("Review 6 reproduction OK")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()

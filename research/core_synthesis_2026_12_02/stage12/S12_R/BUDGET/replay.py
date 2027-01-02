"""Offline fixed policies; a candidate index is one 60-point step."""
import argparse
import csv
import hashlib
import json
from itertools import groupby
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
S12 = HERE.parents[1]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(path, data):
    with path.open("w") as f:
        out = csv.DictWriter(f, data[0], lineterminator="\n")
        out.writeheader()
        out.writerows(data)


def schedule(rank, k, gap, first="B0", second="B0"):
    order = {b: iter(rank[b]) for b in (first, second)}
    banned = set()
    result = []
    for j in range(k):
        b = second if j % 2 else first
        i = next(t for t in order[b] if t not in banned)
        result.append((i, b))
        banned.update(range(i-gap+1, i+gap))
    return result


def clusters(picks):
    groups = []
    for i, _ in sorted(picks):
        if not groups or i > groups[-1][-1]+4:
            groups.append([])
        groups[-1].append(i)
    return groups


def relocate(base, rank, second):
    priority = {i: j for j, (i, _) in enumerate(base)}
    groups = clusters(base)
    anchor = lambda g: min(g, key=priority.get)
    groups.sort(key=lambda g: priority[anchor(g)])
    occupied, ans = set(), []
    for j, group in enumerate(groups):
        b = second if j % 2 else "B0"
        offsets = np.asarray(group)-anchor(group)
        valid = set(rank[b])
        for t in rank[b]:
            proposed = (offsets+t).tolist()
            if occupied.isdisjoint(proposed) and valid.issuperset(proposed):
                ans.extend((v, b) for v in proposed)
                occupied.update(range(proposed[0]-7, proposed[-1]+8))
                break
        else:
            return base, 1
    shape = lambda p: sorted(tuple(np.diff(g)) for g in clusters(p))
    assert shape(ans) == shape(base)
    return ans, 0


def capped(base, rank, budget):
    seen, selected = set(), []
    for j in range(len(base)):
        b = "OM" if j % 2 else "B0"
        available = budget-len(seen)-2*(len(base)-j-1)
        possible = [i for i in rank[b] if available >= 4 or
                    len(set(range(i, i+4))-seen) <= available]
        for d in (8, 2):
            pick = next((i for i in possible if all(abs(i-t) >= d for t, _ in selected)), None)
            if pick is not None:
                selected.append((pick, b))
                seen.update(range(pick, pick+4))
                break
        else:
            return base, 1
    assert len(seen) <= budget
    return selected, 0


def policies(rank, k):
    base = schedule(rank, k, 2)
    budget = sum(g[-1]-g[0]+4 for g in clusters(base))
    yield "B0", base, 0
    for b in ("W6", "B0_max", "B0+W6_mean"):
        yield b, schedule(rank, k, 2, b, b), 0
    for b in ("OM", "W6"):
        yield "r50."+b, schedule(rank, k, 2, second=b), 0
    for gap in (240, 480, 960):
        for b in (("B0", "OM", "W6") if gap == 480 else ("B0",)):
            name = f"gap{gap}" + ("" if b == "B0" else "."+b)
            picks = schedule(rank, k, gap//60, second=b)
            yield name, picks, 0
            yield "floor."+name, picks[:budget//4], 0
    yield "cap480.OM", *capped(base, rank, budget)
    for b in ("B0", "OM"):
        yield "run."+b, *relocate(base, rank, b)


def segments(mask):
    return int(mask[0]) + int(np.count_nonzero(mask[1:] & ~mask[:-1]))


def evaluate(picks, starts, y, alarms, left, right):
    viewed = np.zeros(len(y), bool)
    high = viewed.copy()
    hits = set()
    normal = credits = 0
    for i, b in picks:
        span = slice(starts[i], starts[i]+240)
        viewed[span] = True
        high[span] |= alarms[b][span]
        hits.update(range(left[i], right[i]))
        normal += int(left[i] == right[i])
        credits += right[i]-left[i]
    return dict(seats=len(picks), union=viewed.sum(), runs=segments(viewed),
                normal_windows=normal, normal_points=(viewed & ~y).sum(),
                p99=high.sum(), p99_runs=segments(high), hits=len(hits),
                repeat_credits=credits-len(hits), events_hit=" ".join(map(str, sorted(hits))),
                starts=" ".join(str(starts[i]) for i, _ in picks),
                branches=" ".join(b for _, b in picks))


def one(pack, row, meta, folder, approved):
    sid = row["id"]
    src = pack/row["file"]
    p = folder/src.name
    side = json.loads(p.with_suffix(".json").read_text())
    cut, n = int(meta["train_end"]), int(row["T"])
    assert (side["id"], side["T"], side["train_end"], side["x_sha256"]) == (
        sid, n, cut, row["input_sha256"])
    assert row["group"] == meta["group_id"] and n == int(meta["T"])
    assert sha(src.read_bytes()) == row["file_sha256"]
    assert sha(p.read_bytes()) == side["scores_npz_sha256"] == approved
    with np.load(src) as f:
        assert str(f["id"].item()) == sid and np.isin(f["label"], [0, 1]).all()
        y = f["label"].ravel().astype(bool)
    with np.load(p) as f:
        assert str(f["id"].item()) == sid
        assert set(f.files)-{"id"} == set(side["score_sha256"])
        raw = {b: f[key] for b, key in zip(("B0", "OM", "W6", "L6"),
               ("L12_B0", "L12_OM-PERM", "L6_OM-PERM", "L6_B0"))}
        for key in side["score_sha256"]:
            assert sha(f[key].tobytes()) == side["score_sha256"][key]
    assert len(y) == n and all(x.shape == (n,) and x.dtype == np.float32 for x in raw.values())
    starts = np.arange(cut, n//60*60-239, 60)
    k = (len(starts)+99)//100
    edges = np.where(np.diff(np.pad(y[cut:], 1)))[0]+cut
    left = np.searchsorted(edges[1::2], starts, side="right")
    right = np.searchsorted(edges[::2], starts+240)
    info = dict(id=sid, group=row["group"], pool=row["pool"], stratum=meta["stratum"],
                sha=row["input_sha256"], label_sha=sha(y.tobytes()), scores=approved,
                K=k, events=len(edges)//2, cut=cut, candidates=len(starts))
    alarms, scores, scaled = {}, {}, {}
    for b in ("B0", "OM", "W6"):
        x = raw[b].astype(float)
        ref = x[:cut][np.isfinite(x[:cut])]
        q1, med, q3 = np.quantile(ref, [.25, .5, .75])
        scaled[b] = (x-med)/(q3-q1 or ref.std() or 1.)
    avg = (scaled["B0"]+scaled["W6"])/2
    signals = dict(scaled, B0=raw["B0"], B0_max=raw["B0"])
    signals["B0+W6_mean"] = avg
    for b, x in signals.items():
        orig = raw.get(b, x)
        pre = orig[:cut]
        alarms[b] = ~y & np.isfinite(orig) & (orig > np.quantile(pre[np.isfinite(pre)], .99))
        win = np.lib.stride_tricks.sliding_window_view(x[cut:], 240)[::60][:len(starts)]
        bad = ~np.isfinite(win).all(axis=1)
        info["bad_"+b] = " ".join(map(str, starts[bad]))
        v = win.max(1).astype(float) if b == "B0_max" else win.mean(1, dtype=np.float64)
        v[bad] = np.nan
        scores[b] = v
    early = {}
    for mode, keys in (("early", [starts]), ("late", [-starts]), ("adverse", [starts, right-left])):
        rank = {b: [i for i in np.lexsort((*keys, -v)).tolist() if np.isfinite(v[i])]
                for b, v in scores.items()}
        for arm, picks, fallback in policies(rank, k):
            if mode == "early":
                early[arm] = (picks, fallback)
            elif early[arm] == (picks, fallback):
                continue
            assert np.all(np.diff(sorted(i for i, _ in picks)) >= 2)
            result = evaluate(picks, starts, y, alarms, left, right)
            yield dict(mode=mode, id=sid, arm=arm, fallback=fallback, **result)
    yield info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pack", type=Path)
    parser.add_argument("--r01", type=Path, help="Approved index.csv and e1/ only")
    args = parser.parse_args()
    pack = args.pack
    metadata = {r["id"]: r for r in read(S12/"S12_FUSE/V/evaluation_metadata.csv")}
    approved = {r["id"]: r["npz_sha256"] for r in read(S12/"S12_FUSE/V/results/cost.csv")}
    reference = S12/"S12_FUSE/V/results/series.csv"
    if args.r01:
        reference = args.r01/"series.csv"
        metadata.update({r["id"]: r for r in read(S12/"S12_X/LAYER/pool.csv")})
        index = read(args.r01/"index.csv")
        assert len(index) == 559
        for r in index:
            assert approved.setdefault(r["id"], r["point_sha"]) == r["point_sha"]
        aliases = {r["id"]: r for r in read(S12/"reviews/pr123_review6_aliases.csv")}
        for r in index:
            if r["E"] == "1":
                a = aliases[r["id"]]
                assert a["input_sha256"] == r["input_sha"] and a["group"] == r["group"]
                assert a["train_end"] == r["train_end"]
    official = {(r["id"], r["system"]): r for r in read(reference)}
    folds = sorted((r for r in read(pack/"series_index.csv") if args.r01 or r["pool"] == "E0"),
                   key=lambda r: (r["group"], r["id"]))
    ids, decisions = [], []
    assert len(set(r["group"] for r in folds)) == (226 if args.r01 else 217)
    for group, held in groupby(folds, key=lambda r: r["group"]):
        for r in held:
            path = pack/"e0_scores" if r["pool"] == "E0" else args.r01/"e1"
            *rows, info = one(pack, r, metadata[r["id"]], path, approved[r["id"]])
            assert info["group"] == group
            for d in rows:
                if d["mode"] != "early" or d["arm"] not in ("B0", "W6", "B0_max", "B0+W6_mean"):
                    continue
                ref = official[r["id"], d["arm"]]
                assert list(map(int, d["starts"].split())) == json.loads(ref["starts"])
                assert d["hits"] == int(ref["event_hits"]) and d["normal_windows"] == int(ref["fully_normal_windows"])
                assert all(info[k] == int(ref[k]) for k in ("K", "events", "candidates"))
            decisions.extend(rows)
            ids.append(info)
    assert len(ids) == len(metadata) == len(approved)
    if args.r01:
        arms = {(r["id"], r["arm"]): r for r in read(args.r01/"arms.csv")}
        for d in decisions:
            if d["mode"] == "early" and d["arm"] in ("r50.OM", "r50.W6"):
                expert = "L12OM" if d["arm"] == "r50.OM" else "W6"
                ref = arms[d["id"], "2/4:"+expert]
                assert list(map(int, d["starts"].split())) == json.loads(ref["starts"])
                assert d["hits"] == int(ref["early"]) and d["normal_windows"] == int(ref["normal"])
    save(HERE/"ids.csv", ids)
    save(HERE/"decisions.csv", decisions)
    print(len(ids), len(decisions))


if __name__ == "__main__":
    main()

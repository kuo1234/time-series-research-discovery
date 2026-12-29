"""Score a complete sealed batch. Export panel totals only."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import io
from itertools import combinations
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np

import pack_real
from blind import digest
from geometry import require, safe
from predict import SEED, REPS, apply, pool, version
from score import Events, write


def cases(folder, work, refined=False):
    from refine import extra_version
    pack_real.verify(folder)
    seal = json.loads((work/"seal.json").read_bytes())
    require(seal["source"] == (extra_version(refined == "extension") if refined else version()) and seal["repetitions"] == REPS and seal["seed"] == SEED,
            "seal source")
    files = seal["files"]
    with ZipFile(folder/pack_real.NAME) as z:
        roster = list(csv.DictReader(io.StringIO(z.read("scoring/cohorts.csv").decode())))
        require(set(files) == {r["case"] for r in roster} and len(files) == 30, "incomplete seal")
        outputs = {}
        for cid in files:
            raw = gzip.decompress((work/(cid+".json.gz")).read_bytes())
            require(files[cid] == digest(raw), "prediction changed")
            outputs[cid] = json.loads(raw)
            require(outputs[cid]["inputs"] == digest(z.read(f"inputs/{cid}.npz")), "input changed")
        for row in roster:
            cid = row["case"]
            x = pack_real.decode(z.read(f"inputs/{cid}.npz"), pack_real.VIEWS)
            y = pack_real.decode(z.read(f"scoring/{cid}.npz"), ["y"])["y"]
            a, b = np.flatnonzero(np.diff(np.r_[0, y, 0])).reshape(-1, 2).T
            yield row["panel"], row["group"], outputs[cid], Events(pool(x), list(zip(a.tolist(), b.tolist())))


def values(e, points):
    hit = e.hits(points)
    lost = e.old-hit
    require(not lost & e.long, "long loss")
    return (len(hit & e.short)-len(e.old & e.short), len(lost & e.short),
            e.normal(points)-e.old_norm)


def donor_audit(e, new, drop):
    """Exact counterfactual with fixed incoming set and r old removals."""
    p = e.u
    # Any point unsafe to delete alone even with all replacements is mandatory.
    rich = p.d | new
    eligible = sorted(v for v in p.d-p.p if safe(p.n, p.d, rich-{v}))
    legal, clean, total = 0, 0, 0
    best = (math.inf, math.inf)
    for group in combinations(eligible, len(new)):
        trial = rich-set(group)
        if safe(p.n, p.d, trial):
            net, lost, dn = values(e, trial)
            legal += 1
            total += lost
            clean += int(lost == 0 and dn <= 0)
            best = min(best, (lost, dn))
    require(legal > 0, "no donor witness")
    removed = Counter(normal_out=0, shared_out=0, unique_s=0, unique_l=0)
    for v in drop:
        j = e.seg[v]
        kind = ("normal_out" if j < 0 else "shared_out" if j in e.hits(p.d-{v})
                else "unique_s" if j in e.short else "unique_l")
        removed[kind] += 1
    lost = e.old-e.hits(rich-drop)
    return dict(**removed, normal_in=e.normal(new), irrecoverable=len(lost-e.hits(p.q)),
                min_lost_s=best[0], min_dn_at_min_loss=best[1],
                no_clean_file=int(clean == 0), random_donor_loss=total/legal,
                changed=int(bool(new)), clean_share_sum=(clean/legal if new else 0))


def loss_bound(n, old, final, length):
    """Maximum disjoint lost events with at least one separating zero."""
    ready, total = 0, 0
    for a, b in zip([-1, *sorted(final)], [*sorted(final), n]):
        for p in sorted(x for x in old if a < x < b):
            start = max(a+1, p-length+1, ready)
            if start+length <= min(b, p+length):
                total += 1
                ready = start+length+1
    return total


def veto_distribution(e, pairs, count):
    hist = Counter()
    for chosen in combinations(pairs, count):
        path = apply(e.u.d, chosen)
        require(safe(e.u.n, e.u.d, path), "subset long safety")
        net, lost, dn = values(e, path)
        hist[net, lost, dn, int(dn > 0)] += 1
    return hist


def convolve(first, second):
    out = Counter()
    for a, i in first.items():
        for b, j in second.items():
            out[tuple(x+y for x, y in zip(a, b))] += i*j
    return out


def score_all(folder, work, dest, refined=False):
    totals, sources, caps, attr = (defaultdict(Counter) for _ in range(4))
    veto = defaultdict(lambda: Counter({(0, 0, 0, 0): 1}))
    random = defaultdict(lambda: np.zeros((REPS, 3), dtype=int))
    for panel, src, pred, e in cases(folder, work, refined):
        p = e.u
        if not refined:
            caps[panel].update(pred["cap"])
            caps[panel].update(files=1, windows=p.n-60,
                               can_patch=int(pred["cap"]["patched_moves"] > pred["cap"]["old_moves"]))
        ctr, audits, scores = {}, {}, {}
        for key, (raw, draws) in pred["controls"].items():
            keep = p.d - (set(map(int, key.split(","))) if key else set())
            ctr[key] = (values(e, keep | set(raw)),
                        np.array([values(e, keep | set(d)) for d in draws]))
        for arm, (key, incoming) in pred["arms"].items():
            added = arm.startswith("PLUS_")
            drop = set(map(int, key.split(","))) if key else set()
            new = set(incoming)
            final = (p.d-drop) | new
            cache = key, tuple(incoming), added
            if cache not in scores:
                data = e.score(final, added=added)
                data.update({f"risk_{l}": loss_bound(p.n, p.d, final, l) for l in (1, 5, 15, 31, 61)})
                require(data["risk_61"] == 0 and data["risk_1"] >= data["lost_s"], "bound")
                scores[cache] = data
            k = panel, arm
            row = scores[cache].copy()
            if not added:
                raw, draws = ctr[key]
                row.update(raw_net=raw[0], raw_lost=raw[1], raw_dn=raw[2])
                random[k] += draws
                if cache not in audits:
                    audits[cache] = donor_audit(e, new, drop)
                attr[k].update(audits[cache])
                for base in ("GAIN", "TWO"):
                    if arm.startswith(base+"_") and arm.count("_") == 1:
                        pairs = pred["pairs"][base]
                        sub = [(v, t) for v, t in pairs if v in drop]
                        require(apply(p.d, sub) == final, "veto pair membership")
                        veto[k] = convolve(veto[k], veto_distribution(e, pairs, len(sub)))
            sources[k][src] += row["net"]
            totals[k].update(row)
    summary, attribution, subsets = [], [], []
    for k, t in sorted(totals.items()):
        panel, arm = k
        require(t["wins"]+t["losses"]+t["ties"] == 10, "files")
        require(t["short"]+t["long"]+t["normal"]+t["dup"] == t["K"], "accounting")
        require(len(sources[k]) == pack_real.BASE[panel][1], "source membership")
        t.update(src_up=sum(v > 0 for v in sources[k].values()), loo_min=t["net"]-max(sources[k].values()),
                 loo_max=t["net"]-min(sources[k].values()))
        if k in random:
            r = random[k]
            t.update(random_net=r[:, 0].mean(), random_lost=r[:, 1].mean(), random_dn=r[:, 2].mean(),
                     ge=int((r[:, 0] >= t["net"]).sum()))
            t["clean"] = int(t["net"] > 0 and not (t["lost_s"] or t["up_normal"] or t["lost_l"]))
            t["pass_all"] = int(t["clean"] and t["net"] > max(t["raw_net"], t["random_net"])
                                and t["loo_min"] > 0)
            a = attr[k]
            a["random_donor_loss"] = round(a["random_donor_loss"], 6)
            a["clean_share_sum"] = round(a["clean_share_sum"], 6)
            require(a["shared_out"]+a["unique_s"]+a["unique_l"]+a["normal_out"] == t["moved"]
                    and a["normal_in"]-a["normal_out"] == t["delta_normal"], "donor accounting")
            attribution.append(dict(panel=panel, arm=arm, **a))
        if k in veto:
            hist = veto[k]
            n = sum(hist.values())
            actual = (t["net"], t["lost_s"], t["delta_normal"], t["up_normal"])
            require(hist[actual], "actual subset missing")
            subsets.append(dict(panel=panel, arm=arm, subsets=n,
                                mean_net=round(sum(v*a[0] for a, v in hist.items())/n, 6),
                                ge_net=sum(v for a, v in hist.items() if a[0] >= t["net"]),
                                weakly_better=sum(v for a, v in hist.items() if a[0] >= t["net"]
                                                  and all(x <= y for x, y in zip(a[1:], actual[1:]))),
                                clean=sum(v for a, v in hist.items() if a[0] > 0 and a[1] == a[3] == 0)))
        summary.append(dict(panel=panel, arm=arm, **t))
    require(len(summary) == 3*(48 if refined == "extension" else 216 if refined else 127), "missing methods")
    dest.mkdir(exist_ok=False)
    if refined:
        write(dest, "extension.csv" if refined == "extension" else "grid.csv", summary)
        return
    write(dest, "capacity.csv", [dict(panel=k, **v) for k, v in sorted(caps.items())])
    write(dest, "fixed.csv", [r for r in summary if not r["arm"].startswith("PLUS_")])
    write(dest, "added.csv", [r for r in summary if r["arm"].startswith("PLUS_")])
    write(dest, "donors.csv", attribution)
    write(dest, "subsets.csv", subsets)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for name in ("folder", "work", "dest"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--refined", action="store_true")
    ap.add_argument("--extension", action="store_true")
    args = ap.parse_args()
    score_all(args.folder, args.work, args.dest, "extension" if args.extension else args.refined)

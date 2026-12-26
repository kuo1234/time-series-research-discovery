"""Open the fixed synthetic predictions only after checking the published receipt."""
import argparse
import csv
import gzip
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
import numpy as np
from blind import ROOT, sources, digest, encoded
from proxy import scene, perturb
from rules import Pool
from geometry import Paths, require, safe, validate

PIN = "a54d11a31d1be57ba8e658a32a068189e8bd47a35bde2b44c20b794667965527"


def write(out, file, records):
    with (out/file).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, list(records[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(records)


class Events:
    def __init__(self, pool, intervals):
        self.u, self.events = pool, intervals
        self.seg = [-1]*pool.n
        last = -1
        self.short, self.single, self.long = set(), set(), set()
        for j, (a, b) in enumerate(intervals):
            require(last < a < b <= pool.n, "not maximal disjoint runs")
            last = b
            self.seg[a:b] = [j]*(b-a)
            (self.short if b-a <= 60 else self.long).add(j)
            if b-a == 1:
                self.single.add(j)
        self.dense = {(j, j+1) for j in self.short if j+1 in self.short
                      and intervals[j+1][0]-intervals[j][1] < 240}
        self.old = self.hits(pool.d)
        self.covered = self.hits(x for a, b in pool.boxes for x in range(a, b))
        self.old_norm = self.normal(pool.d)
        self.cell_events = {x: {v for v in self.seg[x-2:x+3] if v >= 0} for x in pool.q}

    def hits(self, points):
        return {self.seg[x] for x in points} - {-1}

    def normal(self, points):
        return sum(self.seg[x] == -1 for x in points)

    def score(self, points, added=False):
        u = self.u
        validate(u.n, u.d, u.p, u.q, points, added=added)
        x = set(points)
        hit = self.hits(x)
        replay = {i for i, (a, b) in enumerate(self.events) if any(a <= p < b for p in x)}
        require(hit == replay, "identity replay")
        gain, loss, new = hit-self.old, self.old-hit, x-u.d
        require(not loss & self.long, "lost long identity")
        ns, nl, nn = len(hit & self.short), len(hit & self.long), self.normal(x)
        dup = len(x)-nn-len(hit)
        require(dup == sum(v-1 for v in Counter(self.seg[p] for p in x if self.seg[p] >= 0).values()),
                "duplicate hits")
        win = set().union(*(self.cell_events[p] for p in new))
        net = ns-len(self.old & self.short)
        dn = nn-self.old_norm
        return dict(K=len(x), kept=len(x & u.d), removed=len(u.d-x), moved=len(new),
                    patch_needed=int(not safe(u.n, u.d, x & u.d)),
                    short=ns, new_s=len(gain & self.short), lost_s=len(loss & self.short), net=net,
                    long=nl, new_l=len(gain & self.long), lost_l=len(loss & self.long),
                    one=len(hit & self.single), new_one=len(gain & self.single), lost_one=len(loss & self.single),
                    dense_both=sum(a in hit and b in hit for a, b in self.dense),
                    normal=nn, delta_normal=dn, up_normal=int(dn > 0), dup=dup,
                    outside_new_s=len((gain & self.short)-self.covered),
                    window_new_s=len((win & self.short)-self.old),
                    empty5=sum(not self.cell_events[p] for p in new),
                    normal5=sum(self.normal(range(p-2, p+3)) for p in new),
                    wins=int(net > 0), ties=int(net == 0), losses=int(net < 0))

    def oracle(self):
        """Lexicographic reward for old short retention, all short, then fewer normal.

        An event ID occupies a single contiguous interval, so it is counted
        once when the predecessor is not inside the event. Universal long
        protection is in the DAG. Oracle outputs never enter the selector.
        """
        u = self.u
        k = len(u.d)+1

        def reward(a, b):
            if b == u.n:
                return 0
            j = self.seg[b]
            if j < 0:
                return -1
            if j not in self.short or (a >= 0 and self.seg[a] == j):
                return 0
            return k + (k*k if j in self.old else 0)

        opt = Paths(u.n, u.d, u.p, u.q).optimize(4, reward)
        # Independent old-only case. For fixed retained old anchors, an
        # exterior insertion can represent any incident event in its cell.
        # Distinct events and distinct cells => a small bipartite matching.
        contacts = {}
        for cell, candidates in u.cells.items():
            for t in candidates:
                j = self.seg[t]
                if j in self.short:
                    contacts.setdefault(j, {})[cell] = t

        def extend(keep, r):
            present = self.hits(keep)
            must = (self.short & self.old)-present
            match = {}

            def augment(j, used):
                for c in contacts.get(j, {}):
                    if c in used:
                        continue
                    used.add(c)
                    if c not in match or augment(match[c], used):
                        match[c] = j
                        return True
                return False
            if len(must) > r or any(not augment(j, set()) for j in sorted(must)):
                return None
            for j in sorted(self.short-present-must):
                if len(match) == r:
                    break
                augment(j, set())
            x = keep | {contacts[j][c] for c, j in match.items()}
            for c in sorted(u.cells.keys()-match.keys()):
                if len(x) == len(u.d):
                    break
                x.add(u.cells[c][0])
            if len(x) != len(u.d):
                return None
            replay = self.score(x)
            require(replay["lost_s"] == 0 and replay["short"] == len(present & self.short)+len(match),
                    "old-only oracle witness")
            return replay["net"]

        rows = []
        for r in range(5):
            old_best = []
            for drop in combinations(sorted(u.d-u.p), r):
                keep = u.d-set(drop)
                if safe(u.n, u.d, keep):
                    v = extend(keep, r)
                    if v is not None:
                        old_best.append(v)
            rec = dict(changes=r, old_only_gain=max(old_best, default="NA"), full_gain="NA",
                       min_normal_at_full="NA", full_needs_patch="NA")
            if r in opt:
                val, path = opt[r]
                z = self.score(path)
                require(val == k*k*(len(self.short & self.old)-z["lost_s"])+k*z["short"]-z["normal"],
                        "oracle replay")
                if not z["lost_s"]:
                    rec.update(full_gain=z["net"], min_normal_at_full=z["normal"],
                               full_needs_patch=z["patch_needed"])
            if old_best:
                require(rec["full_gain"] != "NA" and rec["full_gain"] >= max(old_best), "nested oracles")
            rows.append(rec)
        return rows


def run_one(args):
    work, cfg, seals, variant, i = args
    name = f"{variant}_{i+1:02d}"
    content = gzip.decompress((work/(name+".json.gz")).read_bytes())
    require(digest(content) == seals[name], "prediction receipt")
    data = json.loads(content)
    view, intervals = scene(cfg, i)
    view = perturb(view, variant)
    require(data["name"] == name and
            data["data"] == digest(view.visual.astype("<f8").tobytes()+encoded([view.old, view.locks, view.boxes])),
            "input drift")
    u = Pool(view, cfg)
    e = Events(u, intervals)
    require(set(data["out"]) == set(cfg["fixed"]) | {"PLUS_"+n for n in cfg["plus"]}, "fixed roster")
    require(set(data["controls"]) == set(cfg["matched"]), "paired roster")
    info = dict(condition=variant, case=cfg["cases"][i])
    fixed, masks, paired, masses, capacities, oracle = [], [], [], [], [], []
    for arm, path in sorted(data["out"].items()):
        plus = arm.startswith("PLUS_")
        result = e.score(path, plus)
        if plus:
            require(result["moved"] == 4, "plus budget")
        fixed.append(dict(**info, arm=arm, **result))
    for arm, c in sorted(data["controls"].items()):
        old = u.d.intersection(data["out"][arm])
        require(len(c["random"]) == cfg["repeat"], "replicates")
        masses.append(dict(**info, arm=arm, conditional_mass=f'{c["mass"]:.10g}'))
        for rep, final in enumerate([c["raw"], *c["random"]], -1):
            require(old == u.d.intersection(final), "donor drift")
            row = e.score(final)
            if rep < 0:
                fixed.append(dict(**info, arm="MATCH_"+arm, **row))
            else:
                paired.append((arm, rep, row))
    if variant == "base":
        # Synthetic event IDs by chronological ordinal. No locations.
        for j, (a, b) in enumerate(intervals):
            r = dict(case=info["case"], event=j+1, length=b-a, in_frame=int(j in e.covered),
                     dense_member=int(any(j in edge for edge in e.dense)))
            for arm, path in sorted(data["out"].items()):
                r[arm] = int(j in e.hits(path))
            masks.append(r)
        oracle = [dict(case=info["case"], **v) for v in e.oracle()]
    for pool, rows in data["capacity"].items():
        for r, (size, path) in sorted(rows.items(), key=lambda kv: int(kv[0])):
            r = int(r)
            validate(u.n, u.d, u.p, u.q, path, len(u.d))
            require(len(set(path)-u.d) == r, "moves drift")
            capacities.append(dict(**info, pool=pool, K=len(u.d), locks=len(u.p),
                                   cells=len(u.cells), offers=len(u.q), changes=r,
                                   min_size=size, spare=len(u.d)-size))
    return fixed, masks, paired, masses, capacities, oracle


def score(work, out, jobs):
    raw = (work/"sealed.json").read_bytes()
    require(digest(raw) == PIN and raw == (ROOT/"results/sealed.json").read_bytes(), "seal mismatch")
    seal = json.loads(raw)
    require(seal["inputs"] == sources(), "rules changed")
    cfg = json.loads((ROOT/"config.json").read_bytes())
    jobspec = [(work, cfg, seal["outputs"], v, i) for v in cfg["stress"] for i in range(len(cfg["cases"]))]
    require(len(seal["outputs"]) == len(jobspec) == 40, "incomplete")
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        cols = list(zip(*pool.map(run_one, jobspec), strict=True))
    fixed, masks, _, masses, capacities, oracle = [[v for group in column for v in group] for column in cols]
    write(out, "by_file.csv", fixed)
    write(out, "events.csv", masks)
    write(out, "mass.csv", masses)
    write(out, "frontier.csv", capacities)
    write(out, "oracle.csv", oracle)
    fields = list(fixed[0])[3:]
    totals = {}
    for row in fixed:
        key = row["condition"], row["arm"]
        totals.setdefault(key, Counter()).update({f: row[f] for f in fields})
    write(out, "summary.csv", [dict(condition=v, arm=a, **r) for (v, a), r in totals.items()])

    random_totals = {}
    for args, group in zip(jobspec, cols[2], strict=True):
        for arm, rep, row in group:
            random_totals.setdefault((args[3], arm, rep), Counter()).update(row)
    write(out, "random_reps.csv", [dict(condition=v, arm=a, rep=i, **r)
                                   for (v, a, i), r in random_totals.items()])
    comp = []
    for v in cfg["stress"]:
        for arm in cfg["matched"]:
            a, b = totals[v, arm], totals[v, "MATCH_"+arm]
            draws = [random_totals[v, arm, i] for i in range(cfg["repeat"])]
            require(all(r["kept"] == a["kept"] and r["lost_l"] == 0 for r in [b, *draws]), "control")
            m = np.array([r["net"] for r in draws])
            pass_all = (a["net"] > max(0, b["net"], m.mean()) and
                        not (a["up_normal"] or a["lost_l"] or a["lost_s"]))
            comp.append(dict(condition=v, arm=arm, actual=a["net"], raw=b["net"], avg=m.mean(),
                             q025=np.quantile(m, .025), q975=np.quantile(m, .975),
                             at_least=int(sum(m >= a["net"])), no_loss=sum(not r["lost_s"] for r in draws),
                             avg_normal=np.mean([r["normal"] for r in draws]), pass_all=int(pass_all)))
    write(out, "comparisons.csv", comp)
    print("Verified commitments and scored", len(fixed), "file arms and",
          len(random_totals)*10, "matched draws")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("--out", type=Path, default=ROOT/"results")
    cli.add_argument("--jobs", type=int, default=2)
    o = cli.parse_args()
    score(o.work, o.out, o.jobs)

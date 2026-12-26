"""NIGHT02 attribution bounds. Use only the published targets and original GAIN options."""
import argparse
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

from evaluate import cases, loss_bound
from predict import apply
from geometry import require
from score import write

# 1f868bf8 night02/report.json. K unchanged, no loss and no file-level normal increase.
# moves, active, hit_s, hit_i, hit_l, normal, panel matches, quota size, quota matches, quota mean.
TARGET = {
    "SINGLE10": {"KEEP_CONSENSUS": (2, 2, 52, 28, 1, 96, 6, 2, 1, 51.5),
                 "KEEP_PIX": (1, 1, 52, 28, 1, 96, 1, 2, 1, 51.5)},
    "MIX10-B": {"KEEP_CONSENSUS": (6, 3, 45, 2, 14, 131, 1, 6, 1, 44.0),
                "KEEP_PIX": (5, 3, 44, 2, 14, 132, 5, 4, 2, 43.5)}
}


def subsets(e, pairs):
    options = []
    for mask in product((False, True), repeat=len(pairs)):
        sub = [pair for pair, take in zip(pairs, mask) if take]
        final = apply(e.u.d, sub)
        h = e.hits(final)
        n = e.normal(final)
        row = Counter(moves=len(sub), active=int(bool(sub)), short=len(h & e.short),
                      one=len(h & e.single), long=len(h & e.long), normal=n,
                      lost=len(e.old-h), up=int(n > e.old_norm))
        for width in (1, 5, 15, 31, 61):
            row[width] = loss_bound(e.u.n, e.u.d, final, width)
        options.append(row)
    return options


def check(folder, work, dest):
    by_panel = defaultdict(list)
    for panel, _, pred, e in cases(folder, work):
        if panel in TARGET:
            by_panel[panel].append(subsets(e, pred["pairs"]["GAIN"]))
    output = []
    for panel, data in sorted(by_panel.items()):
        choices = []
        for block in product(*data):
            t = Counter()
            for r in block:
                t.update(r)
            choices.append((tuple(r["moves"] for r in block), t))
        require(len(choices) == 256, "8 original exchanges")
        for arm, target in TARGET[panel].items():
            m, active, s, i, l, n, passes, quota_n, quota_ok, mean = target
            at_count = [(k, t) for k, t in choices if t["moves"] == m]

            def good(t):
                return not (t["lost"] or t["up"]) and t["short"] >= s and t["long"] >= l

            plausible = [k for k, t in at_count if good(t) and
                         (t["active"], t["short"], t["one"], t["long"], t["normal"]) == (active, s, i, l, n)
                         and all(t[j] == m for j in (1, 5, 15, 31)) and not t[61]]
            require(sum(good(t) for _, t in at_count) == passes and plausible, "panel subsets")
            stats = set()
            for quota in set(plausible):
                rows = [r for k, r in at_count if k == quota]
                stats.add((len(rows), sum(good(r) for r in rows), sum(r["short"] for r in rows)/len(rows)))
            require((quota_n, quota_ok, mean) in stats, "unattainable published quota")
            output.append(dict(panel=panel, arm=arm, all_subsets=len(choices), fixed_count=len(at_count),
                               as_good=passes, compatible_selections=len(plausible),
                               compatible_quotas=len(set(plausible)), possible_denominators="|".join(
                                   map(str, sorted({k[0] for k in stats}))),
                               published_quota_n=quota_n, quota_as_good=quota_ok, quota_mean=mean,
                               invariant=int(len(stats) == 1)))
    write(dest, "night02.csv", output)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for arg in ("folder", "work", "dest"):
        ap.add_argument(arg, type=Path)
    args = ap.parse_args()
    check(args.folder, args.work, args.dest)

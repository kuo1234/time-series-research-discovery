"""Nested, post-open bounds for the availability of short events and singletons."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from ceiling import optimize
from evaluate import cases
from geometry import require
from score import write


def analyze(folder, work, dest):
    totals = defaultdict(Counter)
    for panel, _, _, e in cases(folder, work):
        for single in (False, True):
            for threshold in (0., .90, .95, .97, .99):
                q = {t for t in e.u.q if e.u.m[t] >= threshold}
                hit = (e.hits(q)-e.old) & (e.single if single else e.short)
                if not hit:
                    total = room = relax = clean = truth_only = 0
                else:
                    total = optimize(e, q, singles=single, normal=False, retain=False, universal=False)
                    truth_only = optimize(e, q, singles=single, universal=False)
                    room = optimize(e, q, singles=single, normal=False, retain=False)
                    relax = optimize(e, q, singles=single, normal=False)
                    clean = optimize(e, q, singles=single)
                require(len(hit) >= total >= room >= relax >= clean, "non-nested bounds")
                require(total >= truth_only >= clean, "relaxed long check")
                totals[panel, single, threshold].update(peaks=len(q), reach=len(hit), files_reach=int(bool(hit)),
                                                        keep_hit_long=total, universal_long=room,
                                                        keep_old=relax, clean=clean, oracle_long_only=truth_only, files_clean=int(clean > 0))
    write(dest, "funnel.csv", [dict(panel=p, aim="single" if s else "short", gate=t, **c)
                               for (p, s, t), c in sorted(totals.items())])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for arg in ("folder", "work", "dest"):
        ap.add_argument(arg, type=Path)
    args = ap.parse_args()
    analyze(args.folder, args.work, args.dest)

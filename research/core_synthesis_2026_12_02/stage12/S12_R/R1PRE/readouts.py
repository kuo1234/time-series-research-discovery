"""Open a SHA-locked batch against absolute, sorted, maximal test events [a,b)."""
import argparse
import csv
import hashlib
import io
import json
import random
from pathlib import Path

import numpy as np
from windows import select

SEED = 202712161000
PAIRS = (("R1", "B0"), ("Q1", "B0"), ("R1", "Q1"),
         ("R1UR", "B0"), ("Q1UR", "B0"), ("R1UR", "Q1UR"))
METRICS = ("hit", "mid", "half")
COST = ("seats", "U", "R", "switch", "fixed", "assigned", "unscored")


def check(ok, why):
    if not ok:
        raise ValueError(why)


def intervals(events, cut, n):
    ev = np.asarray(events)
    if ev.shape == (0,):
        ev = np.empty((0, 2), int)
    check(ev.ndim == 2 and ev.shape[1] == 2 and ev.dtype.kind == "i", "event format")
    lo, hi = ev.T
    check(np.all((lo >= cut) & (lo < hi) & (hi <= n)) and
          np.all(lo[1:] > hi[:-1]), "test event bounds or non-maximal intervals")
    return ev


def evaluate(B, O, cut, picks, events, unscored=()):
    ev = intervals(events, cut, len(B))
    lo, hi = ev.T
    excluded = np.zeros(len(B), bool)
    for a, b in intervals(unscored, cut, len(B)):
        excluded[a:b] = True
    normal = ~excluded
    for a, b in ev:
        check(not excluded[a:b].any(), "positive overlaps unscored")
        normal[a:b] = False
    hot = []
    for x in (B, O):
        z = x.astype(float)
        ref = z[:cut][np.isfinite(z[:cut])]
        check(len(ref), "empty p99 reference")
        hot.append(normal & np.isfinite(z) & (z > np.quantile(ref, .99)))
    result = {}
    variants = [select(B, O, cut, mode, ev)[0] for mode in ("late", "adverse")]
    for name, seats in picks.items():
        seen = np.zeros(len(B), bool)
        assigned = seen.copy()
        for s, branch in seats:
            seen[s:s+240] = True
            assigned[s:s+240] |= hot[branch][s:s+240]
        acc = np.r_[0, seen.cumsum()]
        covered = acc[hi]-acc[lo]
        r = int(np.count_nonzero(seen[1:] & ~seen[:-1]))
        row = dict(seats=len(seats), U=int(seen.sum()), R=r, switch=r-1,
                   unscored=int((seen & excluded).sum()),
                   fixed=int((seen & hot[0]).sum()), assigned=int(assigned.sum()),
                   hit=int((covered > 0).sum()), mid=int(seen[(lo+hi-1)//2].sum()),
                   half=int((2*covered >= hi-lo).sum()))
        for mode, alt in zip(("late", "adverse"), variants):
            s = np.sort(alt[name][:, 0])
            row[mode] = int((np.searchsorted(s, hi) > np.searchsorted(s+240, lo, "right")).sum())
        row["minimum"] = min(row[k] for k in ("hit", "late", "adverse"))
        result.update({name+"_"+k: v for k, v in row.items()})
    return dict(events=len(ev), K=len(picks["B0"]), unscored=int(excluded.sum()), **result)


def grouped(x, keys):
    return np.stack([x[keys == g].mean(0) for g in np.unique(keys)])


def estimates(rows, mode="unit", review=False):
    good = [r for r in rows if r["events"]]
    if not good:
        return []
    units = np.array([r["unit"] for r in good])
    fields = METRICS + ("late", "adverse", "minimum")
    x = np.array([[[100*(r[a+"_"+m]-r[b+"_"+m])/r["events"] for m in fields]
                   for a, b in PAIRS] for r in good])
    if mode == "SHA":
        sha = np.array([r["sha"] for r in good])
        check(all(len(set(units[sha == k])) == 1 for k in set(sha)), "SHA crosses units")
        x = grouped(x, sha)
        units = units[np.unique(sha, return_index=True)[1]]
    u, counts = np.unique(units, return_counts=True)
    n = len(u)
    y = grouped(x, units)
    w = counts if mode in ("SHA", "ID") else np.ones(n)
    avg = np.average(y, axis=0, weights=w)
    rng = np.random.default_rng(SEED) if review else random.Random(SEED)
    samples = []
    for _ in range(100):
        draws = (rng.integers(n, size=(100, n)) if review else
                 np.array([rng.choices(range(n), k=n) for _ in range(100)]))
        weights = np.stack([np.bincount(d, minlength=n) for d in draws])*w
        samples.append(weights @ y[:, :, :3].reshape(n, -1) / weights.sum(1)[:, None])
    ci = np.quantile(np.vstack(samples), [.025, .975], axis=0).reshape(2, len(PAIRS), 3)
    out = []
    for i, (a, b) in enumerate(PAIRS):
        row = dict(pair=a+"-"+b, ids=len(good), units=n)
        for j, m in enumerate(fields):
            row[m] = float(avg[i, j])
            if j < 3:
                row[m+"_lo"], row[m+"_hi"] = map(float, ci[:, i, j])
        for m in COST:
            row[m] = sum(r[a+"_"+m]-r[b+"_"+m] for r in rows)
        out.append(row)
    return out


def summarize(rows):
    for name, data in [("all", rows), ("K1", [r for r in rows if r["K"] == 1]),
                       ("K2+", [r for r in rows if r["K"] >= 2])]:
        for item in estimates(data):
            yield dict(subset=name, **item)


def write(path, rows):
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def verified(path, digest):
    raw = path.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == digest, str(path))
    return raw


def unique(items):
    check(len(dict(items)) == len(items), "duplicate JSON key")
    return dict(items)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("batch", type=Path)
    p.add_argument("manifest_sha")
    p.add_argument("events", type=Path)
    p.add_argument("events_sha")
    p.add_argument("output", type=Path)
    a = p.parse_args()
    manifest = json.loads(verified(a.batch/"manifest.json", a.manifest_sha), object_pairs_hook=unique)
    verified(Path(__file__).with_name("windows.py"), manifest["code"]["windows.py"])
    frozen = {}
    for sid, meta in manifest["rows"].items():
        check(Path(sid).name == sid and sid, "unsafe ID")
        raw = verified(a.batch/(sid+".npz"), meta["output_sha"])
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            B, O, c = z["B"], z["O"], int(z["train_end"])
            picks, valid = select(B, O, c)
            check(len(B) == meta["T"] and c == meta["train_end"] and
                  len(picks["B0"]) == meta["K"] and np.array_equal(valid, z["valid"]) and
                  all(np.array_equal(z[k], v) for k, v in picks.items()), "selection mismatch")
            frozen[sid] = B, O, c, {k: z[k] for k in picks}
    labels = json.loads(verified(a.events, a.events_sha), object_pairs_hook=unique)
    check(labels.keys() == frozen.keys(), "ID mismatch")
    rows = []
    for s, args in frozen.items():
        check(isinstance(labels[s], dict) and set(labels[s]) == {"events", "unscored"},
              "need both +1 and -1 intervals")
        rows.append(dict(id=s, unit=manifest["rows"][s]["unit"], **evaluate(*args, **labels[s])))
    a.output.mkdir()
    write(a.output/"series.csv", rows)
    summary = list(summarize(rows))
    check(summary, "no eventful units; recall undefined")
    write(a.output/"estimates.csv", summary)


if __name__ == "__main__":
    main()

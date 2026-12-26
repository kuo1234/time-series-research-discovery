"""Post-selection stress tests. Only group aggregates may be published."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from evaluate import cases, values
from geometry import require, validate
from score import write


TARGET = "RUN_90_G_APPEND"


def independent(p, lags=0, veto=.25):
    """Rebuild peaks, ranks, donor order, protection, veto and sustained run."""
    n = p.n
    # Recover the two midrank lanes supplied to the pool through the caller.
    maps = p.audit_lanes
    loc = np.clip(np.arange(n)+lags, 0, n-1)
    d, w, l = maps[0], maps[1], maps[2][loc]
    rank = lambda a: (rankdata(a)-.5)/n
    h, f, l4 = map(rank, [d, w, l])
    a = np.minimum(f, l4)
    g = np.sqrt(h*a)
    m = np.sort([h, f, l4], axis=0)[1]
    permitted = np.ones(n, bool)
    permitted[:2] = permitted[-2:] = False
    for lo, hi in p.boxes:
        permitted[max(0, lo-2):hi+2] = False
    q = set()
    for lane in (d, w, l):
        indices = np.flatnonzero(np.r_[True, lane[:-1] != lane[1:]])
        if len(indices) == 1:
            continue
        vals = np.r_[-np.inf, lane[indices], -np.inf]
        mask = (vals[1:-1] > vals[:-2]) & (vals[1:-1] > vals[2:])
        q.update(int(t) for t in indices[mask] if permitted[t] and 2 <= t % 60 <= 57)
    if not lags:
        require(q == p.q and np.allclose(g, p.g), "independent peak or rank drift")
    order = np.array(sorted(q), dtype=int)

    def top(lane):
        first = {}
        for t in order[np.argsort(-lane[order], kind="stable")]:
            first.setdefault(int(t)//60, int(t))
            if len(first) == 4:
                break
        return list(first.values())

    def removable(drop):
        keep = p.d-set(drop)
        return all(any(s <= v < s+61 for v in keep)
                   for t in drop for s in range(max(0, t-60), min(n-61, t)+1))

    extra = sorted(p.d-p.p)
    floor = np.median(g[extra]) if extra else 1.

    def donors(two):
        drop = []
        for t in top(m if two else g):
            if (m[t] < .99 if two else g[t] <= floor):
                continue
            eligible = [v for v in extra if v not in drop and
                        (two or (h[v] < h[t] and a[v] < a[t])) and removable(drop+[v])]
            if eligible:
                drop.append(min(eligible, key=lambda v: (g[v], v)))
        return drop

    def flat(v):
        def prominence(lane, j):
            sides = np.r_[lane[max(0, j-30):max(0, j-4)], lane[j+5:j+31]]
            return lane[j]-sides.mean()
        return np.median([max(prominence(lane, j) for j in range(max(0, v-2), min(n, v+3)))
                          for lane in (h, f, l4)]) < veto

    drop = [v for v in donors(False) if flat(v)]
    new = top(l4)[:len(drop)]
    first = len(new)
    for v in donors(True):
        if len(drop) >= min(4, len({t//60 for t in q})):
            break
        if v in drop or not flat(v) or not removable(drop+[v]):
            continue
        box = next((i, j) for i, j in p.boxes if i <= v < j)
        anchor = next(t for t in p.p if box[0] <= t < box[1])
        lo, hi = sorted([v, anchor])
        if any(np.min(m[s:s+61]) >= .90 for s in range(max(0, hi-60), min(n-61, lo)+1)):
            drop.append(v)
    for t in top(g):
        if len(new) == len(drop):
            break
        if t//60 not in {s//60 for s in new}:
            new.append(t)
    final = (p.d-set(drop)) | set(new)
    validate(n, p.d, p.p, q, final)
    return final, first


def cohort_tail(counts):
    """Sign-flip reference only, without treating selected effects as confirmatory."""
    observed = sum(counts)
    vals = [sum(t*s for t, s in zip(counts, signs))
            for signs in product((-1, 1), repeat=len(counts))]
    return round(sum(x >= observed for x in vals)/len(vals), 6)


def analyze(folder, work, dest):
    # Import and read only the six inputs here. cases() separately checks the entire seal.
    import pack_real
    from zipfile import ZipFile
    from blind import digest
    lanes = {}
    with ZipFile(folder/pack_real.NAME) as z:
        for name in z.namelist():
            if name.startswith("inputs/"):
                raw = z.read(name)
                x = pack_real.decode(raw, pack_real.VIEWS)
                lanes[digest(raw)] = [x[k] for k in ("d", "fine", "local")]
    sums, signature, winning = defaultdict(Counter), defaultdict(list), defaultdict(list)
    shared = defaultdict(Counter)
    per_group, by_file = defaultdict(Counter), defaultdict(list)
    for panel, src, pred, e in cases(folder, work, "extension"):
        p = e.u
        p.audit_lanes = lanes[pred["inputs"]]
        for arm, (key, pts) in pred["arms"].items():
            drop = set(map(int, key.split(","))) if key else set()
            path = p.d-drop | set(pts)
            signature[arm].append(tuple(sorted(path)))
            net, loss, dn = values(e, path)
            winning[panel, arm].append((net, loss, dn))
        key, points = pred["arms"][TARGET]
        drop = set(map(int, key.split(","))) if key else set()
        final = p.d-drop | set(points)
        raw = p.d-drop | set(pred["controls"][key][0])
        require(not (e.old-e.hits(final)), "old event missing")
        for name, base in (("D", p.d), ("RAW", raw)):
            delta = len(e.hits(final) & e.short)-len(e.hits(base) & e.short)
            per_group[panel, name][src] += delta
            by_file[panel, name].append(delta)
        for shift, threshold in [(s, .25) for s in range(-2, 3)]+[(0, t) for t in (.15, .20, .30, .35)]:
            trial, base_n = independent(p, shift, threshold)
            if not shift and threshold == .25:
                require(final == trial, "independent prediction mismatch")
            k = panel, shift, threshold
            hit = e.hits(trial)
            sums[k].update(moves=len(trial-p.d), extra=len(trial-p.d)-base_n,
                           new_s=len((hit-e.old) & e.short), lost_s=len((e.old-hit) & e.short),
                           new_i=len((hit-e.old) & e.single), lost_i=len((e.old-hit) & e.single),
                           new_l=len((hit-e.old) & e.long), lost_l=len((e.old-hit) & e.long),
                           dn=e.normal(trial)-e.old_norm, up=int(e.normal(trial) > e.old_norm))
        row = shared[panel]
        normal = e.normal(drop)
        row.update(normal_out=normal, shared_out=sum(e.seg[v] in e.hits(p.d-drop) for v in drop),
                   normal_in=e.normal(points), files_changed=int(bool(points)),
                   unique_hits_vs_raw=len((e.hits(final)-e.hits(raw)) & e.short),
                   missed_vs_raw=len((e.hits(raw)-e.hits(final)) & e.short),
                   common_cell=len({v//60 for v in points} & {v//60 for v in raw-p.d}),
                   common_point=len((raw-p.d) & set(points)))
    clean = [arm for arm in signature if all(sum(t[0] for t in winning[p, arm]) > 0 and
             all(not b and c <= 0 for _, b, c in winning[p, arm]) for p in shared)]
    print("different / clean / distinct clean / identical to target",
          len(set(map(tuple, signature.values()))), len(clean),
          len({tuple(signature[a]) for a in clean}), sum(v == signature[TARGET] for v in signature.values()))
    rows = []
    for (panel, name), vals in sorted(per_group.items()):
        data = list(vals.values())
        files = by_file[panel, name]
        rows.append(dict(panel=panel, base=name, delta=sum(data), file_up=sum(v > 0 for v in files),
                         file_down=sum(v < 0 for v in files), group_up=sum(v > 0 for v in data),
                         group_down=sum(v < 0 for v in data), loo_min=sum(data)-max(data),
                         loo_two_min=sum(data)-sum(sorted(data)[-2:]),
                         file_tail=cohort_tail(files), group_tail=cohort_tail(data)))
    write(dest, "influence.csv", rows)
    write(dest, "overlap.csv", [dict(panel=p, **v) for p, v in sorted(shared.items())])
    write(dest, "stress.csv", [dict(panel=p, lag=s, veto=t, **v) for (p, s, t), v in sorted(sums.items())])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for arg in ("folder", "work", "dest"):
        ap.add_argument(arg, type=Path)
    args = ap.parse_args()
    analyze(args.folder, args.work, args.dest)

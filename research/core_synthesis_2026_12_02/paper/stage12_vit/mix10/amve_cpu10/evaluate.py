"""Independent event opening against sealed predictions. No threshold fitting."""
import csv
import io
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import select_arm as sel
from predict import (np, OUT, LOCKS, METHODS, RISK, GROUPS, prev, world,
                     rules, pack, digest, atomic, allowed)
import predict as pr

WIN = prev.load((OUT/"choice.json").read_bytes())["chosen"] if (OUT/"choice.json").exists() else None
REF = sel.REF
FIX = "FILE.FIX.35"


def save(name, rows):
    f = io.StringIO()
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    atomic(OUT/(name+".csv"), f.getvalue().encode())


def labels(data):
    rows, pos, strength = data
    n = len(rows)
    starts = np.full((n, 4), 20000, int)
    ends = np.full_like(starts, 20000)
    clean = np.zeros(n, bool)
    for i, (r, v, length, _, _) in enumerate(rows):
        size, events = world.events(r, v)
        assert size == length
        clean[i] = not events
        for j, (l, h) in enumerate(events):
            starts[i, j], ends[i, j] = l, h
    return starts, ends, clean


def baseline(data, y, lock):
    starts, ends, clean = y
    n = len(starts)
    size = ends-starts
    valid = size > 0
    outside = valid.copy()
    for l, h in world.BOX:
        outside &= (starts >= h) | (ends <= l)
    old = np.zeros_like(valid)
    d = np.zeros_like(valid)
    for c in world.D:
        d |= (starts <= c) & (c < ends)
    assert not (d & outside).any()
    fields = "sent fp empty fp5 D_fp actual_short actual_single actual_long geom strict loose old_lone".split()
    x = {k: np.zeros(n, int) for k in fields}
    for i, row in enumerate(data[0]):
        _, _, length, _, locks = row
        pts, k = locks[lock]
        assert set(pts).isdisjoint(world.D)
        for j, (l, h) in enumerate(zip(starts[i], ends[i])):
            if l == h:
                continue
            if any(l <= c < h for c in pts):
                old[i, j] = True
                if outside[i, j] and h-l > 60 and not any(l <= c < h for c in pts[:k]):
                    x["old_lone"][i] += 1
        x["sent"][i] = len(pts)
        x["D_fp"][i] = len(world.D)-d[i].sum()
        for c in pts:
            s = c if lock == 3 else rules.seed(c)
            ov = sum(max(0, min(h, s+3)-max(l, s-2)) for l, h in zip(starts[i], ends[i]))
            x["empty"][i] += ov == 0
            x["fp5"][i] += 5-ov
            x["fp"][i] += not ((starts[i] <= c) & (ends[i] > c)).any()
        geom = allowed(length, locks[lock])
        x["geom"][i] = int(bool(geom[1].size))
        for j in np.flatnonzero(outside[i] & ~old[i] & (size[i] > 60)):
            l, h = starts[i, j], ends[i, j]
            for tag, opts in zip(("loose", "strict"), geom):
                p = np.searchsorted(opts, l)
                x[tag][i] += int(p < len(opts) and opts[p] < h)
        for tag, cond in [("long", size[i] > 60), ("short", size[i] <= 60), ("single", size[i] == 1)]:
            x["actual_"+tag][i] = np.sum((d[i] | old[i]) & cond)
    remaining = outside & ~old
    x["old_clean_active"] = clean & (x["sent"] > 0)
    x["file"] = np.ones(n, int)
    x["clean"] = clean
    x["old_cover"] = (valid & ~outside).sum(1)
    x["eligible_l"] = (outside & (size > 60)).sum(1)
    x["old_l"] = (outside & old & (size > 60)).sum(1)
    x["old_s"] = (outside & old & (size <= 60)).sum(1)
    x["old_i"] = (outside & old & (size == 1)).sum(1)
    x["miss"] = (remaining & (size > 60)).sum(1)
    x["miss_s"] = (remaining & (size <= 60)).sum(1)
    x["miss_i"] = (remaining & (size == 1)).sum(1)
    assert np.all(x["miss"] <= 1) and np.all(x["strict"] <= x["loose"])
    return x, old | d, remaining


def metrics(y, seen, remaining, points):
    """One possible new center per file. ID is the original within-file event ordinal."""
    l, h, clean = y
    c = points.astype(np.int32)[:, None]
    center = (l <= c) & (c < h)
    width = h-l
    overlap = np.maximum(0, np.minimum(c+3, h)-np.maximum(c-2, l)).sum(axis=1)
    hit = center & remaining
    sent = points >= 0
    return dict(sent=sent, normal=sent & ~center.any(1), empty=sent & (overlap == 0),
                normal5=np.where(sent, 5-overlap, 0), clean_active=sent & clean,
                repeat=(seen & center).any(1), spill=(center & ~seen & ~remaining).any(1),
                long=(hit & (width > 60)).any(1), short=(hit & (width <= 60)).any(1),
                single=(hit & (width == 1)).any(1), event=np.where(center.any(1), center.argmax(1), -1))


def totals(s, take):
    z = {k: int(v[take].sum()) for k, v in s.items() if k != "event"}
    assert z["sent"] == sum(z[k] for k in ("normal", "long", "short", "repeat", "spill"))
    return z


def pair(first, a, second, b, subset=None):
    if subset is not None:
        a, b = a & subset, b & subset
    result = totals(first, a)
    result.update({"ref_"+k: v for k, v in totals(second, b).items()})
    for k in ("long", "short", "single"):
        both = np.sum(a & b & first[k] & second[k] & (first["event"] == second["event"]))
        result["gain_"+k] = result[k]-int(both)
        result["lost_"+k] = result["ref_"+k]-int(both)
    result["up"] = int(np.sum((a & first["normal"]) & ~(b & second["normal"])))
    result["five_up"] = int(np.sum(a*first["normal5"] > b*second["normal5"]))
    return result



def grid(rows, cuts, geo):
    for g in GROUPS:
        ix = np.array([0 if g == "ALL" else x[2 if g == "LEN" else 3] for x in rows])
        keys, index = np.unique(ix, return_inverse=True)
        for level in RISK:
            arranged = np.stack([cuts[g, int(k), level][0][geo] for k in keys])[index]
            yield g, level, arranged


def covariates(rows):
    root = np.array([r for r, *_ in rows])
    version = np.array([v for _, v, *_ in rows])
    return dict(family=np.array(world.FAMILIES)[root % 8],
                length=np.array([n for _, _, n, *_ in rows]),
                noise=np.array([s for _, _, _, s, _ in rows]),
                kind=np.array(("clean", "short", "large", "both"))[version % 4],
                duration=np.where(version % 4 >= 2,
                                  np.array([str(x)+("pt" if j < 3 else "pct")
                                            for j, x in enumerate(world.LENGTHS)])[version//4], "-"))


def capped(data, geo, method, margin, k):
    """Group one version of each of 128 unrelated roots into a workload."""
    count = len(data[0])
    assert count % 8192 == 0
    selected = np.zeros(count, bool)
    for start in range(0, count, 8192):
        t = np.arange(128)
        for b in range(64):
            ix = start+t*64+(b+17*t) % 64
            # Budget denominator: old supplements, excluding D.
            budget = sum(len(data[0][j][4][geo//2][0]) for j in ix)*k//100
            eligible = ix[data[1][ix, geo, method] >= 0]
            selected[eligible[np.argsort(-margin[eligible], kind="stable")[:budget]]] = True
    return selected


def bootstrap(panel, x, left, a, right, b):
    """Paired root totals, never version bootstrap."""
    ref_long = b & right["long"]
    lost = ref_long & ~(a & left["long"])
    diff = lambda k: a*left[k].astype(int)-b*right[k].astype(int)
    m = {"d_recall": (diff("long"), x["miss"]),
         "d_normal": (diff("normal"), x["file"]), "d_normal5": (diff("normal5"), x["file"]),
         "d_active": (diff("clean_active"), x["clean"]),
         "d_sent": (diff("sent"), x["file"]),
         "loss_competitor": (lost, ref_long),
         "loss_legacy": (np.zeros(len(a)), x["old_l"])}
    groups = len(a)//64
    root = np.column_stack([z for pair in m.values() for z in pair]).reshape(groups, 64, -1).sum(1)
    rng = np.random.default_rng(10190101)
    w = rng.multinomial(groups, np.full(groups, 1/groups), size=10000)
    rep = w.astype(float) @ root
    def ratio(v):
        return v[0]/v[1] if v[1] else "NA"
    out = []
    for j, k in enumerate(m):
        s = root[:, j*2:j*2+2]
        ok = rep[:, j*2+1] > 0
        low, high = (np.quantile(rep[ok, 2*j]/rep[ok, 2*j+1], [.025, .975])
                     if ok.any() else ("NA", "NA"))
        fields = dict(value=ratio(s.sum(0)), low=low, high=high, invalid=int((~ok).sum()))
        for i, fam in enumerate(world.FAMILIES):
            fields["drop_"+fam] = ratio(s[np.arange(groups) % 8 != i].sum(0))
        out.append(dict(panel=panel, metric=k, **fields))
    return out


def audit_prior(rows):
    pins = prev.load((OUT/"prior.json").read_bytes())
    for start in range(0, 512, 16):
        records = [z[4] for z in rows[64*start:64*(start+16)]]
        assert digest(pack([[co for co, k in record] for record in records])) == pins[str(start)]


def spectrum(panel, data, y, base, seen, remaining, cal, lock, geo, store):
    rows, positions, scores = data
    arm = METHODS.index(WIN.split(".")[0])
    action = sel.responses(cal, data, geo, WIN) >= 0
    ref_action = sel.responses(cal, data, geo, REF) >= 0
    ref_pts = positions[:, geo, 0]
    xyz = positions[:, geo, arm]
    left = metrics(y, seen, remaining, xyz)
    right = metrics(y, seen, remaining, ref_pts)
    valid = xyz >= 0
    assert np.array_equal(valid, ref_pts >= 0)
    label = dict(panel=panel, lock=LOCKS[lock], support=(61 if geo % 2 else 5))
    common = action & ref_action
    variants = {"dynamic": (action, ref_action), "own_count": (action, action),
                "reverse_count": (ref_action, ref_action), "both_pass": (common, common),
                "every_legal": (valid, valid)}
    for k, (a, b) in variants.items():
        store["paired"].append(dict(**label, test=k, **pair(left, a, right, b)))
    if lock or geo != 1:
        return
    for var, values in covariates(rows).items():
        for val in np.unique(values):
            sub = values == val
            store["strata"].append(dict(panel=panel, factor=var, level=val, files=int(sub.sum()),
                                         clean=int(base["clean"][sub].sum()), miss=int(base["miss"][sub].sum()),
                                         **pair(left, action, right, ref_action, sub)))
    store["intervals"].extend(bootstrap(panel, base, left, action, right, ref_action))
    for k in (1, 2, 5, 10):
        sel1 = capped(data, geo, arm, scores[:, geo, arm]-sel.getcut(cal, rows, geo, WIN), k)
        sel2 = capped(data, geo, 0, scores[:, geo, 0]-sel.getcut(cal, rows, geo, REF), k)
        assert sel1.sum() == sel2.sum()
        for tag, x1, x2 in [("forced", sel1, sel2), ("refuse", sel1 & action, sel2 & ref_action)]:
            store["budget"].append(dict(panel=panel, mode=tag, percent=k,
                                        **pair(left, x1, right, x2)))
    # Independent upper bound by legal cells, plus the union of the twelve top candidates.
    variants = [metrics(y, seen, remaining, positions[:, geo, j]) for j in range(len(METHODS))]
    base["pool"] = np.logical_or.reduce([a["long"] for a in variants])
    assert np.all(base["pool"] <= base["strict"])
    for j, name in enumerate(METHODS):
        q = scores[:, geo, j] >= 3.5
        store["scan"].append(dict(panel=panel, tag=name+".FIX.35", **totals(variants[j], q)))
    for g, level, cut in grid(rows, cal, geo):
        for j, name in enumerate(METHODS):
            q = scores[:, geo, j] > cut[:, j]
            store["scan"].append(dict(panel=panel, tag=f"{name}.{g}.{level}", **totals(variants[j], q)))
    if panel == "new":
        for case, condition in [("saved", action & left["long"] & ~(ref_action & right["long"])),
                                ("loss_vs_new", ref_action & right["long"] & ~(action & left["long"])),
                                ("clean_error", base["clean"] & action),
                                ("duplicate", action & left["repeat"]),
                                ("unreachable", base["miss"] > base["strict"])]:
            matches = np.flatnonzero(condition)
            if len(matches):
                i = min(matches, key=lambda t: (rows[t][2], t))
                r, v, n, _, locks = rows[i]
                store["cases"].append(dict(case=case, root=r, version=v, length=n,
                    events=str(world.events(r,v)[1]), D=str(world.D), protected=str(locks[0][0]),
                    candidate=int(xyz[i]), send=bool(action[i]), ref=int(ref_pts[i]),
                    ref_send=bool(ref_action[i])))


def evaluate(work, panel):
    # Verify every shard seal and all thresholds before requesting labels.
    choice = prev.load((OUT/"choice.json").read_bytes())
    for f, pin in choice["seals"].items():
        assert digest((OUT/(f+".json")).read_bytes()) == pin
    current = prev.load((OUT/(panel+".json")).read_bytes())
    if panel != "dev":
        assert current["choice"] == digest((OUT/"choice.json").read_bytes())
    cal = sel.thresholds(pr.load_panel(work, "cal"))
    data = pr.load_panel(work, panel)
    if panel == "old":
        audit_prior(data[0])
    if panel == "dev":
        assert all(digest(sel.responses(cal, data, 1, tag).tobytes()) == h for tag, h
                   in prev.load((OUT/"dev_actions.json").read_bytes()).items())
    y = labels(data)
    store = dict((k, []) for k in ("locked", "paired", "strata", "intervals", "budget", "scan", "cases"))
    for i, name in enumerate(LOCKS):
        base, seen, remaining = baseline(data, y, i)
        for geo in (2*i, 2*i+1):
            spectrum(panel, data, y, base, seen, remaining, cal, i, geo, store)
        store["locked"].append(dict(panel=panel, lock=name, **{k: int(v.sum()) for k, v in base.items()}))
    for k, records in store.items():
        if records:
            save(panel+"_"+k, records)
    print(panel, "verified", len(data[0]), "cases", store["paired"][5])


if __name__ == "__main__":
    for panel in sys.argv[2:]:
        evaluate(Path(sys.argv[1]), panel)

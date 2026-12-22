"""Candidate gate (PEAKS.md section 3). Reads truth: DEV after the candidate seal, confirm only after the prediction seal.

    $PY -B zgate.py {dev,confirm}
"""
import csv, json, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vp_common as C, zoom as Z

BINS = {"one": (1, 1), "two60": (2, 60), "short": (1, 60), "long": (61, 10 ** 9)}
STEPS = ("segment", "interval", "all", "spaced", "top", "first")


def matching(edges, n):
    """edges: per segment the set of event indices it can reach."""
    if not edges or not n:
        return 0
    m = np.zeros((len(edges), n), np.int8)
    for i, e in enumerate(edges):
        m[i, list(e)] = 1
    return int((maximum_bipartite_matching(csr_matrix(m), perm_type="column") >= 0).sum())


def reach(points, events, open_):
    return {j for j in open_ if any(events[j][0] <= t < events[j][1] for t in points)}


def ceilings(events, segs, peaks, rows):
    """{(source, step, bin): hits}: events already hit by an original peak + maximum matching of one extra point per segment."""
    hit = {j for j, (s, e) in enumerate(events) if any(s <= p < e for p in peaks)}
    out = {}
    for b, (w0, w1) in BINS.items():
        J = [j for j, (s, e) in enumerate(events) if w0 <= e - s <= w1]
        op, base = [j for j in J if j not in hit], sum(j in hit for j in J)
        out["", "events", b] = len(J); out["N0", "hit", b] = base
        near = lambda s, e, p: [t for t in range(s, e) if abs(t - p) >= 2]
        out["", "segment", b] = base + matching([reach(near(s, e, p), events, op) for (s, e), p in zip(segs, peaks)], len(events))
        out["", "interval", b] = base + matching([reach(near(*r["I"], r["anchor"]), events, op) for r in rows], len(events))
        for s in Z.SOURCES:
            for step in ("all", "spaced", "top", "first"):
                pts = [r[s]["top"][:1] if step == "first" else r[s][step] for r in rows]
                out[s, step, b] = base + matching([reach(x, events, op) for x in pts], len(events))
            for k in ("k3", "k4"):
                out[s, k, b] = base + matching([reach(r[s]["top"][:r[k]], events, op) for r in rows], len(events))
    return out


def pair_flags(c1, c2, segs, peaks, rows):
    """Where one T4 pair is lost. both_possible: one scheduled segment, its peak on one event, a candidate on the other."""
    inside = lambda t, c: c[0] <= t < c[1]
    same = [i for i, (s, e) in enumerate(segs) if s < c1[1] and c1[0] < e and s < c2[1] and c2[0] < e]
    f = dict(same_segment=int(bool(same)), both_already=int(all(any(inside(p, c) for p in peaks) for c in (c1, c2))))
    f["anchor_hit"] = int(any(inside(peaks[i], c) for i in same for c in (c1, c2)))
    by = {r["alarm_id"]: r for r in rows}
    f["scheduled"] = int(any(i in by for i in same))
    for s in Z.SOURCES:
        for step in ("all", "top", "first"):
            f[f"{s}_{step}"] = int(any(i in by and any(inside(peaks[i], a) and any(inside(t, b) for t in (by[i][s]["top"][:1] if step == "first" else by[i][s][step]))
                                                      for a, b in ((c1, c2), (c2, c1))) for i in same))
    f["interval"] = int(any(i in by and any(inside(peaks[i], a) and any(by[i]["I"][0] <= t < by[i]["I"][1] and abs(t - peaks[i]) >= 2 for t in range(*b))
                                            for a, b in ((c1, c2), (c2, c1))) for i in same))
    return f


def decide(cl, pairs):
    near = [p for p in pairs if p["gap"] in (1, 4, 12)]
    bp = {s: sum(p[f"{s}_top"] for p in near) for s in Z.SOURCES}
    first = sum(p["Z60_top"] for p in near if p["gap"] in (1, 4))
    c = [dict(name="near both_possible Z60 > A", value=bp["Z60"], reference=bp["A"], ok=bp["Z60"] > bp["A"]),
         dict(name="near both_possible Z60 > Z240", value=bp["Z60"], reference=bp["Z240"], ok=bp["Z60"] > bp["Z240"]),
         dict(name="gap 1 or 4 both_possible Z60 >= 1", value=first, reference=1, ok=first >= 1),
         dict(name="short ceiling Z60 > A", value=cl["Z60", "top", "short"], reference=cl["A", "top", "short"], ok=cl["Z60", "top", "short"] > cl["A", "top", "short"])]
    return c, bp, len(near)


def main(stage):
    root = C.WORK
    d = root / "private/cands" / stage
    C.check_seal(d / "SEAL.json", d)
    if stage != "dev":
        p = root / "private/pred_p" / stage
        C.check_seal(p / "SEAL.json", p)
    t = root / "private/synth" / stage
    man = {r["key"]: r for r in csv.DictReader(open(t / "manifest.csv"))}
    ev, rows = defaultdict(list), defaultdict(list)
    for r in csv.DictReader(open(t / "events_T.csv")):
        ev[r["key"]].append((int(r["start"]), int(r["end"])))
    for r in Z.jsonl(d / "cands.jsonl"):
        rows[r["key"]].append(r)
    tot, byv, pairs, n0 = Counter(), Counter(), [], {}
    for k in man:
        n = C.load_npz(root / "private/n0" / stage / f"{k}.npz"); n0[k] = n["seg__Bi__0.1"].tolist(), n["peak__Bi__0.1"].tolist()
        c = ceilings(sorted(ev[k]), *n0[k], rows[k]); tot.update(c); byv.update({(man[k]["variant"],) + x: v for x, v in c.items()})
    for r in csv.DictReader(open(t / "pairs_T.csv")):
        k = r["key_T4"]
        pairs.append(dict({x: r[x] for x in ("group_id", "family", "base", "slot", "late", "polarity", "mode")}, gap=int(r["gap"]),
                          **pair_flags((int(r["s1"]), int(r["e1"])), (int(r["s2"]), int(r["e2"])), *n0[k], rows[k])))
    cond, bp, nn = decide(tot, pairs)
    state = "INSUFFICIENT" if not nn or not tot["", "events", "short"] else "PASS" if all(c["ok"] for c in cond) else "STOP_Z_DEV" if stage == "dev" else "STOP_Z"
    out = root / "private/eval" / stage
    out.mkdir(parents=True, exist_ok=True)
    keys = [x for x in pairs[0] if x not in ("group_id", "family", "base", "slot", "late", "polarity", "mode", "gap")]
    by_gap = {str(g): dict(pairs=sum(p["gap"] == g for p in pairs), **{x: sum(p[x] for p in pairs if p["gap"] == g) for x in keys}) for g in (1, 4, 12, 32)}
    res = dict(utc=C.utc(), stage=stage, state=state, conditions=cond, near_pairs=nn, both_possible_near=bp, by_gap=by_gap,
               ceilings=[dict(source=s, step=st, bin=b, hits=v) for (s, st, b), v in tot.items()],
               ceilings_by_variant=[dict(variant=v0, source=s, step=st, bin=b, hits=v) for (v0, s, st, b), v in byv.items()],
               cands_seal=C.sha_file(d / "SEAL.json"), code_sha256=C.sha_file(__file__))
    C.atomic_bytes(out / "zgate.json", C.dump(res)); Z.write_jsonl(out / "zgate_pairs.jsonl", pairs)
    print(state); [print(c) for c in cond]
    for g, x in by_gap.items(): print("gap", g, x)
    for b in BINS:
        print(b, "events", tot["", "events", b], "N0", tot["N0", "hit", b], "segment", tot["", "segment", b], "interval", tot["", "interval", b],
              {s: [tot[s, st, b] for st in ("all", "top", "first", "k3", "k4")] for s in Z.SOURCES})


if __name__ == "__main__":
    main(sys.argv[1])

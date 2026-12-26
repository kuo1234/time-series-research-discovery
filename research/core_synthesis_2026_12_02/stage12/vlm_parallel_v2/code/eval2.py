"""vlm_parallel_v2 scoring (RETURN.md sections 2 and 3). Opens truth only when the prediction seals exist.

    $PY -B eval2.py files     {dev,confirm,U} --lines R,P [--procs 8]   per-file counts and official metrics
    $PY -B eval2.py aggregate {dev,confirm,U} --lines R,P               tables, paired intervals, decisions

Counting (measure, transitions, k_keep), the official scorer and the bootstrap design are imported from the v1
modules veval and vaggregate. A cell is (method, threshold, peak rule); N0 has the single cell (N0, q0, Amax).
R2-std = (R2, q2, Amax), R2-op = (R2, qG, Anchor). Rank metrics exist once per curve, never once per cell.
"""
import argparse, csv, json, os, sys
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import veval as ev, vaggregate as ag
import numpy as np, pandas as pd
import vp_common as C, apply2 as P2, questions as Q, zoom as Z, vlm2 as V

AL, DIRS, BINS = ("0.1", "0.01", "0.001"), ("Bi", "F"), ("one", "two60", "short", "long")
N0, STD, OP = ("N0", "q0", "Amax"), ("R2", "q2", "Amax"), ("R2", "qG", "Anchor")
SEED = 6222103
COUNTS = ["alerts", "FP", "outside", "FN", "missed_all"] + [f"{b}_{x}" for b in BINS for x in "CE"]
MARKS = ("G", "GL", "Z_all", "Z_one", "Z_count", "Z_strata", "Z_same", "A_all", "Z240_all", "Z30_all", "Z30_same", "Z60_dense_same")
ONE = ("One_A", "One_Z240", "One_Z60", "One_Z30")


# ------------------------------------------------------------------ inputs
def lines_ready(root, stage, lines):
    out = {}
    for x in lines:
        d = root / f"private/pred_{x.lower()}" / stage
        C.check_seal(d / "SEAL.json", d); out[x] = C.sha_file(d / "SEAL.json")
    if stage == "U":
        rel = json.loads((root / "private/eval/release.json").read_text())
        if rel["confirm_agg_sha256"] != C.sha_file(root / "private/eval/confirm/agg.json") or not set(lines) <= set(rel["lines"]):
            raise SystemExit("line not released for U")
    return out


def roster(root, stage):
    """[key, group (family / source), unit (base / source), variant, r1]"""
    if stage != "U":
        rows = list(csv.DictReader(open(root / "private/synth" / stage / "manifest.csv")))
        return [dict(key=r["key"], group="f" + r["family"], unit=f"f{r['family']}b{int(r['base']):02d}", variant=r["variant"], r1=int(r["r1"])) for r in rows]
    import veval_u
    return [dict(key=r["key"], group=r["dataset"], unit=r["dataset"], variant="", r1=0, U279=int(r["U279"]), U281=int(r["U281"])) for r in veval_u.frozen_roster().to_dict("records")]


def load_truth(root, stage, key):
    if stage != "U":
        E = [(int(r["start"]), int(r["end"])) for r in csv.DictReader(open(root / "private/synth" / stage / "events_T.csv")) if r["key"] == key]
        x = np.load(root / "inputs/synth" / stage / "T" / f"{key}.npy"); y = np.zeros(len(x), np.int64)
        for s, e in E: y[s:e] = 1
        return x, y
    p = C.env("U_PREV") / "private"
    return np.load(p / "inputs" / f"{key}.npy"), np.load(p / "truth" / f"{key}.npy").astype(np.int64)


# ------------------------------------------------------------------ R line, one file
def runs(m):
    d = np.flatnonzero(np.diff(np.r_[0, np.asarray(m, np.int8), 0]))
    return np.stack([d[::2], d[1::2]], 1).reshape(-1, 2)


def lineage(old, new):
    links = [[i for i, (a, b) in enumerate(old) if a < e and s < b] for s, e in new]
    back = [sum(i in l for l in links) for i in range(len(old))]
    c = dict(new_born=sum(not l for l in links), merged=sum(len(l) > 1 for l in links), split=sum(b > 1 for b in back), vanished=back.count(0), extended=0, shortened=0, same=0)
    for (s, e), l in zip(new, links):
        if l:
            a, b = min(old[i][0] for i in l), max(old[i][1] for i in l)
            c["extended"] += s < a or e > b; c["shortened"] += s > a or e < b; c["same"] += len(l) == 1 and (s, e) == (a, b)
    return c


def top_points(H, J):
    m = np.zeros(len(H), bool); m[np.lexsort((np.arange(len(H)), -H))[:J]] = True
    return m


def r_file(root, stage, key, y, w, n0, z, methods, out):
    import tsb_score_vlm as tsb
    a, T, truth = n0["a"], len(y), ev.truth_events(y)
    two = 0 < y.sum() < T
    for d in DIRS:
        base = {s: (n0[f"seg__{d}__{s}"], n0[f"peak__{d}__{s}"]) for s in AL}
        m0 = {s: ev.measure(y, *base[s], truth) for s in AL}
        for s in AL:
            out["risk"].append(dict(key=key, direction=d, alpha=s, method="N0", threshold="q0", peaks="Amax", **m0[s][0]))
        for m in ("N0",) + tuple(methods):
            H = n0["H__" + d] if m == "N0" else z[f"H__{m}__{d}"]
            sets = [("q0", {s: base[s][0] for s in AL})] if m == "N0" else [(q, {s: z[f"seg__{m}__{d}__{q}__{s}"] for s in AL}) for q in ("q2", "qG")]
            for r in ev.score_official("N0", y, w, H, sets[0][1]):
                out["series"].append(dict(key=key, method=m, direction=d, threshold=sets[0][0] if r["alpha"] else "", mode=r["mode"], alpha=r["alpha"], metric=r["metric"], value=r["value"], status=r["status"]))
            if m == "N0":
                continue
            for s in AL:
                seg = sets[1][1][s]
                v = tsb.get_metrics_pred(H, y, ev.mask_from(seg, T), slidingWindow=w) if two else {}
                for k in tsb.SPEC["fixed"]:
                    ok = two and np.isfinite(float(v[k]))
                    out["series"].append(dict(key=key, method=m, direction=d, threshold="qG", mode="fixed", alpha=s, metric=k, value=float(v[k]) if ok else None, status="OK" if ok else "UNDEFINED" if two else "NO_POSITIVE" if not y.any() else "NO_NEGATIVE"))
            on0, eff = {s: n0["H__" + d] > n0[f"thr__{d}__{s}"] for s in AL}, H != n0["H__" + d]
            for s in AL:
                old, opk = base[s][0].tolist(), base[s][1].tolist()
                J = int(on0[s].sum()); mj = top_points(H, J); sj = runs(mj); s0 = runs(top_points(n0["H__" + d], J))
                for side, sg in (("method", sj), ("N0", s0)):
                    out["matched"].append(dict(key=key, direction=d, alpha=s, method=m, threshold="", peaks="Amax", kind="J", n=J, side=side, **ev.measure(y, sg, [int(b + np.argmax(a[b:e])) for b, e in sg.tolist()], truth)[0]))
                for q in P2.QS:
                    seg = z[f"seg__{m}__{d}__{q}__{s}"]; thr = float(z[f"thr__{m}__{d}__{q}__{s}"]); on = H > thr
                    out["segments"].append(dict(key=key, direction=d, alpha=s, method=m, threshold=q, value=thr, q0=float(n0[f"thr__{d}__{s}"]), down_only=int(z["down_only__" + m]), n_old=len(old), n_new=len(seg), **lineage(old, seg.tolist()),
                                                on_unchanged=int((on & ~on0[s] & ~eff).sum()), off_unchanged=int((~on & on0[s] & ~eff).sum()), on_changed=int((on & ~on0[s] & eff).sum()), off_changed=int((~on & on0[s] & eff).sum())))
                    K = min(len(seg), len(old)); k1, k0 = ev.k_keep(seg, H, K), ev.k_keep(base[s][0], n0["H__" + d], K)
                    for rule in P2.RULES:
                        pk = z[f"peak__{m}__{d}__{q}__{rule}__{s}"]; r, e = ev.measure(y, seg, pk, truth)
                        tr = ev.transitions(e, m0[s][1])[3]
                        c = dict(key=key, direction=d, alpha=s, method=m, threshold=q, peaks=rule)
                        out["risk"].append(dict(c, **r, **{k: v for k, v in tr.items() if k.split("_", 1)[1] in ("cov_new", "cov_lost", "ex_new", "ex_lost", "ex_lost_no_alarm", "ex_lost_peak_moved")}))
                        inside = [p for p in opk if any(b <= p < f for b, f in seg.tolist())]
                        out["peaks"].append(dict(c, old_peaks=len(opk), still_inside=len(inside), still_chosen=len(set(opk) & set(pk.tolist())), replaced=len(set(inside) - set(pk.tolist())),
                                                 survivor_events=int(ev.mark_exact(truth, np.r_[pk, inside]).sum()) - r["exact"]))
                        for side, sg, p in (("method", seg[k1], pk[k1]), ("N0", base[s][0][k0], base[s][1][k0])):
                            out["matched"].append(dict(c, kind="K", n=K, side=side, **ev.measure(y, sg, p, truth)[0]))
                        for j in range(len(truth)):
                            out["events"].append(dict(c, event_id=j, width_bin=e["bin"][j], covered=int(e["covered"][j]), exact=int(e["exact"][j]), n0_covered=int(m0[s][1]["covered"][j]), n0_exact=int(m0[s][1]["exact"][j])))


# ------------------------------------------------------------------ P line, one file
def classify(truth, peaks, extra):
    """Exclusive class of every added point, in segment order."""
    hit = lambda t: next((j for j, (s, e) in enumerate(truth) if s <= t < e), None)
    base, seen, out = {hit(p) for p in peaks}, set(), []
    for t in extra:
        j = hit(t)
        out.append((None if j is None else j, "wasted" if j is None else "dup_original" if j in base else "dup_added" if j in seen else "new_" + ev.width_bin(truth[j][1] - truth[j][0])))
        seen.add(j)
    return out


CLASSES = ("new_one", "new_two60", "new_long", "dup_original", "dup_added", "wasted")


def p_file(key, y, n0, z, recs, out):
    truth, peaks, seg = ev.truth_events(y), n0["peak__Bi__0.1"], n0["seg__Bi__0.1"]
    W = np.array([e - s for s, e in truth], int); bins = dict(one=W == 1, two60=(W > 1) & (W <= 60), short=W <= 60, long=W > 60)
    ex0 = ev.mark_exact(truth, peaks)
    def row(m, ex, **kw):
        out["marks"].append(dict(key=key, method=m, **{f"{b}_N": int(k.sum()) for b, k in bins.items()}, **{f"{b}_E": int(ex[k].sum()) for b, k in bins.items()},
                                 gained=int((ex & ~ex0).sum()), lost=int((ex0 & ~ex).sum()), short_gained=int((ex & ~ex0 & bins["short"]).sum()), short_lost=int((ex0 & ~ex & bins["short"]).sum()), **kw))
    zero = {c: 0 for c in CLASSES}
    row("N0", ex0, added=0, **zero)
    where = {r["alarm_id"]: r for r in recs}
    for m in MARKS:
        v = z["padd__" + m]; I = np.flatnonzero(v >= 0); cl = classify(truth, peaks, v[I].tolist()); n = dict(zero)
        for i, (j, c) in zip(I.tolist(), cl):
            n[c] += 1
            out["points"].append(dict(key=key, method=m, alarm_id=i, event_id="" if j is None else j, result=c, L_changed=where[i]["L_changed"], in_v1_budget=where[i]["in_v1_budget"]))
        ex = ev.mark_exact(truth, np.r_[peaks, v[I]])
        assert sum(n.values()) == len(I) and not (ex0 & ~ex).any() and int((ex & ~ex0).sum()) == n["new_one"] + n["new_two60"] + n["new_long"]
        row(m, ex, added=len(I), **n)
    for m in ONE:
        row(m, ev.mark_exact(truth, peaks if m == "One_A" else z["peaks__" + m]), added=0, **zero)
    return truth, peaks, seg


def pair_rows(c1, c2, seg, peaks, z, base):
    """T4 pair outcome of every method: how many of the two peaks are hit, and whether one segment hits both."""
    hit = lambda t, c: c[0] <= t < c[1]; out = []
    for m in ("N0",) + MARKS + ONE:
        v = z["padd__" + m] if m in MARKS else np.full(len(peaks), -1); p = z["peaks__" + m] if m in ONE[1:] else peaks
        pts = [int(t) for t in np.r_[p, v[v >= 0]]]
        same = any(v[i] >= 0 and (hit(p[i], c1) and hit(v[i], c2) or hit(p[i], c2) and hit(v[i], c1)) for i in range(len(p)))
        out.append(dict(base, method=m, hits=sum(any(hit(t, c) for t in pts) for c in (c1, c2)), same_segment_both=int(same)))
    return out


def one(job):
    root, stage, key, lines = job
    x, y = load_truth(root, stage, key); n0 = C.load_npz(root / "private/n0" / stage / f"{key}.npz"); out = defaultdict(list)
    if "R" in lines:
        from tsb_score_vlm import window_for
        z = C.load_npz(root / "private/pred_r" / stage / f"{key}.npz")
        methods = [m for m in P2.R_METHODS + ("R1",) if f"H__{m}__Bi" in z]
        r_file(root, stage, key, y, window_for(x), n0, z, methods, out)
    if "P" in lines:
        z = C.load_npz(root / "private/pred_p" / stage / f"{key}.npz")
        recs = [r for r in Z.jsonl(root / "private/pred_p" / stage / "segments.jsonl") if r["key"] == key]
        truth, peaks, seg = p_file(key, y, n0, z, recs, out)
        if stage != "U":
            for r in csv.DictReader(open(root / "private/synth" / stage / "pairs_T.csv")):
                if r["key_T4"] == key:
                    c = (int(r["s1"]), int(r["e1"])), (int(r["s2"]), int(r["e2"]))
                    out["pairs"] += pair_rows(*c, seg, peaks, z, {k: r[k] for k in ("group_id", "family", "base", "slot", "gap", "late", "polarity", "mode")})
        else:
            for j in range(len(truth) - 1):
                c1, c2 = truth[j], truth[j + 1]; g = c2[0] - c1[1]
                if max(c1[1] - c1[0], c2[1] - c2[0]) <= 60 and any(s < c1[1] and c2[0] < e for s, e in seg.tolist()):
                    n = max(sum(s < b and a < e for a, b in truth) for s, e in seg.tolist() if s < c1[1] and c2[0] < e)
                    out["pairs"] += pair_rows(c1, c2, seg, peaks, z, dict(group_id=f"{key}-{j}", gap="1" if g == 1 else "2-4" if g <= 4 else "5-12" if g <= 12 else "13-32" if g <= 32 else ">32", events_in_segment=n))
    return key, dict(out)


def files(stage, root, lines, procs):
    seals = lines_ready(root, stage, lines); d = root / "private/eval" / stage; d.mkdir(parents=True, exist_ok=True)
    names = [f"{t}.csv.gz" for t in ("risk", "series", "matched", "segments", "peaks", "events")] if "R" in lines else []
    names += [f"{t}.csv.gz" for t in ("marks", "points", "pairs")] if "P" in lines else []
    keys = [r["key"] for r in roster(root, stage)]; tab = defaultdict(list); t0 = C.utc()
    with get_context("fork").Pool(procs) as pool:
        for i, (k, o) in enumerate(pool.imap(one, [(root, stage, k, lines) for k in keys]), 1):
            for t, r in o.items(): tab[t] += r
            if i % 50 == 0: print(i, "files", C.utc(), flush=True)
    for n in names:
        ev.write_csv(pd.DataFrame(tab[n[:-7]]), d / n)
    C.atomic_bytes(d / f"files_{'_'.join(sorted(lines))}.json", C.dump(dict(start=t0, end=C.utc(), stage=stage, lines=sorted(lines), pred_seals=seals, keys=len(keys), files={n: C.sha_file(d / n) for n in names}, code=C.code_sha(("eval2.py", "veval.py", "vaggregate.py", "tsb_score_vlm.py")))))
    print("FILES_DONE", stage, {n: len(tab[n[:-7]]) for n in names})


# ------------------------------------------------------------------ fixed questions and technical failures
def tech(root, stage, lines):
    rows = []
    for b in (["R"] if "R" in lines else []) + (["P", "L"] if "P" in lines else []):
        g = defaultdict(list)
        for r in Q.index_of(root, stage, b): g[r["task"]].append(r)
        for t, x in g.items():
            f = sum(r["status"] in V.TECH for r in x); rows.append(dict(stage=stage, task=t, kind="fixed" if t[0] == "F" else "sequence", sent=len(x), technical_failure=f, rate=f / len(x), within_limit=int(f <= .02 * len(x)),
                                                                      **{s: sum(r["status"] == s for r in x) for s in ("ok", "abstain", "conflict", "contradiction") + V.TECH}, second_attempts=sum(r["attempts"] - 1 for r in x)))
    return rows


def refuse(o):
    return o is not None and o["gap"] == "sustained" and o["candidate"] == "unsupported" and o["anchor"] != "unsure"


def fixed(root, stage, lines):
    T = root / "private/synth" / stage; ans = lambda t: {r["key"]: r for r in csv.DictReader(open(T / f"answers_{t}.csv"))}; q, s = [], {}
    if "R" in lines:
        A, ix = ans("FR"), {(r["task"], r["question_id"]): r for r in Q.index_of(root, stage, "R") if r["task"][0] == "F"}
        for t in ("FR1", "FR2"):
            p = defaultdict(dict)
            for k, a in A.items():
                r = ix[t, k]; p[a["family"], a["base"], a["has_peak"]][a["background"]] = r
                q.append(dict(stage=stage, task=t, question=k, family=a["family"], base=a["base"], has_peak=a["has_peak"], background=a["background"], expected=a["expected"], action=r["action"], status=r["status"], **{"answer_" + x: v for x, v in (r["answer"] or {}).items()}))
            for h, name, want in (("1", "extra", dict(both=-1, none=1)), ("0", "missing", dict(both=1, none=-1))):
                P = [v for k, v in p.items() if k[2] == h]; n = len(P); e = [(v["both"]["action"], v["none"]["action"]) for v in P]; w = (want["both"], want["none"])
                s[f"{t}_{name}"] = dict(pairs=n, both_correct=sum(x == w for x in e), anomaly_side_correct=sum(x["both" if h == "0" else "none"]["action"] == 1 for x in P), normal_side_correct=sum(x["none" if h == "0" else "both"]["action"] == -1 for x in P),
                                        anomaly_side_called_same=sum(x["both" if h == "0" else "none"]["action"] == -1 for x in P), tie=sum(a == b for a, b in e), reversed=sum(x == (-w[0], -w[1]) for x in e),
                                        one_background_changed=sum(v["one"]["action"] != 0 for v in P), one_background_down=sum(v["one"]["action"] == -1 for v in P), phase_changed=sum(v["phase"]["action"] != 0 for v in P), phase_down=sum(v["phase"]["action"] == -1 for v in P))
    if "P" in lines:
        ix = {r["question_id"]: r for r in Q.index_of(root, stage, "P") if r["task"][0] == "F"}
        for t in ("FG", "FL"):
            p = defaultdict(dict)
            for k, a in ans(t).items():
                r = ix[k]; p[a["group"]][a["kind"]] = (a, r)
                ok = (r["action"] == 1 if a["expect_add"] == "1" else r["action"] == 0) if t == "FG" else (str(r["action"]) == a["expect_pos"] if a["expect_pos"] else r["status"] == "ok" and r["action"] is None)
                q.append(dict(stage=stage, task=t, question=k, family=a["family"], base=a["base"], kind=a["kind"], gap=a["gap"], action=int(r["action"] is not None) if t == "FL" else r["action"], correct=int(ok), status=r["status"], **{"answer_" + x: v for x, v in (r["answer"] or {}).items() if x != "choice"}))
            for g in ("1", "4", "12", "32"):
                P = [v for v in p.values() if "returned" in v and v["returned"][0]["gap"] == g]; act = lambda v, k: v[k][1]["action"]
                if t == "FG":
                    s[f"FG_{g}"] = dict(pairs=len(P), both_correct=sum(act(v, "returned") == 1 and refuse(v["sustained"][1]["answer"]) for v in P), returned_added=sum(act(v, "returned") == 1 for v in P), sustained_added=sum(act(v, "sustained") == 1 for v in P),
                                        sustained_refused=sum(refuse(v["sustained"][1]["answer"]) for v in P), all_wrong=len(P), all_wrong_added=sum(act(v, "all_wrong") == 1 for v in P))
                else:
                    good = lambda v: str(act(v, "returned")) == v["returned"][0]["expect_pos"]; none = lambda v, k: v[k][1]["status"] == "ok" and act(v, k) is None
                    s[f"FL_{g}"] = dict(pairs=len(P), both_correct=sum(good(v) and none(v, "sustained") for v in P), returned_correct=sum(good(v) for v in P), sustained_added=sum(act(v, "sustained") is not None for v in P), sustained_none=sum(none(v, "sustained") for v in P), all_wrong_added=sum(act(v, "all_wrong") is not None for v in P))
            if t == "FG":
                o = [v["ordinary"][1]["action"] for v in p.values() if "ordinary" in v]; s["FG_ordinary"] = dict(questions=len(o), added=sum(o))
    return q, s


# ------------------------------------------------------------------ paired comparisons
class Scope:
    def __init__(self, ros, seed, strata):
        self.ros = pd.DataFrame(ros); u = self.ros[["unit", "group"]].drop_duplicates().sort_values(["group", "unit"], key=lambda c: c.map(lambda s: s.encode())); self.units = u.unit.tolist()
        W = ag.weights_strata([int((u.group == g).sum()) for g in u.group.unique()], seed) if strata else ag.weights_u(len(u), seed)[0]
        self.D = ag.Design(self.units, u.group.tolist(), W); self.of = dict(zip(self.ros.key, self.ros.unit))

    def add(self, df, cols):
        x = df[df.key.isin(self.of)]
        return x.assign(unit=x.key.map(self.of)).groupby("unit")[cols].sum().reindex(self.units, fill_value=0)


def paired(sc, label, L, R, risk, wide, drops, extra):
    """All metrics of one contrast; L and R are ((method, threshold, peaks), direction)."""
    out = []
    def put(metric, unit, stat, lv, rv):
        r, by, dr = sc.D.evaluate(stat, True, unit); r = {k: v for k, v in r.items() if k not in ("complete",)}
        out.append(dict(extra, contrast=label, metric=metric, left=lv, right=rv, **r))
        for g, a, b in zip(sc.D.groups, by, dr): drops.append(dict(extra, contrast=label, metric=metric, unit=unit, group=g, only=a, without=b))
    for m in ag.RANK + ag.ORACLE:
        l, r = (wide.get((x[0][0], x[1], m)) for x in (L, R))
        if l is None or r is None or L[0][0] == R[0][0]: continue
        j = pd.concat([l, r], axis=1, keys=["l", "r"]).dropna(); j = j[j.index.isin(sc.of)]; u = j.index.map(sc.of)
        if not len(j): continue
        s = (j.l - j.r).groupby(u).sum().reindex(sc.units, fill_value=0).values; n = j.l.groupby(u).size().reindex(sc.units, fill_value=0).values
        put(m, "pp", ag.file_mean_stat(s, n), 100 * j.l.mean(), 100 * j.r.mean())
    get = lambda x, a: sc.add(risk.get(x[0] + (x[1], a)), ["TP", "FP", "FN", "tp11", "fp11", "fn11"] + [c for c in COUNTS if c not in ("FP", "FN")] + [b + "_N" for b in BINS])
    cl, cr = ({a: get(x, a) for a in AL} for x in (L, R))
    for name, cols in (("author_F1", ["TP", "FP", "FN"]), ("match_F1", ["tp11", "fp11", "fn11"])):
        a, b = (np.stack([c[s][cols].values for s in AL], 1).astype(float) for c in (cl, cr))
        for mode in ("max", "0.1"):
            v = [100 * float(ag.author_value(sc.D.one, x, sc.D.G, sc.D.n_units_g, mode)[0]) for x in (a, b)]
            put(f"{name}_{mode}", "pp", ag.author_stat(a, b, sc.D, mode), *v)
    for c in COUNTS:
        l, r = cl["0.1"][c].values, cr["0.1"][c].values; put(c, "count", ag.count_stat(l - r), int(l.sum()), int(r.sum()))
    for b in BINS:
        l, r, n = cl["0.1"][b + "_E"].values, cr["0.1"][b + "_E"].values, cl["0.1"][b + "_N"].values
        if n.sum(): put(b + "_exact_rate", "pp", ag.ratio_stat(l, n, r, n), 100 * l.sum() / n.sum(), 100 * r.sum() / n.sum())
    return out


def paired_marks(sc, L, R, marks, drops, extra):
    out, by_m = [], {m: sc.add(marks[marks.method == m], [f"{b}_{x}" for b in BINS for x in "NE"] + list(CLASSES) + ["added", "short_gained", "short_lost"]) for m in (L, R)}
    l, r = by_m[L], by_m[R]
    def put(metric, unit, stat, lv, rv):
        e, by, dr = sc.D.evaluate(stat, True, unit); out.append(dict(extra, contrast=f"{L} - {R}", metric=metric, left=lv, right=rv, **{k: v for k, v in e.items() if k != "complete"}))
        for g, a, b in zip(sc.D.groups, by, dr): drops.append(dict(extra, contrast=f"{L} - {R}", metric=metric, unit=unit, group=g, only=a, without=b))
    for c in [b + "_E" for b in BINS] + list(CLASSES) + ["added"]: put(c, "count", ag.count_stat((l[c] - r[c]).values), int(l[c].sum()), int(r[c].sum()))
    for b in BINS:
        n = l[b + "_N"].values
        if n.sum(): put(b + "_exact_rate", "pp", ag.ratio_stat(l[b + "_E"].values, n, r[b + "_E"].values, n), 100 * l[b + "_E"].sum() / n.sum(), 100 * r[b + "_E"].sum() / n.sum())
    return out


# ------------------------------------------------------------------ decisions (pure functions of the tables)
def cond(name, value, op, ref):
    f = {">": lambda a, b: a > b, ">=": lambda a, b: a >= b, "<": lambda a, b: a < b, "<=": lambda a, b: a <= b}[op]
    return dict(name=name, value=value, op=op, reference=ref, ok=bool(value is not None and ref is not None and np.isfinite(float(value)) and np.isfinite(float(ref)) and f(value, ref)))


def verdict(conds, stop, tech_rows, need, enough=True):
    t = {r["task"]: r for r in tech_rows}
    state = "INCOMPLETE" if any(k not in t or not t[k]["within_limit"] for k in need) else "INSUFFICIENT" if not enough else "PASS" if all(c["ok"] for c in conds) else stop
    return dict(state=state, failed=[c["name"] for c in conds if not c["ok"]], conditions=conds)


def gate_r(v, fx, tk):
    c = [cond(f"fixed {n}: both ends correct share", fx[f"FR2_{n}"]["both_correct"] / fx[f"FR2_{n}"]["pairs"], ">", .5) for n in ("extra", "missing")]
    c += [cond("fixed missing: both ends correct vs R1", fx["FR2_missing"]["both_correct"], ">", fx["FR1_missing"]["both_correct"]),
          cond("std VUS-PR vs N0", v["std"]["VUS-PR"], ">", v["n0"]["VUS-PR"]), cond("std author F1-max vs N0", v["std"]["author_F1_max"], ">", v["n0"]["author_F1_max"]),
          cond("std VUS-PR vs R2-vit", v["std"]["VUS-PR"], ">", v["vit"]["VUS-PR"]), cond("std VUS-PR vs R2-perm", v["std"]["VUS-PR"], ">", v["perm"]["VUS-PR"]),
          cond("op FP", v["op"]["FP"], "<", v["n0"]["FP"])]
    c += [cond("op " + k, v["op"][k], "<=", v["n0"][k]) for k in ("outside", "FN", "missed_all")]
    c += [cond(f"op {b} {n}", v["op"][f"{b}_{x}"], ">=", v["n0"][f"{b}_{x}"]) for b in ("one", "two60", "long") for x, n in (("C", "covered"), ("E", "exact"))]
    c += [cond("equal segments " + k, v["opK"][k], "<=", v["n0K"][k]) for k in ("FP", "outside", "FN")]
    c += [cond("T0 " + k, v["opT0"][k], "<=", v["n0T0"][k]) for k in ("FP", "outside")]
    c += [cond("op " + k, v["op"][k], ">=", v["n0"][k]) for k in ("author_F1_max", "author_F1_0.1")]
    return verdict(c, "STOP_R2", tk, ("R2", "FR2", "FR1"), all(fx[f"FR2_{n}"]["pairs"] for n in ("extra", "missing")))


def gate_g(m, pr, t5, z, fx, tk, exch):
    g = [fx[f"FG_{x}"] for x in ("1", "4", "12", "32")]; n = sum(x["pairs"] for x in g); w = sum(x["all_wrong"] for x in g)
    c = [cond("fixed pair success share", sum(x["both_correct"] for x in g) / n if n else None, ">", .5), cond("fixed pair success at gap 1 and 4", g[0]["both_correct"] + g[1]["both_correct"], ">=", 1),
         cond("fixed all-wrong approval share", sum(x["all_wrong_added"] for x in g) / w if w else None, "<=", .1)]
    new = lambda x: m[x]["new_one"] + m[x]["new_two60"]
    for r in ("Z_count", "Z_strata"):
        c += [cond(f"new short events vs {r}", new("G"), ">", new(r)), cond(f"wasted vs {r}", m["G"]["wasted"], "<=", m[r]["wasted"])]
        c += [cond(f"{b} exact vs {r}", m["G"][b + "_E"], ">=", m[r][b + "_E"]) for b in ("one", "two60")]
    c += [cond("T4 near both in one segment", pr["G"], ">=", 1), cond("T4 near both vs A_all", pr["G"], ">", pr["A_all"]), cond("T5 duplicates vs Z_count", t5["G"], "<=", t5["Z_count"]), cond("original hits lost", m["G"]["lost"], "<=", 0)]
    v = verdict(c, "STOP_G", tk, ("G", "FG"), bool(n and w and exch))
    return dict(v, state="STOP_Z") if z != "PASS" else v


def gate_l(g, m, pr, hits, tk, asked):
    if g["state"] != "PASS":
        return dict(state="NOT_ELIGIBLE", failed=["G did not pass"], conditions=[])
    a, b = m["GL"], m["G"]; dup = lambda x: x["dup_original"] + x["dup_added"]
    c = [cond("short exact", a["short_E"], ">", b["short_E"])] + [cond(x + " exact", a[x + "_E"], ">=", b[x + "_E"]) for x in ("one", "two60", "long")]
    c += [cond("wasted", a["wasted"], "<=", b["wasted"]), cond("duplicates", dup(a), "<=", dup(b)), cond("T4 near both in one segment", pr["GL"], ">=", pr["G"]), cond("changed picks hitting a new event", hits, ">=", 1)]
    return verdict(c, "STOP_L", tk, ("L", "FL"), asked > 0) if asked else dict(state="INSUFFICIENT", failed=[], conditions=c)


def stable(rows, contrast, metric, scope):
    r = next(x for x in rows if x["contrast"] == contrast and x["metric"] == metric and x["scope"] == scope)
    return [cond(f"{scope} {contrast} {metric} {k}", r[k], ">", 0) for k in ("delta", "lo", "drop_min")]


def read(d, n):
    x = ev.read_csv(d / n)
    if "gap" in x: x["gap"] = x["gap"].astype(str)
    for c in x.columns:
        if c not in ("key", "method", "direction", "alpha", "threshold", "peaks", "metric", "mode", "status", "kind", "side", "group_id", "gap", "width_bin", "result", "event_id"):
            x[c] = pd.to_numeric(x[c], errors="coerce")
    return x


def aggregate(stage, root, lines):
    lines_ready(root, stage, lines); d = root / "private/eval" / stage; ros = roster(root, stage); syn = stage != "U"; seed = SEED if syn else 4218402
    scopes = [("ALL", ros)] if syn else [("U350", ros), ("U279", [r for r in ros if r["U279"]]), ("U281", [r for r in ros if r["U281"]])]
    if syn: scopes.append(("R1_subset", [r for r in ros if r["r1"]]))
    res, drops, tab = [], [], {}; info = {r["key"]: r for r in ros}; tk = tech(root, stage, lines); dec, vals = {}, {}
    q, fx = fixed(root, stage, lines) if syn else ([], {})
    if "R" in lines:
        risk, ser, mat = read(d, "risk.csv.gz"), read(d, "series.csv.gz"), read(d, "matched.csv.gz")
        cells = {k: x for k, x in risk.groupby(["method", "threshold", "peaks", "direction", "alpha"])}
        w = ser[ser["mode"].isin(["rank", "oracle"])]; wide = {k: x.set_index("key").value for k, x in w.groupby(["method", "direction", "metric"])}
        for name, rr in scopes:
            sc = Scope(rr, seed, syn); ms = [m for m in P2.R_METHODS if (m, "q2", "Amax", "Bi", "0.1") in cells]
            K = [(f"{m} {t}/{p} - N0", ((m, t, p), x), (N0, x)) for x in DIRS for m in ms for t in P2.QS for p in P2.RULES if m == "R2" or (t, p) in (("q2", "Amax"), ("qG", "Anchor"))]
            K += [(f"R2 {t}/{p} - {m} {t}/{p}", (("R2", t, p), x), ((m, t, p), x)) for x in DIRS for m in ms[1:] for t, p in (("q2", "Amax"), ("qG", "Anchor"))]
            if name == "R1_subset":
                K = [(f"R2 {t}/{p} - R1 {t}/{p}", (("R2", t, p), x), (("R1", t, p), x)) for x in DIRS for t in P2.QS for p in P2.RULES] + [(f"{m} {t}/{p} - N0", ((m, t, p), x), (N0, x)) for x in DIRS for m in ("R1", "R2") for t, p in (("q2", "Amax"), ("qG", "Anchor"))]
            for lab, L, R in K:
                res += paired(sc, lab, L, R, cells, wide, drops, dict(line="R", stage=stage, scope=name, direction=L[1]))
        first, by = scopes[0][0], {(r["scope"], r["contrast"], r["metric"]): r for r in res if r["direction"] == "Bi"}
        def cell(s, lab, side): return {m: by[s, lab, m][side] for m in ["VUS-PR", "author_F1_max", "author_F1_0.1"] + COUNTS}
        def total(df, keys): x = df[df.key.isin(keys)]; return {c: int(x[c].sum()) for c in COUNTS}
        mk = lambda side: mat[(mat.kind == "K") & (mat.method == "R2") & (mat.threshold == "qG") & (mat.peaks == "Anchor") & (mat.direction == "Bi") & (mat.alpha == "0.1") & (mat.side == side)]
        for s, rr in scopes[:1] if syn else scopes[:2]:
            ks = {r["key"] for r in rr}; t0 = {r["key"] for r in rr if r["variant"] == "T0"}
            v = dict(std=cell(s, "R2 q2/Amax - N0", "left"), op=cell(s, "R2 qG/Anchor - N0", "left"), n0=cell(s, "R2 q2/Amax - N0", "right"), vit=cell(s, "R2_vit q2/Amax - N0", "left"), perm=cell(s, "R2_perm q2/Amax - N0", "left"),
                     opK=total(mk("method"), ks), n0K=total(mk("N0"), ks), opT0=total(cells[OP + ("Bi", "0.1")], t0), n0T0=total(cells[N0 + ("Bi", "0.1")], t0), stdT0=total(cells[STD + ("Bi", "0.1")], t0)); vals[s] = v
        if syn: dec["R2"] = gate_r(vals["ALL"], fx, tk)
        else:
            c = []
            for s in ("U350", "U279"):
                v = vals[s]; c += stable([r for r in res if r["direction"] == "Bi"], "R2 q2/Amax - N0", "VUS-PR", s) + stable([r for r in res if r["direction"] == "Bi"], "R2 q2/Amax - N0", "author_F1_max", s) + stable([r for r in res if r["direction"] == "Bi"], "R2 qG/Anchor - N0", "author_F1_max", s)
                c += [cond(f"{s} op FP", v["op"]["FP"], "<", v["n0"]["FP"]), cond(f"{s} equal segments FP", v["opK"]["FP"], "<", v["n0K"]["FP"])] + [cond(f"{s} equal segments {k}", v["opK"][k], "<=", v["n0K"][k]) for k in ("outside", "FN")]
                c += [cond(f"{s} op {k}", v["op"][k], "<=", v["n0"][k]) for k in ("outside", "FN", "missed_all")] + [cond(f"{s} op {b}_{x}", v["op"][f"{b}_{x}"], ">=", v["n0"][f"{b}_{x}"]) for b in ("one", "two60", "long") for x in "CE"]
                c += [cond(f"{s} op author_F1_0.1", v["op"]["author_F1_0.1"], ">=", v["n0"]["author_F1_0.1"])] + [cond(f"{s} VUS-PR vs {k}", v["std"]["VUS-PR"], ">", v[k]["VUS-PR"]) for k in ("vit", "perm")]
            dec["R2"] = verdict(c, "HOLD_R2", tk, ("R2",)); dec["R2"]["state"] = dec["R2"]["state"].replace("PASS", "KEEP_R2")
        g = lambda df, keys: df.assign(group=df.key.map(lambda k: info[k]["group"]), variant=df.key.map(lambda k: info[k]["variant"])).groupby(keys)
        num = [c for c in risk.columns if c not in ("key", "method", "direction", "alpha", "threshold", "peaks")]; key = ["method", "threshold", "peaks", "direction", "alpha"]
        for lev in (["group"], ["variant"]) if syn else (["group"],): tab.setdefault("risk", []).append(g(risk, key + lev)[num].sum().reset_index().rename(columns={lev[0]: "value"}).assign(level=lev[0]))
        tab["risk"].append(risk.groupby(key)[num].sum().reset_index().assign(level="ALL", value="ALL")); tab["risk"] = pd.concat(tab["risk"])
        for n, k0 in (("matched", ["kind", "side"]), ("segments", []), ("peaks", [])):
            x = mat if n == "matched" else read(d, n + ".csv.gz"); kk = [k for k in key if k in x.columns] + k0; nn = [c for c in x.columns if c not in kk + ["key", "value", "q0"]]
            tab[n] = pd.concat([x.groupby(kk)[nn].sum().reset_index().assign(level="ALL", value="ALL")] + ([g(x, kk + ["variant"])[nn].sum().reset_index().rename(columns={"variant": "value"}).assign(level="variant")] if syn else []))
        o = ser[ser.value.notna()].assign(group=lambda x: x.key.map(lambda k: info[k]["group"])); kk = ["method", "direction", "threshold", "mode", "alpha", "metric"]
        tab["metrics"] = pd.concat([o.groupby(kk).value.agg(["mean", "count"]).reset_index().assign(level="ALL", group="ALL"), o.groupby(kk + ["group"]).value.agg(["mean", "count"]).reset_index().assign(level="group")])
    if "P" in lines:
        marks, pts, prs = read(d, "marks.csv.gz"), read(d, "points.csv.gz"), read(d, "pairs.csv.gz"); num = [c for c in marks.columns if c not in ("key", "method")]
        for name, rr in [s for s in scopes if s[0] != "R1_subset"]:
            sc = Scope(rr, seed, syn)
            for L, R in [("G", x) for x in ("N0", "Z_count", "Z_strata", "Z_all", "Z_one", "A_all", "Z240_all", "Z30_all")] + [("GL", x) for x in ("G", "Z30_same", "Z60_dense_same", "N0")] + [("Z_all", "A_all"), ("Z_all", "Z240_all"), ("Z30_all", "Z_all")] + [(x, "One_A") for x in ONE[1:]]:
                res += paired_marks(sc, L, R, marks, drops, dict(line="P", stage=stage, scope=name, direction="Bi"))
        tot = {m: {c: int(v) for c, v in r.items()} for m, r in marks.groupby("method")[num].sum().to_dict("index").items()}
        m2 = marks.assign(variant=marks.key.map(lambda k: info[k]["variant"]), group=marks.key.map(lambda k: info[k]["group"]))
        tab["marks_total"] = pd.concat([marks.groupby("method")[num].sum().reset_index().assign(level="ALL", value="ALL")] + [m2.groupby(["method", l])[num].sum().reset_index().rename(columns={l: "value"}).assign(level=l) for l in (("group", "variant") if syn else ("group",))])
        segs = Z.jsonl(root / "private/pred_p" / stage / "segments.jsonl"); st = {(r["key"], tuple(r["stratum"])): (r["stratum_n"], r["stratum_k"]) for r in segs if r["stratum"]}
        ex = {k: v for k, v in st.items() if 0 < v[1] < v[0]}; info_x = dict(strata=len(st), exchangeable_strata=len(ex), points_in_exchangeable=sum(v[1] for v in ex.values()), G_points=sum(r["G"] for r in segs), sent=sum(r["sent"] for r in segs), L_asked=sum(r["L_asked"] for r in segs), L_changed=sum(r["L_changed"] for r in segs),
                                                                         fallback_Z30=sum(r["fallback"]["Z30_same"] for r in segs), fallback_dense=sum(r["fallback"]["Z60_dense_same"] for r in segs))
        ch = pts[(pts.method == "GL") & (pts.L_changed == 1)]; before = pts[pts.method == "G"].merge(ch[["key", "alarm_id"]], on=["key", "alarm_id"]); isnew = lambda x: x.result.str.startswith("new")
        info_x.update(changed_hits_new=int(isnew(ch).sum()), same_segments_hits_new_before=int(isnew(before).sum())); vals["exchange"] = info_x; kk = [c for c in ("method", "gap") if c in prs]
        prs["both"] = (prs.hits == 2).astype(int); prs["single"] = (prs.hits == 1).astype(int); prs["pairs"] = 1
        tab["pair_total"] = prs.groupby(kk)[["pairs", "both", "single", "same_segment_both"]].sum().reset_index() if len(prs) else prs
        vals["marks"] = tot
        if syn:
            near = prs[prs.gap.isin(["1", "4", "12"])].groupby("method").same_segment_both.sum().to_dict(); t5 = m2[m2.variant == "T5"].groupby("method")[["dup_original", "dup_added"]].sum().sum(axis=1).to_dict()
            zf = d / "zgate.json"; z = json.loads(zf.read_text())["state"]; vals.update(T4_near_same_segment=near, T5_duplicates=t5, T0_wasted=m2[m2.variant == "T0"].groupby("method").wasted.sum().to_dict())
            dec["Z"] = dict(state=z, conditions=json.loads(zf.read_text())["conditions"]); dec["G"] = gate_g(tot, near, t5, z, fx, tk, info_x["exchangeable_strata"]); dec["L"] = gate_l(dec["G"], tot, near, info_x["changed_hits_new"], tk, info_x["L_asked"])
        else:
            rl = json.loads((root / "private/eval/release.json").read_text()); sub = {s: {r["key"] for r in rr} for s, rr in scopes[:2]}
            def keep(a, bs, long_):
                c = []
                for s, ks in sub.items():
                    t = marks[marks.key.isin(ks)].groupby("method")[num].sum()
                    for b in bs:
                        c += stable(res, f"{a} - {b}", "short_exact_rate", s) + [cond(f"{s} {x} exact vs {b}", int(t.loc[a, x + "_E"]), ">=", int(t.loc[b, x + "_E"])) for x in ("one", "two60") + (("long",) if long_ else ())]
                        c += [cond(f"{s} wasted vs {b}", int(t.loc[a, "wasted"]), "<=", int(t.loc[b, "wasted"])), cond(f"{s} duplicates vs {b}", int(t.loc[a, ["dup_original", "dup_added"]].sum()), "<=", int(t.loc[b, ["dup_original", "dup_added"]].sum()))]
                return c
            dec["G"] = verdict(keep("G", ("Z_count", "Z_strata"), False), "HOLD_G", tk, ("G",), info_x["exchangeable_strata"] > 0); dec["G"]["state"] = dec["G"]["state"].replace("PASS", "KEEP_G")
            dec["L"] = dict(state="NOT_RELEASED") if not rl["L"] else verdict(keep("GL", ("G",), True) + [cond("G kept", int(dec["G"]["state"] == "KEEP_G"), ">=", 1)], "HOLD_L", tk, ("L",), info_x["L_asked"] > 0)
            if rl["L"]: dec["L"]["state"] = dec["L"]["state"].replace("PASS", "KEEP_L")
    tab.update(paired=pd.DataFrame(res), drop_one=pd.DataFrame(drops), tech=pd.DataFrame(tk), fixed=pd.DataFrame(q)); names = []
    for n, x in tab.items():
        f = f"agg_{n}.csv" + (".gz" if n == "drop_one" else ""); ev.write_csv(x, d / f); names.append(f)
    C.atomic_bytes(d / "agg.json", C.dump(ev.clean(json.loads(json.dumps(dict(utc=C.utc(), stage=stage, lines=sorted(lines), decision=dec, values=vals, fixed=fx, tech=tk, files={f: C.sha_file(d / f) for f in names}, bootstrap=dict(seed=seed, draws=10000)), default=ev._jsonable)))))
    for k, v in dec.items(): print(k, v["state"], v.get("failed"))
    return dec


def release(root):
    """After the confirm decision: which lines may open U."""
    f = root / "private/eval/confirm/agg.json"; d = json.loads(f.read_text())["decision"]; st = {k: d.get(k, {}).get("state", "DEFERRED") for k in ("R2", "Z", "G", "L")}
    r = dict(utc=C.utc(), states=st, lines=[x for x, k in (("R", "R2"), ("P", "G")) if st[k] == "PASS"], L=st["L"] == "PASS", confirm_agg_sha256=C.sha_file(f), freeze_sha256=C.sha_file(root / "public/freeze.json"))
    C.atomic_bytes(root / "private/eval/release.json", C.dump(r)); print(json.dumps(r))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=("files", "aggregate", "release")); ap.add_argument("stage", choices=("dev", "confirm", "U")); ap.add_argument("--lines", default="R,P"); ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args(); L = a.lines.split(",")
    files(a.stage, C.WORK, L, a.procs) if a.step == "files" else aggregate(a.stage, C.WORK, L) if a.step == "aggregate" else release(C.WORK)

"""Turn sealed answers into sealed predictions (RUN.md section 4, PEAKS.md sections 4 and 5). CPU, no truth.

    $PY -B apply2.py {R,P} {dev,confirm,U}

R -> private/pred_r/<stage>/<key>.npz: H__<m>__<d>, thr__<m>__<d>__<q>__<alpha>, seg__<m>__<d>__<q>__<alpha>,
     peak__<m>__<d>__<q>__<rule>__<alpha>, e__<m>, down_only__<m>; q in q0,q2,qG; rule in Amax,Anchor.
P -> private/pred_p/<stage>/<key>.npz: padd__<m> (one added point or -1 per N0 Bi 0.1 segment), peaks__One_<source>.
"""
import argparse, math, os, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vp_common as C, apply as V1, propose as pr, questions as Q, zoom as Z

QS, RULES = ("q0", "q2", "qG"), ("Amax", "Anchor")
R_METHODS = ("R2", "R2_vit", "R2_perm", "R2_up", "R2_down")
P_METHODS = ("G", "GL", "Z_all", "Z_one", "Z_count", "Z_strata", "Z_same", "A_all", "Z240_all", "Z30_all", "Z30_same", "Z60_dense_same")
ONE = ("Z240", "Z60", "Z30")


def pick(a, seg, old, rule):
    """One point per segment. Anchor keeps the surviving original peak with the highest A, earliest on ties."""
    out = []
    for s, e in seg:
        keep = [p for p in old if s <= p < e] if rule == "Anchor" else []
        out.append(min(keep, key=lambda t: (-a[t], t)) if keep else int(s) + int(np.argmax(a[s:e])))
    return np.asarray(out, np.int64)


def readouts(nf, n0, e, m):
    a = n0["a"]
    down = bool((e == -1).any() and not (e == 1).any())
    out = {"e__" + m: e.astype(np.int8), "down_only__" + m: np.bool_(down)}
    for d in C.DIRECTIONS:
        H = V1.bump(n0["H__" + d], e)
        out[f"H__{m}__{d}"] = H
        al = nf.alarms_from(H, a, C.ALPHAS)
        for x in C.ALPHAS:
            s = C.ASTR[x]
            q0, q2 = float(n0[f"thr__{d}__{s}"]), float(al[x][0])
            for q, v in (("q0", q0), ("q2", q2), ("qG", max(q0, q2) if down else q2)):
                seg, top = C.runs_at(H, a, v)
                k = f"{m}__{d}__{q}__"
                out["thr__" + k + s], out["seg__" + k + s] = np.float64(v), seg
                for r in RULES:
                    out[f"peak__{k}{r}__{s}"] = pick(a, seg.tolist(), n0[f"peak__{d}__{s}"].tolist(), r)
                assert np.array_equal(out[f"peak__{k}Amax__{s}"], top)
                if not e.any():
                    assert v == q0 and np.array_equal(seg, n0[f"seg__{d}__{s}"]) and np.array_equal(out[f"peak__{k}Anchor__{s}"], n0[f"peak__{d}__{s}"])
        assert e.any() or np.array_equal(H, n0["H__" + d])
    return out


def r_file(nf, n0, qs, ans, with_r1):
    """qs: this file's R2 questions; ans[(task, question_id)] = action."""
    nt = math.ceil(len(n0["a"]) / C.TILE)
    e = {m: np.zeros(nt, int) for m in R_METHODS + (("R1",) if with_r1 else ())}
    qs = sorted(qs, key=lambda q: q["unit"])
    for q in qs:
        j = q["unit"]
        e["R2"][j] = ans["R2", q["question_id"]]
        e["R2_vit"][j] = V1.r_vit(n0["a"], dict(middle=[60 * j, 60 * j + 60], ref_tiles=q["ref_tiles"]))
        if with_r1:
            e["R1"][j] = ans["R1", q["question_id"]]
    e["R2_up"], e["R2_down"] = np.maximum(e["R2"], 0), np.minimum(e["R2"], 0)
    J = [q["unit"] for q in qs]
    if J:
        e["R2_perm"][J] = np.roll(e["R2"][J], 1)
    out = {"T": np.int64(len(n0["a"])), "sent": np.asarray(J, np.int64)}
    for m in e:
        out.update(readouts(nf, n0, e[m], m))
    return out


def stratum(r):
    w = r["seg"][1] - r["seg"][0]
    return len(r["Z60"]["top"]), 0 if w <= 60 else 1 if w <= 240 else 2


def p_file(n0, rows, g, l):
    """rows: scheduled segments; g / l: {alarm_id: action}. Returns arrays and one record per scheduled segment."""
    n, peaks = len(n0["seg__Bi__0.1"]), n0["peak__Bi__0.1"]
    add = {m: np.full(n, -1, np.int64) for m in P_METHODS}
    by = {r["alarm_id"]: r for r in rows}
    can = [i for i in sorted(by) if by[i]["Z60"]["top"]]
    first, val = {i: by[i]["Z60"]["top"][0] for i in can}, {i: by[i]["Z60"]["score"][0] for i in can}
    ok = [i for i in can if g.get(i) == 1]
    order = lambda I: sorted(I, key=lambda i: (-val[i], i))
    fall = {}
    for i in ok:
        add["G"][i] = add["Z_same"][i] = first[i]
        t = l.get(i)
        assert t is None or t in by[i]["Z60"]["top"]
        add["GL"][i] = first[i] if t is None else t
        for m, s in (("Z30_same", "Z30"), ("Z60_dense_same", "Z60")):
            fall[m, i] = "best_far" not in by[i][s]
            add[m][i] = first[i] if fall[m, i] else by[i][s]["best_far"]
    for i in can:
        add["Z_all"][i] = first[i]
    for i in order(can)[:1]:
        add["Z_one"][i] = first[i]
    for i in order(can)[:len(ok)]:
        add["Z_count"][i] = first[i]
    st = {}
    for i in can:
        st.setdefault(stratum(by[i]), []).append(i)
    for I in st.values():
        for i in order(I)[:sum(i in ok for i in I)]:
            add["Z_strata"][i] = first[i]
    for m, s in (("A_all", "A"), ("Z240_all", "Z240"), ("Z30_all", "Z30")):
        for i, r in by.items():
            if r[s]["top"]:
                add[m][i] = r[s]["top"][0]
    out = {"T": n0["T"]}
    for m, v in add.items():
        i = np.flatnonzero(v >= 0)
        assert (np.abs(v[i] - peaks[i]) >= 2).all() and all(n0["seg__Bi__0.1"][k][0] <= v[k] < n0["seg__Bi__0.1"][k][1] for k in i)
        out["padd__" + m] = v
    k = [int((add[m] >= 0).sum()) for m in ("G", "GL", "Z_count", "Z_strata", "Z_same", "Z30_same", "Z60_dense_same")]
    assert len(set(k)) == 1 and np.array_equal(add["G"], add["Z_same"]) and np.array_equal(add["G"] >= 0, add["GL"] >= 0)
    for s in ONE:
        p = peaks.copy()
        for i, r in by.items():
            if "best_any" in r[s]:
                p[i] = r[s]["best_any"]
        out["peaks__One_" + s] = p
    rec = []
    for i, r in sorted(by.items()):
        I = st.get(stratum(r), []) if i in can else []
        kk = sum(x in ok for x in I)
        rec.append(dict(alarm_id=i, how=r["how"], in_v1_budget=r["in_v1_budget"], seg_len=r["seg"][1] - r["seg"][0], n={s: len(r[s]["top"]) for s in Z.SOURCES}, sent=int(i in can),
                        G=int(i in ok), L_asked=int(i in l), L_changed=int(i in ok and add["GL"][i] != add["G"][i]), stratum=list(stratum(r)) if i in can else None,
                        stratum_n=len(I), stratum_k=kk, exchangeable=int(0 < kk < len(I)), add={m: int(add[m][i]) for m in P_METHODS},
                        fallback={m: int(fall.get((m, i), False)) for m in ("Z30_same", "Z60_dense_same")}))
    return out, rec


def main(line, stage, root):
    nd = root / "private/n0" / stage
    ns = C.check_seal(nd / "SEAL.json", root / "private")
    keys = pr.keys_for(stage)
    d = Z.fresh(root / f"private/pred_{line.lower()}" / stage)
    ad, files, table = root / "private/answers" / stage, [], []
    src = dict(n0_seal=C.sha_file(nd / "SEAL.json"))
    if line == "R":
        nf, ix, by = C.load_nf(), Q.index_of(root, stage, "R"), {k: [] for k in keys}
        src["R_answers"] = C.sha_file(ad / "R.SEAL.json")
        ans = {(r["task"], r["question_id"]): r["action"] for r in ix if r["task"] in ("R1", "R2")}
        for r in ix:
            if r["task"] == "R2":
                by[r["key"]].append(r)
        r1 = set((root / "inputs/synth" / stage / "keys_R1.txt").read_text().split()) if stage != "U" else set()
        for k in keys:
            o = r_file(nf, C.load_npz(nd / f"{k}.npz"), by[k], ans, k in r1)
            C.atomic_npz(d / f"{k}.npz", o); files.append(f"{k}.npz")
        methods = list(R_METHODS) + (["R1"] if r1 else [])
    else:
        cd = root / "private/cands" / stage
        C.check_seal(cd / "SEAL.json", cd); src["cands_seal"] = C.sha_file(cd / "SEAL.json")
        by, g, l = {k: [] for k in keys}, {k: {} for k in keys}, {k: {} for k in keys}
        for r in Z.jsonl(cd / "cands.jsonl"):
            by[r["key"]].append(r)
        for b, t, x in (("P", "G", g), ("L", "L", l)):
            src[t + "_answers"] = C.sha_file(ad / f"{b}.SEAL.json")
            for r in Q.index_of(root, stage, b):
                if r["task"] == t:
                    x[r["key"]][r["unit"]] = r["action"]
        for k in keys:
            assert set(g[k]) == {r["alarm_id"] for r in by[k] if r["Z60"]["top"]} and set(l[k]) == {i for i, v in g[k].items() if v == 1 and len(next(r for r in by[k] if r["alarm_id"] == i)["Z60"]["top"]) > 1}
            o, rec = p_file(C.load_npz(nd / f"{k}.npz"), by[k], g[k], l[k])
            C.atomic_npz(d / f"{k}.npz", o); files.append(f"{k}.npz"); table += [dict(r, key=k) for r in rec]
        Z.write_jsonl(d / "segments.jsonl", table); files.append("segments.jsonl")
        methods = list(P_METHODS) + ["One_" + s for s in ONE]
    Z.seal(d, files, stage=stage, line=line, methods=methods, **src)
    print("SEALED", line, stage, len(keys), C.sha_file(d / "SEAL.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("line", choices=("R", "P")); ap.add_argument("stage", choices=("dev", "confirm", "U"))
    a = ap.parse_args(); main(a.line, a.stage, C.WORK)

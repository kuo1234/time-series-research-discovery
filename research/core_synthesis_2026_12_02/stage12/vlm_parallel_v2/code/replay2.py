"""Recompute the synthetic decisions from the public tables. Standard library only; shares no code with eval2.py.

    python3 replay2.py PACKAGE_ROOT
"""
import csv, gzip, json, sys
from collections import defaultdict
from pathlib import Path

R = Path(sys.argv[1]); D = json.loads((R / "decision.json").read_text())


def rows(n):
    p = R / n
    if not p.exists(): return []
    with (gzip.open(p, "rt", newline="") if n.endswith(".gz") else open(p, newline="")) as f: return list(csv.DictReader(f))


man = {(r["stage"], r["key"]): r for r in rows("synth/manifest.csv")}
risk, series, matched, marks, pairs, fixed, tech, ceil, funnel, points, segs = (rows(n) for n in ("risk_files.csv.gz", "series.csv.gz", "r/matched_files.csv.gz", "p/marks_files.csv.gz", "p/pairs.csv.gz", "synth/fixed.csv", "tech.csv", "p/ceiling.csv", "p/funnel.csv", "p/marks.csv.gz", "p/windows.csv.gz"))
I = lambda x: int(float(x))
for s in [k for k in ("dev", "confirm") if k in D]:
    dec, V, out = D[s]["decision"], D[s]["values"], {}
    ok_tech = {r["task"]: I(r["technical_failure"]) <= .02 * I(r["sent"]) for r in tech if r["stage"] == s}
    fx = {(r["task"], r["family"], r["base"], r.get("has_peak", ""), r["background"] or r["kind"], r["gap"]): r for r in fixed if r["stage"] == s}
    def state(conds, stop, need, enough=True): return "INCOMPLETE" if not all(ok_tech.get(t) for t in need) else "INSUFFICIENT" if not enough else "PASS" if all(conds) else stop
    if "R2" in dec:
        C = defaultdict(lambda: defaultdict(int)); F = defaultdict(lambda: [0, 0, 0]); T0 = defaultdict(lambda: defaultdict(int)); cols = ["FP", "outside", "FN", "missed_all"] + [f"{b}_{x}" for b in ("one", "two60", "long") for x in "CE"]
        want = {("N0", "q0", "Amax"): "n0", ("R2", "q2", "Amax"): "std", ("R2", "qG", "Anchor"): "op"}
        for r in risk:
            m = want.get((r["method"], r["threshold"], r["peaks"]))
            if r["stage"] != s or r["direction"] != "Bi" or m is None: continue
            f = man[s, r["key"]]; x = F[m, f["family"], r["alpha"]]
            for i, c in enumerate(("TP", "FP", "FN")): x[i] += I(r[c])
            if r["alpha"] == "0.1":
                for c in cols:
                    C[m][c] += I(r[c])
                    if f["variant"] == "T0": T0[m][c] += I(r[c])
        f1 = lambda x: 2 * x[0] / (2 * x[0] + x[1] + x[2]) if sum(x) else 0; fam = sorted({k[1] for k in F})
        for m in C: C[m]["max"] = sum(max(f1(F[m, g, a]) for a in ("0.1", "0.01", "0.001")) for g in fam) / len(fam); C[m]["fix"] = sum(f1(F[m, g, "0.1"]) for g in fam) / len(fam)
        vus = defaultdict(list)
        for r in series:
            if r["stage"] == s and r["direction"] == "Bi" and r["metric"] == "VUS-PR" and r["value"] != "": vus[r["method"]].append(float(r["value"]))
        vus = {k: sum(v) / len(v) for k, v in vus.items()}; K = defaultdict(lambda: defaultdict(int))
        for r in matched:
            if (r["stage"], r["kind"], r["method"], r["threshold"], r["peaks"], r["direction"], r["alpha"]) == (s, "K", "R2", "qG", "Anchor", "Bi", "0.1"):
                for c in ("FP", "outside", "FN"): K[r["side"]][c] += I(r[c])
        def both(t, h):
            g = {(k[1], k[2]) for k in fx if k[0] == t}; e = lambda f, b, k: I(fx[t, f, b, h, k, ""]["action"]); w = (-1, 1) if h == "1" else (1, -1)
            return sum((e(f, b, "both"), e(f, b, "none")) == w for f, b in g), len(g)
        fx = {(k[0], k[1], k[2], k[3], k[4], k[5]): v for k, v in fx.items()}; ex, mi, m1 = both("FR2", "1"), both("FR2", "0"), both("FR1", "0"); a, b, n = C["op"], C["std"], C["n0"]
        c = [ex[0] / ex[1] > .5, mi[0] / mi[1] > .5, mi[0] > m1[0], vus["R2"] > vus["N0"], b["max"] > n["max"], vus["R2"] > vus["R2_vit"], vus["R2"] > vus["R2_perm"], a["FP"] < n["FP"]] + [a[k] <= n[k] for k in ("outside", "FN", "missed_all")] + [a[k] >= n[k] for k in cols[4:]]
        c += [K["method"][k] <= K["N0"][k] for k in ("FP", "outside", "FN")] + [T0["op"][k] <= T0["n0"][k] for k in ("FP", "outside")] + [a["max"] >= n["max"], a["fix"] >= n["fix"]]
        out["R2"] = state(c, "STOP_R2", ("R2", "FR2", "FR1")); v = V["ALL"]
        assert abs(100 * vus["R2"] - v["std"]["VUS-PR"]) < 1e-9 and abs(100 * a["max"] - v["op"]["author_F1_max"]) < 1e-9 and all(a[k] == v["op"][k] and n[k] == v["n0"][k] for k in cols) and len(c) == len(dec["R2"]["conditions"]) and c.count(False) == len(dec["R2"]["failed"])
    if "Z" in dec:
        near = [r for r in funnel if r["stage"] == s and r["gap"] in ("1", "4", "12")]; b = {x: sum(I(r[x + "_top"]) for r in near) for x in ("A", "Z240", "Z60")}; h = {r["source"]: I(r["hits"]) for r in ceil if (r["stage"], r["variant"], r["step"], r["bin"]) == (s, "ALL", "top", "short")}
        z = b["Z60"] > b["A"] and b["Z60"] > b["Z240"] and sum(I(r["Z60_top"]) for r in near if r["gap"] in ("1", "4")) >= 1 and h["Z60"] > h["A"]; out["Z"] = "PASS" if z else "STOP_Z_DEV" if s == "dev" else "STOP_Z"
    if "G" in dec:
        M = defaultdict(lambda: defaultdict(int)); t5 = defaultdict(int)
        for r in marks:
            if r["stage"] == s:
                for c in r:
                    if c not in ("key", "method", "stage"): M[r["method"]][c] += I(r[c])
        E = defaultdict(set); W = defaultdict(int)
        for r in points:
            if r["stage"] == s:
                if r["result"] in ("new_one", "new_two60"): E[r["method"]].add((r["key"], r["event_id"]))
                W[r["method"]] += r["result"] == "wasted"; t5[r["method"]] += r["result"].startswith("dup") and man[s, r["key"]]["variant"] == "T5"
        assert all(len(E[m]) == M[m]["new_one"] + M[m]["new_two60"] and W[m] == M[m]["wasted"] for m in ("G", "GL", "Z_count", "Z_strata"))
        P = defaultdict(int)
        for r in pairs:
            if r["stage"] == s and r["gap"] in ("1", "4", "12"): P[r["method"]] += I(r["same_segment_both"])
        g = lambda f, b, k, x: fx["FG", f, b, "", k, x]; U = sorted({(k[1], k[2], k[5]) for k in fx if k[0] == "FG" and k[4] == "returned"}); ref = lambda r: r["answer_gap"] == "sustained" and r["answer_candidate"] == "unsupported" and r["answer_anchor"] in ("credible", "ordinary")
        suc = [u for u in U if I(g(u[0], u[1], "returned", u[2])["action"]) == 1 and ref(g(u[0], u[1], "sustained", u[2]))]; wrong = sum(I(g(u[0], u[1], "all_wrong", u[2])["action"]) for u in U); new = lambda m: len(E[m])
        c = [len(suc) / len(U) > .5, sum(u[2] in ("1", "4") for u in suc) >= 1, wrong / len(U) <= .1]
        for q in ("Z_count", "Z_strata"): c += [new("G") > new(q), W["G"] <= W[q], M["G"]["one_E"] >= M[q]["one_E"], M["G"]["two60_E"] >= M[q]["two60_E"]]
        c += [P["G"] >= 1, P["G"] > P["A_all"], t5["G"] <= t5["Z_count"], M["G"]["lost"] == 0]; out["G"] = "STOP_Z" if out["Z"] != "PASS" else state(c, "STOP_G", ("G", "FG"), V["exchange"]["exchangeable_strata"] > 0)
        assert c.count(False) == len(dec["G"]["failed"]) and len(c) == len(dec["G"]["conditions"])
        if out["G"] == "PASS":
            a, b = M["GL"], M["G"]; hit = sum(r["stage"] == s and r["method"] == "GL" and r["L_changed"] == "1" and r["result"].startswith("new") for r in points)
            c = [a["short_E"] > b["short_E"]] + [a[k] >= b[k] for k in ("one_E", "two60_E", "long_E")] + [a["wasted"] <= b["wasted"], a["dup_original"] + a["dup_added"] <= b["dup_original"] + b["dup_added"], P["GL"] >= P["G"], hit >= 1]; out["L"] = state(c, "STOP_L", ("L", "FL")) if V["exchange"]["L_asked"] else "INSUFFICIENT"
        else: out["L"] = "NOT_ELIGIBLE"
    for k, v in out.items(): assert dec[k]["state"] == v, (s, k, v, dec[k]["state"])
    print("REPLAY_OK", s, out)

"""Scoring tests: hand cases, gates failing on exactly one condition, brute-force cross-checks, and a complete fake split."""
import copy, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
import eval2 as E, veval as ev, vaggregate as ag, vp_common as C, zgate, zoom as Z

# points: hand case from RUN.md section 5 and duplicates
T = [(10, 15), (20, 21), (100, 200)]
assert [c for _, c in E.classify(T, [12], [14, 20, 20, 150, 151, 50])] == ["dup_original", "new_one", "dup_added", "new_long", "dup_added", "wasted"]
z = {"padd__" + m: np.array([-1, -1]) for m in E.MARKS} | {"peaks__" + m: np.array([5, 40]) for m in E.ONE[1:]}
z["padd__G"] = np.array([22, -1]); z["padd__Z_all"] = np.array([11, 22]); r = {x["method"]: x for x in E.pair_rows((10, 15), (20, 25), [(0, 30), (31, 60)], [12, 40], z, {})}
assert (r["G"]["hits"], r["G"]["same_segment_both"]) == (2, 1) and (r["Z_all"]["hits"], r["Z_all"]["same_segment_both"]) == (2, 0) and r["N0"]["hits"] == 1 and r["One_Z60"]["hits"] == 0
r = {x["method"]: x for x in E.pair_rows((10, 15), (20, 25), [(0, 30), (31, 60)], [5, 40], z, {})}; assert r["G"]["hits"] == 1 and not r["G"]["same_segment_both"]
assert E.lineage([(0, 5), (8, 12), (20, 30)], [(0, 12), (21, 23), (25, 40), (50, 51)]) == dict(new_born=1, merged=1, split=1, vanished=0, extended=1, shortened=2, same=0)
H = np.array([1., 5, 5, 2, 9]); assert np.flatnonzero(E.top_points(H, 2)).tolist() == [1, 4] and E.top_points(H, 0).sum() == 0
assert E.refuse(dict(anchor="credible", gap="sustained", candidate="unsupported")) and not E.refuse(dict(anchor="unsure", gap="sustained", candidate="unsupported")) and not E.refuse(None)
# gates: all conditions hold, then each fails alone
tk = [dict(task=t, within_limit=1) for t in ("R2", "FR2", "FR1", "G", "FG", "L", "FL")]
fx = dict(FR2_extra=dict(pairs=10, both_correct=6), FR2_missing=dict(pairs=10, both_correct=6), FR1_missing=dict(both_correct=5))
n0 = {**{k: 10 for k in E.COUNTS}, "VUS-PR": 50., "author_F1_max": 40., "author_F1_0.1": 30.}; v = dict(n0=n0, std=dict(n0, **{"VUS-PR": 51., "author_F1_max": 41.}), op=dict(n0, FP=9), vit=dict(n0), perm=dict(n0), opK=dict(n0), n0K=dict(n0), opT0=dict(n0), n0T0=dict(n0))
assert E.gate_r(v, fx, tk)["state"] == "PASS"; seen = set()
for a, k, x in [("std", "VUS-PR", 50.5), ("std", "author_F1_max", 40.), ("op", "FP", 10), ("op", "outside", 11), ("op", "FN", 11), ("op", "missed_all", 11), ("op", "author_F1_max", 39.), ("op", "author_F1_0.1", 29.)] + [("op", f"{b}_{s}", 9) for b in ("one", "two60", "long") for s in "CE"] + [(a, k, 11) for a in ("opK", "opT0") for k in ("FP", "outside")] + [("opK", "FN", 11)]:
    w = copy.deepcopy(v); w[a][k] = x
    if (a, k) == ("std", "VUS-PR"): w["vit"]["VUS-PR"] = 50.6
    g = E.gate_r(w, fx, tk); assert g["state"] == "STOP_R2" and len(g["failed"]) == 1, (a, k, g["failed"]); seen |= set(g["failed"])
for k, x in (("FR2_extra", 5), ("FR2_missing", 5)):
    f = copy.deepcopy(fx); f[k]["both_correct"] = x; f["FR1_missing"]["both_correct"] = 4; g = E.gate_r(v, f, tk); assert len(g["failed"]) == 1; seen |= set(g["failed"])
f = copy.deepcopy(fx); f["FR1_missing"]["both_correct"] = 6; g = E.gate_r(v, f, tk); assert g["failed"] == ["fixed missing: both ends correct vs R1"]
assert E.gate_r(v, fx, [dict(t, within_limit=int(t["task"] != "FR1")) for t in tk])["state"] == "INCOMPLETE"
row = lambda **k: dict(dict(new_one=1, new_two60=5, wasted=3, one_E=4, two60_E=9, long_E=2, short_E=13, lost=0, dup_original=1, dup_added=0), **k)
m = dict(G=row(new_two60=6, wasted=3), Z_count=row(), Z_strata=row(), GL=row(short_E=14, two60_E=10)); pr = dict(G=2, GL=2, A_all=0); t5 = dict(G=1, Z_count=1); ff = {f"FG_{g}": dict(pairs=4, both_correct=3, all_wrong=4, all_wrong_added=0) for g in ("1", "4", "12", "32")}
G = lambda m=m, pr=pr, t5=t5, z="PASS", f=ff, t=tk, x=3: E.gate_g(m, pr, t5, z, f, t, x)
assert G()["state"] == "PASS" and G(z="STOP_Z")["state"] == "STOP_Z" and G(x=0)["state"] == "INSUFFICIENT" and G(t=[])["state"] == "INCOMPLETE"
for s in ("Z_count", "Z_strata"):
    for k, x in (("new_two60", 6), ("wasted", 2), ("one_E", 5), ("two60_E", 10)): assert len(G(m={**m, s: row(**{k: x})})["failed"]) == 1
assert G(m={**m, "G": row(new_two60=6, lost=1)})["failed"] == ["original hits lost"] and G(pr=dict(G=2, A_all=2))["failed"] == ["T4 near both vs A_all"] and G(t5=dict(G=2, Z_count=1))["failed"] == ["T5 duplicates vs Z_count"]
assert G(f={**ff, "FG_12": dict(ff["FG_12"], all_wrong_added=2)})["failed"] == ["fixed all-wrong approval share"] and len(G(f={k: dict(x, both_correct=2) for k, x in ff.items()})["failed"]) == 1
L = lambda m=m, pr=pr, h=1, g=None, a=5: E.gate_l(g or dict(state="PASS"), m, pr, h, tk, a)
assert L()["state"] == "PASS" and L(g=dict(state="STOP_G"))["state"] == "NOT_ELIGIBLE" and L(a=0)["state"] == "INSUFFICIENT" and L(h=0)["failed"] == ["changed picks hitting a new event"]
for k, x in (("short_E", 13), ("one_E", 3), ("two60_E", 8), ("long_E", 1), ("wasted", 4), ("dup_added", 1)): assert len(L(m={**m, "GL": row(**{**dict(short_E=14, two60_E=10), k: x})})["failed"]) == 1, k
# pooled author F1 with resampling against a slow loop
ros = [dict(key=f"{f}{b}{c}", group=f, unit=f"{f}{b}") for f in "ab" for b in range(3) for c in range(2)]; r = np.random.default_rng(5)
df = pd.DataFrame([dict(key=x["key"], method=me, direction="Bi", alpha=a, threshold=t, peaks=p, **{k: int(r.integers(0, 9)) for k in ["TP", "FP", "FN", "tp11", "fp11", "fn11"] + [c for c in E.COUNTS if c not in ("FP", "FN")]}, **{b + "_N": 9 for b in E.BINS}) for x in ros for me, t, p in (E.N0, E.STD) for a in E.AL])
cells = {k: x for k, x in df.groupby(["method", "threshold", "peaks", "direction", "alpha"])}; sc = E.Scope(ros, 1, True); val = pd.Series(r.random(len(ros)), [x["key"] for x in ros]); wide = {("N0", "Bi", "VUS-PR"): val, ("R2", "Bi", "VUS-PR"): val + .1}
out = {x["metric"]: x for x in E.paired(sc, "t", (E.STD, "Bi"), (E.N0, "Bi"), cells, wide, [], {})}; assert abs(out["VUS-PR"]["delta"] - 10) < 1e-9 and abs(out["VUS-PR"]["lo"] - 10) < 1e-9
def slow(cell, w):
    v = []
    for g in "ab":
        b = []
        for a in E.AL:
            c = np.zeros(3)
            for u, k in w.items():
                if u[0] == g: x = cells[cell + ("Bi", a)]; c += k * x[x.key.str.startswith(u)][["TP", "FP", "FN"]].sum().values
            b.append(2 * c[0] / (2 * c[0] + c[1] + c[2]))
        v.append(max(b))
    return 100 * np.mean(v)
one = {u: 1 for u in sc.units}; assert abs(out["author_F1_max"]["left"] - slow(E.STD, one)) < 1e-9
bs = [slow(E.STD, dict(zip(sc.units, w))) - slow(E.N0, dict(zip(sc.units, w))) for w in sc.D.W[:300]]; got = ag.author_stat(*[np.stack([sc.add(cells[c + ("Bi", a)], ["TP", "FP", "FN"]).values for a in E.AL], 1).astype(float) for c in (E.STD, E.N0)], sc.D, "max")(sc.D.W[:300]); assert np.allclose(bs, got)
assert out["FP"]["delta"] == cells[E.STD + ("Bi", "0.1")].FP.sum() - cells[E.N0 + ("Bi", "0.1")].FP.sum()
print("scoring unit tests PASS")
# complete fake split
if len(sys.argv) > 1:
    t = Path(sys.argv[1]); C.WORK = t; import propose; propose.WORK = t; os.environ["VWORK"] = str(t)
    zgate.main("dev"); E.files("dev", t, ["R", "P"], 4); d = E.aggregate("dev", t, ["R", "P"]); assert set(d) == {"R2", "Z", "G", "L"}
    p = pd.read_csv(t / "private/eval/dev/agg_paired.csv", keep_default_na=False); assert not p.duplicated(["line", "scope", "direction", "contrast", "metric"]).any() and len(p) > 1000
    g = json.loads((t / "private/eval/dev/agg.json").read_text())["values"]["marks"]; assert g["G"]["added"] == g["Z_count"]["added"] == g["Z_strata"]["added"] == g["GL"]["added"]
    print("fake split PASS")

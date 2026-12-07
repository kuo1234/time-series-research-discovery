"""E21-A1 evaluation (rule: MAIN_LOG "E21-A1 修正案"; supersedes e21_analyze.py, which never produced a number).
Fail-closed: no tau is chosen and no DEV-B number is printed unless every list entry has exactly one valid row.
Writes e21a_decision.json (primary decision computed here), e21a_results.csv, e21a_rows.csv."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "e21a_out"
PROTO_DEVB = {"G6d6389bc3b33", "G79bab158ebeb", "G7f61bb3c10e6", "Gc47be4b1840e"}
ARMS = [f"{sp}_{k}|{m}" for sp in ("RAW", "PCW") for k in ("k3", "x30") for m in ("VUS_PR", "AUC_PR")]
DELTA_MIN = 0.015          # minimum meaningful VUS-PR increment (fixed before any E21 number)
HARM = -0.010              # allowed point-estimate loss vs strong fixed controls
SEED = 202712070211
QS = list(range(5, 100, 5))


def fail(problems):
    (HERE / "e21a_decision.json").write_text(json.dumps({"status": "INVALID_INCOMPLETE", "problems": problems[:50],
                                                         "n_problems": len(problems)}, indent=1))
    print("FAIL-CLOSED:", len(problems), "problems; first:", problems[:5])
    sys.exit(2)


# ------------------------------------------------------------------ integrity (fail-closed)
lst = pd.read_csv(HERE / "e21_list.csv")
man = pd.read_csv(HERE.parent / "S4_DATA/dev_split_v1.csv")
man["name"] = man.series_id.str.replace(".csv", "", regex=False)
man = man.set_index("name")
rows, problems = [], []
for _, r in lst.iterrows():
    f = OUT / "rows" / f"{r['name']}.json"
    if not f.exists():
        problems.append(f"missing:{r['name']}")
        continue
    d = json.loads(f.read_text())
    for k in ("group", "stratum", "split"):
        if d.get(k) != r[k]:
            problems.append(f"mismatch_{k}:{r['name']}")
    if bool(d.get("crop")) != bool(r["crop"]):
        problems.append(f"mismatch_crop:{r['name']}")
    if man.loc[r["name"], "group_id"] != r["group"] or man.loc[r["name"], "split"] != r["split"]:
        problems.append(f"manifest:{r['name']}")
    if d.get("status") not in ("ok", "no_positive"):
        problems.append(f"status:{r['name']}")
    if d.get("status") == "ok":
        for a in ARMS:
            v = d.get(a)
            if v is None or not math.isfinite(v):
                problems.append(f"arm:{a}:{r['name']}")
        st = list(range(0, max(d["T"] - 240, 0) + 1, 60))
        if st[-1] + 240 < d["T"]:
            st.append(d["T"] - 240)
        if len(st) != d["n"]:
            problems.append(f"n_windows:{r['name']}")
    rows.append(d)
extra = {p.stem for p in (OUT / "rows").glob("*.json")} - set(lst.name)
problems += [f"unexpected:{e}" for e in sorted(extra)]
if len({d["series"] for d in rows}) != len(rows):
    problems.append("duplicate_rows")
if problems:
    fail(problems)
df = pd.DataFrame(rows)
df.to_csv(HERE / "e21a_rows.csv", index=False)
cov = df.groupby(["split", "status"]).size().to_dict()
df = df[df.status == "ok"].copy()
for sp in ("RAW", "PCW"):
    if f"{sp}_structural" not in df:
        df[f"{sp}_structural"] = False
    df[f"{sp}_valid"] = df[f"{sp}_RR"].notna() & ~df[f"{sp}_structural"].fillna(False).astype(bool)
A, B = df[df.split == "DEV-A"].copy(), df[df.split == "DEV-B"].copy()
print("coverage", cov, "| DEV-A", len(A), A.group.nunique(), "| DEV-B", len(B), B.group.nunique())


# ------------------------------------------------------------------ helpers
def gmean(d, col):
    return d.groupby("group")[col].mean().mean()


def gboot(d, a, b, n=10000, seed=SEED):
    g = d.groupby("group")[[a, b]].mean()
    diff = (g[a] - g[b]).values
    bs = np.random.default_rng(seed).choice(diff, (n, len(diff))).mean(1)
    return dict(groups=len(diff), A=g[a].mean(), B=g[b].mean(), diff=diff.mean(), lo=np.percentile(bs, 2.5),
                hi=np.percentile(bs, 97.5), n_pos=int((diff > 0).sum()), n_neg=int((diff < 0).sum()))


def wquantiles(d, sp):
    v = d[d[f"{sp}_valid"]]
    w = 1.0 / v.groupby("group")["series"].transform("count")
    o = np.argsort(v[f"{sp}_RR"].values, kind="stable")
    rr, cw = v[f"{sp}_RR"].values[o], np.cumsum(w.values[o]) / w.sum()
    return [float(rr[np.searchsorted(cw, q / 100 - 1e-12)]) for q in QS]


def routed(d, sp, policy, met):
    if policy == "ALWAYS_K3":
        return d[f"{sp}_k3|{met}"].values, np.ones(len(d), bool)
    if policy == "ALWAYS_X30":
        return d[f"{sp}_x30|{met}"].values, np.zeros(len(d), bool)
    use_k3 = (d[f"{sp}_valid"] & (d[f"{sp}_RR"] < policy)).values
    return np.where(use_k3, d[f"{sp}_k3|{met}"], d[f"{sp}_x30|{met}"]), use_k3


def choose(d, sp):
    cands = [("ALWAYS_X30", "ALWAYS_X30"), ("ALWAYS_K3", "ALWAYS_K3")]
    seen = set()
    for q, t in zip(QS, wquantiles(d, sp)):
        key = routed(d, sp, t, "VUS_PR")[1].tobytes()
        if key in seen:
            continue
        seen.add(key)
        cands.append((f"q{q}", t))
    vals = []
    for lab_, pol in cands:
        tmp = d[["group"]].copy()
        tmp["r"] = routed(d, sp, pol, "VUS_PR")[0]
        vals.append(gmean(tmp, "r"))
    vals = np.array(vals)
    best = [i for i in range(len(vals)) if vals[i] >= vals.max() - 1e-9]
    curve = {lab_: float(v) for (lab_, _), v in zip(cands, vals)}
    fixed = [i for i in best if i < 2]
    if fixed:
        return cands[fixed[0]], curve, True
    runs, cur = [], [best[0]]
    for i in best[1:]:
        if i == cur[-1] + 1:
            cur.append(i)
        else:
            runs.append(cur)
            cur = [i]
    runs.append(cur)
    L = max(len(r) for r in runs)
    runs = [r for r in runs if len(r) == L]
    mid = lambda r: r[(len(r) - 1) // 2]
    qnum = lambda i: int(cands[i][0][1:])
    run = min(runs, key=lambda r: abs(qnum(mid(r)) - 50))
    return cands[mid(run)], curve, False


def auroc(score, target):
    s, t = np.asarray(score, float), np.asarray(target, bool)
    m = np.isfinite(s)
    s, t = s[m], t[m]
    if t.all() or (~t).all():
        return np.nan
    r = pd.Series(s).rank().values
    return float((r[t].sum() - t.sum() * (t.sum() + 1) / 2) / (t.sum() * (~t).sum()))


# ------------------------------------------------------------------ routers
res, summary = [], {}
for sp, role in (("PCW", "primary"), ("RAW", "secondary")):
    (lab_, pol), curve, degenerate = choose(A, sp)
    summary[sp] = {"tau_label": lab_, "tau": pol if isinstance(pol, float) else None, "degenerate_fixed": degenerate,
                   "devA_curve": curve}
    print(f"\n=== {sp} router ({role}): chosen {lab_} tau={pol} degenerate={degenerate}")
    print("   DEV-A curve:", " ".join(f"{k}:{v:.4f}" for k, v in curve.items()))
    for nm, d in (("DEV-A", A), ("DEV-B", B)):
        d = d.copy()
        for met in ("VUS_PR", "AUC_PR"):
            d[f"ROUTE|{met}"], k3mask = routed(d, sp, pol, met)
            d[f"ORACLE|{met}"] = d[[f"{sp}_k3|{met}", f"{sp}_x30|{met}"]].max(axis=1)
            strata = [("ALL", d)] + list(d.groupby("stratum"))
            if nm == "DEV-B":
                strata.append(("ALL-noPROTO", d[~d.group.isin(PROTO_DEVB)]))
            for strat, sub in strata:
                for b in ("PCW_x30", "PCW_k3", "RAW_k3", "RAW_x30"):
                    r = gboot(sub, f"ROUTE|{met}", f"{b}|{met}")
                    res.append(dict(router=sp, role=role, split=nm, metric=met, stratum=strat, vs=b, **r))
                ref = f"{sp}_x30|{met}"
                rt, orc, fx = gmean(sub, f"ROUTE|{met}"), gmean(sub, f"ORACLE|{met}"), gmean(sub, ref)
                gap = orc - fx
                res.append(dict(router=sp, role=role, split=nm, metric=met, stratum=strat, vs="ORACLE_GAP",
                                groups=sub.group.nunique(), A=rt, B=orc, diff=rt - fx, oracle_gap_abs=gap,
                                gap_closed=(rt - fx) / gap if gap >= 0.01 else np.nan,
                                frac_k3=float(k3mask[sub.index.map(lambda i: d.index.get_loc(i))].mean())))
res = pd.DataFrame(res)
res.to_csv(HERE / "e21a_results.csv", index=False)


def pick(router, split, stratum, vs, met="VUS_PR"):
    q = res[(res.router == router) & (res.split == split) & (res.stratum == stratum) & (res.vs == vs) & (res.metric == met)]
    return q.iloc[0].to_dict()


# ------------------------------------------------------------------ primary decision (frozen logic)
p = pick("PCW", "DEV-B", "ALL", "PCW_x30")
og = pick("PCW", "DEV-B", "ALL", "ORACLE_GAP")
npr = pick("PCW", "DEV-B", "ALL-noPROTO", "PCW_x30")
if summary["PCW"]["degenerate_fixed"]:
    level_a = "NEGATIVE_DEGENERATE_TAU"
elif p["lo"] > 0:
    level_a = "SUPPORTED"
elif p["diff"] > 0 and og["oracle_gap_abs"] >= 0.01 and og["gap_closed"] >= 0.30:
    level_a = "WEAK_SUPPORT"
else:
    level_a = "NEGATIVE"
checks = {
    "A_supported": level_a == "SUPPORTED",
    "point_ge_delta_min": p["diff"] >= DELTA_MIN,
    "noPROTO_ci_lower_gt_0": npr["lo"] > 0,
    "no_harm_vs_PCW_k3": pick("PCW", "DEV-B", "ALL", "PCW_k3")["diff"] >= HARM,
    "no_harm_vs_RAW_k3": pick("PCW", "DEV-B", "ALL", "RAW_k3")["diff"] >= HARM,
    "no_harm_vs_RAW_x30": pick("PCW", "DEV-B", "ALL", "RAW_x30")["diff"] >= HARM,
    "no_stratum_sig_harm_vs_PCW_x30": all(pick("PCW", "DEV-B", s, "PCW_x30")["hi"] >= 0
                                          for s in sorted(B.stratum.unique())),
}
level_b = "ELIGIBLE_FOR_EXTERNAL_CONFIRMATION" if all(checks.values()) else "NOT_ELIGIBLE"

# ------------------------------------------------------------------ diagnostics (never decisive)
diag = {}
for nm, d in (("DEV-A", A), ("DEV-B", B)):
    tgt = d["PCW_x30|VUS_PR"] > d["PCW_k3|VUS_PR"]
    diag[nm] = {f"AUROC_{s}_predicts_x30_better": auroc(d[f"PCW_{s}"], tgt) for s in ("RR", "RRk", "RRsym", "RR_pct")}
    g = d.groupby("group").agg(RR=("PCW_RR", "mean"), dx=("PCW_x30|VUS_PR", "mean"), dk=("PCW_k3|VUS_PR", "mean"))
    diag[nm]["group_spearman_RR_vs_x30_minus_k3"] = float(g.RR.corr(g.dx - g.dk, method="spearman"))
    diag[nm]["n_invalid_or_structural_PCW"] = int((~d["PCW_valid"]).sum())
e20 = HERE / "e20_all.csv"
if e20.exists():
    e = pd.read_csv(e20).set_index("series")
    j = A.set_index("series").join(e[[c for c in ARMS if c in e.columns]], rsuffix="_e20", how="inner")
    diag["E20_parity_devA"] = {a: float((j[a] - j[a + "_e20"]).abs().max()) for a in ARMS if a + "_e20" in j}
    diag["E20_parity_devA"]["n_joined"] = int(len(j))
toy = HERE / "e21a_toy.csv"
if toy.exists():
    diag["toy"] = pd.read_csv(toy)[["source", "variant", "PCW_RR", "RAW_RR"]].to_dict("records")

dec = {"status": "OK", "coverage": {f"{k[0]}|{k[1]}": int(v) for k, v in cov.items()},
       "primary": {"contrast": "PCW router - PCW_x30, DEV-B, VUS-PR, group bootstrap", **{k: p[k] for k in ("groups", "A", "B", "diff", "lo", "hi", "n_pos", "n_neg")},
                   "oracle_gap_abs": og["oracle_gap_abs"], "gap_closed": og["gap_closed"], "frac_k3": og["frac_k3"]},
       "level_A_router_hypothesis": level_a, "level_B_external_confirmation": level_b, "level_B_checks": checks,
       "noPROTO": {k: npr[k] for k in ("groups", "diff", "lo", "hi")}, "tau": summary, "diagnostics": diag,
       "delta_min": DELTA_MIN, "harm_margin": HARM}
(HERE / "e21a_decision.json").write_text(json.dumps(dec, indent=1, default=float))
print("\nPRIMARY", json.dumps(dec["primary"], default=float))
print("LEVEL A:", level_a, "| LEVEL B:", level_b, checks)

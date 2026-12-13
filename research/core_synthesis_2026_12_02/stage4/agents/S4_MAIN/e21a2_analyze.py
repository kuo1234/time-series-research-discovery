"""E21-A2 evaluator (rule: MAIN_LOG "E21-A2 修正案"; supersedes e21a_analyze.py, which was never executed).
Only integrity / degeneracy / tie-rule disambiguation changes after S4_REVIEW R4; every frozen E21-A1 rule, threshold and
seed is unchanged.  Primary decision is computed and written first; secondary analyses and diagnostics are isolated.

usage: python e21a2_analyze.py --rows DIR --out DIR [--logs a.log,b.log --nshards 2 --official] [--list e21_list.csv]
       [--manifest dev_series_v1.csv] [--split-manifest dev_split_v1.csv] [--check-labels]
"""
import argparse
import hashlib
import json
import math
import os
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROTO_DEVB = {"G6d6389bc3b33", "G79bab158ebeb", "G7f61bb3c10e6", "Gc47be4b1840e"}
SPACES = ("RAW", "PCW")
ARMS = [f"{sp}_{k}|{m}" for sp in SPACES for k in ("k3", "x30") for m in ("VUS_PR", "AUC_PR")]
DELTA_MIN, HARM, SEED, NBOOT = 0.015, -0.010, 202712070211, 10000      # frozen in E21-A1, unchanged
QS = list(range(5, 100, 5))
MIN_OK = 10
EXPECTED_ROUTER_SHA = "e3b4c158dd2ef6d5"                               # e21a_router.py at commit dd49b90
INVALID_REASONS = {"too_few_ok_windows", "degenerate_median"}          # RR invalid, scoring arms still valid -> fallback
SCORING_INVALID_REASONS = {"nonfinite_tokens"}                         # scoring arms invalid -> fail-closed


# ------------------------------------------------------------------ io helpers
def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return float(o) if math.isfinite(float(o)) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def write_json(path, obj):
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(clean(obj), indent=1, allow_nan=False))
    os.replace(tmp, path)


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def isnum(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def starts_count(T):
    st = list(range(0, max(T - 240, 0) + 1, 60))
    if st[-1] + 240 < T:
        st.append(T - 240)
    return len(st)


def nref_expected(n):
    return n if n <= 400 else len(np.unique(np.linspace(0, n - 1, 400).round().astype(int)))


def shard_of(name, nsh):
    return int(hashlib.sha256(name.encode()).hexdigest()[:8], 16) % nsh


# ------------------------------------------------------------------ integrity (A2-01, A2-02, A2-03, A2-07)
def load_and_validate(a):
    problems = []
    lst = pd.read_csv(a.list)
    if lst.name.duplicated().any():
        problems.append("list_duplicate_ids")
    sm = pd.read_csv(a.split_manifest)
    sm["name"] = sm.series_id.str.replace(".csv", "", regex=False)
    if sm.name.duplicated().any():
        problems.append("split_manifest_duplicate_ids")
    sm = sm.drop_duplicates("name").set_index("name")
    dm = pd.read_csv(a.manifest)
    dm = dm[dm.id.str.startswith("TSBADU::")].copy()
    dm["name"] = dm.id.str[len("TSBADU::"):]
    if dm.name.duplicated().any():
        problems.append("series_manifest_duplicate_ids")
    dm = dm.drop_duplicates("name").set_index("name")
    rows = []
    for _, r in lst.iterrows():
        nm = r["name"]
        f = Path(a.rows) / f"{nm}.json"
        if not f.exists():
            problems.append(f"missing:{nm}")
            continue
        try:
            d = json.loads(f.read_text())
        except Exception:
            problems.append(f"corrupt_json:{nm}")
            continue
        if d.get("series") != nm:
            problems.append(f"identity:{nm}")
        for k in ("group", "stratum", "split"):
            if d.get(k) != r[k]:
                problems.append(f"mismatch_{k}:{nm}")
        if not isinstance(d.get("crop"), bool) or d.get("crop") != bool(r["crop"]):
            problems.append(f"crop:{nm}")
        if nm not in sm.index or sm.loc[nm, "group_id"] != r["group"] or sm.loc[nm, "split"] != r["split"]:
            problems.append(f"split_manifest:{nm}")
        if nm not in dm.index:
            problems.append(f"series_manifest_missing:{nm}")
        else:
            T0 = int(dm.loc[nm, "T"])
            Texp = min(T0, 40000) if bool(r["crop"]) else T0
            if d.get("T") != Texp:
                problems.append(f"T:{nm}")
            if d.get("n") != starts_count(Texp):
                problems.append(f"n_windows:{nm}")
        if d.get("code_sha") != a.router_sha:
            problems.append(f"code_sha:{nm}")
        st = d.get("status")
        if st == "no_positive":
            if not a.check_labels:
                problems.append(f"no_positive_unverified:{nm}")
            else:
                sys.path.insert(0, str(HERE))
                import lab
                x, y, _ = lab.load_tsbad(nm)
                if bool(r["crop"]):
                    y = y[:40000]
                if int(np.sum(y)) != 0:
                    problems.append(f"no_positive_false:{nm}")
        elif st == "ok":
            if d.get("n_ref") != nref_expected(d.get("n", -1)):
                problems.append(f"n_ref:{nm}")
            for arm in ARMS:
                if not isnum(d.get(arm)):
                    problems.append(f"arm:{arm}:{nm}")
            for sp in SPACES:
                reason = d.get(f"{sp}_RR_reason")
                rr = d.get(f"{sp}_RR")
                if reason in SCORING_INVALID_REASONS:
                    problems.append(f"scoring_invalid:{sp}:{nm}")
                elif reason == "ok":
                    if not isnum(rr):
                        problems.append(f"rr_ok_not_finite:{sp}:{nm}")
                    if not isinstance(d.get(f"{sp}_structural"), bool):
                        problems.append(f"structural_field:{sp}:{nm}")
                    if not (isinstance(d.get(f"{sp}_n_ok"), int) and d[f"{sp}_n_ok"] >= MIN_OK):
                        problems.append(f"n_ok_field:{sp}:{nm}")
                    for k in ("ntop", "c_med", "top_frac"):
                        if not isnum(d.get(f"{sp}_{k}")):
                            problems.append(f"rr_field_{k}:{sp}:{nm}")
                elif reason in INVALID_REASONS:
                    if rr is not None:
                        problems.append(f"rr_invalid_but_value:{sp}:{nm}")
                else:
                    problems.append(f"rr_reason:{sp}:{nm}")
        else:
            problems.append(f"status:{nm}")
        rows.append(d)
    extra = {p.stem for p in Path(a.rows).glob("*.json")} - set(lst.name)
    problems += [f"unexpected:{e}" for e in sorted(extra)]
    # expected strata present with valid data (A2-03)
    ok = [d for d in rows if d.get("status") == "ok"]
    for (sp_, st_), _g in lst.groupby(["split", "stratum"]):
        if not any(d.get("split") == sp_ and d.get("stratum") == st_ for d in ok):
            problems.append(f"empty_stratum:{sp_}:{st_}")
    # shard / assignment evidence from runner logs (A2-07); values in the logs are never printed
    if a.logs:
        seen = {}
        for i, lg in enumerate(a.logs.split(",")):
            shard_line = None
            for line in Path(lg).read_text().splitlines():
                if line.startswith("shard "):
                    shard_line = line
                if line.startswith("{") and '"series"' in line:
                    try:
                        s = json.loads(line)["series"]
                    except Exception:
                        continue
                    seen.setdefault(s, set()).add(i)
            if shard_line is None or int(shard_line.split()[1]) != i:
                problems.append(f"shard_header:{lg}")
        for nm in lst.name:
            sh = seen.get(nm, set())
            if len(sh) != 1:
                problems.append(f"assignment_count:{nm}:{len(sh)}")
            elif next(iter(sh)) != shard_of(nm, a.nshards):
                problems.append(f"assignment_shard:{nm}")
    elif a.official:
        problems.append("official_run_requires_logs")
    return lst, rows, problems


# ------------------------------------------------------------------ statistics
def gmean(d, col):
    return d.groupby("group")[col].mean().mean()


def gboot(d, a, b, n=NBOOT, seed=SEED):
    g = d.groupby("group")[[a, b]].mean()
    diff = (g[a] - g[b]).values
    if len(diff) == 0:
        return dict(groups=0, A=np.nan, B=np.nan, diff=np.nan, lo=np.nan, hi=np.nan, n_pos=0, n_neg=0)
    bs = np.random.default_rng(seed).choice(diff, (n, len(diff))).mean(1)
    return dict(groups=len(diff), A=g[a].mean(), B=g[b].mean(), diff=diff.mean(), lo=np.percentile(bs, 2.5),
                hi=np.percentile(bs, 97.5), n_pos=int((diff > 0).sum()), n_neg=int((diff < 0).sum()))


def wquantiles(d, sp):
    v = d[d[f"{sp}_valid"]]
    if len(v) == 0:
        return []
    w = 1.0 / v.groupby("group")["series"].transform("count")
    o = np.argsort(v[f"{sp}_RR"].values, kind="stable")
    rr, cw = v[f"{sp}_RR"].values[o], np.cumsum(w.values[o]) / w.sum()
    return [float(rr[min(np.searchsorted(cw, q / 100 - 1e-12), len(rr) - 1)]) for q in QS]


def routed(d, sp, policy, met):
    if policy == "ALWAYS_K3":
        return d[f"{sp}_k3|{met}"].values, np.ones(len(d), bool)
    if policy == "ALWAYS_X30":
        return d[f"{sp}_x30|{met}"].values, np.zeros(len(d), bool)
    use_k3 = (d[f"{sp}_valid"] & (d[f"{sp}_RR"] < policy)).values
    return np.where(use_k3, d[f"{sp}_k3|{met}"], d[f"{sp}_x30|{met}"]), use_k3


def choose(d, sp):
    """Frozen A1 rule + A2 disambiguation: fixed policies first (ALWAYS_X30 before ALWAYS_K3); numeric candidates are the
    group-weighted q5..q95 of valid DEV-A RR; candidates with an identical DEV-A routing mask are merged, keeping the
    first (lowest q); the maximum (tol 1e-9) including a fixed policy -> that fixed policy (degenerate); otherwise the
    longest run of consecutive *deduplicated* candidate indices among the maxima; equal-length runs -> run whose
    midpoint q is closest to 50, ties -> lower q; within the run the lower middle element."""
    cands, mapping, keys = [("ALWAYS_X30", "ALWAYS_X30", None), ("ALWAYS_K3", "ALWAYS_K3", None)], [], {}
    for q, t in zip(QS, wquantiles(d, sp)):
        key = routed(d, sp, t, "VUS_PR")[1].tobytes()
        if key in keys:
            mapping.append({"q": q, "tau": t, "merged_into": keys[key]})
            continue
        keys[key] = f"q{q}"
        mapping.append({"q": q, "tau": t, "merged_into": None})
        cands.append((f"q{q}", t, q))
    vals = []
    for lab_, pol, _ in cands:
        tmp = d[["group"]].copy()
        tmp["r"] = routed(d, sp, pol, "VUS_PR")[0]
        vals.append(gmean(tmp, "r"))
    vals = np.array(vals)
    best = [i for i in range(len(vals)) if vals[i] >= vals.max() - 1e-9]
    curve = {lab_: float(v) for (lab_, _, _), v in zip(cands, vals)}
    fixed = [i for i in best if i < 2]
    if fixed:
        i = fixed[0]
        return cands[i][0], cands[i][1], curve, True, mapping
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
    run = min(runs, key=lambda r: (abs(cands[mid(r)][2] - 50), cands[mid(r)][2]))
    i = mid(run)
    return cands[i][0], cands[i][1], curve, False, mapping


def auroc(score, target):
    s, t = np.asarray(score, float), np.asarray(target, bool)
    m = np.isfinite(s)
    s, t = s[m], t[m]
    if len(s) == 0 or t.all() or (~t).all():
        return np.nan, int(len(s))
    r = pd.Series(s).rank().values
    return float((r[t].sum() - t.sum() * (t.sum() + 1) / 2) / (t.sum() * (~t).sum())), int(len(s))


def frame(rows):
    df = pd.DataFrame([d for d in rows if d.get("status") == "ok"])
    for sp in SPACES:
        rr = pd.to_numeric(df.get(f"{sp}_RR"), errors="coerce")
        df[f"{sp}_RR"] = rr
        df[f"{sp}_valid"] = (np.isfinite(rr) & (df[f"{sp}_RR_reason"] == "ok") &
                             (df.get(f"{sp}_structural") == False) & (pd.to_numeric(df.get(f"{sp}_n_ok"), errors="coerce") >= MIN_OK))  # noqa: E712
        df[f"{sp}_valid"] = df[f"{sp}_valid"].fillna(False).astype(bool)
    return df.reset_index(drop=True)


# ------------------------------------------------------------------ main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rows", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--list", default=str(HERE / "e21_list.csv"))
    p.add_argument("--manifest", default=str(HERE.parents[1] / "data_manifests/dev_series_v1.csv"))
    p.add_argument("--split-manifest", dest="split_manifest", default=str(HERE.parent / "S4_DATA/dev_split_v1.csv"))
    p.add_argument("--router-sha", dest="router_sha", default=EXPECTED_ROUTER_SHA)
    p.add_argument("--logs", default="")
    p.add_argument("--nshards", type=int, default=2)
    p.add_argument("--official", action="store_true")
    p.add_argument("--check-labels", dest="check_labels", action="store_true")
    a = p.parse_args()
    lst, rows, problems = load_and_validate(a)
    fp = hashlib.sha256()
    for f in sorted(Path(a.rows).glob("*.json")):
        fp.update(f.name.encode() + f.read_bytes())
    fingerprint = {"rows_sha256": fp.hexdigest(), "list_sha256": sha_file(a.list), "analyzer_sha256": sha_file(__file__),
                   "split_manifest_sha256": sha_file(a.split_manifest), "series_manifest_sha256": sha_file(a.manifest)}
    out = Path(a.out) / f"run_{fingerprint['rows_sha256'][:12]}"
    out.mkdir(parents=True, exist_ok=True)
    meta = {"mode": "OFFICIAL" if a.official else "TEST", "fingerprint": fingerprint}
    if problems:
        write_json(out / "decision.json", {**meta, "status": "INVALID_INCOMPLETE", "n_problems": len(problems),
                                           "problems": problems[:200]})
        print("FAIL-CLOSED:", len(problems), "problems; first:", problems[:5])
        sys.exit(2)
    df = frame(rows)
    A, B = df[df.split == "DEV-A"].copy(), df[df.split == "DEV-B"].copy()
    expected_strata_B = sorted(lst[lst.split == "DEV-B"].stratum.unique())

    # ---------------- primary (PCW router, DEV-B, VUS-PR) -> written before anything else (A2-06)
    lab_, pol, curve, degenerate, mapping = choose(A, "PCW")
    Bp = B.copy()
    Bp["ROUTE|VUS_PR"], k3mask = routed(Bp, "PCW", pol, "VUS_PR")
    Bp["ORACLE|VUS_PR"] = Bp[["PCW_k3|VUS_PR", "PCW_x30|VUS_PR"]].max(axis=1)
    noP = Bp[~Bp.group.isin(PROTO_DEVB)]
    prim = gboot(Bp, "ROUTE|VUS_PR", "PCW_x30|VUS_PR")
    npr = gboot(noP, "ROUTE|VUS_PR", "PCW_x30|VUS_PR")
    vs = {b: gboot(Bp, "ROUTE|VUS_PR", f"{b}|VUS_PR") for b in ("PCW_k3", "RAW_k3", "RAW_x30")}
    strata = {s: gboot(Bp[Bp.stratum == s], "ROUTE|VUS_PR", "PCW_x30|VUS_PR") for s in expected_strata_B}
    rt, orc, fx = gmean(Bp, "ROUTE|VUS_PR"), gmean(Bp, "ORACLE|VUS_PR"), gmean(Bp, "PCW_x30|VUS_PR")
    gap = orc - fx
    gap_closed = (rt - fx) / gap if gap >= 0.01 else np.nan
    if degenerate:
        level_a = "NEGATIVE_DEGENERATE_TAU"
    elif prim["lo"] > 0:
        level_a = "SUPPORTED"
    elif prim["diff"] > 0 and gap >= 0.01 and gap_closed >= 0.30:
        level_a = "WEAK_SUPPORT"
    else:
        level_a = "NEGATIVE"
    checks = {"A_supported": level_a == "SUPPORTED", "point_ge_delta_min": bool(prim["diff"] >= DELTA_MIN),
              "noPROTO_ci_lower_gt_0": bool(npr["lo"] > 0),
              "no_harm_vs_PCW_k3": bool(vs["PCW_k3"]["diff"] >= HARM), "no_harm_vs_RAW_k3": bool(vs["RAW_k3"]["diff"] >= HARM),
              "no_harm_vs_RAW_x30": bool(vs["RAW_x30"]["diff"] >= HARM),
              "no_stratum_sig_harm_vs_PCW_x30": bool(all(strata[s]["groups"] > 0 and strata[s]["hi"] >= 0 for s in expected_strata_B))}
    level_b = "ELIGIBLE_FOR_EXTERNAL_CONFIRMATION" if all(checks.values()) else "NOT_ELIGIBLE"
    primary = {**meta, "status": "OK",
               "primary": {"contrast": "PCW router - PCW_x30, DEV-B, VUS-PR, group bootstrap 10,000 (seed 202712070211)",
                           **prim, "oracle_gap_abs": gap, "gap_closed": gap_closed,
                           "frac_k3_series": float(k3mask.mean())},
               "level_A_router_hypothesis": level_a, "level_B_external_confirmation": level_b, "level_B_checks": checks,
               "noPROTO": npr, "vs_strong_controls": vs, "strata_vs_PCW_x30": strata,
               "tau": {"label": lab_, "value": pol if isinstance(pol, float) else None, "degenerate_fixed": degenerate,
                       "devA_curve": curve, "candidate_mapping": mapping},
               "coverage_counts": {"DEV-A": int(len(A)), "DEV-B": int(len(B)),
                                   "DEV-A_groups": int(A.group.nunique()), "DEV-B_groups": int(B.group.nunique())},
               "frozen": {"delta_min": DELTA_MIN, "harm_margin": HARM, "seed": SEED, "n_boot": NBOOT}}
    write_json(out / "decision.json", primary)
    print("PRIMARY written:", out / "decision.json")
    print("LEVEL A:", level_a, "| LEVEL B:", level_b)

    # ---------------- secondary & diagnostics (isolated; failures recorded, never alter decision.json)
    sec = {**meta}
    try:
        res = []
        for sp, role in (("PCW", "primary_router_all_outputs"), ("RAW", "secondary_router")):
            lab2, pol2, curve2, deg2, _ = choose(A, sp)
            sec[f"{sp}_tau"] = {"label": lab2, "value": pol2 if isinstance(pol2, float) else None, "degenerate": deg2, "curve": curve2}
            for nm, d in (("DEV-A", A), ("DEV-B", B)):
                d = d.copy()
                for met in ("VUS_PR", "AUC_PR"):
                    d[f"ROUTE|{met}"], km = routed(d, sp, pol2, met)
                    d["_k3"] = km
                    sts = [("ALL", d)] + [(s, d[d.stratum == s]) for s in sorted(lst[lst.split == nm].stratum.unique())]
                    if nm == "DEV-B":
                        sts.append(("ALL-noPROTO", d[~d.group.isin(PROTO_DEVB)]))
                    for strat, sub in sts:
                        for b in ("PCW_x30", "PCW_k3", "RAW_k3", "RAW_x30"):
                            res.append(dict(router=sp, role=role, split=nm, metric=met, stratum=strat, vs=b,
                                            **gboot(sub, f"ROUTE|{met}", f"{b}|{met}")))
                        g = sub.groupby("group")
                        res.append(dict(router=sp, role=role, split=nm, metric=met, stratum=strat, vs="COVERAGE",
                                        groups=sub.group.nunique(), frac_k3_series=float(sub["_k3"].mean()) if len(sub) else np.nan,
                                        frac_k3_group=float(g["_k3"].mean().mean()) if len(sub) else np.nan,
                                        valid_series=float(sub[f"{sp}_valid"].mean()) if len(sub) else np.nan,
                                        valid_group=float(g[f"{sp}_valid"].mean().mean()) if len(sub) else np.nan))
        pd.DataFrame(res).to_csv(out / "results.csv", index=False)
        sec["results_csv"] = "results.csv"
    except Exception:
        sec["secondary_error"] = traceback.format_exc()
    diag = {}
    try:
        for nm, d in (("DEV-A", A), ("DEV-B", B)):
            dd = {"reasons": {sp: d[f"{sp}_RR_reason"].value_counts().to_dict() for sp in SPACES},
                  "structural": {sp: int((d.get(f"{sp}_structural") == True).sum()) for sp in SPACES},  # noqa: E712
                  "valid_frac_series": {sp: float(d[f"{sp}_valid"].mean()) for sp in SPACES},
                  "valid_frac_group": {sp: float(d.groupby("group")[f"{sp}_valid"].mean().mean()) for sp in SPACES},
                  "valid_frac_by_stratum": {sp: d.groupby("stratum")[f"{sp}_valid"].mean().to_dict() for sp in SPACES}}
            tgt = (d["PCW_x30|VUS_PR"] > d["PCW_k3|VUS_PR"]).values
            for stat in ("RR", "RRk", "RRsym", "RR_pct"):
                col = pd.to_numeric(d.get(f"PCW_{stat}"), errors="coerce")
                for which, mask in (("finite", np.isfinite(col)), ("operational_valid", np.isfinite(col) & d["PCW_valid"])):
                    a_, n_ = auroc(col[mask], tgt[mask.values])
                    sub = d[mask.values].assign(_s=col[mask])
                    g = sub.groupby("group").agg(s=("_s", "mean"), dx=("PCW_x30|VUS_PR", "mean"), dk=("PCW_k3|VUS_PR", "mean"))
                    rho = float(g.s.corr(g.dx - g.dk, method="spearman")) if len(g) > 2 else np.nan
                    dd[f"{stat}_{which}"] = {"AUROC_series": a_, "n_series": n_, "spearman_group": rho, "n_groups": int(len(g))}
            diag[nm] = dd
        Be = B.copy()
        Be["ROUTE|VUS_PR"], _ = routed(Be, "PCW", pol, "VUS_PR")
        Be["CORACLE|VUS_PR"] = np.where(Be["PCW_valid"], Be[["PCW_k3|VUS_PR", "PCW_x30|VUS_PR"]].max(axis=1), Be["PCW_x30|VUS_PR"])
        diag["DEV-B_eligible_only_route_vs_PCW_x30"] = gboot(Be[Be["PCW_valid"]], "ROUTE|VUS_PR", "PCW_x30|VUS_PR")
        diag["DEV-B_constrained_oracle_minus_PCW_x30"] = float(gmean(Be, "CORACLE|VUS_PR") - gmean(Be, "PCW_x30|VUS_PR"))
        diag["note"] = "diagnostics only; never decisive; k30_med in rows = ceil(.3*int(c_med)), not median of per-window k30"
    except Exception:
        diag["diagnostic_error"] = traceback.format_exc()
    for f, key in ((HERE / "e20_all.csv", "E20_parity_devA"), (HERE / "e21a_toy.csv", "toy")):
        try:
            if f.exists() and key == "E20_parity_devA":
                e = pd.read_csv(f).set_index("series")
                j = A.set_index("series").join(e[[c for c in ARMS if c in e.columns]], rsuffix="_e20", how="inner")
                diag[key] = {**{c: float((j[c] - j[c + "_e20"]).abs().max()) for c in ARMS if c + "_e20" in j}, "n_joined": int(len(j))}
            elif f.exists():
                diag[key] = pd.read_csv(f)[["source", "variant", "PCW_RR", "RAW_RR"]].to_dict("records")
        except Exception:
            diag[f"{key}_error"] = traceback.format_exc()
    sec["diagnostics"] = diag
    write_json(out / "secondary.json", sec)
    print("secondary written:", out / "secondary.json")


if __name__ == "__main__":
    main()

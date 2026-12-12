"""E22 evaluator (rule: MAIN_LOG "E22 規則凍結").  Fail-closed; primary decision written first; secondary isolated.
usage: python e22_analyze.py --rows DIR --out DIR --router-sha SHA [--list e21_list.csv --manifest dev_series_v1.csv]"""
import argparse
import hashlib
import json
import math
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from e21a2_analyze import gboot, gmean, write_json, sha_file, starts_count  # noqa: E402

PROTO_DEVB = {"G6d6389bc3b33", "G79bab158ebeb", "G7f61bb3c10e6", "Gc47be4b1840e"}
ARMS = [f"{ref}_{g}_{k}" for ref in ("SELF", "PREF") for g in ("RAW", "PCWs", "PCWp") for k in ("k3", "x30")]
PREF_ARMS = [a for a in ARMS if a.startswith("PREF")]
COMPARATOR = "SELF_PCWs_x30"                  # best fixed self-reference arm (E21: DEV-A ALWAYS_X30)
DELTA_MIN, HARM, SEED = 0.015, -0.010, 202712070221
OK_STATUS = {"ok", "ineligible_prefix", "no_positive_test", "nonfinite_PCWp"}   # E22-A1: degenerate prefix whitening = ineligible


def isnum(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rows", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--router-sha", dest="router_sha", required=True)
    p.add_argument("--list", default=str(HERE / "e21_list.csv"))
    p.add_argument("--manifest", default=str(HERE.parents[1] / "data_manifests/dev_series_v1.csv"))
    a = p.parse_args()
    lst = pd.read_csv(a.list)
    man = pd.read_csv(a.manifest)
    man = man[man.id.str.startswith("TSBADU::")].copy()
    man["name"] = man.id.str[8:]
    man = man.set_index("name")
    rows, problems = [], []
    for _, r in lst.iterrows():
        f = Path(a.rows) / f"{r['name']}.json"
        if not f.exists():
            problems.append(f"missing:{r['name']}")
            continue
        try:
            d = json.loads(f.read_text())
        except Exception:
            problems.append(f"corrupt:{r['name']}")
            continue
        if d.get("series") != r["name"] or d.get("group") != r["group"] or d.get("split") != r["split"] \
                or d.get("stratum") != r["stratum"] or d.get("crop") is not bool(r["crop"]):
            problems.append(f"identity:{r['name']}")
        if d.get("code_sha") != a.router_sha:
            problems.append(f"code_sha:{r['name']}")
        if d.get("status") not in OK_STATUS:
            problems.append(f"status:{d.get('status')}:{r['name']}")
        T0 = int(man.loc[r["name"], "T"])
        Texp = min(T0, 40000) if bool(r["crop"]) else T0
        if d.get("T") != Texp or d.get("n") != starts_count(Texp) or d.get("train_end") != int(man.loc[r["name"], "train_end"]):
            problems.append(f"T_n_tr:{r['name']}")
        if d.get("status") == "ok":
            for arm in ARMS:
                for m in ("VUS_PR", "AUC_PR"):
                    if not isnum(d.get(f"{arm}|{m}")):
                        problems.append(f"arm:{arm}|{m}:{r['name']}")
        rows.append(d)
    extra = {q.stem for q in Path(a.rows).glob("*.json")} - set(lst.name)
    problems += [f"unexpected:{e}" for e in sorted(extra)]
    fp = hashlib.sha256()
    for f in sorted(Path(a.rows).glob("*.json")):
        fp.update(f.name.encode() + f.read_bytes())
    meta = {"fingerprint": {"rows_sha256": fp.hexdigest(), "list_sha256": sha_file(a.list), "analyzer_sha256": sha_file(__file__)}}
    out = Path(a.out) / f"run_{meta['fingerprint']['rows_sha256'][:12]}"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    ok = df[df.status == "ok"].copy() if len(df) else df
    for sp in ("DEV-A", "DEV-B"):
        if sp not in set(ok.get("split", [])):
            problems.append(f"no_eligible:{sp}")
    if problems:
        write_json(out / "decision.json", {**meta, "status": "INVALID_INCOMPLETE", "n_problems": len(problems), "problems": problems[:200]})
        print("FAIL-CLOSED:", len(problems), problems[:5])
        sys.exit(2)
    status_counts = df.groupby(["split", "status"]).size().to_dict()
    A, B = ok[ok.split == "DEV-A"].copy(), ok[ok.split == "DEV-B"].copy()
    # ---------------- primary
    devA = {arm: gmean(A, f"{arm}|VUS_PR") for arm in PREF_ARMS}
    best = max(devA.values())
    chosen = [arm for arm in PREF_ARMS if devA[arm] >= best - 1e-9][0]
    prim = gboot(B, f"{chosen}|VUS_PR", f"{COMPARATOR}|VUS_PR", seed=SEED)
    npr = gboot(B[~B.group.isin(PROTO_DEVB)], f"{chosen}|VUS_PR", f"{COMPARATOR}|VUS_PR", seed=SEED)
    vs = {b: gboot(B, f"{chosen}|VUS_PR", f"{b}|VUS_PR", seed=SEED) for b in ("SELF_RAW_k3", "SELF_RAW_x30", "SELF_PCWs_k3")}
    strata = sorted(B.stratum.unique())
    st_res = {s: gboot(B[B.stratum == s], f"{chosen}|VUS_PR", f"{COMPARATOR}|VUS_PR", seed=SEED) for s in strata}
    level_a = "SUPPORTED" if prim["lo"] > 0 else ("WEAK_SUPPORT" if prim["diff"] > 0 else "NEGATIVE")
    checks = {"A_supported": level_a == "SUPPORTED", "point_ge_delta_min": bool(prim["diff"] >= DELTA_MIN),
              "noPROTO_ci_lower_gt_0": bool(npr["lo"] > 0),
              "no_harm_vs_SELF_RAW_k3": bool(vs["SELF_RAW_k3"]["diff"] >= HARM),
              "no_harm_vs_SELF_RAW_x30": bool(vs["SELF_RAW_x30"]["diff"] >= HARM),
              "no_stratum_sig_harm": bool(all(st_res[s]["groups"] > 0 and st_res[s]["hi"] >= 0 for s in strata))}
    level_b = "ELIGIBLE_FOR_EXTERNAL_CONFIRMATION" if all(checks.values()) else "NOT_ELIGIBLE"
    dec = {**meta, "status": "OK", "status_counts": {f"{k[0]}|{k[1]}": int(v) for k, v in status_counts.items()},
           "eligible": {"DEV-A": [int(len(A)), int(A.group.nunique())], "DEV-B": [int(len(B)), int(B.group.nunique())]},
           "devA_pref_arm_means": devA, "chosen_pref_arm": chosen, "comparator": COMPARATOR,
           "primary": {"contrast": f"{chosen} - {COMPARATOR}, DEV-B eligible, test-only VUS-PR, group bootstrap 10,000", **prim},
           "level_A": level_a, "level_B": level_b, "level_B_checks": checks, "noPROTO": npr, "vs_controls": vs,
           "strata": st_res, "frozen": {"delta_min": DELTA_MIN, "harm": HARM, "seed": SEED}}
    write_json(out / "decision.json", dec)
    print("PRIMARY written; chosen", chosen, "| LEVEL A:", level_a, "| LEVEL B:", level_b)
    # ---------------- secondary: mechanism predictions P1-P4, sensitivities, all arms
    sec = {**meta}
    try:
        res = []
        for nm, d in (("DEV-A", A), ("DEV-B", B)):
            for strat, sub in [("ALL", d)] + list(d.groupby("stratum")):
                means = {arm: gmean(sub, f"{arm}|VUS_PR") for arm in ARMS}
                res.append(dict(split=nm, stratum=strat, kind="means", groups=sub.group.nunique(), **means))
                g = sub.groupby("group")[[f"{arm}|VUS_PR" for arm in ARMS]].mean()
                v = lambda arm: g[f"{arm}|VUS_PR"]
                def boot(diff):
                    diff = np.asarray(diff)
                    bs = np.random.default_rng(SEED).choice(diff, (10000, len(diff))).mean(1)
                    return dict(diff=float(diff.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), groups=len(diff))
                I = {f"{ref}_{gm}": (v(f"{ref}_{gm}_x30") - v(f"{ref}_{gm}_k3")) - (v(f"{ref}_RAW_x30") - v(f"{ref}_RAW_k3"))
                     for ref in ("SELF", "PREF") for gm in ("PCWs", "PCWp")}
                for key, val in I.items():
                    res.append(dict(split=nm, stratum=strat, kind=f"P1_interaction_{key}", **boot(val)))
                res.append(dict(split=nm, stratum=strat, kind="P1_I_PREF_PCWp_minus_I_SELF_PCWs", **boot(I["PREF_PCWp"] - I["SELF_PCWs"])))
                for ref in ("SELF", "PREF"):
                    for gm in ("PCWs", "PCWp"):
                        res.append(dict(split=nm, stratum=strat, kind=f"P3_{ref}_{gm}_k3_minus_RAW_k3", **boot(v(f"{ref}_{gm}_k3") - v(f"{ref}_RAW_k3"))))
                        res.append(dict(split=nm, stratum=strat, kind=f"P4_{ref}_PCWp_minus_PCWs_{'k3'}", **boot(v(f"{ref}_PCWp_k3") - v(f"{ref}_PCWs_k3"))))
                for arm in ARMS:
                    res.append(dict(split=nm, stratum=strat, kind=f"vs_{COMPARATOR}:{arm}", **boot(v(arm) - v(COMPARATOR))))
        pd.DataFrame(res).to_csv(out / "results.csv", index=False)
        # P2: event length vs x30-k3 (PCW) in MULTI, SELF vs PREF
        p2 = {}
        for nm, d in (("DEV-A", A), ("DEV-B", B)):
            m = d[d.stratum == "MULTI"].copy()
            m["elen"] = [float(man.loc[s, "event_len_median"]) for s in m.series]
            g = m.groupby("group").agg(elen=("elen", "mean"), **{f"{ref}": (f"{ref}_{gm}_x30|VUS_PR", "mean") for ref, gm in (("SELF", "PCWs"), ("PREF", "PCWp"))},
                                       **{f"{ref}k": (f"{ref}_{gm}_k3|VUS_PR", "mean") for ref, gm in (("SELF", "PCWs"), ("PREF", "PCWp"))})
            p2[nm] = {ref: float(g.elen.corr(g[ref] - g[f"{ref}k"], method="spearman")) if len(g) > 3 else None for ref in ("SELF", "PREF")}
            p2[nm]["groups"] = int(len(g))
        sec["P2_spearman_eventlen_vs_x30_minus_k3_MULTI"] = p2
        sens = {}
        for label, cond in (("npre_ge_10", lambda d: d.n_pre >= 10), ("clean_prefix_diag", lambda d: d.prefix_pos == 0)):
            Bs = B[cond(B)]
            sens[label] = {"chosen_minus_comparator": gboot(Bs, f"{chosen}|VUS_PR", f"{COMPARATOR}|VUS_PR", seed=SEED),
                           "n": int(len(Bs))}
        sec["sensitivity_DEV-B"] = sens
        sec["uncovered_points_total"] = int(sum(sum(r.get("uncovered_test_points", {}).values()) for r in rows if r.get("status") == "ok"))
        sec["queries_without_ref"] = {ref: int(ok[f"{ref}_q_noref"].sum()) for ref in ("SELF", "PREF")}
    except Exception:
        sec["secondary_error"] = traceback.format_exc()
    write_json(out / "secondary.json", sec)
    print("secondary written")


if __name__ == "__main__":
    main()

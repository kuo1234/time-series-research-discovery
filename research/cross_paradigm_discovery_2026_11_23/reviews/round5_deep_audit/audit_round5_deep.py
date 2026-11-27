#!/usr/bin/env python3
"""Independent deep audit of Issue #89 Round 5 (PR #90 HEAD d5b33c70).

Audit-only replay. Reads committed Round 5 artifacts, never writes into the
Round 5 experiment directory, performs no CLIP encoding, opens no benchmark
labels and uses no real data. The only "regeneration" is of the deterministic
synthetic raw series via the frozen runner's own pure-NumPy generator functions
(no rendering, no encoder) to quantify preprocessing feedback.

Usage (from the repository root):
    python research/cross_paradigm_discovery_2026_11_23/reviews/round5_deep_audit/audit_round5_deep.py \
        [--pinned-preprocess PATH_TO_VLM4TS_src/preprocessing/preprocess.py]

Outputs (next to this script): ROUND5_DEEP_AUDIT_RECOMPUTED.json and
round5_preproc_feedback_per_seed.csv.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.signal import detrend
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

HERE = Path(__file__).resolve().parent
ROUND_DIR = (HERE / ".." / ".." / "experiments" / "track_b_scale_view_plugin_2026_11_24").resolve()
PINNED_PREPROCESS_SHA256 = "ea28f2da6a2722de4b4f5841ad959c719177f1b6dba5f9dc5aa80cc66085c6b3"
T = 720
PRIMARY = slice(180, 540)
FAM = ("spike4", "reversal8")
EV = {"spike1": (360, 361), "spike4": (358, 362), "reversal8": (356, 364),
      "medium16": (352, 368), "long64": (328, 392)}
BEN = ("normal", "phase_plus8", "period_drift_plus3pct", "linewidth2", "expanded_y")


def load_runner():
    spec = importlib.util.spec_from_file_location("round5_runner", ROUND_DIR / "round5_scale_view_plugin.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["round5_runner"] = mod
    spec.loader.exec_module(mod)
    return mod


def ci(x, idx):
    x = np.asarray(x, dtype=np.float64)
    m = x[idx].mean(axis=1)
    return {"mean": float(x.mean()), "ci95": [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]}


def preprocess_fn(pinned_path):
    """Return the pinned preprocess function if supplied (hash-checked), else a replica."""
    if pinned_path:
        src = Path(pinned_path).read_bytes()
        if hashlib.sha256(src).hexdigest() != PINNED_PREPROCESS_SHA256:
            raise SystemExit("pinned preprocess.py hash mismatch")
        tree = ast.parse(src)
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "preprocess_time_series")
        env = {"np": np, "detrend": detrend}
        exec(compile(ast.Module(body=[node], type_ignores=[]), "pinned_preprocess", "exec"), env)
        return env["preprocess_time_series"], "pinned VLM4TS@0be0fc5 preprocess_time_series (sha256 verified)"

    def replica(x):
        d = detrend(np.asarray(x, dtype=float))
        lo, hi = d.min(), d.max()
        return (d - lo) / (hi - lo) if hi - lo > 0 else np.zeros_like(d)
    return replica, "replica: scipy.signal.detrend (linear) + whole-series min-max"


def tt(M):
    """Map a [9,240] per-view array onto a [9,720] absolute-time array (NaN where uncovered)."""
    o = np.full((9, T), np.nan)
    for v in range(9):
        o[v, 60 * v:60 * v + 240] = M[v]
    return o


COV = np.zeros((9, T), bool)
for _v in range(9):
    COV[_v, 60 * _v:60 * _v + 240] = True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pinned-preprocess", default=None)
    args = ap.parse_args()
    R5 = load_runner()
    out = {"schema": "round5-independent-deep-audit-v1", "round_dir": ROUND_DIR.name,
           "runner_sha256": hashlib.sha256((ROUND_DIR / "round5_scale_view_plugin.py").read_bytes()).hexdigest(),
           "numpy_version": np.__version__, "writes_into_round_dir": False,
           "encodes_run": 0, "benchmark_labels_opened": False}
    res = json.loads((ROUND_DIR / "round5_result.json").read_text())
    mb = json.loads((ROUND_DIR / "round5_metrics_by_seed.json").read_text())
    sm = json.loads((ROUND_DIR / "series_manifest.json").read_text())
    em = json.loads((ROUND_DIR / "encode_manifest.json").read_text())
    out["input_sha256"] = {n: hashlib.sha256((ROUND_DIR / n).read_bytes()).hexdigest()
                           for n in ("round5_result.json", "round5_metrics_by_seed.json", "series_manifest.json",
                                     "ROUND5_BENIGN_GUARD_CI_ADDENDUM.json")}
    out["series_manifest_semantic_sha256_matches_encode_manifest"] = (
        hashlib.sha256(json.dumps(sm, sort_keys=True).encode()).hexdigest() == em["series_manifest_sha256"])

    # ---------- Line 6: statistics from round5_metrics_by_seed.json ----------
    rows = sorted(mb["rows"], key=lambda r: int(r["base_seed"]))
    seeds = [int(r["base_seed"]) for r in rows]
    gens = [r["generator"] for r in rows]
    arms = list(rows[0]["primary_local_detail_macro_ap"].keys())
    P = {a: np.array([np.mean([r["primary_local_detail_macro_ap"][a]["family_ap"][f] for f in FAM]) for r in rows]) for a in arms}
    FA = {(a, f): np.array([r["primary_local_detail_macro_ap"][a]["family_ap"][f] for r in rows]) for a in arms for f in FAM}
    rng = np.random.default_rng(R5.BOOTSTRAP_SEED)
    gidx = [np.array([i for i, g in enumerate(gens) if g == G]) for G in R5.GENERATORS]
    BI = np.concatenate([rng.choice(ids, size=(10000, len(ids)), replace=True) for ids in gidx], axis=1)
    con = {"S11_minus_LMP_RAW": ("S11", "LMP_RAW"), "S11_minus_P_RAW": ("S11", "P_RAW"),
           "S11_minus_P_CAL": ("S11", "P_CAL"), "S11_minus_LMP_CAL_S00": ("S11", "LMP_CAL"),
           "S11_minus_S10": ("S11", "S10"), "S11_minus_S01": ("S11", "S01"),
           "S10_minus_LMP_CAL_S00": ("S10", "LMP_CAL"), "S01_minus_LMP_CAL_S00": ("S01", "LMP_CAL"),
           "S11_minus_random_support": ("S11", "S11_RANDOM_VIEW_SUPPORT"),
           "S11_minus_best_simple_reducer": ("S11", res["best_simple_reducer"])}
    stored = res["paired_bootstrap"]["primary_gain_contrasts"]
    recomputed, maxdiff = {}, 0.0
    for k, (a, b) in con.items():
        recomputed[k] = ci(P[a] - P[b], BI)
        maxdiff = max(maxdiff, abs(recomputed[k]["mean"] - stored[k]["mean"]),
                      *(abs(x - y) for x, y in zip(recomputed[k]["ci95"], stored[k]["ci95"])))
    inter = P["S11"] - P["S10"] - P["S01"] + P["LMP_CAL"]
    recomputed["factorial_operational_contrast"] = ci(inter, BI)
    si = res["paired_bootstrap"]["factorial_interaction_operational_attribution"]
    maxdiff = max(maxdiff, abs(recomputed["factorial_operational_contrast"]["mean"] - si["mean"]),
                  *(abs(x - y) for x, y in zip(recomputed["factorial_operational_contrast"]["ci95"], si["ci95"])))
    guards = {}
    for c in ("medium16", "long64"):
        for met in ("point_ap", "event_recall"):
            d = np.array([r["conditions"][c]["arms"]["S11"][met] - r["conditions"][c]["arms"]["LMP_CAL"][met] for r in rows])
            guards[f"{c}_{met}"] = ci(d, BI)
    extra = {"S10_minus_P_CAL": ("S10", "P_CAL"), "S10_minus_LMP_RAW": ("S10", "LMP_RAW"),
             "LMP_CAL_minus_LMP_RAW": ("LMP_CAL", "LMP_RAW"), "P_CAL_minus_P_RAW": ("P_CAL", "P_RAW"),
             "E_ONLY_minus_S10": ("E_ONLY", "S10"), "E_ONLY_minus_P_CAL": ("E_ONLY", "P_CAL")}
    BIu = np.random.default_rng(12345).choice(30, size=(10000, 30), replace=True)
    lb_range = {}
    for k in ("S11_minus_LMP_RAW", "S11_minus_LMP_CAL_S00", "S10_minus_LMP_CAL_S00", "S01_minus_LMP_CAL_S00",
              "S11_minus_S10", "S11_minus_S01", "S11_minus_random_support", "S11_minus_P_CAL"):
        lows = []
        for s in range(20):
            r_ = np.random.default_rng(1000 + s)
            B_ = np.concatenate([r_.choice(ids, size=(10000, 10), replace=True) for ids in gidx], axis=1)
            a, b = con[k]
            lows.append(ci(P[a] - P[b], B_)["ci95"][0])
        lb_range[k] = [float(min(lows)), float(max(lows))]
    out["line6_statistics"] = {
        "arm_means": {a: float(P[a].mean()) for a in arms},
        "stored_arm_means_maxdiff": float(max(abs(P[a].mean() - res["primary_local_detail_macro_ap_by_arm"][a]) for a in arms)),
        "family_first_vs_seed_first_maxdiff": float(max(abs(np.mean([FA[(a, f)].mean() for f in FAM]) - P[a].mean()) for a in arms)),
        "recomputed_primary_contrasts": recomputed,
        "max_abs_diff_vs_stored_contrasts": float(maxdiff),
        "guards_vs_LMP_CAL": guards,
        "posthoc_extra_contrasts": {k: ci(P[a] - P[b], BI) for k, (a, b) in extra.items()},
        "unstratified_bootstrap_ci": {k: ci(P[a] - P[b], BIu)["ci95"] for k, (a, b) in con.items()},
        "stratified_ci_lower_bound_range_20_alt_seeds": lb_range,
        "per_generator_means": {G: {k: float((P[a] - P[b])[[i for i, g in enumerate(gens) if g == G]].mean())
                                    for k, (a, b) in con.items()} for G in R5.GENERATORS},
        "sign_counts_S11_minus_S10_pos_neg": [int(((P["S11"] - P["S10"]) > 0).sum()), int(((P["S11"] - P["S10"]) < 0).sum())],
        "S10_equals_REDUCER_MEAN_per_seed": bool(np.array_equal(P["S10"], P["REDUCER_MEAN"])),
        "best_reducer": res["best_simple_reducer"],
        "reducer_means": {a: float(P[a].mean()) for a in arms if a.startswith("REDUCER_")},
    }
    g = recomputed
    scale_explains = (g["S10_minus_LMP_CAL_S00"]["mean"] > 0 and g["S10_minus_LMP_CAL_S00"]["ci95"][0] > 0
                      and g["S11_minus_S10"]["ci95"][0] <= 0)
    view_explains = (g["S01_minus_LMP_CAL_S00"]["mean"] > 0 and g["S01_minus_LMP_CAL_S00"]["ci95"][0] > 0
                     and g["S11_minus_S01"]["ci95"][0] <= 0)
    reducer_pred = P["S11"].mean() - P[res["best_simple_reducer"]].mean() <= 0.01
    out["decision_replay"] = {
        "scale_explains_predicate": bool(scale_explains), "view_explains_predicate": bool(view_explains),
        "simple_reducer_margin_predicate_S11_minus_best_le_0.01": bool(reducer_pred),
        "A8_label": "SCALE_ONLY_EXPLAINS_GAIN" if scale_explains else None,
        "base_protocol_section6_order_label": "SIMPLE_REDUCER_SUBSUMED" if reducer_pred else None,
        "stored_label": res["status"],
    }

    # ---------- Lines 2/3: algebra on every gate-calibration and test series ----------
    rows_s = sm["rows"]
    arr = {r["series_id"]: np.load(ROUND_DIR / r["score_file"])["point_scores"].astype(np.float64) for r in rows_s}
    tabs = R5.fit_rank_tables(rows_s, arr)
    tau = R5.fit_excess_threshold(rows_s, arr, tabs)
    RA, Z = {}, {}
    for r in rows_s:
        if r["role"] in ("test", "gate_calibration"):
            z = R5.apply_rank_tables(arr[r["series_id"]], tabs)
            RA[r["series_id"]], _ = R5.make_series_arms(arr[r["series_id"]], z, tau, r["random_support_donor_manifest"])
            Z[r["series_id"]] = z
    chain = {"S01_lt_S00": 0, "S11_lt_S01": 0, "S10_lt_S11": 0}
    for a in RA.values():
        chain["S01_lt_S00"] += int(np.sum(a["S01"] < a["LMP_CAL"] - 1e-12))
        chain["S11_lt_S01"] += int(np.sum(a["S11"] < a["S01"] - 1e-12))
        chain["S10_lt_S11"] += int(np.sum(a["S10"] < a["S11"] - 1e-12))
    m1 = list(range(60)) + list(range(660, 720))
    out["line2_3_algebra"] = {
        "tau_E": tau, "tau_E_matches_stored": tau == res["tau_E"],
        "series_checked": len(RA), "timestamps_checked": int(sum(np.isfinite(a["LMP_CAL"]).sum() for a in RA.values())),
        "S10_bitwise_equal_REDUCER_MEAN_all_series": all(np.array_equal(a["S10"], a["REDUCER_MEAN"], equal_nan=True) for a in RA.values()),
        "S11_vs_PHASE_SLOT_PERM_max_abs": float(max(np.nanmax(np.abs(a["S11"] - a["S11_PHASE_SLOT_PERM"])) for a in RA.values())),
        "pointwise_chain_violations_S00_le_S01_le_S11_le_S10": chain,
        "m1_timestamps_S11_S01_equal_LMP_CAL": bool(all(np.array_equal(a["S11"][m1], a["LMP_CAL"][m1])
                                                        and np.array_equal(a["S01"][m1], a["LMP_CAL"][m1]) for a in RA.values())),
    }
    worst = 0.0
    for r in rows:
        sd = r["base_seed"]
        for a in arms:
            for f in FAM:
                y = np.zeros(T, bool)
                y[EV[f][0]:EV[f][1]] = True
                v = average_precision_score(y[PRIMARY], RA[f"test_{sd}_{f}"][a][PRIMARY])
                worst = max(worst, abs(v - r["primary_local_detail_macro_ap"][a]["family_ap"][f]))
    out["line2_3_algebra"]["sklearn_AP_vs_stored_family_AP_max_abs"] = float(worst)

    def decomp(cond, tsel):
        A, G, nab, ung, loss, zml = [], [], [], [], [], []
        for sd in seeds:
            z = Z[f"test_{sd}_{cond}"]
            E = tt(np.maximum(0, z[:, :, 0] - np.maximum(z[:, :, 1], z[:, :, 2])))
            ZML = tt(np.maximum(z[:, :, 1], z[:, :, 2]))
            for t in tsel:
                e = E[COV[:, t], t]
                ab = e > tau
                prs = [(i, j) for i in range(4) for j in range(i + 1, 4)]
                a_ = e.mean()
                g_ = np.mean([math.sqrt(e[i] * e[j]) if ab[i] and ab[j] else 0.0 for i, j in prs])
                sup = np.mean([(e[i] + e[j]) / 2 if ab[i] and ab[j] else 0.0 for i, j in prs])
                A.append(a_); G.append(g_); nab.append(ab.sum()); ung.append(a_ - sup); loss.append(a_ - g_)
                zml.append(ZML[COV[:, t], t].mean())
        return {"mean_A": float(np.mean(A)), "mean_G": float(np.mean(G)),
                "share_of_A_minus_G_from_ungated_mass": float(np.sum(ung) / np.sum(loss)) if np.sum(loss) > 0 else None,
                "frac_timestamps_with_lt2_views_above_tau": float(np.mean(np.array(nab) < 2)),
                "mean_max_zM_zL": float(np.mean(zml))}
    dec = {f"{c}_event": decomp(c, range(*EV[c])) for c in FAM}
    dec.update({f"{c}_nonevent_primary_every6": decomp(c, [t for t in range(180, 540) if not EV[c][0] <= t < EV[c][1]][::6]) for c in FAM})
    dec["normal_primary_every6"] = decomp("normal", list(range(180, 540))[::6])
    out["posthoc_A_to_G_decomposition"] = dec
    fam_pairs = {"S10_minus_S00": ("S10", "LMP_CAL"), "S11_minus_S10": ("S11", "S10"), "S10_minus_P_CAL": ("S10", "P_CAL"),
                 "S11_minus_P_CAL": ("S11", "P_CAL"), "S11_minus_random": ("S11", "S11_RANDOM_VIEW_SUPPORT"),
                 "S01_minus_S00": ("S01", "LMP_CAL"), "E_ONLY_minus_P_CAL": ("E_ONLY", "P_CAL"),
                 "LMP_CAL_minus_LMP_RAW": ("LMP_CAL", "LMP_RAW")}
    out["posthoc_family_contrasts"] = {f: {k: ci(FA[(a, f)] - FA[(b, f)], BI) for k, (a, b) in fam_pairs.items()} for f in FAM}
    out["posthoc_family_means"] = {f: {a: float(FA[(a, f)].mean()) for a in arms} for f in FAM}

    # ---------- Line 4: preprocessing feedback ----------
    prep, prep_desc = preprocess_fn(args.pinned_preprocess)
    gen_of = dict(zip(seeds, gens))
    recs = []
    for sd in seeds:
        pb = R5.generate_padded_base(sd, gen_of[sd])
        base = R5.condition_values(pb, "normal")
        nb, db = prep(base), detrend(base)
        for c in EV:
            x = R5.condition_values(pb, c)
            nx, dx = prep(x), detrend(x)
            a, b = EV[c]
            mask = np.ones(T, bool)
            mask[a:b] = False
            disp = np.abs(nx - nb)[mask] * 240.0
            ov = [v for v in range(9) if 60 * v < b and 60 * v + 240 > a]
            nov = [v for v in range(9) if v not in ov]
            d = arr[f"test_{sd}_{c}"] - arr[f"test_{sd}_normal"]
            rec = {"base_seed": sd, "generator": gen_of[sd], "condition": c,
                   "range_ratio": float((dx.max() - dx.min()) / (db.max() - db.min())),
                   "nonevent_px_max": float(disp.max()), "nonevent_px_median": float(np.median(disp)),
                   "nonevent_frac_ge_1px": float(np.mean(disp >= 1.0))}
            for i, k in enumerate(("P", "M", "L", "LMP")):
                rec[f"nonoverlap_abs_dscore_{k}"] = float(np.abs(d[nov, :, i]).mean())
                rec[f"overlap_abs_dscore_{k}"] = float(np.abs(d[ov, :, i]).mean())
            recs.append(rec)
    with (HERE / "round5_preproc_feedback_per_seed.csv").open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(recs[0].keys()))
        wr.writeheader()
        wr.writerows(recs)
    pf = {}
    for c in EV:
        s = [r for r in recs if r["condition"] == c]
        pf[c] = {"range_ratio_median": float(np.median([r["range_ratio"] for r in s])),
                 "range_ratio_min_max": [float(min(r["range_ratio"] for r in s)), float(max(r["range_ratio"] for r in s))],
                 "nonevent_px_max_median": float(np.median([r["nonevent_px_max"] for r in s])),
                 "nonevent_px_median_median": float(np.median([r["nonevent_px_median"] for r in s])),
                 "nonevent_frac_ge_1px_median": float(np.median([r["nonevent_frac_ge_1px"] for r in s])),
                 "spearman_abs_log_range_ratio_vs_nonoverlap_dP": float(spearmanr(
                     np.abs(np.log([r["range_ratio"] for r in s])), [r["nonoverlap_abs_dscore_P"] for r in s]).correlation)}
        for k in ("P", "L", "LMP"):
            pf[c][f"nonoverlap_over_overlap_abs_dscore_{k}"] = float(
                np.mean([r[f"nonoverlap_abs_dscore_{k}"] for r in s]) / np.mean([r[f"overlap_abs_dscore_{k}"] for r in s]))
    zmax = math.log(len(tabs[(0, 0)]) + 1)
    sat = {c: [float(np.mean(np.concatenate([Z[f"test_{sd}_{c}"].reshape(-1, 4) for sd in seeds])[:, k] >= zmax - 1e-9))
               for k in range(4)] for c in ("normal", "spike1", "spike4", "reversal8")}
    out["line4_preprocessing_feedback"] = {"preprocess_function": prep_desc, "by_condition": pf,
                                           "z_ceiling_log_N_plus_1": zmax,
                                           "frac_observations_at_z_ceiling_P_M_L_LMP": sat}

    # ---------- Line 5: geometry and donors ----------
    sig = {t: R5.ordered_view_signature(t) for t in range(180, 540)}
    dms = {int(r["base_seed"]): r["random_support_donor_manifest"] for r in rows_s
           if r["role"] == "test" and r["condition"] == "normal"}
    ev_offsets, ev_shared, ev_inside = [], [], 0
    for dm in dms.values():
        for t in range(356, 364):
            o = dm["donor_timestamp_offset_by_target"][t]
            ev_offsets.append(o)
            ev_shared.append(dm["shared_view_id_count_by_target"][t])
            ev_inside += int(356 <= t + o < 364)
    prim_abs = [abs(dm["donor_timestamp_offset_by_target"][t]) for dm in dms.values() for t in range(180, 540)]
    prim_sh = [dm["shared_view_id_count_by_target"][t] for dm in dms.values() for t in range(180, 540)]

    def counts(x):
        k, v = np.unique(x, return_counts=True)
        return {str(int(a)): int(b) for a, b in zip(k, v)}
    out["line5_geometry"] = {
        "views_covering_360": [{"view": v, "start": 60 * v, "local_col": 360 - 60 * v, "local_mod16": (360 - 60 * v) % 16,
                                "P_patch_col": (360 - 60 * v) // 16, "phase_slot": v % 4, "start_mod16": (60 * v) % 16}
                               for v in R5.timestamp_views(360)],
        "distinct_exact_signatures_primary": len(set(sig.values())),
        "distinct_unordered_local_phase_sets_primary": sorted({tuple(sorted(p for _, p in s[1])) for s in sig.values()}),
        "event_interval_t_mod4_classes": {c: sorted({t % 4 for t in range(*EV[c])}) for c in EV},
        "event_interval_exact_signatures": {c: len({R5.ordered_view_signature(t) for t in range(*EV[c])}) for c in EV},
        "phase_plus8_shift_mod4": 8 % 4,
        "event_region_356_364_donor_offset_counts": counts(ev_offsets),
        "event_region_shared_view_counts": counts(ev_shared),
        "event_region_donors_inside_reversal8_interval": ev_inside,
        "primary_abs_offset_counts": counts(prim_abs),
        "primary_shared_view_counts": counts(prim_sh),
        "A6_same_map_all_conditions": all(r["random_support_donor_manifest"]["donor_timestamp_by_target"]
                                          == dms[int(r["base_seed"])]["donor_timestamp_by_target"]
                                          for r in rows_s if r["role"] == "test"),
    }

    # ---------- Line 6 (cont.): thresholds, FAR decomposition, benign CIs ----------
    thr = {a: float(np.quantile(np.concatenate([RA[r["series_id"]][a][PRIMARY] for r in rows_s
                                                if r["role"] == "gate_calibration"]), 0.99))
           for a in RA[next(iter(RA))]}
    full = np.ones(T, bool)
    prim = np.zeros(T, bool)
    prim[PRIMARY] = True
    edge = ~prim

    def far_eps(score, th, dom):
        pred = np.zeros(T, bool)
        pred[dom] = score[dom] > th
        return float(pred[dom].mean()), int(pred[0]) + int(np.sum(pred[1:] & ~pred[:-1]))
    far = {}
    for a in ("S11", "LMP_CAL", "LMP_RAW", "P_CAL", "S10"):
        far[a] = {dn: float(np.mean([far_eps(RA[f"test_{sd}_normal"][a], thr[a], dom)[0] for sd in seeds]))
                  for dn, dom in (("full", full), ("primary", prim), ("edge", edge))}
        far[a]["primary_by_generator_test"] = {G: float(np.mean([far_eps(RA[f"test_{sd}_normal"][a], thr[a], prim)[0]
                                                                for sd, gg in zip(seeds, gens) if gg == G]))
                                               for G in R5.GENERATORS}
        far[a]["primary_by_generator_gatecal"] = {G: float(np.mean([far_eps(RA[r["series_id"]][a], thr[a], prim)[0]
                                                                   for r in rows_s if r["role"] == "gate_calibration"
                                                                   and r["generator"] == G])) for G in R5.GENERATORS}
    s11p = np.array([far_eps(RA[f"test_{sd}_normal"]["S11"], thr["S11"], prim)[0] for sd in seeds])

    def exc(ids):
        v = []
        for i in ids:
            z = Z[i]
            E = tt(np.maximum(0, z[:, :, 0] - np.maximum(z[:, :, 1], z[:, :, 2])))
            v.append(E[:, PRIMARY][COV[:, PRIMARY]])
        return float(np.mean(np.concatenate(v) > tau))
    tau_tr = {G: {"gatecal": exc([r["series_id"] for r in rows_s if r["role"] == "gate_calibration" and r["generator"] == G]),
                  "test_normal": exc([f"test_{sd}_normal" for sd, gg in zip(seeds, gens) if gg == G])}
              for G in R5.GENERATORS}
    tau_tr["pooled"] = {"gatecal": exc([r["series_id"] for r in rows_s if r["role"] == "gate_calibration"]),
                        "test_normal": exc([f"test_{sd}_normal" for sd in seeds])}
    benign = {}
    for c in BEN:
        s = np.array([far_eps(RA[f"test_{sd}_{c}"]["S11"], thr["S11"], full) for sd in seeds])
        b = np.array([far_eps(RA[f"test_{sd}_{c}"]["LMP_CAL"], thr["LMP_CAL"], full) for sd in seeds])
        benign[c] = {"far_delta": ci(s[:, 0] - b[:, 0], BI), "episode_delta": ci(s[:, 1] - b[:, 1], BI)}
    out["line6_thresholds_and_calibration"] = {
        "thresholds_maxdiff_vs_stored": float(max(abs(thr[a] - res["arm_thresholds_q99"][a]) for a in thr)),
        "test_normal_far": far,
        "S11_test_normal_primary_far_per_seed": {"zero_count": int((s11p == 0).sum()), "max": float(s11p.max())},
        "tau_E_exceedance": tau_tr,
        "benign_full_domain_paired_cis": benign,
        "benign_point_maxdiff_vs_stored": float(max(
            max(abs(benign[c]["far_delta"]["mean"] - res["benign_noninferiority"][c]["point_far_increase"]),
                abs(benign[c]["episode_delta"]["mean"] - res["benign_noninferiority"][c]["alert_episode_increase_per_series"]))
            for c in BEN)),
    }
    (HERE / "ROUND5_DEEP_AUDIT_RECOMPUTED.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"decision_replay": out["decision_replay"],
                      "max_abs_diff_vs_stored_contrasts": out["line6_statistics"]["max_abs_diff_vs_stored_contrasts"]},
                     indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

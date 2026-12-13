#!/usr/bin/env python3
"""P4-ROUTE routing headroom analysis (descriptive, exposed DEV only).

Inputs (all committed in repo; no remote host, no P2/P3/P4 results):
  stage7/agents/S7_RUN/phase1_formal/s7_a4_result.json   (outer.oof, single_component_rows)
  stage7/agents/S7_RUN/phase1_formal/s7_a4_single_components.csv  (cross-check)
  stage7/agents/S7_RUN/phase1_formal/s7_a4_oof.csv                (cross-check)
  stage4/data_manifests/dev_series_v1.csv                          (T, train_end, family, event_len_median)

Conventions (follow stage5/reviews/S5_REVIEW_R13_1fbf6f0_astra63.md §二):
  - per-series delta vs B0 -> mean within source group -> equal weight over groups
  - group bootstrap: groups sorted by group_id, numpy default_rng(104).multinomial, 10,000 reps, percentile 95%
  - expert column order R1a, R1b-x30, R1b-k3, R2, T7, B0 (B0 delta = 0); ties -> first in this order
  - OOF: outer.oof fold k = test, other four folds = train
Run:  python3 routing_headroom.py   (from any cwd)
"""
from __future__ import annotations

import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.tree import DecisionTreeRegressor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]  # research/core_synthesis_2026_12_02
P1 = ROOT / "stage7/agents/S7_RUN/phase1_formal"
MANIFEST = ROOT / "stage4/data_manifests/dev_series_v1.csv"
OUT_JSON = HERE / "ROUTING_HEADROOM_ANALYSIS.json"

EXPERTS = ["R1a", "R1b-x30", "R1b-k3", "R2", "T7", "B0"]
SEED = 104
NBOOT = 10_000
STRATA = ["UCR", "TSB-SINGLE", "TSB-MULTI"]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ---------------------------------------------------------------- load
def load():
    res = json.loads((P1 / "s7_a4_result.json").read_text())
    oof = pd.DataFrame(res["outer"]["oof"])
    x = oof[["id", "group_id", "fold", "stratum", "B0_VUS-PR"]].copy()
    sc = pd.DataFrame(res["single_component_rows"])
    sc = sc[sc.component.isin(EXPERTS[:-1])]
    q = sc.pivot(index="id", columns="component", values="delta_VUS-PR")
    q["B0"] = 0.0
    q = q.loc[x.id, EXPERTS].reset_index(drop=True)
    comp_vus = sc.pivot(index="id", columns="component", values="component_VUS-PR")
    vus = comp_vus.loc[x.id].reset_index(drop=True)
    vus["B0"] = x["B0_VUS-PR"].to_numpy()
    vus = vus[EXPERTS]

    # cross-checks against committed CSVs
    csv_sc = pd.read_csv(P1 / "s7_a4_single_components.csv")
    m = csv_sc.merge(sc, on=["id", "component"], suffixes=("_csv", "_json"))
    chk = {
        "n_single_rows_json_6exp": int(len(sc)),
        "n_single_rows_csv_6exp": int(csv_sc.component.isin(EXPERTS[:-1]).sum()),
        "max_abs_diff_delta_csv_vs_json": float((m["delta_VUS-PR_csv"] - m["delta_VUS-PR_json"]).abs().max()),
    }
    csv_oof = pd.read_csv(P1 / "s7_a4_oof.csv").set_index("id").loc[x.id]
    chk["oof_fold_match_csv"] = bool((csv_oof.fold.to_numpy() == x.fold.to_numpy()).all())
    chk["oof_group_match_csv"] = bool((csv_oof.group_id.to_numpy() == x.group_id.to_numpy()).all())
    b0_sc = sc.groupby("id")["B0_VUS-PR"].agg(["min", "max"]).loc[x.id]
    chk["max_abs_diff_B0_single_vs_oof"] = float(
        np.maximum((b0_sc["min"].to_numpy() - x["B0_VUS-PR"].to_numpy()).__abs__(),
                   (b0_sc["max"].to_numpy() - x["B0_VUS-PR"].to_numpy()).__abs__()).max())
    chk["max_abs_diff_comp_minus_B0_vs_delta"] = float(
        ((vus[EXPERTS[:-1]].to_numpy() - vus[["B0"]].to_numpy()) - q[EXPERTS[:-1]].to_numpy()).__abs__().max())

    man = pd.read_csv(MANIFEST).set_index("id")
    missing = set(x.id) - set(man.index)
    assert not missing, missing
    man = man.loc[x.id].reset_index()
    x["dataset"] = man["dataset"].to_numpy()
    x["family"] = man["family"].to_numpy()
    x["T"] = man["T"].to_numpy()
    x["train_end"] = man["train_end"].to_numpy()
    x["test_len"] = x["T"] - x["train_end"]
    x["train_frac"] = x["train_end"] / x["T"]
    x["event_len_median"] = man["event_len_median"].to_numpy()
    x["event_count"] = man["event_count"].to_numpy()
    x["ucr_archive_match"] = man["ucr_archive_match"].to_numpy()
    chk["n_series"] = int(len(x))
    chk["n_groups"] = int(x.group_id.nunique())
    chk["manifest_columns"] = list(pd.read_csv(MANIFEST, nrows=1).columns)
    chk["datasets"] = x.dataset.value_counts().to_dict()
    return res, x, q, vus, chk


# ---------------------------------------------------------------- stats
def group_macro(x, d, mask=None):
    s = pd.Series(np.asarray(d, float), index=x.index)
    g = x.group_id
    if mask is not None:
        s, g = s[mask], g[mask]
    gm = s.groupby(g).mean().sort_index()
    return gm


def est(x, d, mask=None, boot=True):
    gm = group_macro(x, d, mask)
    out = {"delta": float(gm.mean()), "n_groups": int(len(gm)),
           "n_series": int(len(x) if mask is None else int(np.asarray(mask).sum()))}
    if boot and len(gm) > 1:
        rng = np.random.default_rng(SEED)
        G = len(gm)
        cnt = rng.multinomial(G, np.full(G, 1.0 / G), size=NBOOT)
        bs = cnt @ gm.to_numpy() / G
        lo, hi = np.percentile(bs, [2.5, 97.5])
        out["ci95"] = [float(lo), float(hi)]
    return out


def est_strata(x, d, boot=True):
    r = {"all": est(x, d, boot=boot)}
    for s in STRATA:
        r[s] = est(x, d, (x.stratum == s).to_numpy(), boot=boot)
    return r


def series_weights(x):
    """weight per series so that sum = mean over groups of group means"""
    gs = x.groupby("group_id").group_id.transform("size")
    return (1.0 / gs / x.group_id.nunique()).to_numpy()


# ---------------------------------------------------------------- selectors
def pick_delta(q, pick):
    Q = q.to_numpy()
    return Q[np.arange(len(Q)), pick]


def select_by_partition(x, q, key):
    """OOF: for each fold, within each training subgroup pick expert with max group-equal delta."""
    pick = np.full(len(x), EXPERTS.index("B0"))
    log = []
    for k in range(1, 6):
        tr = (x.fold != k).to_numpy()
        te = ~tr
        # fallback: global best on training
        gtr = group_macro_matrix(x[tr], q[tr])
        fallback = int(np.argmax(gtr))
        for val in pd.unique(key[te]):
            sub = tr & (key == val)
            if sub.sum() == 0:
                e = fallback
            else:
                e = int(np.argmax(group_macro_matrix(x[sub], q[sub])))
            pick[te & (key == val)] = e
            log.append({"fold": k, "key": str(val), "expert": EXPERTS[e], "n_train": int(sub.sum())})
    return pick, log


def group_macro_matrix(xs, qs):
    return qs.groupby(xs.group_id.to_numpy()).mean().mean(axis=0).to_numpy()


def tree_oof(x, q, feats, depth, min_leaf=30):
    pick = np.zeros(len(x), int)
    imps = []
    for k in range(1, 6):
        tr = (x.fold != k).to_numpy()
        w = 1 / x[tr].groupby("group_id").fold.transform("size")
        mdl = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=min_leaf, random_state=SEED)
        mdl.fit(x.loc[tr, feats], q[tr], sample_weight=w)
        pick[~tr] = mdl.predict(x.loc[~tr, feats]).argmax(axis=1)
        imps.append(mdl.feature_importances_)
    return pick, np.mean(imps, axis=0)


def knn_oof(x, q, feats, k_nn):
    Z = np.column_stack([np.log(x[f].to_numpy(float)) if f != "train_frac" else x[f].to_numpy(float)
                         for f in feats])
    pick = np.zeros(len(x), int)
    Q = q.to_numpy()
    for k in range(1, 6):
        tr = (x.fold != k).to_numpy()
        mu, sd = Z[tr].mean(0), Z[tr].std(0)
        sd[sd == 0] = 1
        Ztr, Zte = (Z[tr] - mu) / sd, (Z[~tr] - mu) / sd
        w = (1 / x[tr].groupby("group_id").fold.transform("size")).to_numpy()
        D = ((Zte[:, None, :] - Ztr[None, :, :]) ** 2).sum(-1)
        # stable order -> deterministic ties
        idx = np.argsort(D, axis=1, kind="stable")[:, :k_nn]
        Wn = w[idx]
        pred = (Q[tr][idx] * Wn[..., None]).sum(1) / Wn.sum(1, keepdims=True)
        pick[~tr] = pred.argmax(1)
    return pick


# ---------------------------------------------------------------- main
def main():
    res, x, q, vus, chk = load()
    out = {"schema": "s7-p4-routing-headroom-v1", "descriptive_only": True,
           "population": "Phase 1 retained 586 series / 286 source groups (exposed DEV)",
           "experts": EXPERTS, "bootstrap": {"seed": SEED, "reps": NBOOT,
                                              "method": "groups sorted by group_id; default_rng(104).multinomial; percentile"},
           "sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__,
           "inputs_sha256": {p.name: sha(p) for p in [P1 / "s7_a4_result.json", P1 / "s7_a4_single_components.csv",
                                                       P1 / "s7_a4_oof.csv", MANIFEST]},
           "checks": chk}
    W = series_weights(x)
    Q = q.to_numpy()

    # ---- 0. reproduce review §二
    db_key = np.where(x.dataset.str.startswith("UCR"), "UCR2021", "TSBADU")
    p_db, log_db = select_by_partition(x, q, db_key)
    p_t2, _ = tree_oof(x, q, ["T"], 2)
    p_t1, _ = tree_oof(x, q, ["T"], 1)
    ucrlike = np.where((x.dataset.str.startswith("UCR")) | (x.family == "UCR"), "UCRlike", "other")
    p_ucrl, _ = select_by_partition(x, q, ucrlike)
    out["reproduce_review"] = {
        "by_database": est_strata(x, pick_delta(q, p_db)),
        "by_database_picks": log_db,
        "ucr_family_merged": est_strata(x, pick_delta(q, p_ucrl)),
        "len_tree_depth1": est_strata(x, pick_delta(q, p_t1)),
        "len_tree_depth2": est_strata(x, pick_delta(q, p_t2)),
        "per_fold_by_database": [est(x, pick_delta(q, p_db), (x.fold == k).to_numpy(), boot=False)["delta"]
                                 for k in range(1, 6)],
        "review_numbers": {"by_database": [0.03635, 0.02234, 0.05182], "ucr_merged": [0.04012, 0.02588, 0.05589],
                           "len_depth1": 0.00915, "len_depth2": [0.02499, 0.01180, 0.04052]},
    }

    # ---- 1. per-series oracle
    best = Q.argmax(1)  # first max in EXPERTS order
    oracle = Q.max(1)
    out["fixed_single_expert"] = {e: est_strata(x, Q[:, i]) for i, e in enumerate(EXPERTS[:-1])}
    o = {"oracle": est_strata(x, oracle)}
    o["oracle_nonB0_only"] = est_strata(x, Q[:, :-1].max(1))  # forced to pick a non-B0 expert
    # event length median ==1 vs >1
    el1 = (x.event_len_median == 1).to_numpy()
    o["by_event_len_median"] = {"eq1": est(x, oracle, el1), "gt1": est(x, oracle, ~el1),
                                "n_eq1_by_stratum": x[el1].stratum.value_counts().to_dict()}
    # family
    fam = {}
    for f, sub in x.groupby("family"):
        m = (x.family == f).to_numpy()
        ws = W[m] / W[m].sum()
        fixed = (Q[m] * ws[:, None]).sum(0)
        fam[f] = {"n_series": int(m.sum()), "n_groups": int(x[m].group_id.nunique()),
                  "group_weight_share": float(W[m].sum()),
                  "oracle_delta": float((oracle[m] * ws).sum()),
                  "best_fixed_in_family": EXPERTS[int(fixed.argmax())],
                  "best_fixed_in_family_delta": float(fixed.max()),
                  "within_family_headroom": float((oracle[m] * ws).sum() - fixed.max()),
                  "contribution_to_total_oracle": float((oracle[m] * W[m]).sum()),
                  "per_expert_delta": {e: float(v) for e, v in zip(EXPERTS, fixed)},
                  "winners": pd.Series([EXPERTS[i] for i in best[m]]).value_counts().to_dict()}
    o["by_family"] = dict(sorted(fam.items(), key=lambda kv: -kv[1]["contribution_to_total_oracle"]))
    # decomposition (in-sample, group-equal)
    fixed_all = (Q * W[:, None]).sum(0)
    per_fam_best = sum(v["best_fixed_in_family_delta"] * v["group_weight_share"] for v in fam.values())
    db_in = 0.0
    for val in np.unique(db_key):
        m = db_key == val
        db_in += ((Q[m] * W[m, None]).sum(0)).max()
    o["decomposition_in_sample"] = {
        "best_single_fixed_expert": {"expert": EXPERTS[int(fixed_all.argmax())], "delta": float(fixed_all.max())},
        "best_expert_per_database_in_sample": float(db_in),
        "best_expert_per_family_in_sample": float(per_fam_best),
        "per_series_oracle": float((oracle * W).sum()),
        "note": "in-sample selection on exposed labels; family has 50+ levels so per-family in-sample is optimistic"}
    # concentration
    order = np.argsort(-oracle * W)
    contrib = (oracle * W)[order]
    tot = contrib.sum()
    o["concentration"] = {f"top_{p}pct_series_share": float(contrib[: int(np.ceil(len(x) * p / 100))].sum() / tot)
                          for p in (5, 10, 20, 50)}
    o["concentration"]["n_series_oracle_gt_0"] = int((oracle > 1e-12).sum())
    o["concentration"]["n_series_oracle_ge_0.05"] = int((oracle >= 0.05).sum())
    o["concentration"]["n_series_oracle_ge_0.10"] = int((oracle >= 0.10).sum())
    out["oracle"] = o

    # ---- 2. winner distribution & gap
    srt = np.sort(Q, 1)
    gap = srt[:, -1] - srt[:, -2]
    ntie = (np.isclose(Q, oracle[:, None], atol=1e-12)).sum(1)
    win = {}
    for i, e in enumerate(EXPERTS):
        m = best == i
        win[e] = {"n_series_first_max": int(m.sum()),
                  "n_series_strict_unique_best": int((m & (ntie == 1)).sum()),
                  "group_weight_share": float(W[m].sum()),
                  "by_stratum": x[m].stratum.value_counts().to_dict(),
                  "top_families": x[m].family.value_counts().head(8).to_dict(),
                  "mean_gain_over_B0_when_best": float(oracle[m].mean()) if m.any() else None}
    qs = [0.1, 0.25, 0.5, 0.75, 0.9]
    gapd = {"quantiles_series": {str(p): float(np.quantile(gap, p)) for p in qs},
            "n_exact_ties_best": int((ntie > 1).sum())}
    for thr in (0.001, 0.005, 0.01, 0.02, 0.05):
        m = gap < thr
        gapd[f"lt_{thr}"] = {"n_series": int(m.sum()), "group_weight_share": float(W[m].sum()),
                             "share_of_oracle_gain": float((oracle * W)[m].sum() / tot)}
    # oracle gain if we only route series whose best-vs-second gap >= thr (others: best fixed R2)
    gapd["by_stratum_median_gap"] = {s: float(np.median(gap[(x.stratum == s).to_numpy()])) for s in STRATA}
    out["winners"] = win
    out["best_minus_second_gap"] = gapd
    # oracle gain vs B0 distribution
    out["oracle_gain_quantiles"] = {str(p): float(np.quantile(oracle, p)) for p in qs}
    out["n_series_B0_is_best"] = int((best == EXPERTS.index("B0")).sum())

    # ---- 3. label-free features
    lf_cols = ["T", "train_end", "test_len", "train_frac"]
    out["label_free_features"] = {
        "used": lf_cols,
        "channels": "all 586 series are univariate (TSB-AD-U / UCR-Archive-2021); manifest has no channel column -> constant, unusable",
        "excluded": ["dataset", "family (source-name proxy; diagnostic only)", "event_* (label)",
                     "anomaly positions in file name", "sha256/z_sha256/source_file", "eva_member/tuning_member/ucr_archive_match (curation/database proxies)"],
        "caveat": "train_end is the benchmark-provided normal-prefix boundary (label-free by construction) but its choice by curators may correlate with anomaly placement"}
    trees = {}
    fsets = {"T": ["T"], "train_end": ["train_end"], "test_len": ["test_len"], "train_frac": ["train_frac"],
             "T+train_end": ["T", "train_end"], "all4": lf_cols}
    for name, fs in fsets.items():
        for d in (1, 2, 3):
            p, imp = tree_oof(x, q, fs, d)
            r = est_strata(x, pick_delta(q, p))
            r["importance_mean_over_folds"] = {f: float(v) for f, v in zip(fs, imp)}
            r["picks"] = pd.Series([EXPERTS[i] for i in p]).value_counts().to_dict()
            r["capture_of_oracle"] = r["all"]["delta"] / o["oracle"]["all"]["delta"]
            trees[f"{name}|depth{d}"] = r
    out["tree_oof"] = trees
    knn = {}
    for name in ("T", "T+train_end", "all4"):
        for k_nn in (5, 15, 30, 60):
            p = knn_oof(x, q, fsets[name], k_nn)
            r = est_strata(x, pick_delta(q, p))
            r["capture_of_oracle"] = r["all"]["delta"] / o["oracle"]["all"]["delta"]
            r["picks"] = pd.Series([EXPERTS[i] for i in p]).value_counts().to_dict()
            knn[f"{name}|k{k_nn}"] = r
    out["knn_oof"] = knn
    # kNN sanity: (a) permutation null (T shuffled across series), (b) neighbour family purity
    rng = np.random.default_rng(SEED)
    null = {}
    for k_nn in (5, 15):
        vals = []
        for _ in range(200):
            xp = x.copy()
            xp["T"] = rng.permutation(x["T"].to_numpy())
            vals.append(est(x, pick_delta(q, knn_oof(xp, q, ["T"], k_nn)), boot=False)["delta"])
        vals = np.array(vals)
        obs = knn[f"T|k{k_nn}"]["all"]["delta"]
        null[f"T|k{k_nn}"] = {"n_perm": 200, "null_mean": float(vals.mean()), "null_p95": float(np.quantile(vals, .95)),
                              "null_max": float(vals.max()), "observed": obs,
                              "perm_p_one_sided": float((1 + (vals >= obs).sum()) / 201)}
    out["knn_permutation_null"] = null
    pur = {}
    for k_nn in (5, 15):
        Z = np.log(x["T"].to_numpy(float))
        same_fam, same_db = [], []
        for k in range(1, 6):
            tr = (x.fold != k).to_numpy()
            D = np.abs(Z[~tr][:, None] - Z[tr][None, :])
            idx = np.argsort(D, axis=1, kind="stable")[:, :k_nn]
            ftr, dtr = x.family.to_numpy()[tr], x.dataset.to_numpy()[tr]
            same_fam += list((ftr[idx] == x.family.to_numpy()[~tr][:, None]).mean(1))
            same_db += list((dtr[idx] == x.dataset.to_numpy()[~tr][:, None]).mean(1))
        pur[f"T|k{k_nn}"] = {"mean_frac_neighbours_same_family": float(np.mean(same_fam)),
                             "mean_frac_neighbours_same_dataset": float(np.mean(same_db))}
    out["knn_neighbour_purity"] = pur
    # sensitivity: drop OPPORTUNITY (largest single contributor to oracle gain); selectors keep their OOF picks
    nopp = (x.family != "OPPORTUNITY").to_numpy()
    p_k15 = knn_oof(x, q, ["T"], 15)
    p_tf2, _ = tree_oof(x, q, ["train_frac"], 2)
    out["sensitivity_without_OPPORTUNITY"] = {
        "n_series": int(nopp.sum()),
        "oracle": est(x, oracle, nopp), "fixed_R2": est(x, Q[:, 3], nopp),
        "by_database": est(x, pick_delta(q, p_db), nopp), "len_tree_depth2": est(x, pick_delta(q, p_t2), nopp),
        "knn_T_k15": est(x, pick_delta(q, p_k15), nopp), "tree_train_frac_depth2": est(x, pick_delta(q, p_tf2), nopp)}
    # leave-one-expert-out oracle (how much each expert contributes to the cap)
    out["oracle_leave_one_out"] = {e: est(x, np.delete(Q, i, axis=1).max(1), boot=False)["delta"]
                                   for i, e in enumerate(EXPERTS[:-1])}
    out["oracle_pairs_with_B0"] = {e: est(x, np.maximum(Q[:, i], 0), boot=False)["delta"]
                                   for i, e in enumerate(EXPERTS[:-1])}
    # diagnostic: OOF by family (source-name proxy; not a method)
    p_fam, _ = select_by_partition(x, q, x.family.to_numpy())
    out["diagnostic_by_family_oof"] = est_strata(x, pick_delta(q, p_fam))
    out["diagnostic_by_family_oof"]["capture_of_oracle"] = out["diagnostic_by_family_oof"]["all"]["delta"] / o["oracle"]["all"]["delta"]
    out["fixed_R2_capture_of_oracle"] = out["fixed_single_expert"]["R2"]["all"]["delta"] / o["oracle"]["all"]["delta"]
    out["review_baselines_capture_of_oracle"] = {
        "by_database": out["reproduce_review"]["by_database"]["all"]["delta"] / o["oracle"]["all"]["delta"],
        "len_tree_depth2": out["reproduce_review"]["len_tree_depth2"]["all"]["delta"] / o["oracle"]["all"]["delta"]}

    # ---- 4. per-column headroom
    out["per_column_headroom"] = {
        "estimable": False,
        "reason": "repo contains only series-level VUS-PR per expert (s7_a4_result.json single_component_rows / CSV) and "
                  "series-level metric hashes in s7_a4_ledger.jsonl.gz; per-column or point scores of the single "
                  "components live only in the Stage 7 store on the training host (not accessed). Per-column oracle "
                  "cannot be estimated from committed files."}

    OUT_JSON.write_text(json.dumps(out, indent=1, ensure_ascii=False, default=lambda v: v.item() if hasattr(v, "item") else str(v)))
    print(json.dumps({"review": {k: out["reproduce_review"][k]["all"] for k in ("by_database", "ucr_family_merged", "len_tree_depth1", "len_tree_depth2")},
                      "oracle": o["oracle"]["all"], "checks": chk}, indent=1, default=str))


if __name__ == "__main__":
    main()

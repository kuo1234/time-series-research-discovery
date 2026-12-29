"""vlm_parallel_v1 aggregation: paired cluster bootstrap, drop-one, fixed questions, gates, decisions (agent VE).

vaggregate.py synth --stage {dev,confirm}   -> private/eval/<stage>/{agg.json, pub_*.csv}
vaggregate.py release                        -> private/eval/release.json (confirm gates -> which tasks may run on U)
vaggregate.py u                              -> public/... U rows (see veval_u.aggregate_u)
vaggregate.py decide                         -> public/decision.json (reads whatever agg.json files exist)

Statistic engine (copied from the CLIP line's aggregate.py): every paired quantity is stat(W) of a unit-weight
matrix W[draws, units]; units are bases (synthetic: resampled within family, PCG64 6211103) or datasets (U:
PCG64 4218402). Bootstrap, drop-one group and per-group values reuse the same function.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import veval as ev
from veval import ALPHAS, BINS, DIRS, METHODS, P_METHODS, PAIRS, SUMBINS, check

DRAWS = 10000
U_SEED = 4218402
SYN_SEED = 6211103
RANK = ["AUC-PR", "AUC-ROC", "VUS-PR", "VUS-ROC"]
ORACLE = ["Standard-F1", "PA-F1", "Event-based-F1", "R-based-F1", "Affiliation-F"]
FIXED = ORACLE + ["VUS-Recall", "VUS-Precision", "VUS-F"]
PROBLEMS = ["NO_CURVE", "NO_POSITIVE", "NO_NEGATIVE", "UNDEFINED", "ERROR"]
ALPHA_ORDER = {a: i for i, a in enumerate(ALPHAS)}
TECH_LIMIT = 0.02


# ----------------------------------------------------------------------------- weights (copied)
def weights_u(n_groups, seed=U_SEED, draws=DRAWS):
    rng = np.random.Generator(np.random.PCG64(seed))
    idx = rng.integers(n_groups, size=(draws, n_groups))
    W = np.zeros((draws, n_groups))
    np.add.at(W, (np.arange(draws)[:, None], idx), 1)
    return W, idx


def weights_strata(sizes, seed=SYN_SEED, draws=DRAWS):
    """Bases resampled with replacement within each family (families in order), one generator per scope."""
    rng = np.random.Generator(np.random.PCG64(seed))
    blocks = []
    for n in sizes:
        idx = rng.integers(n, size=(draws, n))
        w = np.zeros((draws, n))
        np.add.at(w, (np.arange(draws)[:, None], idx), 1)
        blocks.append(w)
    return np.hstack(blocks)


def ratio(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return np.divide(a, b, out=np.full(np.broadcast(a, b).shape, np.nan), where=b != 0)


class Design:
    """Units, groups (drop-one / author F1 groups) and the bootstrap matrix of one scope (copied)."""

    def __init__(self, units, unit_group, W):
        self.units = list(units)
        self.unit_group = np.asarray(unit_group, dtype=object)
        self.groups = list(dict.fromkeys(self.unit_group))
        self.W = W
        U = len(self.units)
        check(W.shape[1] == U, "bootstrap width")
        self.one = np.ones((1, U))
        self.G = np.array([[g == x for x in self.unit_group] for g in self.groups], dtype=float)
        self.drop = 1.0 - self.G
        self.n_units_g = self.G.sum(1)

    def evaluate(self, stat, complete=True, unit="pp"):
        point = float(stat(self.one)[0])
        boot = stat(self.W) if len(self.W) else np.zeros(0)
        valid = boot[np.isfinite(boot)]
        lo, hi = (np.quantile(valid, [0.025, 0.975], method="linear") if len(valid) else (np.nan, np.nan))
        by = stat(self.G)
        drop = stat(self.drop)
        fin = np.isfinite(by)
        worst = int(np.nanargmin(by)) if fin.any() else None
        dmin = int(np.nanargmin(drop)) if np.isfinite(drop).any() else None
        res = dict(delta=point, lo=float(lo), hi=float(hi), draws=len(boot), draws_valid=int(len(valid)),
                   n_groups=len(self.groups), n_groups_valid=int(fin.sum()),
                   win=int((by[fin] > 0).sum()), tie=int((by[fin] == 0).sum()), loss=int((by[fin] < 0).sum()),
                   worst_group=self.groups[worst] if worst is not None else "",
                   worst_delta=float(by[worst]) if worst is not None else np.nan,
                   drop_min=float(drop[dmin]) if dmin is not None else np.nan,
                   drop_min_group=self.groups[dmin] if dmin is not None else "",
                   drop_all_finite=bool(np.isfinite(drop).all()), complete=bool(complete), unit=unit)
        res["positive"] = bool(complete and np.isfinite(point) and point > 0 and lo > 0
                               and res["drop_all_finite"] and res["drop_min"] > 0
                               and res["draws_valid"] == len(boot) and len(boot) > 0)
        return res, by, drop


def file_mean_stat(S, n):
    S, n = np.asarray(S, float), np.asarray(n, float)
    return lambda W: 100 * ratio(W @ S, W @ n)


def level_mean_stat(S, n, scale=100.0):
    S, n = np.asarray(S, float), np.asarray(n, float)
    return lambda W: scale * ratio(W @ S, W @ n)


def count_stat(c):
    c = np.asarray(c, float)
    return lambda W: W @ c


def ratio_stat(numL, denL, numR, denR):
    numL, denL, numR, denR = (np.asarray(x, float) for x in (numL, denL, numR, denR))
    return lambda W: 100 * (ratio(W @ numL, W @ denL) - ratio(W @ numR, W @ denR))


def f1_from(tp, fp, fn):
    den = 2 * tp + fp + fn
    return np.where(den > 0, ratio(2 * tp, den), 0.0), den == 0


def author_value(W, counts, G, n_units_g, mode):
    """Equal-group author F1 (per-group pooled counts per alpha, max over alpha, equal-group mean). (copied)"""
    if len(n_units_g)==len(G[0]) and np.all(n_units_g==1):
        f1,_=f1_from(counts[...,0],counts[...,1],counts[...,2])
        vals=f1.max(axis=1) if mode=="max" else f1[:,ALPHA_ORDER[mode]]
        return ratio(W@vals,W.sum(1))
    gw = W[:, None, :] * G[None, :, :]
    c = np.einsum("dgu,uak->dgak", gw, counts)
    f1, _ = f1_from(c[..., 0], c[..., 1], c[..., 2])
    val = f1.max(axis=2) if mode == "max" else f1[..., ALPHA_ORDER[mode]]
    mass = (W @ G.T) / n_units_g[None, :]
    return ratio((mass * val).sum(1), mass.sum(1))


def author_stat(cL, cR, design, mode):
    G, n = design.G, design.n_units_g
    return lambda W: 100 * (author_value(W, cL, G, n, mode) - author_value(W, cR, G, n, mode))


# ----------------------------------------------------------------------------- tables (copied)
def official_wide(off):
    off = off.copy()
    off["alpha"] = off["alpha"].fillna("").astype(str).replace({"nan": ""})
    off["value"] = off["value"].replace("",np.nan).astype(float)
    return off


def metric_rows(off, roster, scope, groups_col):
    """Equal-file means per scope x group for every official cell (denominator = all two-class files)."""
    rows = []
    rost = roster.set_index("key")
    tw = rost["two_class"].astype(bool)
    for g, keys in [("ALL", list(roster["key"]))] + list(roster.groupby(groups_col)["key"].apply(list).items()):
        sub = off[off["key"].isin(keys)]
        for (m, d, mode, al, met), t in sub.groupby(["method", "direction", "mode", "alpha", "metric"], sort=False):
            v = t["value"]
            st = t["status"]
            n_two = int(tw.loc[keys].sum())
            check(len(t)==len(keys) and t.key.is_unique,"incomplete official cell")
            nvalid = int(v.notna().sum())
            ok_all = nvalid == n_two and n_two > 0
            val = float(v.mean()) if nvalid else np.nan
            rows.append(dict(scope=scope, group=g, method=m, direction=d, mode=mode, alpha=al, metric=met,
                             weight="equal_file", value=val if ok_all else np.nan, value_valid_subset=val,
                             n_total=len(set(t["key"])), n_two_class=n_two, n_valid=nvalid, n_missing=n_two - nvalid,
                             **{p: int((st == p).sum()) for p in PROBLEMS},
                             selected_alpha="", ties="", null_reason="" if ok_all else "incomplete_denominator"))
    return rows


def author_rows(risk_sum, scope, groups):
    rows = []
    for (m, d), t in risk_sum.groupby(["method", "direction"], sort=False):
        for name, (a, b, c) in (("author_F1", ("TP", "FP", "FN")), ("match_F1", ("tp11", "fp11", "fn11"))):
            per = {}
            for g in groups:
                tg = t[t["group"] == g].set_index("alpha")
                vals = {}
                for al in ALPHAS:
                    f, z = f1_from(np.array([tg.loc[al, a]]), np.array([tg.loc[al, b]]), np.array([tg.loc[al, c]]))
                    vals[al] = float(f[0])
                    rows.append(dict(scope=scope, group=g, method=m, direction=d, mode="fixed", alpha=al,
                                     metric=name, weight="pooled_counts", value=vals[al], n_total=int(tg.loc[al, "series"]),
                                     zero_denominator=int(z[0]), selected_alpha="", ties=""))
                best = max(vals.values())
                ties = [al for al in ALPHAS if vals[al] == best]
                per[g] = best
                rows.append(dict(scope=scope, group=g, method=m, direction=d, mode="max", alpha="",
                                 metric=name + "max", weight="max_over_alpha", value=best,
                                 n_total=int(tg.loc["0.1", "series"]), zero_denominator="",
                                 selected_alpha=ties[0], ties="|".join(ties)))
            rows.append(dict(scope=scope, group="ALL", method=m, direction=d, mode="max", alpha="",
                             metric=name + "max", weight="equal_group", value=float(np.mean(list(per.values()))),
                             n_total=int(t[t["alpha"] == "0.1"]["series"].sum()), zero_denominator="",
                             selected_alpha="", ties=""))
            for al in ALPHAS:
                fixed = [r["value"] for r in rows if r["scope"] == scope and r["method"] == m and r["direction"] == d
                         and r["metric"] == name and r["mode"] == "fixed" and r["alpha"] == al and r["group"] in groups]
                check(len(fixed) == len(groups), "author fixed rows per group")
                rows.append(dict(scope=scope, group="ALL", method=m, direction=d, mode="fixed", alpha=al,
                                 metric=name, weight="equal_group", value=float(np.mean(fixed)),
                                 n_total=int(t[t["alpha"] == al]["series"].sum()), zero_denominator="",
                                 selected_alpha="", ties=""))
    return rows


SUM_COLS = list(ev.RISK_KEYS) + list(ev.TRANS_KEYS)


def risk_sums(risk, roster, scope, groups_col, unit_col):
    r = risk.drop(columns=[c for c in (groups_col, unit_col, "group") if c in risk]).merge(
        roster[["key", groups_col, unit_col]], on="key", how="inner", validate="many_to_one")
    r = r.rename(columns={groups_col: "group"})
    r["series"] = 1
    cols = SUM_COLS + ["series"]
    for c in cols:
        r[c] = pd.to_numeric(r[c])
    g = r.groupby(["group", "method", "direction", "alpha"], sort=False)[cols].sum().reset_index()
    a = r.groupby(["method", "direction", "alpha"], sort=False)[cols].sum().reset_index().assign(group="ALL")
    out = pd.concat([a, g], ignore_index=True)
    out.insert(0, "scope", scope)
    out["long_fragmentation_rate"] = ratio(out.long_split,out.long_N)
    out["FPR"] = ratio(out["outside"], out["normal_points"])
    out["FP_per_10k_normal"] = 1e4 * ratio(out["FP"], out["normal_points"])
    for b in SUMBINS:
        out[f"{b}_cover_rate"] = ratio(out[f"{b}_C"], out[f"{b}_N"])
        out[f"{b}_exact_rate"] = ratio(out[f"{b}_E"], out[f"{b}_N"])
        out[f"{b}_total_kept_events_lost"] = ((out[f"{b}_ex_new"] >= out[f"{b}_ex_lost"])
                                             & (out[f"{b}_ex_lost"] > 0)).astype(int)
    for name, (a_, b_, c_) in (("author_F1", ("TP", "FP", "FN")), ("match_F1", ("tp11", "fp11", "fn11"))):
        f, z = f1_from(out[a_].to_numpy(float), out[b_].to_numpy(float), out[c_].to_numpy(float))
        out[name] = f
        out[name + "_zero_den"] = z.astype(int)
    per_unit = r.groupby([unit_col, "method", "direction", "alpha"], sort=False)[cols].sum()
    return out, per_unit


# ----------------------------------------------------------------------------- paired (adapted copy)
COUNT_METRICS = ["FP", "outside", "FN", "missed_all", "empty", "alerts", "pure_normal_alerted"] + \
    [f"{b}_{c}" for b in SUMBINS for c in ("C", "E")]
RATIO_METRICS = {"FPR": ("outside", "normal_points")}
RATIO_METRICS.update({f"{b}_cover_rate": (f"{b}_C", f"{b}_N") for b in SUMBINS})
RATIO_METRICS.update({f"{b}_exact_rate": (f"{b}_E", f"{b}_N") for b in SUMBINS})
MK_METRICS = ["FP", "outside", "FN"] + [f"{b}_{c}" for b in SUMBINS for c in ("C", "E")]


def paired_scope(stage, scope, design, roster, off, per_unit, mk_unit, unit_col, file_metrics, pairs=PAIRS,
                 author_ok=True, dirs=DIRS):
    rows, drops = [], []
    units = design.units
    keys = list(roster["key"])
    tw = roster.set_index("key")["two_class"].astype(bool)
    n_two = int(tw[keys].sum())
    ukey = roster.set_index("key")[unit_col]

    def emit(ident, res, by, drop, extra):
        unit = res.pop("unit")
        suf = "_pp" if unit == "pp" else "_count"
        rec = dict(stage=stage, scope=scope, **ident, unit=unit, **extra)
        for k in ("delta", "lo", "hi", "worst_delta", "drop_min"):
            rec[k + suf] = res.pop(k)
        rec.update(res)
        rows.append(rec)
        for g, dv, bv in zip(design.groups, drop, by):
            drops.append(dict(stage=stage, scope=scope, **ident, unit=unit, removed=g,
                              removed_units=int(design.n_units_g[design.groups.index(g)]),
                              **{"group_delta" + suf: bv, "delta_after_removal" + suf: dv}))

    cells = dict(tuple(off.groupby(["direction","mode","alpha","metric"],sort=False)))
    for d in dirs:
        for left, right in pairs:
            base = dict(direction=d, method=left, ref_method=right)
            for mode, al, met in file_metrics:
                cell = cells[d,mode,al,met]
                vl = cell[cell["method"] == left].set_index("key")["value"].reindex(keys)
                vr = cell[cell["method"] == right].set_index("key")["value"].reindex(keys)
                st = cell[cell["method"].isin([left, right])]
                n_err = int((st["status"] == "ERROR").sum())
                diff = vl - vr
                common = diff.notna() & tw
                sums=diff[common].groupby(ukey).agg(["sum","size"]).reindex(units,fill_value=0)
                S,n=sums["sum"].to_numpy(),sums["size"].to_numpy()
                complete = int(common.sum()) == n_two and n_err == 0 and int(vl.notna().sum()) == n_two and n_two > 0
                res, by, drop = design.evaluate(file_mean_stat(S, n), complete=complete)
                emit(dict(**base, metric=met, mode=mode, alpha=al, kind="file_mean", weight="equal_file"), res, by, drop,
                     dict(n_total=len(keys), n_two_class=n_two, n_left=int(vl.notna().sum()),
                          n_right=int(vr.notna().sum()), n_common=int(common.sum()), n_error=n_err,
                          left_value=float(vl[common].mean()) if common.any() else np.nan,
                          right_value=float(vr[common].mean()) if common.any() else np.nan))
            if per_unit is None:
                continue
            if author_ok:
                for name, cols in (("author_F1", ("TP", "FP", "FN")), ("match_F1", ("tp11", "fp11", "fn11"))):
                    cnt={m:per_unit.loc[[(u,m,d,al) for u in units for al in ALPHAS],list(cols)].to_numpy(float).reshape(len(units),3,3)
                         for m in (left,right)}
                    for mode in ("max", "0.1"):
                        res, by, drop = design.evaluate(author_stat(cnt[left], cnt[right], design, mode))
                        lv = author_value(design.one, cnt[left], design.G, design.n_units_g, mode)[0]
                        rv = author_value(design.one, cnt[right], design.G, design.n_units_g, mode)[0]
                        emit(dict(**base, metric=name + ("max" if mode == "max" else ""),
                                  mode="max" if mode == "max" else "fixed", alpha="" if mode == "max" else "0.1",
                                  kind="author", weight="equal_group"), res, by, drop,
                             dict(n_total=len(keys), n_two_class=n_two, n_left=len(keys), n_right=len(keys),
                                  n_common=len(keys), n_error=0, left_value=lv, right_value=rv))
            al = "0.1"
            L = np.stack([per_unit.loc[(u, left, d, al)].to_numpy(float) for u in units])
            R = np.stack([per_unit.loc[(u, right, d, al)].to_numpy(float) for u in units])
            ix = {c: i for i, c in enumerate(per_unit.columns)}
            for met in COUNT_METRICS:
                res, by, drop = design.evaluate(count_stat(L[:, ix[met]] - R[:, ix[met]]), unit="count")
                emit(dict(**base, metric=met, mode="fixed", alpha=al, kind="count", weight="total"), res, by, drop,
                     dict(n_total=len(keys), n_two_class=n_two, n_left=len(keys), n_right=len(keys), n_common=len(keys),
                          n_error=0, left_value=float(L[:, ix[met]].sum()), right_value=float(R[:, ix[met]].sum())))
            for met, (num, den) in RATIO_METRICS.items():
                dl, dr = L[:, ix[den]], R[:, ix[den]]
                res, by, drop = design.evaluate(ratio_stat(L[:, ix[num]], dl, R[:, ix[num]], dr),
                                                complete=bool(dl.sum() > 0))
                emit(dict(**base, metric=met, mode="fixed", alpha=al, kind="ratio", weight="pooled_ratio"), res, by, drop,
                     dict(n_total=len(keys), n_two_class=n_two, n_left=len(keys), n_right=len(keys), n_common=len(keys),
                          n_error=0, left_value=float(ratio(L[:, ix[num]].sum(), dl.sum())),
                          right_value=float(ratio(R[:, ix[num]].sum(), dr.sum())), denominator=float(dl.sum())))
            if right == "N0" and mk_unit is not None:
                for met in MK_METRICS:
                    Lk = np.array([mk_unit.loc[(u, left, d, "method"), met] for u in units], float)
                    Rk = np.array([mk_unit.loc[(u, left, d, "ref"), met] for u in units], float)
                    res, by, drop = design.evaluate(count_stat(Lk - Rk), unit="count")
                    emit(dict(**base, metric="matchedK_" + met, mode="matched_K", alpha="0.1", kind="count",
                              weight="total"), res, by, drop,
                         dict(n_total=len(keys), n_two_class=n_two, n_left=len(keys), n_right=len(keys),
                              n_common=len(keys), n_error=0, left_value=float(Lk.sum()), right_value=float(Rk.sum())))
    return rows, drops


# ----------------------------------------------------------------------------- P paired / V rows
P_COUNT = ["added", "added_in_event", "wasted", "duplicate", "new_distinct_events", "new_distinct_short",
           "anchor_exact_lost"] + [f"{b}_E" for b in SUMBINS]
P_PAIRS = (("P", "P_same"), ("P", "P_count"), ("P", "P_all"), ("P", "N0"))


def p_paired(stage, scope, design, peaks, unit_col):
    """P against each control: count differences and the all-short exact-rate difference (pp, pooled events)."""
    rows, drops = [], []
    units = design.units
    pu = peaks.groupby([unit_col, "method"])[P_COUNT + [f"{b}_N" for b in SUMBINS] + ["short_E_N0"]].sum()

    def get(m, c):
        return np.array([pu.loc[(u, m), c] if (u, m) in pu.index else 0 for u in units], float)

    for left, right in P_PAIRS:
        if left not in set(peaks["method"]) or right not in set(peaks["method"]):
            continue
        for met in P_COUNT:
            res, by, drop = design.evaluate(count_stat(get(left, met) - get(right, met)), unit="count")
            rows.append(_prow(stage, scope, left, right, met, "count", res, get(left, met).sum(), get(right, met).sum()))
            drops += _pdrop(stage, scope, left, right, met, design, by, drop, "_count")
        num_l, num_r, den = get(left, "short_E"), get(right, "short_E"), get(left, "short_N")
        res, by, drop = design.evaluate(ratio_stat(num_l, den, num_r, den), complete=bool(den.sum() > 0))
        rows.append(_prow(stage, scope, left, right, "short_exact_rate", "ratio", res,
                          float(ratio(num_l.sum(), den.sum())), float(ratio(num_r.sum(), den.sum())), den.sum()))
        drops += _pdrop(stage, scope, left, right, "short_exact_rate", design, by, drop, "_pp")
    return rows, drops


INT_COLS = ("n_total", "n_two_class", "n_left", "n_right", "n_common", "n_error", "draws", "draws_valid", "n_groups",
            "n_groups_valid", "win", "tie", "loss", "removed_units")


def int_cols(df):
    """Integer bookkeeping columns stay integers in CSV (rows of other kinds leave them empty)."""
    for c in INT_COLS:
        if c in df:
            v = pd.to_numeric(df[c].replace("", np.nan))
            check(bool(((v % 1 == 0) | v.isna()).all()), "non-integer " + c)
            df[c] = v.astype("Int64")
    return df


def _prow(stage, scope, left, right, met, kind, res, lv, rv, den=None):
    unit = res.pop("unit")
    suf = "_pp" if unit == "pp" else "_count"
    rec = dict(stage=stage, scope=scope, task="P", direction="Bi", method=left, ref_method=right, metric=met,
               mode="fixed", alpha="0.1", kind=kind, unit=unit, left_value=lv, right_value=rv,
               denominator="" if den is None else float(den))
    for k in ("delta", "lo", "hi", "worst_delta", "drop_min"):
        rec[k + suf] = res.pop(k)
    rec.update(res)
    return rec


def _pdrop(stage, scope, left, right, met, design, by, drop, suf):
    return [dict(stage=stage, scope=scope, task="P", direction="Bi", method=left, ref_method=right, metric=met,
                 mode="fixed", alpha="0.1", removed=g, **{"group_delta" + suf: bv, "delta_after_removal" + suf: dv})
            for g, dv, bv in zip(design.groups, drop, by)]


def v_summary(veto):
    """V totals per set and the V decision ingredients (RETURN §3)."""
    if veto is None or not len(veto):
        return dict(status="NOT_AVAILABLE")
    cols = ["deleted", "deleted_FP", "deleted_true", "FP", "FP_N0", "outside", "outside_N0", "FN", "FN_N0",
            "lost_last_cover", "lost_exact"]
    t = veto.groupby("set")[cols].sum()
    out = {s: {c: int(t.loc[s, c]) for c in cols} for s in t.index}
    pr = out.get("protected")
    if pr is None:
        return dict(status="NOT_AVAILABLE", totals=out)
    check("ctrl" in out and pr["deleted"]==out["ctrl"]["deleted"],"unequal V deletion count")
    if pr["deleted"] == 0:
        return dict(status="NO_ACTION", totals=out)
    ct = out.get("ctrl", {})
    cond = {"FP_down": pr["FP"] < pr["FP_N0"], "outside_not_up": pr["outside"] <= pr["outside_N0"],
            "no_last_cover_lost": pr["lost_last_cover"] == 0, "no_exact_lost": pr["lost_exact"] == 0,
            "fewer_true_deleted_than_ctrl": bool(ct) and pr["deleted_true"] < ct.get("deleted_true", 0)}
    return dict(status="SAFE" if all(cond.values()) else "NOT_SAFE", conditions=cond, totals=out)


# ----------------------------------------------------------------------------- fixed questions
def fixed_stats(stage, fr_pairs, fr_q, fp_pairs, fp_q, design_fn):
    """SYNTH §2 summaries with base-within-family bootstrap and drop-one family (rows) + gate ingredients."""
    rows, res = [], {}

    def add(task, name, sub, col, scale, unit):
        units = sorted(sub["unit"].unique(), key=_unit_key)
        if not units:
            res[task, name] = None
            return
        groups = [sub[sub["unit"] == u]["family"].astype(str).iloc[0] for u in units]
        design = design_fn(units, groups)
        S = np.array([sub.loc[sub["unit"] == u, col].astype(float).sum() for u in units])
        n = np.array([int((sub["unit"] == u).sum()) for u in units])
        r, by, drop = design.evaluate(level_mean_stat(S, n, scale), unit=unit)
        res[task, name] = r
        rows.append(dict(stage=stage, task=task, quantity=name, n=int(n.sum()), n_units=len(units), **{
            k: r[k] for k in ("delta", "lo", "hi", "drop_min", "drop_min_group", "worst_group", "worst_delta",
                              "draws_valid")}, **{f"family_{g}": v for g, v in zip(design.groups, by)},
            **{f"drop_{g}": v for g, v in zip(design.groups, drop)}))

    if fr_pairs is not None and len(fr_pairs):
        for dname in ("extra", "missing"):
            sub = fr_pairs[fr_pairs["direction"] == dname]
            add("R", f"direction_score_{dname}", sub, "score", 1.0, "rate")
            add("R", f"mean_d_{dname}", sub, "d", 1.0, "d")
            add("R", f"both_correct_{dname}", sub, "both_correct", 1.0, "rate")
            for c in ("positive", "tie", "negative", "abstain_any", "fail_any", "both_definite"):
                rows.append(dict(stage=stage, task="R", quantity=f"{c}_{dname}", n=len(sub), delta=int(sub[c].sum())))
            bd = sub[sub["both_definite"] == 1]
            rows.append(dict(stage=stage, task="R", quantity=f"correct_among_both_definite_{dname}", n=len(bd),
                             delta=float(bd["both_correct"].mean()) if len(bd) else np.nan))
        q = fr_q
        pol = q[q["pollution"] == 1]
        rows.append(dict(stage=stage, task="R", quantity="pollution_false_strong_veto_rate", n=len(pol),
                         delta=float((pol["e"].astype(int) == -1).mean()) if len(pol) else np.nan))
        mq = q[q["pollution"] == 0]
        rows.append(dict(stage=stage, task="R", quantity="inconsistent_combination_share", n=len(mq),
                         delta=float((mq["inconsistent"].astype(str) == "1").mean()) if len(mq) else np.nan))
    if fp_pairs is not None and len(fp_pairs):
        add("P", "recovery_correct_add_rate", fp_pairs, "recovery_correct_add", 1.0, "rate")
        add("P", "persistent_wrong_add_rate", fp_pairs, "persistent_wrong_add", 1.0, "rate")
        fp_pairs = fp_pairs.assign(diff=fp_pairs["recovery_correct_add"] - fp_pairs["persistent_wrong_add"])
        add("P", "recovery_minus_persistent", fp_pairs, "diff", 1.0, "rate")
        add("P", "pair_success_rate", fp_pairs, "pair_success", 1.0, "rate")
        rows.append(dict(stage=stage, task="P", quantity="pair_success_count", n=len(fp_pairs),
                         delta=int(fp_pairs["pair_success"].sum())))
        for g, sub in fp_pairs.groupby("gap"):
            for c in ("recovery_correct_add", "persistent_wrong_add", "pair_success"):
                rows.append(dict(stage=stage, task="P", quantity=f"{c}_gap{g}", n=len(sub), delta=float(sub[c].mean())))
        for (kind, ver), sub in fp_q.groupby(["kind", "version"]):
            for cat, c in sub["category"].value_counts().items():
                rows.append(dict(stage=stage, task="P", quantity=f"category_{kind}_{ver}_{cat}", n=len(sub), delta=int(c)))
    return pd.DataFrame(rows), res


def _unit_key(u):
    a, b = str(u).split(":")
    return (int(a) if a.isdigit() else a, int(b) if b.isdigit() else b)


# ----------------------------------------------------------------------------- gates (SYNTH §4)
def tech_status(tech, task):
    """(ok, detail) for the precondition technical failure <= 2% per denominator (fixed, full sequence)."""
    t = tech[(tech["task"] == task) & tech["denominator"].isin(["fixed", "full_sequence"])]
    det = {r["denominator"]: dict(n=int(r["n_main"]), fail=int(r["tech_fail"]),
                                  rate=None if not int(r["n_main"]) else int(r["tech_fail"])/int(r["n_main"]))
           for r in t.to_dict("records")}
    ok = all(d in det and det[d]["n"] > 0 and det[d]["rate"] is not None and det[d]["rate"] <= TECH_LIMIT
             for d in ("fixed", "full_sequence"))
    zero = [d for d in ("fixed", "full_sequence") if d not in det or det[d]["n"] == 0]
    return ok, det, zero


def r_gate(P, fixed_res, risk_all, tech, issues):
    """SYNTH §4 R (point estimates, unrounded)."""
    c = {}
    for dname in ("extra", "missing"):
        s, m = fixed_res.get(("R", f"direction_score_{dname}")), fixed_res.get(("R", f"mean_d_{dname}"))
        c[f"direction_score_{dname}>0.5"] = dict(value=None if s is None else s["delta"], ok=bool(s and s["delta"] > 0.5))
        c[f"mean_d_{dname}>0"] = dict(value=None if m is None else m["delta"], ok=bool(m and m["delta"] > 0))
    vus = P.get(("R", "N0", "VUS-PR", "rank"))
    c["VUS_PR_R-N0>0"] = dict(value=vus and vus["delta_pp"], ok=bool(vus and vus["complete"] and vus["delta_pp"] > 0))
    for met, name, op in (("FP", "FP_R-N0<0", "lt"), ("outside", "outside_R-N0<=0", "le"), ("FN", "FN_R-N0<=0", "le")):
        r = P.get(("R", "N0", met, "fixed"))
        v = None if r is None else r["delta_count"]
        c[name] = dict(value=v, left=r and r["left_value"], right=r and r["right_value"],
                       ok=bool(r is not None and (v < 0 if op == "lt" else v <= 0)))
    insufficient = []
    for b in BINS:
        n = int(risk_all[f"{b}_N"]) if risk_all is not None else 0
        if n == 0:
            insufficient.append(b)
        for k, lab in (("C", "covered"), ("E", "exact")):
            r = P.get(("R", "N0", f"{b}_{k}", "fixed"))
            c[f"{b}_{lab}_not_down"] = dict(value=r and r["delta_count"], N=n,
                                            ok=bool(r is not None and n > 0 and r["delta_count"] >= 0))
    for ref in ("R_vit", "R_perm"):
        r = P.get(("R", ref, "VUS-PR", "rank"))
        c[f"VUS_PR_R-{ref}>0"] = dict(value=r and r["delta_pp"], ok=bool(r and r["complete"] and r["delta_pp"] > 0))
    incomplete=any(not P.get(("R",r,"VUS-PR","rank"),{}).get("complete") for r in ("N0","R_vit","R_perm"))
    return _gate("R", c, tech, insufficient, issues, incomplete)


def p_gate(fixed_res, fp_pairs, ceil_tot, peaks_tot, tech, issues):
    c = {}
    rc, pw = fixed_res.get(("P", "recovery_correct_add_rate")), fixed_res.get(("P", "persistent_wrong_add_rate"))
    c["recovery_correct>persistent_wrong"] = dict(value=None if rc is None or pw is None else [rc["delta"], pw["delta"]],
                                                   ok=bool(rc and pw and rc["delta"] > pw["delta"]))
    ns = int(fp_pairs["pair_success"].sum()) if fp_pairs is not None and len(fp_pairs) else 0
    c["pair_success>=1"] = dict(value=ns, ok=ns >= 1)
    insufficient = []
    if ceil_tot is None or peaks_tot is None:
        return _gate("P", c, tech, ["full_sequence_P_tables"], issues, True)
    budget = int(ceil_tot["after_budget"])
    pall = int(peaks_tot.loc["P_all", "short_E"]) if "P_all" in peaks_tot.index else None
    c["budget_ceiling>P_all_short_exact"] = dict(value=[budget, pall], ok=pall is not None and budget > pall)
    for ref in ("P_same", "P_count"):
        if ref not in peaks_tot.index or "P" not in peaks_tot.index:
            c[f"new_short_P>{ref}"] = dict(value=None, ok=False)
            continue
        a, b = int(peaks_tot.loc["P", "new_distinct_short"]), int(peaks_tot.loc[ref, "new_distinct_short"])
        c[f"new_short_P>{ref}"] = dict(value=[a, b], ok=a > b)
        a, b = int(peaks_tot.loc["P", "wasted"]), int(peaks_tot.loc[ref, "wasted"])
        c[f"wasted_P<={ref}"] = dict(value=[a, b], ok=a <= b)
    if int(ceil_tot["N"]) == 0:
        insufficient.append("short")
    return _gate("P", c, tech, insufficient, issues, False)


def _gate(task, c, tech, insufficient, issues, incomplete):
    ok_t, det, zero = tech_status(tech, task) if tech is not None else (False, {}, ["fixed", "full_sequence"])
    pre = dict(technical_failure=det, technical_ok=ok_t, invariant_issues=len(issues), zero_denominator=zero)
    failed = [k for k, v in c.items() if not v["ok"]]
    if incomplete or issues or (det and not ok_t and not zero):
        status = "INCOMPLETE"
    elif insufficient or zero:
        status = "INSUFFICIENT"
    else:
        status = "PASS" if not failed else f"STOP_{task}"
    return dict(task=task, status=status, passed=status == "PASS", conditions=c, failed=failed,
                missing_denominator=insufficient + zero, preconditions=pre,
                note=("technical failure > 2%: task cannot be adopted" if det and not ok_t and not zero else ""))


# ----------------------------------------------------------------------------- synthetic driver
def synth_roster(stage):
    man = ev.synth_manifest(stage)
    info = ev.read_csv(ev.stage_dirs(stage)["out"] / "series_info.csv")
    man = man.merge(info[["key", "w"]], on="key", how="left", validate="one_to_one")
    man["two_class"] = (man["variant"] != "T0").astype(int)
    man["fam_i"] = man["family"].map(lambda s: int(s) if str(s).isdigit() else s)
    man["base_i"] = man["base"].map(lambda s: int(s) if str(s).isdigit() else s)
    return man.sort_values(["fam_i", "base_i", "variant"]).reset_index(drop=True)


def synth_design(units_sorted, unit_group):
    fam = list(dict.fromkeys(unit_group))
    sizes = [sum(1 for g in unit_group if g == f) for f in fam]
    check(list(unit_group) == [f for f in fam for _ in range(sizes[fam.index(f)])], "units grouped by family")
    return Design(units_sorted, unit_group, weights_strata(sizes))


def _rd(p, name):
    f = p / name
    return ev.read_csv(f) if f.is_file() else None


def synth(stage):
    p = ev.stage_dirs(stage)
    o = p["out"]
    ev.side_unchanged(stage)
    roster = synth_roster(stage)
    units = list(dict.fromkeys(roster["unit"]))
    ugroup = [roster[roster["unit"] == u]["family"].iloc[0] for u in units]
    design = synth_design(units, ugroup)
    off = official_wide(_rd(o, "official.csv.gz"))
    off_all = off[off["subset"] == "all"]
    risk = _rd(o, "risk_file.csv.gz")
    mk = _rd(o, "matched_k_file.csv.gz")
    rs, per_unit = risk_sums(risk, roster, stage, "family", "unit")
    for c in ev.RISK_KEYS:
        mk[c] = pd.to_numeric(mk[c])
    mk2 = mk.drop(columns=["unit"], errors="ignore").merge(roster[["key", "unit"]], on="key")
    mk_unit = mk2.groupby(["unit", "method", "direction", "side"])[MK_METRICS + ["K", "K_zero"]].sum()
    file_metrics = [("rank", "", m) for m in RANK] + [("oracle", "", m) for m in ORACLE] + \
        [("fixed", "0.1", m) for m in FIXED]
    prs, drops = paired_scope(stage, "T", design, roster, off_all, per_unit, mk_unit, "unit", file_metrics)
    # R_near vs R_far on the same far subset (official rows only)
    far = off[(off["subset"] == "far") & (off.far_active.astype(str)=="1")]
    far_keys = sorted(set(far["key"]))
    if far_keys:
        fr = roster[roster["key"].isin(far_keys)].reset_index(drop=True)
        fd = design  # same base draws; bases without eligible files contribute zero weight
        a, b = paired_scope(stage, "T_far", fd, fr, far, None, None, "unit", [("rank", "", "VUS-PR"), ("rank", "", "AUC-PR")],
                            pairs=(("R_near", "R_far"),))
        prs += a
        drops += b
    metrics = pd.DataFrame(metric_rows(off_all, roster, stage, "family") +
                           author_rows(rs[rs["group"] != "ALL"], stage, list(dict.fromkeys(ugroup))) +
                           (metric_rows(far, roster[roster["key"].isin(far_keys)], stage + "_far", "family")
                            if far_keys else []))
    # P and V
    peaks, ceil, layer, veto = (_rd(o, f"{t}_file.csv.gz") for t in ("peaks", "ceiling", "layer", "veto"))
    p_rows, p_drops, peaks_tot, ceil_tot = [], [], None, None
    if peaks is not None and len(peaks):
        for c in P_COUNT + [f"{b}_N" for b in SUMBINS] + ["short_E_N0"]:
            peaks[c] = pd.to_numeric(peaks[c])
        p_rows, p_drops = p_paired(stage, "T", design, peaks, "unit")
        peaks_tot = peaks.groupby("method")[P_COUNT + ["short_N"]].sum()
    if ceil is not None and len(ceil):
        cc = ["N", "original", "after_budget", "all_candidates", "any_position", "covered"]
        for c in cc + ["P_new"]:
            ceil[c] = pd.to_numeric(ceil[c].replace("", np.nan))
        ceil_tot = ceil[ceil["bin"] == "short"][cc + ["P_new"]].sum()
    # fixed questions
    fr_q, fr_p, fp_q, fp_p = (_rd(o, n) for n in ("fixed_R_questions.csv", "fixed_R_pairs.csv",
                                                  "fixed_P_questions.csv", "fixed_P_pairs.csv"))
    fixed_tab, fixed_res = fixed_stats(stage, fr_p, fr_q, fp_p, fp_q, synth_design)
    tech = _rd(o, "tech.csv")
    errs = _rd(o, "errors.csv")
    issues = [] if errs is None else errs["detail"].tolist()
    Pd = {(r["method"], r["ref_method"], r["metric"], r["mode"]): r for r in prs
          if r["direction"] == "Bi" and r["scope"] == "T"}
    ra = rs[(rs["group"] == "ALL") & (rs["method"] == "R") & (rs["direction"] == "Bi") & (rs["alpha"] == "0.1")]
    g_r = r_gate(Pd, fixed_res, ra.iloc[0] if len(ra) else None, tech, [i for i in issues if not i.startswith("P")])
    g_p = p_gate(fixed_res, fp_p, ceil_tot, peaks_tot, tech, [i for i in issues if i.startswith("P")])
    v = v_summary(veto)
    g_p["single_candidate"] = single_candidate(ceil)
    for name, df in (("paired.csv", int_cols(pd.DataFrame(prs + p_rows))), ("drop_one.csv", int_cols(pd.DataFrame(drops + p_drops))),
                     ("metrics.csv", metrics), ("risk.csv", level_concat(rs, risk, stage)),
                     ("matched_k.csv", mk.assign(stage=stage)), ("counterfactual.csv", _cf(stage, fr_q, fr_p, fp_q, fp_p)),
                     ("fixed_summary.csv", fixed_tab)):
        ev.write_csv(df, o / ("pub_" + name))
    for t in ("rank_effects", "veto", "peaks", "ceiling", "layer", "events"):
        f = _rd(o, f"{t}_file.csv.gz")
        if f is not None:
            ev.write_csv(f.assign(stage=stage), o / f"pub_{t}.csv.gz")
    ev.write_csv(off.assign(stage=stage), o / "pub_series.csv.gz")
    ev.write_csv(strata(stage, rs, fixed_tab, layer, peaks, ceil), o / "pub_strata.csv")
    agg = dict(stage=stage, exploratory=stage != "confirm", R=g_r, P=g_p, V=v,
               seal_sha256=ev.seal_ok(stage)["seal_sha256"],
               far=dict(files=len(far_keys),questions=len(ev.queue_records(stage,"R_far")),
                        status="OK" if len(far_keys) and fr.two_class.sum() else "INSUFFICIENT"),
               fixed={f"{k[0]}:{k[1]}": v_ for k, v_ in fixed_res.items()},
               background=background_evidence(stage, fr_p, prs),
               bootstrap=dict(unit="base_within_family", seed=SYN_SEED, draws=DRAWS, percentiles=[2.5, 97.5],
                              method="linear", units=len(units), families=design.groups))
    ev.dump_json(ev.clean(agg), o / "agg.json")
    print("AGG_SYNTH", stage, "R", g_r["status"], "P", g_p["status"], "V", v["status"])
    return agg


def background_evidence(stage, fr_p, prs):
    """Descriptive, not a gate (RETURN §3, PROMPTS §4.3): a background-reading claim needs the fixed
    counterfactual effect (share of R pairs with d != 0) to exceed the B1/B2 order-swap effect (1 - agreement of
    VM's audit_swap, private/audit/<stage>/summary.json) and R_near > R_far on Bi VUS-PR over the same subset."""
    swap = None
    f = ev.work() / "private" / "audit" / stage / "summary.json"
    if f.is_file():
        s = json.loads(f.read_bytes()).get("R/audit_swap") or {}
        if s.get("compared"):
            swap = dict(compared=int(s["compared"]), change_rate=1 - s["agree"] / s["compared"],
                        sign_flip=int(s.get("sign_flip", 0)), errors=int(s.get("errors", 0)))
    cf = None
    if fr_p is not None and len(fr_p):
        d = pd.to_numeric(fr_p["d"])
        cf = dict(pairs=len(d), change_rate=float((d != 0).mean()))
    far = next((r for r in prs if r["scope"] == "T_far" and r["direction"] == "Bi" and r["metric"] == "VUS-PR"
                and r["method"] == "R_near" and r["ref_method"] == "R_far"), None)
    nf_ = None if far is None else dict(delta_pp=far["delta_pp"], lo_pp=far["lo_pp"], hi_pp=far["hi_pp"],
                                        complete=far["complete"], n_common=far["n_common"])
    missing = [n for n, v in (("audit_swap", swap), ("fixed_pairs", cf), ("near_far", nf_)) if v is None]
    ok = not missing and nf_["complete"] and nf_["delta_pp"] > 0 and swap["change_rate"] < cf["change_rate"]
    return dict(swap=swap, counterfactual=cf, near_minus_far=nf_, missing=missing, supports_background_claim=bool(ok),
                rule="counterfactual change rate > swap change rate and R_near - R_far Bi VUS-PR > 0 (point, complete)")


def single_candidate(ceil):
    """RETURN §3: if every sent P segment has a single candidate, P_same reproduces P and no selection claim is possible."""
    if ceil is None or not len(ceil) or "sent_single_candidate" not in ceil:
        return dict(sent=None, sent_single=None, only_single=None)
    c = ceil[ceil["bin"] == "short"]
    sent, single = int(pd.to_numeric(c["sent"]).sum()), int(pd.to_numeric(c["sent_single_candidate"]).sum())
    return dict(sent=sent, sent_single=single, only_single=bool(sent > 0 and single == sent))


def _cf(stage, fr_q, fr_p, fp_q, fp_p):
    """synth/counterfactual.csv: one row per fixed question (R: e, P: category) with its pair outcome."""
    parts = []
    if fr_q is not None:
        t = fr_q.copy()
        t.insert(0, "task", "R")
        if fr_p is not None and len(fr_p):
            m = pd.concat([fr_p.rename(columns={"qid_anomalous": "qid"})[["qid", "d", "score", "both_correct", "q_equal"]],
                           fr_p.rename(columns={"qid_reproduce": "qid"})[["qid", "d", "score", "both_correct", "q_equal"]]])
            t = t.merge(m, on="qid", how="left")
        parts.append(t)
    if fp_q is not None:
        t = fp_q.copy()
        t.insert(0, "task", "P")
        if fp_p is not None and len(fp_p):
            m = pd.concat([fp_p.rename(columns={"qid_recovery": "qid"})[["qid", "pair_success"]],
                           fp_p.rename(columns={"qid_persistent": "qid"})[["qid", "pair_success"]]])
            t = t.merge(m, on="qid", how="left")
        parts.append(t)
    out = pd.concat(parts, ignore_index=True, sort=False) if parts else pd.DataFrame()
    return out.assign(stage=stage) if len(out) else out


def strata(stage, rs, fixed_tab, layer, peaks, ceil):
    """synth/strata.csv: per family and per variant T0-T7 totals, fixed-question family values, P layer losses."""
    rows = []
    g = rs[(rs["method"].isin(["N0", "R"])) & (rs["alpha"] == "0.1")]
    for r in g.to_dict("records"):
        rows.append(dict(stage=stage, table="risk_by_family", group=r["group"], method=r["method"],
                         direction=r["direction"], **{k: r[k] for k in ("series", "FP", "outside", "FN", "missed_all",
                                                                       "one_C", "one_E", "two60_C", "two60_E",
                                                                       "long_C", "long_E", "one_N", "two60_N", "long_N")}))
    risk = ev.read_csv(ev.stage_dirs(stage)["out"] / "risk_file.csv.gz")
    risk = risk[risk["alpha"] == "0.1"]
    cols = ["FP", "outside", "FN", "missed_all", "one_N", "one_C", "one_E", "two60_N", "two60_C", "two60_E",
            "long_N", "long_C", "long_E"]
    for c in cols:
        risk[c] = pd.to_numeric(risk[c])
    for (v, m, d), t in risk.groupby(["variant", "method", "direction"]):
        rows.append(dict(stage=stage, table="risk_by_variant", group=v, method=m, direction=d, series=len(t),
                         **{c: int(t[c].sum()) for c in cols}))
    if layer is not None and len(layer):
        rows.extend(dict(r, table="P_layer_by_pair") for r in layer.to_dict("records"))
        lc = ["both_alarmed", "same_segment", "in_candidates", "sent", "chosen", "extra_exact", "duplicate_same_event"]
        for v, t in layer.groupby("variant"):
            rows.append(dict(stage=stage, table="P_layer_loss", group=v, method="P", direction="Bi", series=t.key.nunique(),
                             pairs=len(t), **{c: int(pd.to_numeric(t[c]).sum()) for c in lc}))
    if peaks is not None and len(peaks):
        for (v, m), t in peaks.groupby(["variant", "method"]):
            rows.append(dict(stage=stage, table="P_by_variant", group=v, method=m, direction="Bi", series=len(t),
                             **{c: int(pd.to_numeric(t[c]).sum()) for c in P_COUNT}))
    if ceil is not None and len(ceil):
        for (v, b), t in ceil.groupby(["variant", "bin"]):
            rows.append(dict(stage=stage, table="P_ceiling_by_variant", group=v, method=b, direction="Bi",
                             series=len(t), **{c: float(pd.to_numeric(t[c]).sum()) for c in
                                               ("N", "original", "P_new", "after_budget", "all_candidates",
                                                "any_position", "covered")}))
    for r in ev.read_csv(ev.stage_dirs(stage)["out"]/"tech.csv").to_dict("records"):
        rows.append(dict(r,table="technical_failure"))
    for r in fixed_tab.to_dict("records"):
        rows.append(dict(r,table="fixed_summary"))
        for k, v in r.items():
            if pd.notna(v) and k.startswith(("family_", "drop_")) and k != "drop_min_group" and k != "drop_min":
                rows.append(dict(stage=stage, table="fixed_" + ("by_family" if k.startswith("family_") else "drop_family"),
                                 group=k.split("_", 1)[1], method=r["task"], direction=r["quantity"], value=v))
    return pd.DataFrame(rows)


def level_concat(rs, risk, stage):
    f = risk.copy()
    f.insert(0, "level", "file")
    g = rs.copy()
    g.insert(0, "level", np.where(g["group"] == "ALL", "ALL", "group"))
    out = pd.concat([g, f], ignore_index=True, sort=False)
    out["stage"] = stage
    return out


# ----------------------------------------------------------------------------- release (confirm -> U)
def release():
    W = ev.work()
    agg = W / "private" / "eval" / "confirm" / "agg.json"
    check(agg.is_file(), "confirm synthetic evaluation missing")
    a = json.loads(agg.read_bytes())
    fz = W / "public" / "freeze.json"
    check(a["stage"]=="confirm" and not a["exploratory"] and a["seal_sha256"]==ev.side_unchanged("confirm")["seal_sha256"],
          "invalid confirm receipt")
    check(ev.sha_file(fz)==(W/"private"/"freeze.sha256").read_text().split()[0],"freeze digest mismatch")
    import subprocess
    subprocess.run([sys.executable,"-B",str(HERE/"vfreeze.py"),"verify"],check=True)
    check(not (agg.parent.parent/"release.json").exists(),"already released")
    rec = dict(utc=ev.utc(), R_released=a["R"]["status"] == "PASS", P_released=a["P"]["status"] == "PASS",
               V_released=a["R"]["status"] == "PASS", R_status=a["R"]["status"], P_status=a["P"]["status"],
               confirm_agg_sha256=ev.sha_file(agg), freeze_sha256=ev.sha_file(fz) if fz.is_file() else None,
               seal_confirm_sha256=ev.sha_file(W / "private" / "pred" / "confirm" / "SEAL.json"),
               rule="SYNTH §4: U runs only for tasks whose confirm gate is PASS; V only with R")
    ev.dump_json(rec, W / "private" / "eval" / "release.json")
    print("RELEASE", {k: rec[k] for k in ("R_status", "P_status")})
    return rec


# ----------------------------------------------------------------------------- U decision (RETURN §3)
def u_decision(prs, risk_tot, p_rows, veto, released, roster):
    """prs: R paired rows (all scopes); risk_tot: {scope: R/N0 Bi 0.1 ALL totals}; p_rows: P paired rows."""
    out = {}
    if released.get("R"):
        P = {(r["scope"], r["method"], r["ref_method"], r["metric"], r["mode"]): r for r in prs if r["direction"] == "Bi"}
        J = {}
        for s in ("U350", "U279"):
            j = {}
            for name, met, mode in (("VUS_PR", "VUS-PR", "rank"), ("author_F1max", "author_F1max", "max")):
                r = P.get((s, "R", "N0", met, mode))
                j[name] = None if r is None else {k: r[k] for k in ("delta_pp", "lo_pp", "hi_pp", "drop_min_pp",
                                                                     "drop_min_group", "complete", "positive",
                                                                     "draws_valid", "n_common", "n_two_class")}
            g = lambda met, mode="fixed": P.get((s, "R", "N0", met, mode))
            prot = {"FP<0": g("FP")["delta_count"] < 0, "matchedK_FP<0": g("matchedK_FP", "matched_K")["delta_count"] < 0,
                    "outside<=0": g("outside")["delta_count"] <= 0, "FN<=0": g("FN")["delta_count"] <= 0,
                    "missed_all<=0": g("missed_all")["delta_count"] <= 0}
            for b in BINS:
                prot[f"{b}_C>=0"] = g(f"{b}_C")["delta_count"] >= 0
                prot[f"{b}_E>=0"] = g(f"{b}_E")["delta_count"] >= 0
            j["protection"] = dict(items={k: bool(v) for k, v in prot.items()}, ok=all(prot.values()),
                                   zero_bins=[b for b in BINS if int(risk_tot[s][f"{b}_N"]) == 0])
            for ref in ("R_vit", "R_perm"):
                r = P.get((s, "R", ref, "VUS-PR", "rank"))
                j[f"VUS_PR_over_{ref}"] = None if r is None else dict(delta_pp=r["delta_pp"], ok=bool(r["complete"] and r["delta_pp"] > 0),
                                                                       complete=r["complete"])
            j["pairing_warning"] = bool(g("author_F1max","max")["delta_pp"]>0 and g("match_F1max","max")["delta_pp"]<0)
            j["protection"]["counts"]={met:dict(R=r["left_value"],N0=r["right_value"]) for met in COUNT_METRICS+["matchedK_FP"]
                                       for r in [g(met,"matched_K" if met=="matchedK_FP" else "fixed")]}
            J[s] = j
        stable = {k: all(J[s][k] and J[s][k]["positive"] for s in ("U350", "U279")) for k in ("VUS_PR", "author_F1max")}
        complete = all(J[s][k] and J[s][k]["complete"] for s in ("U350", "U279") for k in ("VUS_PR", "author_F1max"))
        prot_ok = all(J[s]["protection"]["ok"] for s in ("U350", "U279"))
        above = all(J[s][f"VUS_PR_over_{r}"] and J[s][f"VUS_PR_over_{r}"]["ok"] for s in ("U350", "U279")
                    for r in ("R_vit", "R_perm"))
        zero = any(J[s]["protection"]["zero_bins"] for s in ("U350", "U279"))
        complete=complete and all(J[s]["VUS_PR_over_"+r] and J[s]["VUS_PR_over_"+r]["complete"]
                                  for s in ("U350","U279") for r in ("R_vit","R_perm"))
        if not complete:
            st = "INCOMPLETE"
        elif zero:
            st = "INSUFFICIENT"
        elif stable["VUS_PR"] and stable["author_F1max"] and prot_ok and above:
            st = "KEEP_R"
        else:
            st = "HOLD_R"
        passed = [k for k, v in stable.items() if v] + (["protection"] if prot_ok else []) + \
            (["above_R_vit_and_R_perm"] if above else [])
        out["R"] = dict(status=st, stable_double_win=stable["VUS_PR"] and stable["author_F1max"], stable=stable,
                        protection_ok=prot_ok, above_controls=above, passed_items=passed, scopes=J)
        v={s:v_summary(veto[veto.key.isin(roster.loc[roster[s]==1,"key"])]) for s in ("U350","U279","U281")}
        statuses={v[s]["status"] for s in ("U350","U279")}
        out["V"]=dict(status="NO_ACTION" if statuses=={"NO_ACTION"} else "SAFE" if statuses=={"SAFE"} else "NOT_SAFE",scopes=v)
    else:
        out["R"] = dict(status="NOT_RUN")
        out["V"] = dict(status="NOT_RUN")
    if released.get("P"):
        Pp = {(r["scope"], r["ref_method"], r["metric"]): r for r in p_rows}
        J = {}
        for s in ("U350", "U279"):
            j = {}
            for ref in ("P_same", "P_count"):
                r = Pp.get((s, ref, "short_exact_rate"))
                one, two = Pp.get((s, ref, "one_E")), Pp.get((s, ref, "two60_E"))
                wst = Pp.get((s, ref, "wasted"))
                j[ref] = dict(rate_delta_pp=r and r["delta_pp"], lo_pp=r and r["lo_pp"], drop_min_pp=r and r["drop_min_pp"],
                              stable=bool(r and r["positive"]), hi_pp=r and r["hi_pp"], denominator=r and r["denominator"],
                              draws_valid=r and r["draws_valid"],worst_drop=r and r["drop_min_group"],
                              one_not_lower=bool(one and one["delta_count"] >= 0),
                              two60_not_lower=bool(two and two["delta_count"] >= 0),
                              wasted_not_more=bool(wst and wst["delta_count"] <= 0))
            lng = Pp.get((s, "N0", "long_E"))
            anchor = Pp.get((s, "N0", "anchor_exact_lost"))
            j["long_not_below_N0"] = bool(lng is not None and lng["delta_count"] >= 0)
            j["original_exact_zero_loss"] = bool(anchor is not None and anchor["left_value"] == 0)
            j["ok"] = all(j[ref][k] for ref in ("P_same", "P_count") for k in
                          ("stable", "one_not_lower", "two60_not_lower", "wasted_not_more")) and \
                j["long_not_below_N0"] and j["original_exact_zero_loss"]
            j["zero_bins"]=[b for b in BINS if not risk_tot[s][b+"_N"]]
            J[s] = j
        pst="INSUFFICIENT" if any(j["zero_bins"] for j in J.values()) else "KEEP_P" if all(j["ok"] for j in J.values()) else "HOLD_P"
        out["P"] = dict(status=pst, scopes=J,
                        P_all={s: {m: Pp.get((s, "P_all", m), {}).get("right_value") for m in
                                   ("added", "new_distinct_short", "wasted")} for s in ("U350", "U279")})
    else:
        out["P"] = dict(status="NOT_RUN")
    return out


ALWAYS_NOT = ["the VLM outputs exact time coordinates (coordinates come from the host lookup)",
              "U is unseen data or an independent second validation (U was previously exposed)",
              "the original N0 or the pure CLIP results are replaced"]


def claims(final, conf, U):
    """RETURN §3 wording limits per task, derived only from the recorded statuses (no new statistics)."""
    out = dict(system="N0 + local VLM hybrid; the model sees extra high-resolution line plots", always_not=ALWAYS_NOT)
    R = (U or {}).get("R") or {}
    bg = (conf or {}).get("background") or {}
    r = dict(status=final["R"], may_claim=[], may_not_claim=[])
    if final["R"] == "KEEP_R":
        r["may_claim"].append("R Bi beats N0 Bi on VUS-PR and author F1-max (stable in U350 and U279), passes the "
                              "actual-risk protection and has higher VUS-PR than R_vit and R_perm")
    elif final["R"] == "HOLD_R":
        r["may_claim"].append("only the listed passed items: " + (", ".join(R.get("passed_items", [])) or "none"))
        if R.get("stable_double_win") and not R.get("above_controls"):
            r["may_not_claim"].append("advantage over the cheaper R_vit / R_perm controls")
        if not R.get("protection_ok"):
            r["may_not_claim"].append("that every original hit is kept (aggregate totals do not show this)")
    elif final["R"].startswith("STOP"):
        r["may_not_claim"].append("any U or V result for R (synthetic gate did not pass: " +
                                  ", ".join((conf or {}).get("R", {}).get("failed", [])) + ")")
    else:
        r["may_not_claim"].append(f"any R result ({final['R']})")
    if not bg.get("supports_background_claim") or final["R"] != "KEEP_R":
        r["may_not_claim"].append("that the model reads the background (needs fixed counterfactual, far-reference and "
                                  "order-swap evidence; a win over N0 alone does not show it)")
    v = dict(status=final["V"], may_claim=[], may_not_claim=["a new VUS-PR or F1-max, more coverage, deployment "
                                                             "authorisation, or a substitute for R"])
    if final["V"] == "SAFE":
        v["may_claim"].append("whole-segment veto at N0 Bi 0.1 removed FP without losing last cover or exact hits and "
                              "deleted fewer true alarms than the equal-count ViT deletion")
    p = dict(status=final["P"], may_claim=[], may_not_claim=["changes of coverage, whole-segment FP, F1 or ranking",
                                                             "that several marks split an alarm into several segments"])
    Pd = (U or {}).get("P") or {}
    single = [s for s, x in (Pd.get("single_candidate") or {}).items() if x.get("only_single")]
    if final["P"] == "KEEP_P":
        p["may_claim"].append("more distinct short events exactly marked than P_same and P_count at the same number "
                              "of added marks, with no anchor exact loss")
    if single:
        p["may_not_claim"].append("selection ability beyond pure ViT in " + ", ".join(single) +
                                  " (only single-candidate segments were sent; P_same reproduces them)")
    if "scopes" in Pd and not all(Pd["scopes"][s]["P_count"]["stable"] for s in ("U350", "U279")):
        p["may_not_claim"].append("an improvement beyond simply adding marks (not stable against P_count)")
    out.update(R=r, V=v, P=p)
    return out


def decide():
    """public/decision.json from whatever exists: dev (exploratory), confirm gates, release, U decisions."""
    W = ev.work()
    E = W / "private" / "eval"
    res = dict(id="vlm-parallel-v1", utc=ev.utc(), missing=[], warnings=[])
    syn = {s: (json.loads((E / s / "agg.json").read_bytes()) if (E / s / "agg.json").is_file() else None)
           for s in ("dev", "confirm")}
    res["synthetic_dev"] = None if syn["dev"] is None else dict(exploratory=True, R=syn["dev"]["R"], P=syn["dev"]["P"],
                                                                V=syn["dev"]["V"])
    conf = syn["confirm"]
    if conf is None:
        res["missing"].append("confirm synthetic evaluation")
    res["confirm"] = None if conf is None else dict(R=conf["R"], P=conf["P"], V=conf["V"])
    rel = E / "release.json"
    res["release"] = json.loads(rel.read_bytes()) if rel.is_file() else None
    u = E / "U" / "agg.json"
    U = json.loads(u.read_bytes()) if u.is_file() else None
    res["U"] = None if U is None else U.get("decision")
    final = {}
    for task in ("R", "P"):
        if conf is None:
            final[task] = "INCOMPLETE"
            continue
        st = conf[task]["status"]
        if st != "PASS":
            final[task] = st                       # STOP_R / STOP_P / INCOMPLETE / INSUFFICIENT
        elif U is None:
            final[task] = "INCOMPLETE"
            res["missing"].append(f"U {task} scoring")
        else:
            final[task] = U["decision"][task]["status"]
    final["V"] = ("NOT_RUN" if final["R"] in ("STOP_R",) or U is None else U["decision"]["V"]["status"])
    res["decision"] = final
    res["claims"] = claims(final, conf, res["U"])
    ev.dump_json(ev.clean(res), W / "public" / "decision.json")
    print("DECISION", final)
    return res


# ----------------------------------------------------------------------------- export (public/)
SYN_ROOT = {"series.csv.gz": "pub_series.csv.gz", "metrics.csv": "pub_metrics.csv", "risk.csv": "pub_risk.csv",
            "events.csv.gz": "pub_events.csv.gz", "rank_effects.csv": "pub_rank_effects.csv.gz",
            "matched_k.csv": "pub_matched_k.csv", "veto.csv": "pub_veto.csv.gz", "peaks.csv": "pub_peaks.csv.gz",
            "ceiling.csv": "pub_ceiling.csv.gz", "paired.csv": "pub_paired.csv", "drop_one.csv": "pub_drop_one.csv"}


def export():
    """Root tables carry a stage column (dev, confirm, U); synth/{manifest,counterfactual,strata}.csv."""
    W = ev.work()
    pub = W / "public"
    stages = [s for s in ("dev", "confirm", "U") if (W / "private" / "eval" / s / "agg.json").is_file()]
    check(stages, "nothing aggregated")
    for name, src in SYN_ROOT.items():
        frames = []
        for s in stages:
            f = W / "private" / "eval" / s / src
            if f.is_file():
                t = ev.read_csv(f)
                if "stage" not in t:
                    t.insert(0, "stage", s)
                frames.append(t)
        if frames:
            ev.write_csv(pd.concat(frames, ignore_index=True, sort=False), pub / name)
    syn = [s for s in stages if s != "U"]
    for name, src in (("counterfactual.csv", "pub_counterfactual.csv"), ("strata.csv", "pub_strata.csv")):
        frames = [ev.read_csv(W / "private" / "eval" / s / src) for s in syn if (W / "private" / "eval" / s / src).is_file()]
        if frames:
            ev.write_csv(pd.concat(frames, ignore_index=True, sort=False), pub / "synth" / name)
    for target,subset in (("synth/fixed_summary.csv",syn),("tech.csv",stages)):
        src="pub_fixed_summary.csv" if subset is syn else "tech.csv"
        tabs=[ev.read_csv(W/"private"/"eval"/s/src) for s in subset if (W/"private"/"eval"/s/src).exists()]
        if tabs: ev.write_csv(pd.concat(tabs,ignore_index=True),pub/target)
    if syn:
        man = [ev.read_csv(W / "private" / "synth" / s / "manifest.csv").assign(root=6211101 if s=="dev" else 6211102) for s in syn if (W/"private"/"synth"/s/"manifest.csv").exists()]
        if man: ev.write_csv(pd.concat(man, ignore_index=True).drop(columns=["array_sha256"], errors="ignore"),
                     pub / "synth" / "manifest.csv")
    print("EXPORT", stages)


def main():
    if not __debug__:
        raise RuntimeError("run without -O")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("synth", "release", "u", "decide", "export"))
    ap.add_argument("--tasks",choices=("R","P","R,P"))
    ap.add_argument("--stage", choices=("dev", "confirm"))
    a = ap.parse_args()
    os.umask(0o077)
    if a.cmd == "synth":
        synth(a.stage)
    elif a.cmd == "release":
        release()
    elif a.cmd == "u":
        ev.stage_tasks("U",a.tasks)
        import veval_u
        veval_u.aggregate_u()
    elif a.cmd == "decide":
        decide()
    else:
        export()


if __name__ == "__main__":
    main()

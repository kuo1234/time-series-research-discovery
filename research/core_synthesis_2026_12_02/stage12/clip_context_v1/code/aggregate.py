"""clip_context_v1 aggregation: tables, paired cluster bootstrap, drop-one, gates, decision.json (agent C).

aggregate.py synth --stage {dev,confirm}   -> public/synth/... (stage column), private/eval/<stage>/agg.json
aggregate.py u                             -> public/u/...
aggregate.py decide                        -> public/decision.json (reads the agg.json files that exist)

Statistic engine: every paired quantity is a function stat(W) of a unit-weight matrix W[draws, units]
(W = ones for the point value). Units are bases (synthetic, resampled within family) or datasets (U).
Bootstrap, drop-one-group and per-group values all reuse the same function.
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
import evaluate as ev
from evaluate import ALPHAS, BINS, DIRS, METHODS, PAIRS, SUMBINS, check

DRAWS = 10000
U_SEED = 4218402
SYN_SEED = 6122103
RANK = ["AUC-PR", "AUC-ROC", "VUS-PR", "VUS-ROC"]
ORACLE = ["Standard-F1", "PA-F1", "Event-based-F1", "R-based-F1", "Affiliation-F"]
FIXED = ORACLE + ["VUS-Recall", "VUS-Precision", "VUS-F"]
PROBLEMS = ["NO_CURVE", "NO_POSITIVE", "NO_NEGATIVE", "UNDEFINED", "ERROR"]
ALPHA_ORDER = {a: i for i, a in enumerate(ALPHAS)}


# ----------------------------------------------------------------------------- weights
def weights_u(n_groups, seed=U_SEED, draws=DRAWS):
    """Dataset-cluster bootstrap: Generator(PCG64(seed)) reset per scope, integers(Gn, size=(draws, Gn))."""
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
    """Units, groups (drop-one / author F1 groups) and the bootstrap matrix of one scope."""

    def __init__(self, units, unit_group, W):
        self.units = list(units)
        self.unit_group = np.asarray(unit_group, dtype=object)
        self.groups = list(dict.fromkeys(self.unit_group))
        self.W = W
        U = len(self.units)
        check(W.shape[1] == U, "bootstrap width")
        self.one = np.ones((1, U))
        self.G = np.array([[g == x for x in self.unit_group] for g in self.groups], dtype=float)  # [G, U]
        self.drop = 1.0 - self.G
        self.n_units_g = self.G.sum(1)

    def evaluate(self, stat, complete=True, unit="pp"):
        point = float(stat(self.one)[0])
        boot = stat(self.W)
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
                               and res["draws_valid"] == len(boot))
        return res, by, drop


# ----------------------------------------------------------------------------- statistics
def file_mean_stat(S, n):
    """100 * sum(m_g S_g) / sum(m_g n_g): S = per-unit sum of file differences, n = per-unit file count."""
    S, n = np.asarray(S, float), np.asarray(n, float)
    return lambda W: 100 * ratio(W @ S, W @ n)


def level_mean_stat(S, n, scale=100.0):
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
    """Equal-group author F1 for each weight row.

    counts[u, alpha, 3] (TP, FP, FN) per unit. Per group the weighted counts are summed per alpha,
    F1 = 2TP/(2TP+FP+FN) (0 when the denominator is 0), mode 'max' takes the max over the three alphas
    per group, mode '0.1' keeps alpha 0.1. Groups are averaged with weight sum(W in group)/n_units_in_group,
    i.e. equal datasets (U: = m_g) or equal families (synthetic, stratified draws).
    """
    gw = W[:, None, :] * G[None, :, :]                                  # [D, G, U]
    c = np.einsum("dgu,uak->dgak", gw, counts)                          # [D, G, A, 3]
    f1, _ = f1_from(c[..., 0], c[..., 1], c[..., 2])                    # [D, G, A]
    val = f1.max(axis=2) if mode == "max" else f1[..., ALPHA_ORDER[mode]]
    mass = (W @ G.T) / n_units_g[None, :]                               # [D, G]
    return ratio((mass * val).sum(1), mass.sum(1))


def author_stat(cL, cR, design, mode):
    G, n = design.G, design.n_units_g

    def stat(W):
        return 100 * (author_value(W, cL, G, n, mode) - author_value(W, cR, G, n, mode))
    return stat


# ----------------------------------------------------------------------------- tables
def official_wide(off):
    """{(method, direction, mode, alpha, metric): Series(value by key)}, plus status frame."""
    off = off.copy()
    off["alpha"] = off["alpha"].fillna("").astype(str).replace({"nan": ""})
    off["value"] = pd.to_numeric(off["value"], errors="coerce")
    return off


def metric_rows(off, roster, scope, groups_col):
    """Equal-file means per scope x group for all 33 official cells (denominator = all files in group)."""
    rows = []
    rost = roster.set_index("key")
    tw = rost["two_class"].astype(bool)
    for g, keys in [("ALL", list(roster["key"]))] + list(roster.groupby(groups_col)["key"].apply(list).items()):
        sub = off[off["key"].isin(keys)]
        for (m, d, mode, al, met), t in sub.groupby(["method", "direction", "mode", "alpha", "metric"], sort=False):
            v = t["value"]
            st = t["status"]
            nvalid = int(v.notna().sum())
            ok_all = nvalid == int(tw[keys].sum())
            val = float(v.mean()) if nvalid else np.nan
            rows.append(dict(scope=scope, group=g, method=m, direction=d, mode=mode, alpha=al, metric=met,
                             weight="equal_file", value=val if ok_all else np.nan,
                             value_valid_subset=val, n_total=len(keys), n_two_class=int(tw[keys].sum()),
                             n_valid=nvalid, n_missing=len(keys) - nvalid,
                             **{p: int((st == p).sum()) for p in PROBLEMS},
                             selected_alpha="", ties="", null_reason="" if ok_all else "incomplete_denominator"))
    return rows


def author_rows(risk_sum, scope, groups):
    """Author / one-to-one F1 per group per alpha, per-group max over alphas, equal-group mean."""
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
            for al in ALPHAS:    # fixed alpha, equal-group mean (0.1 is the reported one; all three for replay)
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
    """Group and ALL totals plus derived rates. Also per-unit totals for the engine."""
    r = risk.drop(columns=[c for c in (groups_col, unit_col, "group") if c in risk]).merge(
        roster[["key", groups_col, unit_col]], on="key", how="inner", validate="many_to_one")
    r = r.rename(columns={groups_col: "group"})
    r["series"] = 1
    cols = SUM_COLS + ["series"]
    g = r.groupby(["group", "method", "direction", "alpha"], sort=False)[cols].sum().reset_index()
    a = r.groupby(["method", "direction", "alpha"], sort=False)[cols].sum().reset_index().assign(group="ALL")
    out = pd.concat([a, g], ignore_index=True)
    out.insert(0, "scope", scope)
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


# ----------------------------------------------------------------------------- paired
COUNT_METRICS = ["FP", "outside", "FN", "missed_all", "empty", "alerts", "pulses_hit", "pure_normal_alerted"] + \
    [f"{b}_{c}" for b in SUMBINS for c in ("C", "E")]
RATIO_METRICS = {"FPR": ("outside", "normal_points"), "pulse_hit_rate": ("pulses_hit", "pulses_N")}
RATIO_METRICS.update({f"{b}_cover_rate": (f"{b}_C", f"{b}_N") for b in SUMBINS})
RATIO_METRICS.update({f"{b}_exact_rate": (f"{b}_E", f"{b}_N") for b in SUMBINS})
MK_METRICS = ["FP", "outside", "FN"] + [f"{b}_{c}" for b in SUMBINS for c in ("C", "E")]


def paired_scope(stage, scope, design, roster, off, per_unit, mk_unit, unit_col, file_metrics, author_ok=True):
    """All paired rows (left - right) of one scope. Returns (rows, drop rows)."""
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

    for d in DIRS:
        for left, right in PAIRS:
            base = dict(direction=d, method=left, ref_method=right)
            # official metrics, equal-file over two-class files
            for mode, al, met in file_metrics:
                cell = off[(off["direction"] == d) & (off["mode"] == mode) & (off["alpha"] == al) & (off["metric"] == met)]
                vl = cell[cell["method"] == left].set_index("key")["value"].reindex(keys)
                vr = cell[cell["method"] == right].set_index("key")["value"].reindex(keys)
                st = cell[cell["method"].isin([left, right])]
                n_err = int((st["status"] == "ERROR").sum())
                diff = vl - vr
                common = diff.notna()
                S = np.array([diff[common & (ukey == u)].sum() for u in units])
                n = np.array([int((common & (ukey == u)).sum()) for u in units])
                complete = int(common.sum()) == n_two and n_err == 0 and int(vl.notna().sum()) == n_two
                res, by, drop = design.evaluate(file_mean_stat(S, n), complete=complete)
                emit(dict(**base, metric=met, mode=mode, alpha=al, kind="file_mean", weight="equal_file"), res, by, drop,
                     dict(n_total=len(keys), n_two_class=n_two, n_left=int(vl.notna().sum()),
                          n_right=int(vr.notna().sum()), n_common=int(common.sum()), n_error=n_err,
                          left_value=float(vl[common].mean()) if common.any() else np.nan,
                          right_value=float(vr[common].mean()) if common.any() else np.nan))
            # author / one-to-one F1 (counts per unit x alpha)
            if author_ok:
                for name, cols in (("author_F1", ("TP", "FP", "FN")), ("match_F1", ("tp11", "fp11", "fn11"))):
                    cnt = {m: np.stack([np.stack([per_unit.loc[(u, m, d, al), list(cols)].to_numpy(float)
                                                  for al in ALPHAS]) for u in units]) for m in (left, right)}
                    for mode in ("max", "0.1"):
                        res, by, drop = design.evaluate(author_stat(cnt[left], cnt[right], design, mode))
                        lv = author_value(design.one, cnt[left], design.G, design.n_units_g, mode)[0]
                        rv = author_value(design.one, cnt[right], design.G, design.n_units_g, mode)[0]
                        emit(dict(**base, metric=name + ("max" if mode == "max" else ""), mode="max" if mode == "max" else "fixed",
                                  alpha="" if mode == "max" else "0.1", kind="author", weight="equal_group"), res, by, drop,
                             dict(n_total=len(keys), n_two_class=n_two, n_left=len(keys), n_right=len(keys),
                                  n_common=len(keys), n_error=0, left_value=lv, right_value=rv))
            # fixed alpha 0.1 risk and localisation totals, plus rates
            for al in ("0.1",):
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
                              right_value=float(ratio(R[:, ix[num]].sum(), dr.sum())),
                              denominator=float(dl.sum())))
            # matched K (only against N0; each pairing has its own K)
            if right == "N0" and mk_unit is not None:
                for met in MK_METRICS:
                    L = np.array([mk_unit.loc[(u, left, d, "method"), met] for u in units], float)
                    R = np.array([mk_unit.loc[(u, left, d, "ref"), met] for u in units], float)
                    res, by, drop = design.evaluate(count_stat(L - R), unit="count")
                    emit(dict(**base, metric="matchedK_" + met, mode="matched_K", alpha="0.1", kind="count", weight="total"),
                         res, by, drop, dict(n_total=len(keys), n_two_class=n_two, n_left=len(keys), n_right=len(keys),
                                             n_common=len(keys), n_error=0, left_value=float(L.sum()),
                                             right_value=float(R.sum())))
    return rows, drops


# ----------------------------------------------------------------------------- gates
def _base_mean(t, col):
    """Within base: equal-weight mean over background x width cells (v1 rule), per method x layer."""
    cell = t.groupby(["unit", "family", "method", "layer", "background", "width"])[col].mean().reset_index()
    return cell.groupby(["unit", "family", "method", "layer"])[col].mean().reset_index()


def m_gate(mech, design_fn):
    """SYNTH §1 M gate, version v1.1 (see evaluate.M_GATE_DEFINITION). Per direction: acc_C > 0.5,
    mean(std delta_C - std delta_G) > 0, mean(std delta_C - std delta_S) > 0. v1 accuracy comparisons are kept
    as v1_reference (not gating)."""
    mech, scales = ev.std_margins(mech)
    out = {}
    tables = []
    for direction in ("extra", "missing"):
        t = mech[mech["direction"] == direction]
        per = _base_mean(t, "score")
        per_std = _base_mean(t[t["layer"] == "new"], "delta_std")
        units = sorted(per["unit"].unique(), key=lambda u: tuple(int(x) for x in u.split(":")))
        unit_group = [per[per["unit"] == u]["family"].iloc[0] for u in units]
        design = design_fn(units, unit_group)
        val = {(m, l): per[(per["method"] == m) & (per["layer"] == l)].set_index("unit")["score"].reindex(units).to_numpy()
               for m, l in per[["method", "layer"]].drop_duplicates().itertuples(index=False)}
        std = {m: per_std[per_std["method"] == m].set_index("unit")["delta_std"].reindex(units).to_numpy()
               for m in ev.STD_METHODS}
        check(all(np.isfinite(v).all() for v in std.values()), "standardised margin missing for a base")
        ones = np.ones(len(units))
        res = {}

        def keep(name, a, scale, unit, role):
            r, by, drop = design.evaluate(level_mean_stat(a, ones, scale), unit=unit)
            r["role"] = role
            res[name] = r
            return by, drop
        # v1.1 gate and report quantities (unit: multiples of the split scale s_m)
        for L, m in (("C", "ctx_flank"), ("G", "ctx_center"), ("S", "ctx_swap")):
            keep("std_delta_" + L, std[m], 1.0, "std", "v1.1_report")
        for name, (x, y) in {"std_C-G": ("ctx_flank", "ctx_center"), "std_C-S": ("ctx_flank", "ctx_swap")}.items():
            by, drop = keep(name, std[x] - std[y], 1.0, "std", "v1.1_gate")
            for g, dv, bv in zip(design.groups, drop, by):
                tables.append(dict(direction=direction, comparison=name, unit="std", removed_family=g,
                                   family_delta=bv, delta_after_removal=dv))
        # accuracies (acc_C gates in both versions); the rest is v1_reference
        for name, a_ in {"C": ("ctx_flank", "new"), "G": ("ctx_center", "new"), "S": ("ctx_swap", "new"),
                         "N0": ("N0", "P"), "C_mixed": ("ctx_flank", "mixed")}.items():
            keep("acc_" + name, val[a_], 100.0, "pp", "v1.1_gate" if name == "C" else "v1_reference")
        for name, (a_, b_) in {"C-G": (("ctx_flank", "new"), ("ctx_center", "new")),
                               "C-S": (("ctx_flank", "new"), ("ctx_swap", "new")),
                               "C-N0_mixed": (("ctx_flank", "mixed"), ("N0", "P")),
                               "G-N0_mixed": (("ctx_center", "mixed"), ("N0", "P")),
                               "S-N0_mixed": (("ctx_swap", "mixed"), ("N0", "P")),
                               "C-G_mixed": (("ctx_flank", "mixed"), ("ctx_center", "mixed")),
                               "C-S_mixed": (("ctx_flank", "mixed"), ("ctx_swap", "mixed"))}.items():
            by, drop = keep(name, val[a_] - val[b_], 100.0, "pp", "v1_reference")
            for g, dv, bv in zip(design.groups, drop, by):
                tables.append(dict(direction=direction, comparison=name, unit="pp", removed_family=g,
                                   family_delta=bv, delta_after_removal=dv))
        accC = res["acc_C"]["delta"] / 100
        cond = {"accuracy_C>0.5": bool(accC > 0.5), "std_C-G>0": bool(res["std_C-G"]["delta"] > 0),
                "std_C-S>0": bool(res["std_C-S"]["delta"] > 0)}
        cond_v1 = {"accuracy_C>0.5": bool(accC > 0.5), "accuracy_C>accuracy_G": bool(res["C-G"]["delta"] > 0),
                   "accuracy_C>accuracy_S": bool(res["C-S"]["delta"] > 0)}
        out[direction] = dict(n_bases=len(units), n_queries=int(len(t[(t["method"] == "ctx_flank") & (t["layer"] == "new")])),
                              conditions=cond, passed=bool(all(cond.values())),
                              v1_reference_conditions=cond_v1, v1_reference_pass=bool(all(cond_v1.values())),
                              stats={k: dict(v) for k, v in res.items()})
    passed = all(out[d]["passed"] for d in ("extra", "missing"))
    return dict(passed=passed, gate_version=ev.M_GATE_VERSION, definition=ev.M_GATE_DEFINITION,
                revision_reason=ev.M_GATE_REASON, scales=scales,
                v1_reference_pass=all(out[d]["v1_reference_pass"] for d in ("extra", "missing")),
                directions=out), tables


def d_gate(paired_rows, mk_ok, risk_all):
    """SYNTH §2 D gate for C Bi vs N0 Bi at alpha 0.1 (raw totals; intervals are reported only)."""
    P = {(r["metric"], r["mode"]): r for r in paired_rows
         if r["direction"] == "Bi" and r["method"] == "ctx_flank" and r["ref_method"] == "N0"}
    vus = P["VUS-PR", "rank"]
    mk = P["matchedK_FP", "matched_K"]
    c = {}
    c["delta_VUS_PR>0"] = dict(value=vus["delta_pp"], ok=bool(vus["complete"] and vus["delta_pp"] > 0),
                               n_common=vus["n_common"], n_two_class=vus["n_two_class"])
    c["delta_FP_matched<0"] = dict(value=mk["delta_count"], ok=bool(mk["delta_count"] < 0 and mk_ok))
    for met, name in (("FP", "delta_FP<=0"), ("outside", "delta_outside<=0"), ("FN", "delta_FN<=0"),
                      ("missed_all", "delta_missed_all<=0"), ("pulses_hit", "delta_D0_pulses_hit<=0")):
        r = P[met, "fixed"]
        c[name] = dict(value=r["delta_count"], left=r["left_value"], right=r["right_value"], ok=bool(r["delta_count"] <= 0))
    L = {}
    insufficient = []
    for b in BINS:
        n = int(risk_all[f"{b}_N"])
        if n == 0:
            insufficient.append(b)
        for k in ("C", "E"):
            r = P[f"{b}_{k}", "fixed"]
            L[f"{b}_{'covered' if k == 'C' else 'exact'}"] = dict(value=r["delta_count"], left=r["left_value"],
                                                                 right=r["right_value"], N=n,
                                                                 ok=bool(n > 0 and r["delta_count"] >= 0))
    c["L"] = dict(items=L, ok=all(v["ok"] for v in L.values()))
    failed = [k for k, v in c.items() if not v["ok"]]
    if not vus["complete"]:
        status = "INCOMPLETE"
    elif insufficient or not mk_ok:
        status = "INSUFFICIENT"
    else:
        status = "PASS" if not failed else "FAIL"
    return dict(status=status, passed=status == "PASS", conditions=c, failed=failed,
                missing_denominator=insufficient, matched_K_all_zero=not mk_ok)


def u_judgement(paired_rows, risk_tot, scope):
    """EVALUATION §4 V, F1, R, L for C Bi vs N0 Bi in one scope."""
    P = {(r["metric"], r["mode"]): r for r in paired_rows if r["scope"] == scope and r["direction"] == "Bi"
         and r["method"] == "ctx_flank" and r["ref_method"] == "N0"}
    v, f = P["VUS-PR", "rank"], P["author_F1max", "max"]
    J = {}
    for name, r in (("V", v), ("F1", f)):
        J[name] = dict(delta_pp=r["delta_pp"], lo_pp=r["lo_pp"], hi_pp=r["hi_pp"], drop_min_pp=r["drop_min_pp"],
                       drop_min_group=r["drop_min_group"], complete=r["complete"], positive=r["positive"],
                       draws_valid=r["draws_valid"])
    fp, out, mk = P["FP", "fixed"], P["outside", "fixed"], P["matchedK_FP", "matched_K"]
    J["R"] = dict(delta_FP=fp["delta_count"], delta_outside=out["delta_count"], delta_FP_matched=mk["delta_count"],
                  ok=bool(fp["delta_count"] < 0 and out["delta_count"] <= 0 and mk["delta_count"] < 0),
                  note="FP segments only" if fp["delta_count"] < 0 and out["delta_count"] > 0 else "")
    items = {}
    zero = []
    for b in BINS:
        n = int(risk_tot[f"{b}_N"])
        if n == 0:
            zero.append(b)
        for k, lab in (("C", "covered"), ("E", "exact")):
            r = P[f"{b}_{k}", "fixed"]
            items[f"{b}_{lab}"] = dict(delta=r["delta_count"], N=n, ok=bool(n > 0 and r["delta_count"] >= 0))
    for met in ("FN", "missed_all"):
        r = P[met, "fixed"]
        items[met] = dict(delta=r["delta_count"], ok=bool(r["delta_count"] <= 0))
    J["L"] = dict(items=items, ok=all(x["ok"] for x in items.values()), zero_denominator=zero)
    return J


def final_state(complete, insufficient, m_pass, d_pass, u):
    """INCOMPLETE > INSUFFICIENT > STOP_SYNTH > (U) NO_STABLE_DOUBLE_WIN / HOLD_RISK / ADOPT_C."""
    if not complete:
        return "INCOMPLETE"
    if insufficient:
        return "INSUFFICIENT"
    if not (m_pass and d_pass):
        return "STOP_SYNTH"
    if u is None:
        return "INCOMPLETE"
    stable = all(u[s][k]["positive"] for s in ("U350", "U279") for k in ("V", "F1"))
    guard = all(u[s][k]["ok"] for s in ("U350", "U279") for k in ("R", "L"))
    if stable and guard:
        return "ADOPT_C"
    if stable:
        return "HOLD_RISK"
    return "NO_STABLE_DOUBLE_WIN"


# ----------------------------------------------------------------------------- synthetic driver
def synth_roster(stage):
    p = ev.stage_dirs(stage)
    man = pd.read_csv(p["synth"] / "manifest.csv", dtype=str, keep_default_na=False)
    d = man[man["module"].isin(["D", "1"])].copy()
    info = pd.read_csv(p["out"] / "series_info.csv", dtype={"key": str})
    d = d.merge(info[["key", "w"]], on="key", how="left", validate="one_to_one")
    d["family_index"] = d["family_index"].astype(int)
    d["base_index"] = d["base_index"].astype(int)
    d["unit"] = d["family_index"].astype(str) + ":" + d["base_index"].astype(str)
    d["family"] = d["family_name"] if "family_name" in d else d["family_index"].astype(str)
    d["two_class"] = (d["variant"] != "D0").astype(int)
    d = d.sort_values(["family_index", "base_index", "variant"]).reset_index(drop=True)
    return d


def synth_design(units_sorted, unit_group):
    fam = list(dict.fromkeys(unit_group))
    sizes = [sum(1 for g in unit_group if g == f) for f in fam]
    return Design(units_sorted, unit_group, weights_strata(sizes))


def synth(stage):
    p = ev.stage_dirs(stage)
    o = p["out"]
    pub = ev.work() / "public" / "synth"
    roster = synth_roster(stage)
    units = list(dict.fromkeys(roster["unit"]))
    ugroup = [roster[roster["unit"] == u]["family"].iloc[0] for u in units]
    design = synth_design(units, ugroup)
    off = official_wide(pd.read_csv(o / "official.csv.gz", dtype={"key": str, "alpha": str}, keep_default_na=False))
    off = off[off["key"].isin(roster["key"])]
    # ranking only on D1-D8 (two-class); D0 kept for risk
    risk = pd.read_csv(o / "risk_file.csv.gz", dtype={"key": str, "alpha": str}, keep_default_na=False)
    mk = pd.read_csv(o / "matched_k_file.csv.gz", dtype={"key": str, "alpha": str}, keep_default_na=False)
    sw = pd.read_csv(o / "swap_file.csv.gz", dtype={"key": str, "alpha": str}, keep_default_na=False)
    rs, per_unit = risk_sums(risk, roster, stage, "family", "unit")
    mk2 = mk.merge(roster[["key", "unit"]], on="key")
    mk_unit = mk2.groupby(["unit", "method", "direction", "side"])[MK_METRICS + ["K", "K_zero"]].sum()
    file_metrics = [("rank", "", m) for m in RANK] + [("oracle", "", m) for m in ORACLE] + \
        [("fixed", "0.1", m) for m in FIXED]
    prs, drops = paired_scope(stage, "D", design, roster, off, per_unit, mk_unit, "unit", file_metrics)
    metrics = pd.DataFrame(metric_rows(off, roster, stage, "family") +
                           author_rows(rs[rs["group"] != "ALL"], stage, list(dict.fromkeys(ugroup))))
    ra = rs[(rs["group"] == "ALL") & (rs["method"] == "ctx_flank") & (rs["direction"] == "Bi") & (rs["alpha"] == "0.1")].iloc[0]
    mk_any = int((mk[(mk["method"] == "ctx_flank") & (mk["direction"] == "Bi")]["K"] > 0).any())
    gate_d = d_gate(prs, bool(mk_any), ra)
    # M
    mech = pd.read_csv(o / "mech_rows.csv.gz", keep_default_na=False)
    mman = pd.read_csv(p["synth"] / "manifest.csv", dtype=str, keep_default_na=False)
    mman = mman[mman["module"].isin(["M", "0"])][["key", "family_index", "base_index"] +
                                                 (["family_name"] if "family_name" in mman else [])]
    mman = mman.rename(columns={"key": "mkey"})
    mech = mech.drop(columns=[c for c in ("family_index", "base_index", "family_name") if c in mech]).merge(
        mman, on="mkey", how="left", validate="many_to_one")
    mech["unit"] = mech["family_index"].astype(str) + ":" + mech["base_index"].astype(str)
    mech["family"] = mech["family_name"] if "family_name" in mech else mech["family_index"].astype(str)
    mech, _ = ev.std_margins(mech)        # v1.1 scales recomputed from this split's rows
    gate_m, mdrop = m_gate(mech, synth_design)
    mechanism = mechanism_table(stage, mech, gate_m, mdrop)
    # write
    for name, df in (("paired.csv", pd.DataFrame(prs)), ("drop_one.csv", pd.DataFrame(drops)),
                     ("metrics.csv", metrics), ("risk.csv", level_concat(rs, risk, roster, stage)),
                     ("matched_k.csv", mk.assign(stage=stage)), ("swap_peaks.csv", sw.assign(stage=stage)),
                     ("mechanism.csv", mechanism)):
        ev.write_csv(df, o / ("pub_" + name))
    ev.write_csv(off.assign(stage=stage), o / "pub_series.csv.gz")
    ev.write_csv(pd.read_csv(o / "events_file.csv.gz", dtype={"key": str, "alpha": str}, keep_default_na=False)
                 .assign(stage=stage), o / "pub_events.csv.gz")
    ev.write_csv(mech.assign(stage=stage), o / "pub_pairs.csv")
    ev.write_csv(roster.assign(stage=stage), o / "pub_roster.csv")
    agg = dict(stage=stage, exploratory=stage != "confirm", M=gate_m, D=gate_d,
               bootstrap=dict(unit="base_within_family", seed=SYN_SEED, draws=DRAWS, percentiles=[2.5, 97.5],
                              method="linear", units=len(units), families=design.groups))
    ev.dump_json(agg, o / "agg.json")
    print("AGG_SYNTH", stage, "M", gate_m["passed"], "D", gate_d["status"])
    return agg


def level_concat(rs, risk, roster, stage):
    f = risk.copy()
    f.insert(0, "level", "file")
    g = rs.copy()
    g.insert(0, "level", np.where(g["group"] == "ALL", "ALL", "group"))
    out = pd.concat([g, f], ignore_index=True, sort=False)
    out["stage"] = stage
    return out


def mechanism_table(stage, mech, gate_m, mdrop):
    """mechanism.csv. unit pp = percentage points (accuracies), std = multiples of the split scale s_m.
    role: v1.1_gate (gating), v1.1_report, v1_reference (v1 accuracy quantities, not gating)."""
    mech, scales = ev.std_margins(mech)
    gv = gate_m["gate_version"]
    rows = []
    for m, s in scales.items():
        rows.append(dict(stage=stage, gate_version=gv, direction="ALL", scope="scale", family="ALL", width="ALL",
                         quantity=f"scale_{ev.LETTER[m]}", role="v1.1_report", unit="z", value=s,
                         n_queries=int(((mech["method"] == m) & (mech["layer"] == "new")).sum()),
                         M_pass=gate_m["passed"]))
    for direction, res in gate_m["directions"].items():
        for name, r in res["stats"].items():
            rows.append(dict(stage=stage, gate_version=gv, direction=direction, scope="ALL", family="ALL", width="ALL",
                             quantity=name, role=r["role"], unit=r["unit"], value=r["delta"], lo=r["lo"], hi=r["hi"],
                             drop_min=r["drop_min"], drop_min_family=r["drop_min_group"], worst_family=r["worst_group"],
                             worst_family_value=r["worst_delta"], n_bases=res["n_bases"], draws_valid=r["draws_valid"],
                             M_pass_direction=res["passed"], M_pass=gate_m["passed"],
                             v1_reference_pass_direction=res["v1_reference_pass"],
                             v1_reference_pass=gate_m["v1_reference_pass"]))
    # descriptive breakdowns by family x width and by width: accuracy, tie rate, standardised margins
    for keys, scope in ((["direction", "family", "width"], "breakdown"), (["direction", "width"], "by_width"),
                        (["direction", "family"], "by_family")):
        for kv, t in mech.groupby(keys):
            kd = dict(zip(keys, kv))
            base = dict(stage=stage, gate_version=gv, scope=scope, family=kd.get("family", "ALL"),
                        width=kd.get("width", "ALL"), direction=kd["direction"])
            for (m, layer), tm in t.groupby(["method", "layer"]):
                per = _base_mean(tm, "score")["score"]
                rows.append(dict(base, quantity=f"acc_{m}_{layer}", role="v1_reference", unit="pp",
                                 value=100 * per.mean(), n_bases=len(per), tie_rate=float(tm["tie"].mean()),
                                 n_queries=len(tm)))
            tn = t[t["layer"] == "new"]
            ps = _base_mean(tn, "delta_std").pivot(index="unit", columns="method", values="delta_std")
            for L, m in (("C", "ctx_flank"), ("G", "ctx_center"), ("S", "ctx_swap")):
                rows.append(dict(base, quantity="std_delta_" + L, role="v1.1_report", unit="std",
                                 value=float(ps[m].mean()), n_bases=len(ps)))
            for name, (x, y) in {"std_C-G": ("ctx_flank", "ctx_center"), "std_C-S": ("ctx_flank", "ctx_swap")}.items():
                rows.append(dict(base, quantity=name, role="v1.1_report", unit="std",
                                 value=float((ps[x] - ps[y]).mean()), n_bases=len(ps)))
    for r in mdrop:
        rows.append(dict(stage=stage, gate_version=gv, direction=r["direction"], scope="drop_family",
                         family=r["removed_family"], width="ALL", quantity=r["comparison"], unit=r["unit"],
                         role="v1.1_gate" if r["comparison"].startswith("std_") else "v1_reference",
                         value=r["delta_after_removal"], family_value=r["family_delta"]))
    return pd.DataFrame(rows)


SYN_TABLES = {"pairs.csv": "pub_pairs.csv", "mechanism.csv": "pub_mechanism.csv", "roster.csv": "pub_roster.csv",
              "series.csv.gz": "pub_series.csv.gz", "metrics.csv": "pub_metrics.csv", "risk.csv": "pub_risk.csv",
              "events.csv.gz": "pub_events.csv.gz", "matched_k.csv": "pub_matched_k.csv",
              "swap_peaks.csv": "pub_swap_peaks.csv", "paired.csv": "pub_paired.csv", "drop_one.csv": "pub_drop_one.csv",
              "stages.csv.gz": "stages.csv.gz", "references.csv": "references.csv"}


def export_synth():
    """public/synth/*: dev and confirm rows in one table each, separated by the stage column."""
    W = ev.work()
    pub = W / "public" / "synth"
    stages = [s for s in ("dev", "confirm") if (W / "private" / "eval" / s / "agg.json").is_file()]
    check(stages, "no aggregated synthetic stage")
    for name, src in SYN_TABLES.items():
        frames = []
        for s in stages:
            f = W / "private" / "eval" / s / src
            if f.is_file():
                t = pd.read_csv(f, dtype={"key": str, "alpha": str}, keep_default_na=False, low_memory=False)
                if "stage" not in t:
                    t.insert(0, "stage", s)
                frames.append(t)
        if frames:
            ev.write_csv(pd.concat(frames, ignore_index=True, sort=False), pub / name)
    nb = []
    for s in stages:
        for f, mod in (("mech_neighbors.csv.gz", "M"), ("d_neighbors.csv.gz", "D")):
            p = W / "private" / "eval" / s / f
            if p.is_file():
                t = pd.read_csv(p, keep_default_na=False, low_memory=False)
                t.insert(0, "module", mod)
                if "stage" not in t:
                    t.insert(0, "stage", s)
                nb.append(t)
    if nb:
        ev.write_csv(pd.concat(nb, ignore_index=True, sort=False), pub / "neighbors.csv.gz")
    man = [pd.read_csv(W / "private" / "synth" / s / "manifest.csv", dtype=str, keep_default_na=False) for s in stages]
    ev.write_csv(pd.concat(man, ignore_index=True), pub / "manifest.csv")
    print("EXPORT_SYNTH", stages)


def main():
    if not __debug__:
        raise RuntimeError("run without -O")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("synth", "export", "u", "decide"))
    ap.add_argument("--stage", choices=("dev", "confirm"))
    a = ap.parse_args()
    os.umask(0o077)
    if a.cmd == "synth":
        synth(a.stage)
    elif a.cmd == "export":
        export_synth()
    elif a.cmd == "u":
        import evaluate_u
        evaluate_u.aggregate_u()
    else:
        import evaluate_u
        evaluate_u.decide()


if __name__ == "__main__":
    main()

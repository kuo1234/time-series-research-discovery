"""Summary statistics and decisions (EVALUATION.md 1-5). Reads scored/<batch>/ only.

python nf_stats.py [--scored DIR] [--out DIR]
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

import legacy
import nf

PRIMARY = ("N6", "26011")
S_BATCHES = ("S10", "S11", "S12")
STRESS = ("CLOSE3", "Q4")
DRAWS = nf.PLAN["evaluation"]["draws"]
PAIR_SEED = nf.PLAN["evaluation"]["synthetic_pair_seed"]
GROUP_SEED = nf.PLAN["evaluation"]["group_seed"]
V2_NOTE = "V2 = frozen tri-v2 FULL f2f88625 (QUIET95 calibration d68e3757), read-only"


# ------------------------------------------------------------- gate helpers
def r_status(manifest):
    """R_NF eligibility: None -> NOT_RUN; exposed or <4 independent event groups -> INSUFFICIENT."""
    if manifest is None:
        return "NOT_RUN"
    if manifest.get("exposed") or manifest.get("event_groups", 0) < nf.PLAN["evaluation"]["min_independent_event_groups"]:
        return "INSUFFICIENT"
    return "ELIGIBLE"


def arm_status(table, method, direction):
    sel = table[(table.method == method) & (table.direction == direction)]
    return "OK" if len(sel) else "MISSING"


def public_r_columns():
    return ["lineage_group_alias", "status", "series", "event_series", "pure_normal_series", "eligible",
            "reason", "license_note"]


# ------------------------------------------------------------- core metrics
def f1(tp, fp, fn):
    den = 2 * tp + fp + fn
    return np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), 0.0)


def load(scored):
    per, ev = {}, {}
    for b in S_BATCHES + STRESS:
        p = scored / b / "per_series.csv.gz"
        if p.exists():
            per[b] = pd.read_csv(p, dtype={"key": str, "model_seed": str, "pair": str, "group": str},
                                 keep_default_na=False, low_memory=False)
            ev[b] = pd.read_csv(scored / b / "events.csv.gz", dtype={"key": str, "model_seed": str},
                                keep_default_na=False, low_memory=False)
    return per, ev


def scope_frame(per, scope):
    if scope == "S":
        return pd.concat([per[b] for b in S_BATCHES if b in per], ignore_index=True)
    return per[scope]


def arm_keys(df):
    return sorted(set(zip(df.method, df.model_seed)))


class Scope:
    """Counts arrays per arm for one scope (raw mode by default)."""

    def __init__(self, name, df, mode="raw"):
        self.name = name
        d = df[df["mode"] == mode]
        self.groups = sorted(d.source.unique())
        self.alphas = list(nf.ALPHAS)
        d = d.assign(unit=(d.batch + "|" + d.pair.where(d.pair != "", d.key)))
        units = d[["unit", "batch", "source", "T"]].drop_duplicates("unit")
        units = units.assign(seed=units.batch).sort_values(["seed", "source", "T", "unit"])
        self.units = units.unit.tolist()
        self.unit_idx = {u: i for i, u in enumerate(self.units)}
        self.unit_group = np.array([self.groups.index(s) for s in units.source])
        self.strata = units.groupby(["seed", "source", "T"], sort=True).unit.apply(
            lambda s: np.array([self.unit_idx[u] for u in s])).tolist()
        self.cache = {}
        self.d = d

    def counts(self, method, seed, direction, cols=("TP", "FP", "FN")):
        key = (method, seed, direction, cols)
        if key in self.cache:
            return self.cache[key]
        x = self.d[(self.d.method == method) & (self.d.model_seed == seed) & (self.d.direction == direction)]
        if not len(x):
            self.cache[key] = None
            return None
        arr = np.zeros((len(self.units), len(self.alphas), len(cols)))
        u = x.unit.map(self.unit_idx).to_numpy()
        a = x.alpha.map({al: i for i, al in enumerate(self.alphas)}).to_numpy()
        for j, c in enumerate(cols):
            np.add.at(arr[:, :, j], (u, a), x[c].to_numpy(dtype=float))
        self.cache[key] = arr
        return arr

    def group_sums(self, arr, weights=None):
        """-> [draws?, groups, alphas, 3]"""
        out = []
        for g in range(len(self.groups)):
            m = self.unit_group == g
            if weights is None:
                out.append(arr[m].sum(0))
            else:
                out.append(np.einsum("du,uak->dak", weights[:, m], arr[m]))
        return np.stack(out, -4 if weights is not None else 0)

    def f1max_groups(self, arr, weights=None, alpha=None):
        s = self.group_sums(arr, weights)
        f = f1(s[..., 0], s[..., 1], s[..., 2])  # [.., groups, alphas]
        if alpha is not None:
            return f[..., self.alphas.index(alpha)]
        return f.max(-1)

    def pair_weights(self):
        if "W" in self.cache:
            return self.cache["W"]
        rng = np.random.Generator(np.random.PCG64(PAIR_SEED))
        W = np.zeros((DRAWS, len(self.units)), dtype=np.float32)
        rows = np.arange(DRAWS)[:, None]
        for idx in self.strata:
            pick = rng.integers(0, len(idx), size=(DRAWS, len(idx)))
            np.add.at(W, (np.broadcast_to(rows, pick.shape), idx[pick]), 1.0)
        self.cache["W"] = W
        return W


def group_draws(k):
    if k < 2:
        return None
    if k <= 6:
        return np.array(list(itertools.product(range(k), repeat=k)))
    rng = np.random.Generator(np.random.PCG64(GROUP_SEED))
    return rng.integers(0, k, size=(DRAWS, k))


def q95(v):
    return (float(np.quantile(v, 0.025, method="linear")), float(np.quantile(v, 0.975, method="linear")))


def contrast(sc, A, B, alpha=None, pair_boot=True, interaction=None):
    """A, B: (method, seed, direction). Returns dict with diff (pp) and intervals."""
    ca, cb = sc.counts(*A), sc.counts(*B)
    if ca is None or cb is None:
        return dict(status="MISSING")
    fa, fb = sc.f1max_groups(ca, alpha=alpha), sc.f1max_groups(cb, alpha=alpha)
    if interaction is not None:
        ci, cj = sc.counts(*interaction[0]), sc.counts(*interaction[1])
        if ci is None or cj is None:
            return dict(status="MISSING")
        dg = (fa - fb) - (sc.f1max_groups(ci, alpha=alpha) - sc.f1max_groups(cj, alpha=alpha))
    else:
        dg = fa - fb
    out = dict(status="OK", A_value=float(fa.mean()) if interaction is None else np.nan,
               B_value=float(fb.mean()) if interaction is None else np.nan, diff=float(dg.mean()),
               wins=int((dg > 0).sum()), ties=int((dg == 0).sum()), losses=int((dg < 0).sum()),
               groups=len(dg), per_group=";".join(f"{g}:{v:.17g}" for g, v in zip(sc.groups, dg)),
               worst_group=sc.groups[int(np.argmin(dg))], worst=float(dg.min()))
    gd = group_draws(len(dg))
    if gd is not None:
        out["group_lo"], out["group_hi"] = q95(dg[gd].mean(1))
        loo = [np.delete(dg, i).mean() for i in range(len(dg))]
        out["loo_min"], out["loo_max"] = float(min(loo)), float(max(loo))
    else:
        out["group_lo"] = out["group_hi"] = out["loo_min"] = out["loo_max"] = np.nan
    if pair_boot:
        W = sc.pair_weights()
        da = sc.f1max_groups(ca, W, alpha=alpha) - sc.f1max_groups(cb, W, alpha=alpha)
        if interaction is not None:
            da = da - (sc.f1max_groups(ci, W, alpha=alpha) - sc.f1max_groups(cj, W, alpha=alpha))
        out["pair_lo"], out["pair_hi"] = q95(da.mean(-1))
    else:
        out["pair_lo"] = out["pair_hi"] = np.nan
    return out


def s_pass(rows_by_scope):
    """EVALUATION 2 new-S rule on a dict scope -> contrast dict."""
    try:
        each = all(rows_by_scope[b]["diff"] > 0 for b in S_BATCHES)
        s = rows_by_scope["S"]
        return bool(each and s["diff"] > 0 and s["group_lo"] > 0 and s["loo_min"] > 0 and s["pair_lo"] > 0)
    except (KeyError, TypeError):
        return False


# ------------------------------------------------------------- tables
def thresholds_table(per):
    rows = []
    for scope in ("S",) + S_BATCHES + STRESS:
        if scope != "S" and scope not in per:
            continue
        d = scope_frame(per, scope)
        g = d.groupby(["method", "model_seed", "direction", "mode", "alpha", "source"])[
            ["TP", "FP", "FN", "TP11", "FP11", "FN11", "alerts", "events"]].sum().reset_index()
        g["scope"] = scope
        rows.append(g)
    t = pd.concat(rows, ignore_index=True)
    t["P"] = np.where(t.TP + t.FP > 0, t.TP / (t.TP + t.FP).where(t.TP + t.FP > 0, 1), np.nan)
    t["R"] = np.where(t.TP + t.FN > 0, t.TP / (t.TP + t.FN).where(t.TP + t.FN > 0, 1), np.nan)
    t["F1"] = f1(t.TP, t.FP, t.FN)
    t["F1_11"] = f1(t.TP11, t.FP11, t.FN11)
    t["F1_zero_den"] = ((2 * t.TP + t.FP + t.FN) == 0).astype(int)
    best = []
    for key, g in t[t["mode"] == "raw"].groupby(["scope", "method", "model_seed", "direction", "mode", "source"]):
        m = g.F1.max()
        sel = g[g.F1 == m].alpha.tolist()
        m11 = g.F1_11.max()
        at_best = g[g.alpha == sel[0]].F1_11.iloc[0]
        best.append(dict(zip(["scope", "method", "model_seed", "direction", "mode", "source"], key),
                         F1max=m, alpha_selected=";".join(map(str, sel)), F1_11max=m11, F1_11_at_author_best=at_best))
    best = pd.DataFrame(best)
    macro = best.groupby(["scope", "method", "model_seed", "direction", "mode"])[
        ["F1max", "F1_11max", "F1_11_at_author_best"]].mean().reset_index()
    fixed = t.groupby(["scope", "method", "model_seed", "direction", "mode", "alpha"]).F1.mean().reset_index()
    return t, best, macro, fixed


CONTRASTS = [
    # name, A, B, kind
    ("N6_Bi-N0_Bi", ("N6", "26011", "Bi"), ("N0", "NA", "Bi"), "primary_ref1"),
    ("N6_Bi-V2_Bi", ("N6", "26011", "Bi"), ("V2", "NA", "Bi"), "primary_ref2"),
    ("N6_Bi-N0_F", ("N6", "26011", "Bi"), ("N0", "NA", "F"), "released_forward"),
    ("N6_F-N0_F", ("N6", "26011", "F"), ("N0", "NA", "F"), "same_direction"),
    ("N6_F-V2_F", ("N6", "26011", "F"), ("V2", "NA", "F"), "same_direction"),
    ("N6_Bi-N1_Bi", ("N6", "26011", "Bi"), ("N1", "NA", "Bi"), "secondary"),
    ("N6_Bi-N1_pre_Bi", ("N6", "26011", "Bi"), ("N1_pre", "NA", "Bi"), "secondary"),
    ("N6_Bi-Y_Bi", ("N6", "26011", "Bi"), ("Y", "NA", "Bi"), "secondary"),
    ("N6_Bi-N5_Bi", ("N6", "26011", "Bi"), ("N5", "26011", "Bi"), "secondary"),
    ("N6_Bi-V2_PICK_Bi", ("N6", "26011", "Bi"), ("V2_PICK", "NA", "Bi"), "secondary"),
    ("N0_Bi-N0_F", ("N0", "NA", "Bi"), ("N0", "NA", "F"), "direction"),
    ("N1_Bi-N1_F", ("N1", "NA", "Bi"), ("N1", "NA", "F"), "direction"),
    ("V2_Bi-V2_F", ("V2", "NA", "Bi"), ("V2", "NA", "F"), "direction"),
    ("N6_Bi-N6_F", ("N6", "26011", "Bi"), ("N6", "26011", "F"), "direction"),
]
for s in nf.SEEDS:
    CONTRASTS += [(f"N2_{d}-N1_{d}#{s}", ("N2", str(s), d), ("N1", "NA", d), "control") for d in nf.DIRECTIONS]
    CONTRASTS += [(f"N3_{d}-N2_{d}#{s}", ("N3", str(s), d), ("N2", str(s), d), "control") for d in nf.DIRECTIONS]
    CONTRASTS += [(f"N4_{d}-N2_{d}#{s}", ("N4", str(s), d), ("N2", str(s), d), "control") for d in nf.DIRECTIONS]
    CONTRASTS += [(f"N4_{d}-N4_static_{d}#{s}", ("N4", str(s), d), ("N4_static", str(s), d), "control")
                  for d in nf.DIRECTIONS]
    CONTRASTS += [(f"N5_{d}-N3_{d}#{s}", ("N5", str(s), d), ("N3", str(s), d), "control") for d in nf.DIRECTIONS]
    CONTRASTS += [(f"N7_{d}-N6_{d}#{s}", ("N7", str(s), d), ("N6", str(s), d), "layers") for d in nf.DIRECTIONS]
    CONTRASTS += [(f"N7_{d}-N7_copy_{d}#{s}", ("N7", str(s), d), ("N7_copy", str(s), d), "layers")
                  for d in nf.DIRECTIONS]
    CONTRASTS += [(f"N7_{d}-N7_mean_{d}#{s}", ("N7", str(s), d), ("N7_mean", str(s), d), "layers")
                  for d in nf.DIRECTIONS]
for ctl in nf.SINGLE_SEED + nf.N7_SINGLE:
    base = "N7" if ctl.startswith("N7") else "N6"
    CONTRASTS += [(f"{base}_{d}-{ctl}_{d}", (base, "26011", d), (ctl, "26011", d), "ablation") for d in nf.DIRECTIONS]


def contrasts_table(per):
    scopes = {}
    for scope in ("S",) + S_BATCHES + STRESS:
        if scope == "S" or scope in per:
            scopes[scope] = Scope(scope, scope_frame(per, scope))
    rows = []
    for name, A, B, kind in CONTRASTS:
        for scope, sc in scopes.items():
            for alpha in (None,) + nf.ALPHAS:
                if kind in ("control", "layers", "ablation") and alpha is not None:
                    continue
                pb = scope.startswith("S") and kind in ("primary_ref1", "primary_ref2", "released_forward",
                                                        "same_direction", "secondary", "direction", "control")
                r = contrast(sc, A, B, alpha=alpha, pair_boot=pb)
                rows.append(dict(scope=scope, contrast=name, kind=kind, alpha="max" if alpha is None else alpha,
                                 A="/".join(A), B="/".join(B), **r))
    # direction interaction (N6_Bi-B_Bi)-(N6_F-B_F) for B in N0, V2, N1
    for B in ("N0", "V2", "N1"):
        for scope, sc in scopes.items():
            r = contrast(sc, ("N6", "26011", "Bi"), (B, "NA", "Bi"), pair_boot=scope.startswith("S"),
                         interaction=(("N6", "26011", "F"), (B, "NA", "F")))
            rows.append(dict(scope=scope, contrast=f"(N6_Bi-{B}_Bi)-(N6_F-{B}_F)", kind="interaction",
                             alpha="max", **r))
    c = pd.DataFrame(rows)
    for col in ("diff", "A_value", "B_value", "group_lo", "group_hi", "loo_min", "loo_max", "pair_lo", "pair_hi",
                "worst"):
        if col in c:
            c[col + "_pp"] = 100 * c[col]
    return c, scopes


def seed_table(scopes):
    rows = []
    for ref in (("N0", "NA"), ("V2", "NA"), ("N1", "NA")):
        for s in nf.SEEDS:
            for alpha in (None, 0.1):
                res = {}
                for scope in ("S",) + S_BATCHES:
                    if scope in scopes:
                        res[scope] = contrast(scopes[scope], ("N6", str(s), "Bi"), (ref[0], ref[1], "Bi"),
                                              alpha=alpha, pair_boot=True)
                r = dict(model="N6", seed=s, reference=f"{ref[0]}_Bi", alpha="max" if alpha is None else alpha,
                         **{f"{k}_diff_pp": 100 * v["diff"] for k, v in res.items() if v.get("status") == "OK"},
                         S_group_lo_pp=100 * res["S"].get("group_lo", np.nan),
                         S_loo_min_pp=100 * res["S"].get("loo_min", np.nan),
                         S_pair_lo_pp=100 * res["S"].get("pair_lo", np.nan),
                         passes=s_pass(res))
                rows.append(r)
    d = pd.DataFrame(rows)
    out = []
    for (ref, alpha), g in d.groupby(["reference", "alpha"]):
        main = g[g.seed == nf.PRIMARY_SEED].iloc[0]
        others = g[g.seed != nf.PRIMARY_SEED]
        out.append(dict(reference=ref, alpha=alpha, primary_pass=bool(main.passes),
                        direction_consistent=bool(main.passes and (others.S_diff_pp > 0).all()),
                        stable_all_five=bool(g.passes.all()), min_S_diff_pp=g.S_diff_pp.min(),
                        median_S_diff_pp=g.S_diff_pp.median(), max_S_diff_pp=g.S_diff_pp.max()))
    return d, pd.DataFrame(out)


def risk_table(per):
    rows = []
    for scope in ("S",) + S_BATCHES + STRESS:
        if scope != "S" and scope not in per:
            continue
        d = scope_frame(per, scope)
        pure = d[d.pure_normal == 1]
        ev = d[d.pure_normal == 0]
        g = d.groupby(["method", "model_seed", "direction", "mode", "alpha"])
        base = g[["TP", "FP", "FN", "outside", "inside", "normal_points", "alerts", "out_before", "out_between",
                  "out_after", "peaks_outside"]].sum()
        base["series"] = g.size()
        pn = pure.groupby(["method", "model_seed", "direction", "mode", "alpha"])
        base["pure_normal_series"] = pn.size()
        base["pure_normal_fp"] = pn.FP.sum()
        base["pure_normal_alerted"] = pn.alerted.sum()
        base["pure_normal_outside"] = pn.outside.sum()
        eg = ev.groupby(["method", "model_seed", "direction", "mode", "alpha"])
        base["event_series_fp"] = eg.FP.sum()
        base["missed_all_series"] = eg.apply(lambda x: int((x.distinct_covered == 0).sum()))
        base = base.reset_index()
        base["scope"] = scope
        base["trigger_rate"] = base.pure_normal_alerted / base.pure_normal_series
        base["outside_per_10k_normal"] = 1e4 * base.outside / base.normal_points
        base["fp_per_10k_normal"] = 1e4 * base.FP / base.normal_points
        base["fp_per_series"] = base.FP / base.series
        rows.append(base)
    return pd.concat(rows, ignore_index=True)


def risk_decisions(risk):
    out = []
    for scope in risk.scope.unique():
        for alpha in nf.ALPHAS:
            for ref in ("N0", "V2", "N1"):
                r = risk[(risk.scope == scope) & (risk.alpha == alpha) & (risk["mode"] == "raw") & (risk.direction == "Bi")]
                a = r[(r.method == "N6") & (r.model_seed == "26011")]
                b = r[(r.method == ref) & (r.model_seed == "NA")]
                if not len(a) or not len(b):
                    continue
                a, b = a.iloc[0], b.iloc[0]
                checks = dict(fp_strict_decrease=a.FP < b.FP, fn_no_increase=a.FN <= b.FN,
                              outside_no_increase=a.outside <= b.outside,
                              pure_normal_fp_no_increase=(a.pure_normal_fp <= b.pure_normal_fp)
                              if b.pure_normal_series > 0 else None,
                              trigger_no_increase=(a.trigger_rate <= b.trigger_rate) if b.pure_normal_series > 0 else None)
                ok = all(v for v in checks.values() if v is not None) and b.pure_normal_series > 0
                out.append(dict(scope=scope, alpha=alpha, reference=f"{ref}_Bi", candidate="N6_Bi/26011",
                                FP=a.FP, FP_ref=b.FP, FN=a.FN, FN_ref=b.FN, outside=a.outside, outside_ref=b.outside,
                                pure_fp=a.pure_normal_fp, pure_fp_ref=b.pure_normal_fp,
                                trigger_rate=a.trigger_rate, trigger_rate_ref=b.trigger_rate,
                                quieter=bool(a.trigger_rate < b.trigger_rate),
                                all_triggered=bool(a.trigger_rate == 1.0),
                                **{k: (None if v is None else bool(v)) for k, v in checks.items()},
                                status="PASS" if ok else ("INSUFFICIENT" if b.pure_normal_series == 0 else "FAIL")))
    return pd.DataFrame(out)


def short_tables(ev):
    rows, exch, ret, track = [], [], [], []
    allev = pd.concat([e.assign(scope="S") for b, e in ev.items() if b in S_BATCHES] +
                      [e.assign(scope=b) for b, e in ev.items()], ignore_index=True)
    allev["eid"] = allev.batch + "|" + allev.key + "|" + allev.event_id.astype(str)
    for (scope, direction, alpha), g in allev.groupby(["scope", "direction", "alpha"]):
        piv = {}
        for (m, s), x in g.groupby(["method", "model_seed"]):
            piv[m, s] = x.set_index("eid")[["covered", "hit", "bin", "width", "segments"]]
        if PRIMARY not in piv:
            continue
        cand = piv[PRIMARY]
        for (m, s), x in piv.items():
            for bname in ("one", "two60", "long"):
                xb = x[x.bin == bname]
                n = len(xb)
                rows.append(dict(scope=scope, direction=direction, alpha=alpha, method=m, model_seed=s, bin=bname,
                                 N=n, C=int(xb.covered.sum()), P=int(xb.hit.sum()),
                                 C_over_N=xb.covered.mean() if n else np.nan, P_over_N=xb.hit.mean() if n else np.nan,
                                 P_over_C=(xb.hit.sum() / xb.covered.sum()) if xb.covered.sum() else np.nan,
                                 covered_not_hit=int(((xb.covered == 1) & (xb.hit == 0)).sum()),
                                 fragmented_long=int(((xb.segments > 1) & (xb.width > 60)).sum())))
        for ref in (("N0", "NA"), ("A3P", "NA"), ("N1", "NA"), ("V2", "NA")):
            r = piv.get(ref)
            if r is None:
                continue
            j = cand.join(r, rsuffix="_ref")
            for bname in ("one", "two60", "long"):
                jb = j[j.bin == bname]
                for kind in ("covered", "hit"):
                    a, b = jb[kind], jb[kind + "_ref"]
                    row = dict(scope=scope, direction=direction, alpha=alpha, reference=ref[0], bin=bname, kind=kind,
                               both=int(((a == 1) & (b == 1)).sum()), new_only=int(((a == 1) & (b == 0)).sum()),
                               old_only=int(((a == 0) & (b == 1)).sum()), neither=int(((a == 0) & (b == 0)).sum()),
                               new_total=int(a.sum()), ref_total=int(b.sum()), status="OK")
                    if kind == "hit":
                        lost = jb[(a == 0) & (b == 1)]
                        row["old_only_new_uncovered"] = int((lost.covered == 0).sum())
                        row["old_only_new_covered_wrong_peak"] = int((lost.covered == 1).sum())
                    row["not_decreased"] = row["new_total"] >= row["ref_total"]
                    exch.append(row)
        # retention cells [N0,V2,N6], [A3P,V2,N6], [N1,V2,N6] (left = highest bit) and [N0,N1,N6]
        for left, mid in (("N0", "V2"), ("A3P", "V2"), ("N1", "V2"), ("N0", "N1")):
            if (left, "NA") not in piv or (mid, "NA") not in piv:
                continue
            L, X = piv[left, "NA"], piv[mid, "NA"]
            for kind in ("covered", "hit"):
                code = (L[kind].astype(int) * 4 + X[kind].reindex(L.index).astype(int) * 2 +
                        cand[kind].reindex(L.index).astype(int))
                for bname in ("one", "two60", "long"):
                    cb = code[L.bin == bname]
                    for c in range(8):
                        ret.append(dict(scope=scope, direction=direction, alpha=alpha, cells=f"[{left},{mid},N6]",
                                        kind=kind, bin=bname, cell=format(c, "03b"), events=int((cb == c).sum())))
        # per-event tracking: original-A-only hits, V2-only hits and hits V2 gains by splitting
        if scope != "S" and all(x in piv for x in ((("N0", "NA")), ("V2", "NA"), ("V2_PICK", "NA"))):
            N0, V2, VP = piv["N0", "NA"], piv["V2", "NA"], piv["V2_PICK", "NA"]
            idx = N0.index
            cats = {"A_only_hit": (N0.hit == 1) & (V2.hit.reindex(idx) == 0),
                    "V2_only_hit": (N0.hit == 0) & (V2.hit.reindex(idx) == 1),
                    "V2_split_new_hit": (V2.hit.reindex(idx) == 1) & (VP.hit.reindex(idx) == 0)}
            for cat, m in cats.items():
                for eid in idx[m.to_numpy()]:
                    track.append(dict(scope=scope, direction=direction, alpha=alpha, category=cat, event=eid,
                                      bin=N0.at[eid, "bin"], width=int(N0.at[eid, "width"]),
                                      N6_covered=int(cand.at[eid, "covered"]), N6_hit=int(cand.at[eid, "hit"]),
                                      retained=int(cand.at[eid, "hit"])))
    return pd.DataFrame(rows), pd.DataFrame(exch), pd.DataFrame(ret), pd.DataFrame(track)


def quiet_table(per):
    rows = []
    for scope in S_BATCHES + STRESS:
        if scope not in per:
            continue
        d = per[scope]
        d = d[d.alpha == 0.1]
        for (m, s, direction, T), g in d.groupby(["method", "model_seed", "direction", "T"]):
            for qmode in ("NF_QUIET", "V2_QUIET95"):
                raw, q = g[g["mode"] == "raw"], g[g["mode"] == qmode]
                if not len(q):
                    continue
                pn_r, pn_q = raw[raw.pure_normal == 1], q[q.pure_normal == 1]
                rows.append(dict(scope=scope, quiet=qmode, method=m, model_seed=s, direction=direction, T=T,
                                 normal_series=len(pn_q), triggered=int(pn_q.alerted.sum()),
                                 trigger_rate=pn_q.alerted.mean() if len(pn_q) else np.nan,
                                 raw_trigger_rate=pn_r.alerted.mean() if len(pn_r) else np.nan,
                                 FP=int(q.FP.sum()), FP_raw=int(raw.FP.sum()), FN=int(q.FN.sum()),
                                 FN_raw=int(raw.FN.sum()), TP=int(q.TP.sum()), TP_raw=int(raw.TP.sum()),
                                 meets_5pct=bool(pn_q.alerted.mean() <= 0.05) if len(pn_q) else None))
    return pd.DataFrame(rows)


def split_quality(ev, per):
    if "CLOSE3" not in ev:
        return pd.DataFrame()
    e = ev["CLOSE3"]
    p = per["CLOSE3"]
    rows = []
    sel = p[p["mode"] == "raw"]
    for (m, s, direction, alpha, gap), g in sel[sel.pure_normal == 0].groupby(
            ["method", "model_seed", "direction", "alpha", "gap"]):
        x = e[(e.method == m) & (e.model_seed == s) & (e.direction == direction) & (e.alpha == alpha)]
        x = x[x.gap.astype(str) == str(gap)]
        per_series = x.groupby("key").agg(n=("event_id", "size"), cov=("covered", "sum"), hit=("hit", "sum"),
                                          split=("segments", lambda v: int((v > 1).sum())))
        both_hit = int((per_series.hit == per_series.n).sum())
        rows.append(dict(method=m, model_seed=s, direction=direction, alpha=alpha, gap=gap,
                         series=len(per_series), events=int(per_series.n.sum()), covered=int(per_series["cov"].sum()),
                         hit=int(per_series.hit.sum()), split_events=int(per_series.split.sum()),
                         all_events_hit_series=both_hit, missed_all_series=int((per_series["cov"] == 0).sum()),
                         shared_segment_alarms=int(g.multi_event_alarms.sum()),
                         TP=int(g.TP.sum()), FP=int(g.FP.sum()), FN=int(g.FN.sum()), TP11=int(g.TP11.sum())))
    return pd.DataFrame(rows)


def aggregate(scored, name, keys, sums):
    parts = []
    for b in S_BATCHES + STRESS:
        p = scored / b / name
        if p.exists():
            d = pd.read_csv(p, dtype={"key": str}, keep_default_na=False)
            d["batch"] = b
            parts.append(d)
    if not parts:
        return pd.DataFrame()
    d = pd.concat(parts, ignore_index=True)
    d = pd.concat([d.assign(scope=d.batch), d[d.batch.isin(S_BATCHES)].assign(scope="S")])
    return d.groupby(["scope"] + keys)[sums].sum().reset_index()


def decisions(contr, seeds_sum, risk_dec, exch, n7_status, track=None):
    rows = []

    def add(**kw):
        base = dict(scope="", model="N6", seed=26011, reference="", direction="Bi", alpha="max",
                    metric="author_F1max", denominator="", numeric_status="", eligible_independent="",
                    claim_status="", gap="")
        base.update(kw)
        rows.append(base)

    add(scope="R_NF", reference="N0_Bi;V2_Bi", numeric_status="NOT_RUN", eligible_independent=False,
        claim_status="NOT_RUN", gap="no approved unseen real source list (real_manifest absent); prior real DEV only")
    res = {}
    for ref in ("N0", "V2"):
        sel = contr[(contr.contrast == f"N6_Bi-{ref}_Bi") & (contr.alpha == "max")]
        byscope = {r.scope: r._asdict() for r in sel.itertuples()}
        ok = s_pass(byscope) if "S" in byscope else False
        missing = "S" not in byscope or byscope["S"].get("status") != "OK"
        res[ref] = ok
        st = "INCOMPLETE" if missing else ("PASS" if ok else "FAIL")
        add(scope="S10-S12", reference=f"{ref}_Bi", numeric_status=st, eligible_independent=True, claim_status=st,
            denominator="3 seeds x 4 backgrounds, 864 pairs",
            gap="synthetic in-generator confirmation only" + ("; " + V2_NOTE if ref == "V2" else ""))
    both = res["N0"] and res["V2"]
    add(scope="S10-S12", reference="N0_Bi+V2_Bi", metric="beats_both", numeric_status="PASS" if both else "FAIL",
        eligible_independent=True, claim_status="PASS" if both else "FAIL",
        gap="new-S only; a cross-scope claim also needs R_NF, which is NOT_RUN")
    f = contr[(contr.scope == "S") & (contr.contrast == "N6_Bi-N0_F") & (contr.alpha == "max")]
    if len(f):
        fr = {r.scope: r._asdict() for r in contr[(contr.contrast == "N6_Bi-N0_F") & (contr.alpha == "max")].itertuples()}
        okf = s_pass(fr)
        add(scope="S10-S12", reference="N0_F", metric="beats_released_forward",
            numeric_status="PASS" if okf else "FAIL", eligible_independent=True, claim_status="PASS" if okf else "FAIL")
    for r in seeds_sum.itertuples():
        add(scope="S10-S12", seed="all", reference=r.reference, alpha=r.alpha, metric="initialization_stability",
            numeric_status="PASS" if r.stable_all_five else ("CONSISTENT" if r.direction_consistent else "FAIL"),
            eligible_independent=True,
            claim_status="PASS" if r.stable_all_five else "FAIL",
            gap=f"primary_pass={r.primary_pass}; direction_consistent={r.direction_consistent}")
    for r in risk_dec.itertuples():
        add(scope=r.scope, reference=r.reference, alpha=r.alpha, metric="fixed_alpha_risk",
            numeric_status=r.status, claim_status=r.status, eligible_independent=r.scope != "R_NF")
    for r in exch.itertuples() if len(exch) else []:
        if r.bin == "long" or r.alpha != 0.1 or r.direction != "Bi":
            continue
        add(scope=r.scope, reference=r.reference, alpha=0.1, metric=f"short_{r.bin}_{r.kind}_retained",
            denominator=r.both + r.old_only + r.new_only + r.neither,
            numeric_status="PASS" if r.not_decreased else "FAIL", claim_status="PASS" if r.not_decreased else "FAIL")
    add(scope="S10-S12", model="N7", reference="N6;N7_copy;N7_mean", metric="cross_layer_gain",
        numeric_status=n7_status, claim_status=n7_status)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scored", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    scored = a.scored or legacy.work() / "scored"
    out = a.out or scored / "summary"
    out.mkdir(parents=True, exist_ok=True)
    per, ev = load(scored)
    t, best, macro, fixed = thresholds_table(per)
    nf.write_csv(t, out / "thresholds.csv")
    nf.write_csv(best, out / "f1max_by_group.csv")
    nf.write_csv(macro, out / "f1max.csv")
    contr, scopes = contrasts_table(per)
    nf.write_csv(contr, out / "contrasts.csv")
    sd, ss = seed_table(scopes)
    nf.write_csv(sd, out / "seed_stability.csv")
    nf.write_csv(ss, out / "seed_stability_summary.csv")
    risk = risk_table(per)
    nf.write_csv(risk, out / "risk_by_arm.csv")
    rd = risk_decisions(risk)
    nf.write_csv(rd, out / "risk_decisions.csv")
    cells, exch, ret, track = short_tables(ev)
    nf.write_csv(cells, out / "event_cells.csv")
    nf.write_csv(exch, out / "event_exchange.csv")
    nf.write_csv(ret, out / "original_retention.csv")
    nf.write_csv(track, out / "tracked_events.csv")
    nf.write_csv(quiet_table(per), out / "quiet.csv")
    nf.write_csv(split_quality(ev, per), out / "split_quality.csv")
    nf.write_csv(aggregate(scored, "location_by_mask.csv.gz", ["mask", "direction", "alpha", "locator", "bin"],
                           ["N", "C", "P", "TP", "FP", "FN", "TP11"]), out / "location_by_mask.csv")
    cap = aggregate(scored, "capacity.csv.gz", ["mask", "direction", "alpha", "bin"],
                    ["N", "C", "K_any", "K4", "K4p", "P_U", "P_p"])
    if len(cap):
        cap["order_ok"] = ((cap.K4 <= cap.K4p) & (cap.K4p <= cap.K_any) & (cap.K_any <= cap.C) & (cap.C <= cap.N) &
                           (cap.P_U <= cap.K4) & ((cap.P_p < 0) | (cap.P_p <= cap.K4p)))
    nf.write_csv(cap, out / "capacity.csv")
    nov = aggregate(scored, "normal_overlap.csv.gz", ["kind", "direction", "alpha", "cell", "class"], ["n"])
    nf.write_csv(nov, out / "normal_overlap.csv")
    layer = contr[contr.kind == "layers"]
    n7_rows = layer[layer.scope == "S"]
    if not len(n7_rows) or (n7_rows.status != "OK").all():
        n7_status = "NOT_RUN"
    else:
        main_ = n7_rows[n7_rows.contrast.str.endswith("#26011") & n7_rows.contrast.str.startswith("N7_Bi")]
        n7_status = "PASS" if len(main_) and (main_["diff"] > 0).all() and (main_.group_lo > 0).all() else "FAIL"
    nf.write_csv(contr[contr.kind.isin(["control", "direction", "secondary", "interaction"])], out / "paired_controls.csv")
    nf.write_csv(contr[contr.kind == "ablation"], out / "ablations.csv")
    nf.write_csv(layer, out / "layer_effects.csv")
    nf.write_csv(pd.concat([fixed.assign(table="fixed_alpha_F1"),
                            risk[risk.alpha != 0.1].assign(table="risk_strict_alphas")], ignore_index=True),
                 out / "sensitivity.csv")
    dec = decisions(contr, ss, rd, exch, n7_status, track)
    nf.write_csv(dec, out / "decisions.csv")
    fails = dec[dec.claim_status.isin(["FAIL", "INSUFFICIENT", "BLOCKED", "NOT_RUN", "INCOMPLETE"])]
    nf.write_csv(fails, out / "failures.csv")
    print(dec[["scope", "model", "reference", "alpha", "metric", "claim_status"]].to_string())


if __name__ == "__main__":
    main()

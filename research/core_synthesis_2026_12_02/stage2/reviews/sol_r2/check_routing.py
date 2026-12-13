"""Independent local replay; no writes, renderer, or encoder."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

STAGE = Path(__file__).resolve().parents[2]
B = STAGE / "agents/S2B_routing"
sys.path[:0] = [str(B), str(B / "followup1"), str(B / "followup2")]
import s2_harness as h
import run_followup1 as f
import run_part_a as a


def v2(items, labels):
    gates = h.normal_calibrations(items)
    for held in h.BASES:
        changed = dict(items)
        for c in ("N0", "N1"):
            item = items[held, c]
            changed[held, c] = item | {
                k: item[k] * 100.0 for k in ("lmp", "tile", "num", "raw", "lmp_views")
            }
        _, _, actual, gate = h.run_outer_fold(items, labels, held)
        _, _, perturbed, perturbed_gate = h.run_outer_fold(changed, labels, held)
        assert actual == perturbed and gates[held] == gate == perturbed_gate
    print(f"R1 x100 perturbation rerun: all {len(actual) * len(h.BASES)} fold/arm taus bit-equal")

    view_cases = cp_cases = 0
    raster_proxy_cases = 0
    for (base, cond), item in items.items():
        x = h.make_cond_inputs(item, gates[base])
        for branch in ("tile", "num"):
            mask, _ = h.make_mask("DET_TRIM", x, branch)
            expanded = np.convolve(mask.astype(int), np.ones(33, dtype=int), mode="same") > 0
            blocked = np.array([expanded[s:s + h.WIN].any() for s in h.STARTS])
            acc = np.zeros(h.T)
            count = np.zeros(h.T)
            reachable = np.zeros(h.T, dtype=bool)
            for i, start in enumerate(h.STARTS):
                sl = slice(start, start + h.WIN)
                if blocked[i]:
                    reachable[sl] = True
                else:
                    acc[sl] += item["lmp_views"][i]
                    count[sl] += 1
            expected = item["lmp"].copy()
            use = reachable & ~mask & (count > 0)
            expected[use] = acc[use] / count[use]
            missing = reachable & ~mask & (count == 0)
            expected[missing] = item[branch][missing]
            np.testing.assert_array_equal(h.view_excluded_lmp(x, mask, item[branch]), expected)
            view_cases += 1

            hit = np.abs(np.diff(x["raw"], prepend=x["raw"][0])) > gates[base]["cp_hi"]
            cp = np.zeros(h.T, dtype=bool)
            for a, b in h.runs(x["lmp"] > gates[base]["lmp_hi"]):
                pts = np.flatnonzero(hit[a:b]) + a
                if len(pts):
                    pad = 32 if len(pts) == 1 else 8
                    cp[max(0, pts[0] - pad):min(h.T, pts[-1] + pad + 1)] = True
            np.testing.assert_array_equal(h.make_mask("CP_SEGMENT", x, branch)[0], cp)
            cp_cases += 1
        raster_proxy_cases += len(h.views_for_mask(mask, 0))
    print("Independent v2 ±16 VIEW cases, [a,b) CP cases; raw-overlap DET_NUM view pairs:",
          view_cases, cp_cases, raster_proxy_cases)
    p = pd.read_csv(B / "v2/h3_parity.csv")
    assert len(p) == 224 and (p.abs_diff == 0).all()


def metrics_for_ws(scores, labels, taus):
    out = {}
    for (base, cond, method), value in scores.items():
        if cond.startswith("WS|"):
            for metric, y in h.h.metric_values(value, labels[base, cond], taus[base, method], 1.).items():
                out[base, cond, method, metric] = y
    return pd.Series(out, name="value").rename_axis(["base", "cond", "method", "metric"])


def followup1(items, labels):
    ref = "SCALE_SAFE_VIEWEX_DET_TRIM_NUM"
    same = "ORACLE_REPAIR_SAME_MASK_SAFE_DET_NUM"
    gold = "ORACLE_REPAIR_GOLD_MASK_SAFE_NUM"
    scores, diags, taus, _, _ = f.run_followup_lobo(items, labels)
    hsh = pd.read_csv(B / "followup1/score_hashes.csv")
    assert len(hsh) == len(scores)
    assert all(h.sha_array(scores[r.base, r.cond, r.method]) == r.score_sha256
               for r in hsh.itertuples(index=False))
    print("Followup1 score hashes match:", len(hsh), "; 12 new arm names:", len(f.NEW_METHODS))
    print("Followup1 same/gold own tau minus candidate tau:",
          [(b, taus[b, same] - taus[b, ref], taus[b, gold] - taus[b, ref]) for b in h.BASES])
    print("2×2 all four normal tau equal for each base/branch:",
          all(len({v for (b, m), v in taus.items() if b == base and m.startswith("ORACLE_2X2_")
                   and m.endswith(branch)}) == 1 for base in h.BASES for branch in f.BRANCHES))

    verify = pd.read_csv(B / "followup1/oracle_2x2_conditions.csv")
    decomp = pd.read_csv(B / "followup1/oracle_2x2_factor_decomposition.csv")
    detail = pd.read_csv(B / "followup1/condition_metrics.csv")
    for r in decomp.itertuples(index=False):
        table = detail[(detail.group == r.group) & (detail.metric == r.metric) &
                       detail.method.str.startswith("ORACLE_2X2_") & detail.method.str.endswith(r.branch)]
        means = table.pivot(index=["base", "cond"], columns="method", values="value").groupby("base").mean()
        y00, y01, y10, y11 = (means[f"ORACLE_2X2_{c}_{r.branch}"] for c in
                              ("NO_PRESERVE_FROZEN", "NO_PRESERVE_RECOMPUTED",
                               "PRESERVE_FROZEN", "PRESERVE_RECOMPUTED"))
        a, b, interaction = (y10 - y00 + y11 - y01) / 2, (y01 - y00 + y11 - y10) / 2, y11 - y10 - y01 + y00
        np.testing.assert_allclose([a.mean(), b.mean(), interaction.mean()],
                                   [r.preserve_factor_shapley, r.scale_recompute_factor_shapley, r.interaction], atol=1e-14)
    print(f"Independent 2×2 Shapley/interaction rows: {len(decomp)}; source cell rows: {len(verify)}")

    repaired_context = "SAME_CONTEXT_ONLY_FROZEN"
    own_scale = "SAME_ALL_FULL_RZ"
    preserve_view = "PRESERVE_VIEWEX"
    preserve_ct = "PRESERVE_SAME_ALL"
    subset = {k: y for k, y in scores.items() if k[2] in (ref, same, gold)}
    more_tau = dict(taus)
    for base in h.BASES:
        for method in (repaired_context, own_scale, preserve_view, preserve_ct):
            more_tau[base, method] = taus[base, ref]
    out_of_reach = empty = 0
    for (base, cond), item in items.items():
        if not cond.startswith("WS|"):
            continue
        d = diags[base, cond, ref]
        mask = d["mask"]
        reachable = h.context_reachable(h.local.expand_points(mask, 16))
        route = h.view_excluded_lmp(item, mask, item["num"])
        repaired = np.where(mask, item["lmp"], item["ctilde_lmp"])
        restricted = np.where(reachable & ~mask, item["ctilde_lmp"], route)
        znum = h.h.robust_z(item["num"])
        stats = d["safe_lmp_median"], d["safe_lmp_scaled_mad"]
        subset[base, cond, repaired_context] = 0.5 * (f.rz_with_stats(restricted, *stats) + znum)
        subset[base, cond, own_scale] = h.zfuse(repaired, item["num"])
        zoriginal = h.h.robust_z(item["lmp"])
        for name, lmp in ((preserve_view, route), (preserve_ct, repaired)):
            y = h.zfuse(lmp, item["num"])
            y[mask] = np.maximum(y[mask], zoriginal[mask])
            subset[base, cond, name] = y
        empty += not mask.any()
        out_of_reach += np.count_nonzero((~reachable) & (repaired != route))
    print("WS empty DET masks; ctilde changed stitched points outside candidate reach:", empty, out_of_reach)
    raw = metrics_for_ws(subset, labels, more_tau)
    ws = raw.groupby(["base", "method", "metric"]).mean().groupby(["method", "metric"]).mean().unstack()
    for a, b in ((same, ref), (gold, same), (repaired_context, ref), (own_scale, ref), (preserve_ct, preserve_view)):
        delta = ws.loc[a] - ws.loc[b]
        print(a, "minus", b, delta[["vus_pr", "weak_local_ap", "strong_coverage_1pct",
                                     "shift128_inner64_coverage_1pct", "far_point_1pct"]].to_dict())
    oracle = pd.read_csv(B / "followup1/oracle_same_mask_headroom.csv")
    for r in oracle[oracle.group == "WS"].itertuples(index=False):
        np.testing.assert_allclose([ws.loc[ref, r.metric], ws.loc[same, r.metric], ws.loc[gold, r.metric]],
                                   [r.candidate_mean_at_fixed_tau, r.same_mask_ctilde_mean_at_fixed_tau,
                                    r.gold_mask_ctilde_same_rule_mean_at_fixed_tau], atol=1e-14)
    vus = raw.xs("vus_pr", level="metric").unstack("method").groupby("base").mean()
    print("Paired base CI of same-mask minus route VUS:", h.bootstrap_ci((vus[same] - vus[ref]).to_numpy()))
    matched = pd.read_csv(B / "followup1/matched_fp_targets.csv")
    cols = [c for c in matched if c.endswith("_actual_far")]
    ref_alarm = matched.reference_alarm_points.to_numpy()
    counts = np.rint(matched[cols].to_numpy() * matched.reference_exterior_points.to_numpy()[:, None]).astype(int)
    short = ref_alarm[:, None] - counts
    print("Matched-FP deficit points across base/method: min/max/number nonzero",
          int(short.min()), int(short.max()), int((short != 0).sum()),
          "; floating floor undercounts:", int(np.sum(np.floor(matched.target_event_exterior_far.to_numpy()
                         * matched.reference_exterior_points.to_numpy()) < ref_alarm)))
    print("Matched-FP SAME vs ROUTE counts delta:",
          (counts[:, cols.index(same + "_actual_far")] - counts[:, cols.index(ref + "_actual_far")]).tolist())
    primary = pd.read_csv(B / "followup1/matched_fp_summary.csv")
    print("Matched-FP primary+same coverage:", primary[(primary.method.isin((ref, same))) &
          primary.metric.isin(("strong_coverage_1pct", "shift128_inner64_coverage_1pct"))][
              ["method", "metric", "mean"]].to_dict("records"))


def followup2_part_a(items):
    archived = pd.read_csv(B / "followup2/candidate_score_hashes.csv")
    gates = h.normal_calibrations(items)
    n = 0
    for held in h.BASES:
        scores, _ = a.scores_under_gate(items, gates[held])
        subset = archived[archived.base == held]
        for r in subset.itertuples(index=False):
            assert h.sha_array(scores[r.base, r.cond, r.method]) == r.score_sha256
        n += len(subset)
        for b, c in (k for k in items if k[0] == held):
            assert np.array_equal(scores[b, c, "VIEWEX_0_SCALESAFE_0_PRESERVE_0"], scores[b, c, "ZFUSE_NUM"])
            assert np.array_equal(scores[b, c, "VIEWEX_0_SCALESAFE_1_PRESERVE_0"], scores[b, c, "SCALE_SAFE_ONLY"])
    print("Followup2 Part A factor/control fingerprints match:", n, "; duplicate anchor/scale-control identities 144/144")


if __name__ == "__main__":
    items, labels, _, _ = h.build_data()
    v2(items, labels)
    followup1(items, labels)
    followup2_part_a(items)

"""Read-only local DEV checks; run with PYTHONDONTWRITEBYTECODE=1."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

stage = Path(__file__).resolve().parents[2]
routing_dir = stage / "agents/S2B_routing"
state_dir = stage / "agents/S2E_state"
sys.path[:0] = [str(routing_dir), str(state_dir)]

import s2_harness as routing
import replay_state as state

NON_ORACLE = tuple(m for m in routing.ALL_METHODS if m not in routing.ORACLE_METHODS)


def fold_thresholds(items, scores, gate_tau, labels):
    """One outer fold's frozen gate for both calibration and held-out inference."""
    current = routing.calibrate_final(scores, NON_ORACLE)
    corrected = {}
    expected = pd.read_csv(routing_dir / "thresholds.csv")
    for row in expected.itertuples(index=False):
        if row.threshold.startswith("eval_") and (row.held_base, row.threshold[5:]) in current:
            assert np.isclose(current[row.held_base, row.threshold[5:]], row.value,
                              rtol=1e-14, atol=1e-14)
    for held in routing.BASES:
        normals = {key: item for key, item in items.items()
                   if key[0] != held and key[1] in ("N0", "N1")}
        routed, _ = routing.run_all_candidates(normals, dict.fromkeys(routing.BASES, gate_tau[held]))
        for methods in routing.METHOD_FAMILIES.values():
            for method in methods:
                outputs = [routed[b, c, method] for b, c in normals]
                corrected[held, method] = routing.h.threshold_from(outputs, routing.EVAL_FAR)
    changed = [(b, m, current[b, m], v) for (b, m), v in corrected.items()
               if not np.isclose(current[b, m], v, atol=1e-14, rtol=1e-14)]
    print(f"Fold-consistent eval tau changes {len(changed)}/{len(corrected)}:",
          [(b, m, round(old, 6), round(new, 6)) for b, m, old, new in changed])
    assert changed
    switches = 0
    metric_changes = dict.fromkeys(("far_point_1pct", "fa_ep_per_1k_1pct",
                                    "strong_coverage_1pct", "shift128_inner64_coverage_1pct"), 0)
    for held, method, old, new in changed:
        for (base, cond), lb in labels.items():
            if base != held:
                continue
            score = scores[base, cond, method]
            switches += int(np.count_nonzero((score > old) != (score > new)))
            before = routing.h.metric_values(score, lb, old, 1.0)
            after = routing.h.metric_values(score, lb, new, 1.0)
            for metric in metric_changes.keys() & before.keys():
                metric_changes[metric] += before[metric] != after[metric]
    print("Point alarm switches", switches, "changed conditions per metric", metric_changes)
    return current, corrected


def check_outer_fold_intervention(items, current, correct):
    held = "AR2_202612010001"
    modified = dict(items)
    for c in ("N0", "N1"):
        item = items[held, c]
        modified[held, c] = item | {
            key: item[key] * 100.0 for key in ("lmp", "tile", "num", "raw", "lmp_views")
        }
    changed_tau = routing.normal_calibrations(modified)
    assert changed_tau[held] == routing.normal_calibrations(items)[held]
    normals = {key: item for key, item in modified.items() if key[1] in ("N0", "N1")}
    routed, _ = routing.run_all_candidates(normals, changed_tau)
    frozen, _ = routing.run_all_candidates(normals, dict.fromkeys(routing.BASES, changed_tau[held]))
    modified_current = routing.calibrate_final(routed, NON_ORACLE)
    differences = []
    for methods in routing.METHOD_FAMILIES.values():
        for m in methods:
            calibrated = routing.h.threshold_from(
                [frozen[b, c, m] for b, c in normals if b != held], routing.EVAL_FAR
            )
            assert calibrated == correct[held, m]
            if current[held, m] != modified_current[held, m]:
                differences.append((m, round(current[held, m], 6), round(modified_current[held, m], 6)))
    print("Changed only held-out N0/N1, current held-out tau changes:", differences)
    assert differences


def check_view_and_cp(items, gate_tau, diagnostics):
    cp_examples = []
    view_delta = []
    for key, item in items.items():
        base, cond = key
        inputs = routing.make_cond_inputs(item, gate_tau[base])
        for branch in ("tile", "num"):
            method = f"VIEW_EXCLUDE_DET_TRIM_{branch.upper()}"
            mask = diagnostics[base, cond, method]["mask"]
            actual = routing.view_excluded_lmp(inputs, mask, item[branch])
            plain_views = np.array([not mask[s:s + routing.WIN].any() for s in routing.STARTS])
            expanded = np.convolve(mask.astype(int), np.ones(33, dtype=int), mode="same") > 0
            safe_views = np.array([not expanded[s:s + routing.WIN].any() for s in routing.STARTS])
            expected = item["lmp"].copy()
            wider = item["lmp"].copy()
            for p in np.flatnonzero(~mask):
                indexes = np.flatnonzero((routing.STARTS <= p) & (p < routing.STARTS + routing.WIN))
                for available, result in ((plain_views, expected), (safe_views, wider)):
                    selected = indexes[available[indexes]]
                    result[p] = (
                        item["lmp_views"][selected, p - routing.STARTS[selected]].mean()
                        if selected.size else item[branch][p]
                    )
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-14)
            n = int(np.count_nonzero(~np.isclose(actual, wider, atol=1e-14, rtol=0)))
            if n:
                view_delta.append((base, cond, branch, n))

        mask = diagnostics[base, cond, "GATE_CP_SEGMENT_NUM"]["mask"]
        hits = np.abs(np.diff(item["raw"], prepend=item["raw"][0])) > gate_tau[base]["cp_hi"]
        strict_mask = np.zeros_like(mask)
        for a, b in routing.runs(item["lmp"] > gate_tau[base]["lmp_hi"]):
            points = np.flatnonzero(hits[a:b]) + a
            if points.size:
                pad = 32 if points.size == 1 else 8
                strict_mask[max(0, points[0] - pad):min(routing.T, points[-1] + pad + 1)] = True
        if not np.array_equal(mask, strict_mask):
            cp_examples.append((base, cond, int(mask.sum()), int(strict_mask.sum())))
    print(f"VIEW actual matches literal disjoint query restitch 288/288; with ±16: "
          f"{len(view_delta)}/288 change, {sum(r[-1] for r in view_delta)} score points, first={view_delta[:1]}")
    print(f"CP ±32 search vs registered in-run search: {len(cp_examples)}/144 masks differ; "
          f"first 3={cp_examples[:3]}; extra triggers={sum(old != 0 and new == 0 for _, _, old, new in cp_examples)}")
    assert view_delta and cp_examples


def check_parity_and_bootstrap(scores, labels, diagnostics, items, gate_tau):
    recorded = pd.read_csv(routing_dir / "h3_parity.csv")
    summary = pd.read_csv(routing_dir / "metric_summary.csv")
    parity = routing.parity_table(summary)
    pd.testing.assert_frame_equal(parity, recorded, atol=0, rtol=0)
    assert (parity.abs_diff == 0).all()
    print("H3 shared aggregate comparisons:", parity.groupby("legacy_method").size().to_dict(),
          "total", len(parity), "max", parity.abs_diff.max())
    legacy = pd.read_csv(routing.H3 / "fusion_metric_summary.csv").query("method == 'FZ_TRIM_TILE'")
    method = "ORACLE_CT_OLDCONTRACT"
    routing.install_oracles(scores, diagnostics, items, labels, gate_tau)
    tau = routing.calibrate_final(scores, (method,))
    target = {(r.group, r.metric) for r in legacy.itertuples(index=False)}
    observed = []
    for (base, cond), lb in labels.items():
        group = "BEN" if cond.startswith("BEN_") else routing.group_for(cond)
        if group not in set(legacy.group):
            continue
        metrics = routing.h.metric_values(scores[base, cond, method], lb, tau[base, method], 1.0)
        observed.extend((base, group, metric, value) for metric, value in metrics.items()
                        if (group, metric) in target)
    rows = pd.DataFrame(observed, columns=["base", "group", "metric", "value"])
    means = rows.groupby(["group", "metric", "base"]).value.mean().groupby(level=[0, 1]).mean()
    actual = legacy.merge(means.rename("replay"), on=["group", "metric"], validate="one_to_one")
    assert len(actual) == len(target) == 28
    oracle_error = (actual["mean"] - actual.replay).abs().max()
    assert oracle_error < 1e-14
    print("Independent correctly mapped H3 oracle replay:", len(actual), "cells; max diff", oracle_error)

    details = pd.read_csv(routing_dir / "condition_metrics.csv")
    arm = "VIEW_EXCLUDE_DET_TRIM_NUM"
    control = "ZFUSE_NUM"
    sub = details[(details.group == "WS") & (details.metric == "weak_local_ap")
                  & details.method.isin([arm, control])]
    pairs = sub.pivot(index=["base", "cond"], columns="method", values="value")
    deltas = (pairs[arm] - pairs[control]).groupby("base").mean().to_numpy()
    idx = np.random.default_rng(202612021003).integers(0, 6, (10_000, 6))
    ci = np.quantile(deltas[idx].mean(axis=1), [.025, .975])
    published = pd.read_csv(routing_dir / "paired_deltas.csv").query(
        "group == 'WS' and metric == 'weak_local_ap' and method == @arm and control == @control"
    ).iloc[0]
    np.testing.assert_allclose([deltas.mean(), *ci], published[["mean_diff", "ci95_lo", "ci95_hi"]].astype(float))
    print("Independent paired base bootstrap, WS VIEW NUM vs ZFUSE_NUM weak AP:", deltas.mean(), ci)


def check_state(items, labels):
    b = pd.read_csv(routing_dir / "score_hashes.csv").query("method == 'ZFUSE_NUM'")
    e = pd.read_csv(state_dir / "score_hashes.csv").query("method == 'ZFUSE_NUM'")
    equality = b.merge(e, on=["base", "cond", "method"], suffixes=("_b", "_e"), validate="one_to_one")
    assert len(equality) == 144 and (equality.score_sha256_b == equality.score_sha256_e).all()
    b = pd.read_csv(routing_dir / "condition_metrics.csv").query("method == 'ZFUSE_NUM'")
    e = pd.read_csv(state_dir / "condition_metrics.csv").query("method == 'ZFUSE_NUM'")
    joined = b.merge(e, on=["base", "cond", "method", "metric"], suffixes=("_b", "_e"), validate="one_to_one")
    sub = joined[~joined.metric.str.endswith("contrast_iqr")]
    assert len(sub) > 0 and (sub.value_b == sub.value_e).all() and (sub.tau == sub.tau_1pct).all()
    print("ZFUSE_NUM: 144/144 score hashes,",
          len(sub), "shared condition metrics and corresponding tau values exact;",
          len(joined) - len(sub), "contrast rows use different denominators")

    stored = pd.read_csv(state_dir / "score_hashes.csv").set_index(["base", "cond", "method"])
    raw_hash = pd.read_csv(state_dir / "regenerated_raw_hashes.csv").set_index(["base", "cond"])
    first_event = min(e["start"] for lb in labels.values() for e in lb["events"])
    warmup_local_ap = 0
    early_strong = 0
    fully_cold_inner64 = []
    for (base, cond), item in items.items():
        x = item["raw"]
        assert routing.sha_array(x) == raw_hash.loc[(base, cond), "raw_sha256"]
        fixed, adaptive = state.forecast_innovations(x)
        _, cp = state.cp_segments(x)
        for method, score in zip(("AR_INNOV_FIXED", "AR_INNOV_ADAPT", "CP_STATE"), (fixed, adaptive, cp)):
            assert routing.sha_array(score) == stored.loc[(base, cond, method), "score_sha256"]
        for event in labels[base, cond]["events"]:
            a, b = event["start"], event["end"]
            early_strong += event["cls"] == "strong" and a < state.FIT_WINDOW
            if b - a == 128 and (a + b) // 2 + 32 <= state.FIT_WINDOW:
                fully_cold_inner64.append((base, cond))
        weak = routing.h.span(labels[base, cond], "weak")
        warmup_local_ap += bool(weak and weak[0] - 240 < state.FIT_WINDOW)
    print(f"S2E candidate replay hashes 432/432 exact; earliest event {first_event}; "
          f"{early_strong} strong spans start in warm-up; {warmup_local_ap} weak AP neighborhoods "
          f"overlap warm-up; full inner64 zero by construction for {fully_cold_inner64}")
    e = pd.read_csv(state_dir / "condition_metrics.csv")
    inner = e[(e.metric == "shift128_inner64_coverage_1pct") &
              e.method.isin(("AR_INNOV_FIXED", "AR_INNOV_ADAPT"))]
    cold = pd.MultiIndex.from_frame(inner[["base", "cond"]]).isin(fully_cold_inner64)
    for name, frame in (("all", inner), ("exclude entirely cold inner64", inner[~cold])):
        print(name, frame.groupby(["method", "group", "base"]).value.mean()
              .groupby(level=[0, 1]).mean().to_dict())

    x = np.r_[np.zeros(96), np.full(64, 8.0), np.zeros(96)]
    original = state.forecast_innovations(np.tile(x, 3))
    altered_series = np.tile(x, 3)
    altered_series[500:] += np.sin(np.arange(len(altered_series) - 500))
    perturbed = state.forecast_innovations(altered_series)
    for a, b in zip(original, perturbed):
        np.testing.assert_array_equal(a[:500], b[:500])
    segments, score = state.cp_segments(x)
    print("CP on isolated up/down rectangular event:", segments, "score values", np.unique(score).tolist())
    assert segments == [(0, 96), (96, 160), (160, 256)] and np.unique(score).size == 1


def main():
    items, labels, _, _ = routing.build_data()
    gate_tau = routing.normal_calibrations(items)
    scores, diagnostics = routing.run_all_candidates(items, gate_tau)
    assert len(items) == 144 and len(diagnostics) == 1440
    assert all(np.isfinite(score).all() for score in scores.values())
    assert all(np.isfinite(item[field]).all() for item in items.values()
               for field in ("lmp_views", "lmp", "tile", "num", "basep", "joint", "raw"))
    for (base, _), item in items.items():
        assert routing.test_candidate_invariance(item, gate_tau[base])["candidate_method_checks"] == 11
    print("All 144 inputs finite; 1440 candidate outputs finite; 1584 metadata invariance checks pass")
    current, corrected = fold_thresholds(items, scores, gate_tau, labels)
    check_outer_fold_intervention(items, current, corrected)
    check_view_and_cp(items, gate_tau, diagnostics)
    check_parity_and_bootstrap(scores, labels, diagnostics, items, gate_tau)
    check_state(items, labels)


if __name__ == "__main__":
    main()

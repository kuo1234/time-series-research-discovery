"""Replay the frozen six-base DEV pilot score store; no encoder or training.

Use the original DEV condition evaluator and both historical operating points
(1% primary; 2% retained in the condition table). Summary rows use a common
condition set within a base and equal weights across bases. Paired intervals
resample the six base deltas, with thresholds fixed at the original LOBO fits.
Weak, strong and position strata are marginal slices within WS, W or S.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ARMS = (
    "BASE_P", "TINT_P", "TILE_P", "INDEP_VIEW", "SHARED_VIEW", "SHARED_TOKEN",
    "ZFUSE_P", "ZFUSE_TINT",
)
J, I, V = "SHARED_TOKEN", "SHARED_VIEW", "INDEP_VIEW"
PAIRS = ((J, I), (I, V), (J, V), (J, "ZFUSE_P"), (J, "ZFUSE_TINT"), (J, "BASE_P"), (J, "TILE_P"))
WEAK = ("SPIKE4_a0.4", "SHIFT32_a0.4")
STRONG = ("SPIKE4_a5", "SHIFT128_a3")
POS = ("SAME", "NEAR", "FAR")
NORMAL = ("N0", "N1")
NEGATIVE = NORMAL + ("BEN_LVL", "BEN_AMP")
ANOMALY_METRICS = ("ap_all", "vus_pr_all", "far_point@0.01", "far_point_halo@0.01")
WEAK_METRICS = ("ap_weak_local", "ap_weak_halo", "recall_weak@0.01", "cover_weak@0.01")
STRONG_METRICS = ("ap_strong_local", "ap_strong_halo", "recall_strong@0.01", "cover_strong@0.01")
NEGATIVE_METRICS = ("far_point@0.01", "fa_ep_per_1k@0.01")
METRICS = {
    "WS": ANOMALY_METRICS + WEAK_METRICS + STRONG_METRICS + ("joint_recall@0.01",),
    "W": ANOMALY_METRICS + WEAK_METRICS,
    "S": ANOMALY_METRICS + STRONG_METRICS,
    **dict.fromkeys(NEGATIVE, NEGATIVE_METRICS),
}
META_FIELDS = ("base", "gen", "seed", "split", "idx", "ph", "weak", "strong", "pos")
FARS = (0.01, 0.02)
CALIB_SOURCE = "pooled_other_bases_normal"
DEV_CODE = Path(__file__).resolve().parents[3] / "code"
REMOTE_CODE = Path.home() / "i96_r1" / "code_v5"


def unique_object(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate JSON object key")
    return result


def validate_store(store, fx):
    """Check frozen DEV identities, labels and the full score pairing before evaluation."""
    bases = sorted(fx.bases("DEV", n_per_gen=2), key=lambda base: base.name)
    names = [base.name for base in bases]
    observed = {p.stem for p in (store / "scores").glob("*.npz") if not p.stem.endswith(".pending")}
    if len(names) != 6 or set(names) != observed:
        raise ValueError(f"Expected six frozen DEV bases; missing={set(names) - observed}, extra={observed - set(names)}")
    normals = {}
    for base in bases:
        name = base.name
        expected = fx.conditions(base, weak=WEAK, strong=STRONG, pos=POS)
        meta_path = store / "meta" / f"{name}.json"
        metadata = json.loads(meta_path.read_text(), object_pairs_hook=unique_object)
        if len(expected) != 24 or metadata.keys() != expected.keys():
            raise ValueError(f"{meta_path}: expected the 24 frozen conditions")
        for cond, item in expected.items():
            actual = metadata[cond]
            if actual["labels"] != item["labels"] or any(
                field not in actual["meta"] or actual["meta"][field] != item["meta"][field]
                for field in META_FIELDS
            ):
                raise ValueError(f"{meta_path}: frozen labels or metadata mismatch in {cond}")

        path = store / "scores" / f"{name}.npz"
        with np.load(path, allow_pickle=False) as archive:
            keys = set(archive.files)
            required = {f"{arm}|{cond}" for arm in ARMS for cond in expected}
            if len(keys) != len(archive.files) or required - keys:
                raise ValueError(f"{path}: duplicate keys or missing pilot scores: {sorted(required - keys)}")
            normals[name] = {}
            for key in sorted(required):
                arm, cond = key.split("|", 1)
                score = archive[key]
                if (score.shape != (expected[cond]["labels"]["T"],)
                        or score.dtype.kind not in "fiu" or not np.isfinite(score).all()):
                    raise ValueError(f"{path}: invalid score vector for {key}")
                if cond in NORMAL:
                    normals[name][arm, cond] = score
    return normals


def calibrate(normals, ev):
    thresholds = {}
    records = []
    for base in normals:
        other = [name for name in normals if name != base]
        thresholds[base] = {}
        for arm in ARMS:
            calibration = [normals[name][arm, cond] for name in other for cond in NORMAL]
            thresholds[base][arm] = {}
            for far in FARS:
                result = ev.calibrate_threshold(calibration, far)
                thresholds[base][arm][far] = result["tau"]
                records.append({
                    "base": base, "arm": arm, "nominal_far": far, "calib_source": CALIB_SOURCE,
                    "calib_bases": ";".join(other), "calib_conditions": ";".join(NORMAL),
                    "n_calib_bases": len(other), "n_calib_series": len(calibration), **result,
                })
    return thresholds, pd.DataFrame(records)


def strata(rows):
    for kind, metrics in METRICS.items():
        selected = rows[rows.kind_c == kind]
        if selected.empty:
            continue
        yield kind, "all", "all", selected, metrics
        for field, values in (("weak", WEAK), ("strong", STRONG), ("pos", POS)):
            for value in values:
                subset = selected[selected[field] == value]
                if not subset.empty:
                    yield kind, field, value, subset, metrics


def summaries(rows, ev, names):
    arm_rows, paired_rows, base_rows = [], [], []
    info = rows.drop_duplicates("base").set_index("base")[["gen", "ph"]]
    for kind, field, value, selected, metrics in strata(rows):
        for metric in metrics:
            scores = selected.pivot(index=["base", "cond"], columns="arm", values=metric)
            if not np.isfinite(scores.to_numpy()).all():
                raise ValueError(f"Nonfinite or unpaired {metric} in {kind}/{field}={value}")
            grouped = scores.groupby(level="base", sort=True)
            levels, counts = grouped.mean(), grouped.size()
            if list(levels.index) != names:
                raise ValueError(f"Mismatch in paired bases for {kind}/{field}={value}/{metric}")
            key = {"kind_c": kind, "stratum": field, "value": value, "metric": metric}
            arm_rows.extend({
                **key, "arm": arm, "mean": levels[arm].mean(),
                "n_bases": len(levels), "n_conditions": counts.sum(),
            } for arm in ARMS)
            for a, b in PAIRS:
                # The pivot enforces exact condition pairing before within-base means.
                a_base, b_base = levels[a], levels[b]
                delta = a_base - b_base
                ci = ev.paired_bootstrap(a_base.to_dict(), b_base.to_dict())
                pair = {**key, "arm_a": a, "arm_b": b}
                boot_positive = ci.pop("frac_gt0")
                paired_rows.append({
                    **pair, **ci, "level_a": a_base.mean(), "level_b": b_base.mean(),
                    "n_conditions": counts.sum(), "frac_boot_gt0": boot_positive,
                    "frac_bases_gt0": (delta > 0).mean(),
                })
                base_rows.extend({
                    **pair, "base": name, "gen": info.at[name, "gen"], "ph": info.at[name, "ph"],
                    "level_a": a_base[name], "level_b": b_base[name], "delta": delta[name],
                    "n_conditions": counts[name],
                } for name in names)
    return tuple(pd.DataFrame(r) for r in (arm_rows, paired_rows, base_rows))


def self_test(ev):
    # Distinct per-base/arm constants make a fold leak or arm mix-up visible.
    normals = {
        f"base{i}": {(arm, cond): np.full(32, 10 * i + j) for j, arm in enumerate(ARMS) for cond in NORMAL}
        for i in range(6)
    }
    thresholds, audit = calibrate(normals, ev)
    assert thresholds["base5"][J][0.01] == 40 + ARMS.index(J)
    assert thresholds["base0"][J][0.01] == 50 + ARMS.index(J)
    assert len(audit) == 6 * len(ARMS) * len(FARS)
    assert (audit.n_calib_series == 10).all() and (audit.n_points == 320).all()
    assert not audit.apply(lambda row: row.base in row.calib_bases.split(";"), axis=1).any()
    benign = ev.evaluate([0., 1., 2., 3.], ev.make_labels(4, [], "benign"), thresholds={0.01: 1.})
    assert benign["far_point@0.01"] == 0.5  # Strict >, including the tied point in the denominator.

    rows = pd.DataFrame([
        {"base": name, "cond": cond, "gen": "test", "ph": 0, "arm": arm, "kind_c": "N0",
         "weak": None, "strong": None, "pos": None, "far_point@0.01": i * (arm == J) / 10,
         "fa_ep_per_1k@0.01": 0}
        for i, name in enumerate(normals) for cond in ("N0", "N0_test")[:1 + (i == 0)] for arm in ARMS
    ])
    _, pairs, by_base = summaries(rows, ev, list(normals))
    ji = pairs[(pairs.arm_a == J) & (pairs.arm_b == I) & (pairs.metric == "far_point@0.01")].iloc[0]
    assert ji.n_bases == 6 and ji.n_conditions == 7 and np.isclose(ji["mean"], 0.25)
    assert ji.lo < ji["mean"] < ji.hi
    ji_bases = by_base[(by_base.arm_a == J) & (by_base.arm_b == I) & (by_base.metric == "far_point@0.01")]
    assert np.allclose(ji_bases.delta, np.arange(6) / 10)
    print("P1 evaluation assertions passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("store", type=Path, nargs="?", help="root containing scores/ and meta/")
    parser.add_argument("out", type=Path, nargs="?", help="directory for the five eval* tables")
    parser.add_argument("--code-dir", type=Path, help="path to original code/ or remote code_v5/")
    parser.add_argument("--workers", type=int, default=6, choices=range(1, 7))
    parser.add_argument("--self-test", action="store_true", help="exercise calibration and pairing without a store")
    args = parser.parse_args()
    if not args.self_test and (args.store is None or args.out is None):
        parser.error("store and out are required unless using --self-test")
    code = args.code_dir or (DEV_CODE if (DEV_CODE / "eval_scores.py").is_file() else REMOTE_CODE)
    if not (code / "eval_scores.py").is_file():
        parser.error(f"eval_scores.py missing in {code}; set --code-dir")
    sys.path.insert(0, str(code.resolve()))
    import eval_scores
    import i94_fixture as fx

    if eval_scores.FARS != FARS:
        raise ValueError("Unexpected operating points in the original evaluator")
    if args.self_test:
        self_test(eval_scores.ev)
        return
    normals = validate_store(args.store, fx)
    thresholds, calibration = calibrate(normals, eval_scores.ev)
    jobs = [(args.store, name, thresholds[name], set(ARMS)) for name in normals]
    if args.workers == 1:
        batches = list(map(eval_scores._job, jobs))
    else:
        with mp.get_context("spawn").Pool(args.workers) as pool:
            batches = pool.map(eval_scores._job, jobs)
    rows = pd.DataFrame(r for batch in batches for r in batch).sort_values(["base", "cond", "arm"])
    if len(rows) != 6 * 24 * len(ARMS) or rows.duplicated(["base", "cond", "arm"]).any():
        raise ValueError("Expected exactly 1152 unique condition metrics rows")
    arms, paired, by_base = summaries(rows, eval_scores.ev, list(normals))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, frame in (
        ("eval_conditions.csv.gz", rows), ("eval_calibration.csv", calibration),
        ("eval_arm_summary.csv", arms), ("eval_paired.csv", paired), ("eval_paired_bases.csv.gz", by_base),
    ):
        path = args.out / name
        compression = {"method": "gzip", "mtime": 0} if name.endswith(".gz") else None
        frame.to_csv(path, index=False, compression=compression)
        print(f"{path}: {len(frame)} rows")


if __name__ == "__main__":
    main()

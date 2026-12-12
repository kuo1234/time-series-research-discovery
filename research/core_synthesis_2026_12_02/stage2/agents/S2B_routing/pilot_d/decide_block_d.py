#!/usr/bin/env python3
"""Prespecified Block D paired-bootstrap, Holm, safety, and sham decisions."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

import score_block_d as scorer


HERE = Path(__file__).resolve().parent
STAGE2 = HERE.parents[2]
DEFAULT_PREREG = STAGE2 / "PREREG_V1P.md"
DEFAULT_PREREG_SHA = STAGE2 / "PREREG_V1P.sha256"
DEFAULT_BUNDLE = STAGE2 / "FREEZE_BUNDLE_V1P.json"
BOOT_N = 10_000
BOOT_SEED = 20261204
PRIMARY_METRIC = "weak_local_ap"
PRIMARY_GROUP = "WS"
ARMS = ("D_KB", "D_INTERP")
REFERENCE = "D_VIEWEX"
SHAM_METHODS = ("D_KB_SHAM", "D_INTERP_SHAM")


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _base_means(
    metrics: pd.DataFrame,
    *,
    method: str,
    group: str,
    metric: str,
    condition_keys: set[tuple[str, str, str]] | None = None,
) -> pd.Series:
    rows = metrics[
        (metrics.method == method)
        & (metrics.group == group)
        & (metrics.metric == metric)
    ].copy()
    if condition_keys is not None:
        keys = set(condition_keys)
        rows = rows[
            [
                (r.fold, r.base, r.cond) in keys
                for r in rows.itertuples(index=False)
            ]
        ]
    return rows.groupby("base", sort=True).value.mean().sort_index()


def _bootstrap(values: np.ndarray, seed: int = BOOT_SEED) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or len(x) < 2:
        raise ValueError(f"expected at least two paired base values, got {x.shape}")
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, len(x), size=(BOOT_N, len(x)))
    return x[ids].mean(axis=1)


def _paired_delta(
    metrics: pd.DataFrame,
    method: str,
    reference: str,
    group: str,
    metric: str,
    *,
    condition_keys: set[tuple[str, str, str]] | None = None,
    min_bases: int = 6,
) -> tuple[np.ndarray, dict]:
    a = _base_means(
        metrics, method=method, group=group, metric=metric,
        condition_keys=condition_keys,
    )
    b = _base_means(
        metrics, method=reference, group=group, metric=metric,
        condition_keys=condition_keys,
    )
    common = a.index.intersection(b.index)
    if len(common) < min_bases:
        raise ValueError(
            f"{method}-{reference} {group}/{metric}: expected at least "
            f"{min_bases} paired bases, "
            f"got {len(common)}"
        )
    delta = (a.loc[common] - b.loc[common]).to_numpy(float)
    draws = _bootstrap(delta)
    return delta, {
        "mean_diff": float(delta.mean()),
        "ci95_lo": float(np.quantile(draws, 0.025)),
        "ci95_hi": float(np.quantile(draws, 0.975)),
        "n_pos": int((delta > 0).sum()),
        "n_neg": int((delta < 0).sum()),
        "n_base": int(len(delta)),
        "base_differences": {
            str(base): float(value) for base, value in zip(common, delta)
        },
    }


def _primary_holm(metrics: pd.DataFrame) -> tuple[list[dict], np.ndarray]:
    deltas, draws_by_arm, p_values = {}, {}, {}
    for arm in ARMS:
        delta, _stats = _paired_delta(
            metrics, arm, REFERENCE, PRIMARY_GROUP, PRIMARY_METRIC
        )
        deltas[arm] = delta
    rng = np.random.default_rng(BOOT_SEED)
    ids = rng.integers(0, 6, size=(BOOT_N, 6))
    for arm in ARMS:
        draws_by_arm[arm] = deltas[arm][ids].mean(axis=1)
        p_values[arm] = float(np.mean(draws_by_arm[arm] <= 0))
    ordered = sorted(
        ARMS,
        key=lambda arm: (p_values[arm], 0 if arm == "D_KB" else 1),
    )
    rows = []
    stopped = False
    for rank, arm in enumerate(ordered, start=1):
        alpha = 0.025 if rank == 1 else 0.05
        draws = draws_by_arm[arm]
        lower = float(np.quantile(draws, alpha))
        upper = float(np.quantile(draws, 1.0 - alpha))
        reject = bool(not stopped and p_values[arm] < alpha)
        rows.append({
            "arm": arm,
            "contrast": f"{arm}-{REFERENCE}",
            "metric": f"{PRIMARY_GROUP} {PRIMARY_METRIC}",
            "mean_diff": float(deltas[arm].mean()),
            "holm_rank": rank,
            "bootstrap_one_sided_p": p_values[arm],
            "step_alpha": alpha,
            "one_sided_ci_lower": lower,
            "one_sided_ci_upper": upper,
            "holm_pass": reject,
            "stepdown_stopped": stopped,
            "n_pos": int((deltas[arm] > 0).sum()),
            "n_neg": int((deltas[arm] < 0).sum()),
        })
        if not reject:
            stopped = True
    return rows, draws_by_arm[ordered[0]]


def _safety_failures(metrics: pd.DataFrame, arm: str) -> list[dict]:
    failures = []
    for metric, bound in (
        ("strong_coverage_1pct", -0.05),
        ("shift128_inner64_coverage_1pct", -0.10),
    ):
        _delta, stats = _paired_delta(metrics, arm, REFERENCE, "S", metric)
        if stats["ci95_lo"] < bound:
            failures.append({
                "arm": arm, "group": "S", "metric": metric,
                "observed_ci95": [stats["ci95_lo"], stats["ci95_hi"]],
                "failed_rule": f"CI lower >= {bound}",
            })
    for group in ("N0", "N1", "BEN_LVL", "BEN_AMP", "W"):
        for metric, bound in (
            ("far_point_1pct", 0.01),
            ("fa_ep_per_1k_1pct", 0.50),
        ):
            _delta, stats = _paired_delta(
                metrics, arm, REFERENCE, group, metric
            )
            if stats["ci95_hi"] > bound:
                failures.append({
                    "arm": arm, "group": group, "metric": metric,
                    "observed_ci95": [stats["ci95_lo"], stats["ci95_hi"]],
                    "failed_rule": f"CI upper <= {bound}",
                })
    return failures


def _equivalence_90(
    metrics: pd.DataFrame, arm: str
) -> dict:
    delta, _stats = _paired_delta(
        metrics, arm, REFERENCE, PRIMARY_GROUP, PRIMARY_METRIC
    )
    draws = _bootstrap(delta)
    lo, hi = np.quantile(draws, [0.05, 0.95])
    return {
        "ci90": [float(lo), float(hi)],
        "equivalent_pm_0_02": bool(lo >= -0.02 and hi <= 0.02),
    }


def _sham_effect(
    metrics: pd.DataFrame,
    arm: str,
    sham_manifest: dict,
) -> dict:
    all_pairable = {
        tuple(value.split("|", 2))
        for value in sham_manifest["comparison_subset"]
    }
    if len(all_pairable) != 114:
        return {
            "evaluable": False,
            "reason": "frozen sham manifest does not contain the 114 preregistered pairable cases",
        }
    subset = {key for key in all_pairable if key[2].startswith("WS|")}
    if not subset:
        return {"evaluable": False, "reason": "empty predeclared sham subset"}
    sham_method = f"{arm}_SHAM"
    present = metrics[
        (metrics.method == sham_method)
        & (metrics.group == PRIMARY_GROUP)
        & (metrics.metric == PRIMARY_METRIC)
    ]
    if present.base.nunique() < 2:
        return {
            "evaluable": False,
            "reason": "fewer than two bases in the sham score table",
            "pairable_bases": int(present.base.nunique()),
        }
    observed = {
        (str(row.fold), str(row.base), str(row.cond))
        for row in present.itertuples(index=False)
    }
    if observed != subset:
        return {
            "evaluable": False,
            "reason": "sham WS weak-AP rows do not exactly cover the pairable WS subset",
            "expected_pairable_conditions": len(subset),
            "observed_pairable_conditions": len(observed),
        }
    _sham_delta, sham_stats = _paired_delta(
        metrics, sham_method, REFERENCE, PRIMARY_GROUP, PRIMARY_METRIC,
        condition_keys=subset, min_bases=2,
    )
    _main_delta, main_stats = _paired_delta(
        metrics, arm, REFERENCE, PRIMARY_GROUP, PRIMARY_METRIC,
        condition_keys=subset, min_bases=2,
    )
    if sham_stats["n_base"] != 6 or main_stats["n_base"] != 6:
        return {
            "evaluable": False,
            "reason": "pairable subset does not include all six bases",
            "pairable_conditions": len(subset),
            "pairable_bases": sham_stats["n_base"],
        }
    below_half = (
        main_stats["mean_diff"] > 0
        and sham_stats["mean_diff"] < 0.5 * main_stats["mean_diff"]
    )
    return {
        "evaluable": True,
        "pairable_conditions_all": len(all_pairable),
        "pairable_ws_conditions": len(subset),
        "main_delta_on_pairable_subset": main_stats["mean_diff"],
        "sham_delta_on_pairable_subset": sham_stats["mean_diff"],
        "sham_below_half_main_increment": bool(below_half),
    }


def _arm_result_shas(run_dir: Path, run_manifest: dict) -> dict[str, str]:
    path = run_dir / "score_hashes.csv"
    expected = run_manifest.get("output_sha256", {}).get(path.name)
    if not path.is_file() or not expected or sha_file(path) != expected:
        raise ValueError("score_hashes.csv is missing or not bound by run_manifest")
    provenance = run_manifest.get("repair_result_provenance")
    if not isinstance(provenance, list):
        raise ValueError("run manifest lacks validated S2C repair-result provenance")
    result = {}
    for item in provenance:
        arm = item.get("arm")
        if arm not in ARMS:
            continue
        if arm in result:
            raise ValueError(f"run manifest has duplicate result manifests for {arm}")
        digest = item.get("result_manifest_sha256")
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError(f"run manifest has an invalid S2C result SHA for {arm}")
        result[arm] = digest
    if set(result) != set(ARMS):
        raise ValueError("both S2C main-arm result manifest SHAs are required")
    return result


def _verify_trigger(
    path: Path,
    prereg_sha: str,
    bundle_sha: str,
    arm_result_shas: dict[str, str],
    sham_arms_present: set[str],
) -> dict:
    sidecar = path.with_suffix(".sha256")
    if not path.is_file() or not sidecar.is_file():
        raise FileNotFoundError("a SHA-bound conditional sham trigger is required")
    parts = sidecar.read_text().strip().split()
    if not parts or sha_file(path) != parts[0]:
        raise ValueError("sham trigger SHA-256 mismatch")
    trigger = json.loads(path.read_text())
    if trigger.get("prereg_sha256") != prereg_sha:
        raise ValueError("trigger prereg SHA does not match this run")
    if trigger.get("freeze_bundle_sha256") != bundle_sha or trigger.get("bundle_sha256") != bundle_sha:
        raise ValueError("trigger freeze-bundle SHA does not match this run")
    if trigger.get("main_arm_result_sha256") != arm_result_shas:
        raise ValueError("trigger does not bind both current main-arm results")
    pending = trigger.get("pending_sham_arms")
    valid_sham_arms = {"D_SHAM_KB", "D_SHAM_INTERP"}
    if (
        not isinstance(pending, list)
        or pending != sorted(set(pending))
        or not set(pending).issubset(valid_sham_arms)
    ):
        raise ValueError("trigger has an invalid pending_sham_arms list")
    present_shams = {
        "D_SHAM_KB" if arm == "D_KB" else "D_SHAM_INTERP"
        for arm in sham_arms_present
    }
    if not present_shams.issubset(set(pending)):
        raise ValueError("sham result supplied for an arm absent from the trigger")
    decision_path = Path(trigger.get("decision_manifest", ""))
    decision_sha = trigger.get("decision_sha256")
    if (
        not decision_path.is_file()
        or sha_file(decision_path) != decision_sha
        or trigger.get("decide_output_sha256") != decision_sha
    ):
        raise ValueError("trigger does not bind an unchanged decision output")
    decision = json.loads(decision_path.read_text())
    expected_pending = sorted(
        f"D_SHAM_{row['arm'].removeprefix('D_')}"
        for row in decision.get("arm_decisions", [])
        if row.get("status") == "PENDING_CONDITIONAL_SHAM"
    )
    if pending != expected_pending:
        raise ValueError("trigger must include every and only pending sham arm")
    manifest_path = Path(trigger.get("decision_artifact_manifest", ""))
    if (
        not manifest_path.is_file()
        or sha_file(manifest_path) != trigger.get("decision_artifact_manifest_sha256")
    ):
        raise ValueError("trigger decision-artifact manifest is missing or changed")
    decision_manifest = json.loads(manifest_path.read_text())
    if (
        decision_manifest.get("freeze_bundle_sha256") != bundle_sha
        or decision_manifest.get("prereg_sha256") != prereg_sha
        or decision_manifest.get("main_arm_result_sha256") != arm_result_shas
        or decision_manifest.get("outputs_sha256", {}).get("decision.json")
        != decision_sha
    ):
        raise ValueError("trigger does not bind the decision outputs and both arm results")
    if trigger.get("approved_by") != "root":
        raise ValueError("conditional sham trigger is not approved by the main model")
    approval = trigger.get("approval_sha256")
    signed = {key: value for key, value in trigger.items() if key != "approval_sha256"}
    if approval != scorer.canonical_sha(signed):
        raise ValueError("conditional sham trigger approval hash is invalid")
    return trigger


def _write_outputs(
    out_dir: Path,
    paired_rows: list[dict],
    holm_rows: list[dict],
    decision: dict,
    *,
    run_dir: Path,
    prereg_sha: str,
    bundle_sha: str,
    arm_result_shas: dict[str, str],
    trigger_arms: list[str],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=False)
    outputs = {
        "paired_deltas.csv": out_dir / "paired_deltas.csv",
        "holm_primary.csv": out_dir / "holm_primary.csv",
        "decision.json": out_dir / "decision.json",
    }
    pd.DataFrame(paired_rows).to_csv(outputs["paired_deltas.csv"], index=False)
    pd.DataFrame(holm_rows).to_csv(outputs["holm_primary.csv"], index=False)
    outputs["decision.json"].write_text(json.dumps(decision, indent=2) + "\n")
    decision_manifest = {
        "format_version": 1,
        "prereg_sha256": prereg_sha,
        "freeze_bundle_sha256": bundle_sha,
        "scorer_run_manifest_sha256": sha_file(run_dir / "run_manifest.json"),
        "main_arm_result_sha256": arm_result_shas,
        "outputs_sha256": {
            name: sha_file(path) for name, path in outputs.items()
        },
    }
    manifest_path = out_dir / "decision_manifest.json"
    manifest_path.write_text(json.dumps(decision_manifest, indent=2, sort_keys=True) + "\n")
    manifest_sha = sha_file(manifest_path)
    (out_dir / "decision_manifest.sha256").write_text(
        f"{manifest_sha}  decision_manifest.json\n"
    )
    if trigger_arms:
        sham_arm_names = sorted(
            f"D_SHAM_{arm.removeprefix('D_')}" for arm in trigger_arms
        )
        trigger = {
            "format_version": 1,
            "status": "AWAITING_MAIN_MODEL_SIGNOFF",
            "pending_sham_arms": sham_arm_names,
            "prereg_sha256": prereg_sha,
            "bundle_sha256": bundle_sha,
            "freeze_bundle_sha256": bundle_sha,
            "decision_manifest": str(outputs["decision.json"].resolve()),
            "decision_sha256": sha_file(outputs["decision.json"]),
            "decide_output_sha256": sha_file(outputs["decision.json"]),
            "decision_artifact_manifest": str(manifest_path.resolve()),
            "decision_artifact_manifest_sha256": manifest_sha,
            "main_arm_result_sha256": arm_result_shas,
        }
        trigger_path = out_dir / "sham_trigger.json"
        trigger_path.write_text(json.dumps(trigger, indent=2, sort_keys=True) + "\n")
        (out_dir / "sham_trigger.sha256").write_text(
            f"{sha_file(trigger_path)}  sham_trigger.json\n"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--sham-manifest",
        type=Path,
        default=HERE / "sham_manifest.json",
    )
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--prereg", type=Path, default=DEFAULT_PREREG)
    parser.add_argument("--prereg-sha", type=Path, default=DEFAULT_PREREG_SHA)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--bundle-sha", type=Path)
    parser.add_argument("--trigger", type=Path)
    args = parser.parse_args()

    freeze = scorer.verify_freeze_inputs(
        args.prereg, args.prereg_sha, args.bundle, args.bundle_sha
    )
    prereg_sha = freeze["prereg_sha256"]
    bundle_sha = freeze["bundle_sha256"]

    metrics_path = args.run_dir / "condition_metrics.csv"
    if not metrics_path.is_file():
        raise FileNotFoundError(metrics_path)
    run_manifest_path = args.run_dir / "run_manifest.json"
    if not run_manifest_path.is_file():
        raise FileNotFoundError(run_manifest_path)
    run_manifest_sha_path = args.run_dir / "run_manifest.sha256"
    if (
        not run_manifest_sha_path.is_file()
        or not run_manifest_sha_path.read_text().strip().split()
        or sha_file(run_manifest_path)
        != run_manifest_sha_path.read_text().strip().split()[0]
    ):
        raise ValueError("run_manifest.json SHA-256 sidecar is missing or invalid")
    run_manifest = json.loads(run_manifest_path.read_text())
    if run_manifest.get("runner_sha256") != sha_file(Path(scorer.__file__)):
        raise ValueError("run manifest was not produced by this frozen Block D scorer")
    for output_path in (metrics_path, args.run_dir / "score_hashes.csv"):
        expected_sha = run_manifest.get("output_sha256", {}).get(output_path.name)
        if not expected_sha or not output_path.is_file() or sha_file(output_path) != expected_sha:
            raise ValueError(f"{output_path.name} does not match scorer run manifest")
    if not run_manifest.get("no_encode") or not run_manifest.get("no_training"):
        raise ValueError("scorer run manifest does not certify zero-encode execution")
    if (
        run_manifest.get("prereg_sha256") != prereg_sha
        or run_manifest.get("freeze_bundle_sha256") != bundle_sha
    ):
        raise ValueError("scorer run was not produced under these frozen inputs")
    metrics = pd.read_csv(metrics_path)
    out_dir = args.out_dir or (args.run_dir / "decision")
    if out_dir.exists():
        raise FileExistsError(f"refusing to overwrite {out_dir}")
    if not args.sham_manifest.is_file():
        raise FileNotFoundError(args.sham_manifest)
    sham_sidecar = args.sham_manifest.with_suffix(".sha256")
    if not sham_sidecar.is_file() or sha_file(args.sham_manifest) != (
        sham_sidecar.read_text().split()[0]
    ):
        raise ValueError("sham manifest SHA-256 verification failed")
    if run_manifest.get("sham_manifest_sha256") != sha_file(args.sham_manifest):
        raise ValueError("scorer run and decision sham manifests differ")
    sham_manifest = json.loads(args.sham_manifest.read_text())
    if sham_manifest.get("status") != "BLIND_FROZEN_BEFORE_D_OUTCOME_ACCESS":
        raise ValueError("decision requires the blind-frozen sham manifest")

    present_methods = set(metrics.method.unique())
    sham_methods_present = present_methods.intersection(SHAM_METHODS)
    arm_result_shas = _arm_result_shas(args.run_dir, run_manifest)
    if sham_methods_present:
        score_hashes = pd.read_csv(args.run_dir / "score_hashes.csv")
        full_pairable = {
            tuple(value.split("|", 2))
            for value in sham_manifest["comparison_subset"]
        }
        if len(full_pairable) != 114:
            raise ValueError("sham manifest must freeze exactly 114 pairable conditions")
        for method in sham_methods_present:
            rows = score_hashes[score_hashes.method == method]
            observed = {
                (str(row.fold), str(row.base), str(row.cond))
                for row in rows.itertuples(index=False)
            }
            if observed != full_pairable:
                raise ValueError(
                    f"{method} score hashes must cover exactly all 114 pairable cases"
                )
    if sham_methods_present and args.trigger is None:
        raise ValueError("sham scores require the original SHA-bound trigger")
    if args.trigger is not None:
        triggered_primary_arms = {
            "D_KB" if method == "D_KB_SHAM" else "D_INTERP"
            for method in sham_methods_present
        }
        _verify_trigger(
            args.trigger, prereg_sha, bundle_sha, arm_result_shas,
            triggered_primary_arms,
        )

    paired_rows = []
    for method in sorted(metrics.method.unique()):
        if method == REFERENCE:
            continue
        for reference in (REFERENCE, "D_NONE"):
            if reference not in metrics.method.unique():
                continue
            for group in sorted(metrics.group.unique()):
                for metric in sorted(metrics.metric.unique()):
                    selected = metrics[
                        (metrics.method == method)
                        & (metrics.group == group)
                        & (metrics.metric == metric)
                    ]
                    if selected.empty:
                        continue
                    min_bases = 2 if method in SHAM_METHODS else 6
                    if selected.base.nunique() < min_bases:
                        continue
                    _delta, stats = _paired_delta(
                        metrics, method, reference, group, metric,
                        min_bases=min_bases,
                    )
                    paired_rows.append({
                        "method": method, "reference": reference,
                        "group": group, "metric": metric, **stats,
                    })

    holm_rows, _ = _primary_holm(metrics)
    arm_decisions = []
    trigger_arms = []
    for arm in ARMS:
        failures = _safety_failures(metrics, arm)
        holm = next(row for row in holm_rows if row["arm"] == arm)
        equivalence = _equivalence_90(metrics, arm)
        if failures:
            pre_sham_status = "SAFETY_FAIL"
        elif not holm["holm_pass"]:
            pre_sham_status = "NOT_DEMONSTRATED"
        else:
            pre_sham_status = "PENDING_CONDITIONAL_SHAM"

        sham_method = f"{arm}_SHAM"
        sham_effect = None
        final_status = pre_sham_status
        if sham_method in present_methods:
            if pre_sham_status != "PENDING_CONDITIONAL_SHAM":
                raise ValueError(
                    f"{sham_method} present but {arm} was not sham-trigger eligible"
                )
            sham_effect = _sham_effect(metrics, arm, sham_manifest)
            if not sham_effect["evaluable"]:
                final_status = "SHAM_NOT_EVALUABLE"
            elif sham_effect["sham_below_half_main_increment"]:
                final_status = "DEMONSTRATED"
            else:
                final_status = "NOT_DEMONSTRATED_NONSPECIFIC"
        elif pre_sham_status == "PENDING_CONDITIONAL_SHAM":
            trigger_arms.append(arm)

        arm_decisions.append({
            "arm": arm,
            "status": pre_sham_status,
            "status_before_sham": pre_sham_status,
            "final_status": final_status,
            "holm_primary": holm,
            "equivalence_90": equivalence,
            "safety_failures": failures,
            "sham_effect": sham_effect,
        })

    overall = (
        "SAFETY_FAIL" if any(r["status"] == "SAFETY_FAIL" for r in arm_decisions)
        else "PENDING_CONDITIONAL_SHAM" if trigger_arms
        else "DEMONSTRATED" if any(r["final_status"] == "DEMONSTRATED" for r in arm_decisions)
        else "NOT_DEMONSTRATED"
    )
    decision = {
        "status": overall,
        "primary_endpoint": "WS weak local AP",
        "holm_method": (
            "one-sided base bootstrap p=P(delta<=0); Holm step-down at .025 then .05; "
            "stop after first non-rejection; ties order D_KB first"
        ),
        "bootstrap_draws": BOOT_N,
        "bootstrap_seed": BOOT_SEED,
        "prereg_sha256": prereg_sha,
        "freeze_bundle_sha256": bundle_sha,
        "arm_result_sha256": arm_result_shas,
        "arm_decisions": arm_decisions,
        "trigger_arms": trigger_arms,
        "safety_rule": (
            "S strong coverage CI lower >= -.05; S inner64 lower >= -.10; "
            "N0/N1/BEN_LVL/BEN_AMP/W FAR and episodes CI upper <= +.01/+ .50"
        ),
        "equivalence_rule": "90% base-bootstrap CI wholly within [-.02,+.02]",
        "sham_manifest_seed": sham_manifest["seed"],
    }
    _write_outputs(
        out_dir, paired_rows, holm_rows, decision,
        run_dir=args.run_dir, prereg_sha=prereg_sha, bundle_sha=bundle_sha,
        arm_result_shas=arm_result_shas, trigger_arms=trigger_arms,
    )
    print(pd.DataFrame(holm_rows).to_string(index=False))
    print((out_dir / "decision.json").read_text())


if __name__ == "__main__":
    main()

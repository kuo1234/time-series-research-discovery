#!/usr/bin/env python3
"""CPU-only §8 contract rehearsal with the formal bundle and fake ledger/worker."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
S2C = HERE.parent
STAGE2 = S2C.parents[1]
REPO = S2C.parents[4]
LEDGER_DIR = STAGE2 / "ledger"
sys.path.insert(0, str(LEDGER_DIR))

from canonical_ledger import (  # noqa: E402
    CanonicalLedgerError,
    CanonicalLedgerStore,
    EncodeCapError,
    POLICY,
)
from gate import (  # noqa: E402
    GateError,
    canonical_sha,
    file_sha,
    require,
    verify_bundle,
)
from runner import (  # noqa: E402
    require_smoke_success,
    run_reserved_batch,
    verify_sham_trigger,
)


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _file_map(root: Path, fixture_files: list[Path]) -> dict[str, str]:
    source_paths = [
        STAGE2 / "ledger/canonical_ledger.py",
        STAGE2 / "ledger/canonical_policy.json",
        S2C / "build_pilot_manifests.py",
        S2C / "analyze_block_m.py",
        S2C / "s2_fork_encoder.py",
        HERE / "build_freeze_bundle.py",
        HERE / "runner.py",
        HERE / "gate.py",
        HERE / "dispatcher.py",
        HERE / "worker.py",
        HERE / "dry_run_e2e.py",
    ]
    s2b = STAGE2 / "agents/S2B_routing/pilot_d"
    source_paths.extend(
        path for path in s2b.iterdir()
        if path.is_file() and path.suffix in {".py", ".json", ".sha256"}
    )
    paths = [*source_paths, *fixture_files]
    return {
        path.resolve().relative_to(root).as_posix(): file_sha(path)
        for path in paths
    }


def _make_bundle_fixture(temp_root: Path) -> tuple[Path, dict, list[dict]]:
    fixture_root = temp_root / "fixture"
    fake_stage2 = (
        fixture_root
        / "research/core_synthesis_2026_12_02/stage2"
    )
    artifacts = fake_stage2 / "agents/S2C_forkenc/manifests"
    artifacts.mkdir(parents=True)
    prereg = fake_stage2 / "PREREG_V1P.md"
    prereg.write_text("# Temporary CPU dry-run preregistration\n§8 contract fixture.\n")
    prereg_sidecar = fake_stage2 / "PREREG_V1P.sha256"
    prereg_sha = file_sha(prereg)
    prereg_sidecar.write_text(f"{prereg_sha}  PREREG_V1P.md\n")

    bases = [f"BASE_{index}" for index in range(6)]
    conditions = ["N0"] + [
        f"S|SHIFT128_a3|{position}"
        for position in ("SAME", "NEAR", "FAR")
    ] + [
        f"S|SPIKE4_a5|{position}"
        for position in ("SAME", "NEAR")
    ]
    _write_json(artifacts / "m_manifest.json", {
        "block": "M",
        "n_conditions": 36,
        "views_per_condition": 21,
        "conditions": [
            f"{base}|{condition}" for base in bases for condition in conditions
        ],
    })
    _write_json(artifacts / "m_forward_counts.json", {
        "counts": {"M_scheduled_exact_unique_forwards": 2139},
        "INTERP": {"scheduled_forwards": 183},
    })
    (artifacts / "m_view_manifest.jsonl").write_text("{}\n")
    _write_json(artifacts / "m_smoke_manifest.json", {
        "planned_exact_forwards": 54,
        "format_version": 1,
    })
    _write_json(artifacts / "d_manifest.json", {
        "counts": {
            "outer_lobo_unique_forwards_both_arms": 1352,
            "outer_lobo_unique_D_KB_forwards": 676,
            "outer_lobo_unique_D_INTERP_forwards": 676,
        },
    })
    _write_json(artifacts / "d_sham_summary.json", {
        "official_pairable_conditions": 114,
        "official_raster_nonempty_view_rows_per_arm": 676,
        "per_arm_forward_cap": 700,
        "official_source_manifest_sha256": file_sha(
            STAGE2 / "agents/S2B_routing/pilot_d/sham_manifest.json"
        ),
    })
    _write_json(artifacts / "pilot_forward_counts.json", {
        "D_sham": {
            "per_arm_cap": 700,
            "exact_unique_forwards_per_arm": 676,
        },
        "smoke": {"planned_exact_forwards": 54},
        "cross_block": {
            "s2b_d_manifest_sha256": file_sha(
                STAGE2 / "agents/S2B_routing/pilot_d/d_manifest.json"
            ),
        },
    })

    cases = [
        (f"HELD_{index:03d}", f"BASE_{index:03d}", f"S|SHIFT128_a3|CASE{index:03d}")
        for index in range(114)
    ]
    masks = []
    mask_hashes = {}
    for index, key in enumerate(cases):
        mask = np.zeros(1440, dtype=bool)
        mask[100 + index] = True
        masks.append(mask)
        mask_hashes["|".join(key)] = hashlib.sha256(
            np.ascontiguousarray(mask).view(np.uint8)
        ).hexdigest()
    mask_archive = artifacts / "d_sham_masks.npz"
    np.savez_compressed(
        mask_archive,
        keys=np.asarray(["|".join(key) for key in cases], dtype=str),
        masks=np.stack(masks),
    )
    sham_views = artifacts / "d_sham_views.csv"
    with sham_views.open("w", newline="") as handle:
        fields = (
            "held_base", "base", "condition", "view", "chosen_mask_sha256",
        )
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row_index in range(676):
            held, base, condition = cases[row_index % len(cases)]
            writer.writerow({
                "held_base": held,
                "base": base,
                "condition": condition,
                "view": row_index // len(cases),
                "chosen_mask_sha256": mask_hashes[f"{held}|{base}|{condition}"],
            })
    (artifacts / "d_sham_placements.jsonl").write_text(
        "".join(json.dumps({
            "fold": held,
            "base": base,
            "condition": condition,
            "pairable": True,
        }) + "\n" for held, base, condition in cases)
    )

    artifact_files = [
        prereg,
        prereg_sidecar,
        *(path for path in artifacts.iterdir() if path.is_file()),
    ]
    files = _file_map(REPO, artifact_files)
    bundle = {
        "format_version": 1,
        "bundle_id": "stage2-v1p-v4",
        "preregistration": {
            "path": prereg.resolve().relative_to(REPO).as_posix(),
            "sha256": prereg_sha,
            "sidecar_path": prereg_sidecar.resolve().relative_to(REPO).as_posix(),
            "sidecar_sha256": file_sha(prereg_sidecar),
        },
        "files": dict(sorted(files.items())),
        "s2b_frozen_inputs": {
            "score_block_d.py": files[
                (STAGE2 / "agents/S2B_routing/pilot_d/score_block_d.py")
                .resolve().relative_to(REPO).as_posix()
            ],
            "decide_block_d.py": files[
                (STAGE2 / "agents/S2B_routing/pilot_d/decide_block_d.py")
                .resolve().relative_to(REPO).as_posix()
            ],
            "d_manifest.json": files[
                (STAGE2 / "agents/S2B_routing/pilot_d/d_manifest.json")
                .resolve().relative_to(REPO).as_posix()
            ],
            "sham_manifest.json": files[
                (STAGE2 / "agents/S2B_routing/pilot_d/sham_manifest.json")
                .resolve().relative_to(REPO).as_posix()
            ],
        },
        "status": "freeze_candidate",
    }
    bundle["content_sha256"] = canonical_sha(bundle)
    bundle_path = temp_root / "FREEZE_BUNDLE_V1P.json"
    _write_json(bundle_path, bundle)
    bundle_path.with_suffix(".sha256").write_text(
        f"{file_sha(bundle_path)}  {bundle_path.name}\n"
    )
    return bundle_path, bundle, [
        {
            "event": "history_import",
            "batch_id": "dry-run-history",
            "n_forward": 182,
        }
    ]


def _store(directory: Path) -> CanonicalLedgerStore:
    store = CanonicalLedgerStore(directory, policy=POLICY)
    store.import_history({
        "batch_id": "dry-run-history",
        "scope": "exploration",
        "n_forward": 182,
        "source_sha256": "f" * 64,
        "notes": "temporary CPU dry-run only",
    })
    return store


def _reservation(bundle_sha: str, phase: str, arm: str, batch_id: str, count: int):
    return {
        "agent": "S2C_forkenc_pilot_v1p",
        "scope": "exploration",
        "phase": phase,
        "n_forward": count,
        "n_new_input_images": count,
        "purpose": f"CPU dry-run {phase}/{arm}",
        "code_sha256": "c" * 64,
        "inputs_sha256": "d" * 64,
        "gpu_job_id": "cpu-dry-run-no-gpu",
        "gpu_device_hours_reserved": 0.05,
        "batch_id": batch_id,
        "metadata": {
            "arm": arm,
            "bundle_sha256": bundle_sha,
        },
    }


def _fake_success(store, bundle_sha: str, phase: str, arm: str,
                  batch_id: str, count: int) -> dict:
    result = run_reserved_batch(
        store,
        _reservation(bundle_sha, phase, arm, batch_id, count),
        validate_after_reserve=lambda: {"status": "byte_exact_cpu_stub"},
        dispatch=lambda _verified: {
            "status": "ok",
            "n_forward": count,
            "gpu_device_hours_actual": 0.001,
            "result_sha256": hashlib.sha256(batch_id.encode()).hexdigest(),
            "bundle_sha256": bundle_sha,
            "result_dir": "temporary-cpu-result",
        },
    )
    return result["dispatch"]


def _make_signed_trigger(
    result_root: Path, bundle_sha: str, prereg_sha: str
) -> tuple[Path, list[dict]]:
    run_dir = result_root / "s2b-score-run"
    decision_dir = run_dir / "decision"
    decision_dir.mkdir(parents=True)
    worker_results = {}
    result_provenance = []
    ledger_events = []
    for method in ("D_KB", "D_INTERP"):
        result_dir = result_root / "worker-results" / method
        result_dir.mkdir(parents=True)
        result_path = result_dir / "result_manifest.json"
        _write_json(result_path, {
            "format_version": 1,
            "status": "ok",
            "phase": "D_main",
            "arm": method,
            "bundle_sha256": bundle_sha,
            "score_outputs": [],
        })
        result_sha = file_sha(result_path)
        worker_results[method] = (result_path, result_sha)
        result_provenance.append({
            "arm": method,
            "result_manifest": str(result_path.resolve()),
            "result_manifest_sha256": result_sha,
        })
        batch_id = f"main-{method}"
        ledger_events.extend([
            {
                "event": "reservation",
                "batch_id": batch_id,
                "phase": "D_main",
                "arm": method,
                "bundle_sha256": bundle_sha,
            },
            {
                "event": "result",
                "batch_id": batch_id,
                "status": "ok",
                "bundle_sha256": bundle_sha,
                "result_sha256": result_sha,
            },
        ])
    _write_json(run_dir / "run_manifest.json", {
        "freeze_bundle_sha256": bundle_sha,
        "prereg_sha256": prereg_sha,
        "no_encode": True,
        "no_training": True,
        "repair_result_provenance": result_provenance,
    })
    decision_json = decision_dir / "decision.json"
    _write_json(decision_json, {
        "prereg_sha256": prereg_sha,
        "freeze_bundle_sha256": bundle_sha,
        "trigger_arms": ["D_KB", "D_INTERP"],
        "arm_decisions": [
            {"arm": "D_KB", "status": "PENDING_CONDITIONAL_SHAM"},
            {"arm": "D_INTERP", "status": "PENDING_CONDITIONAL_SHAM"},
        ],
    })
    decision_manifest = decision_dir / "decision_manifest.json"
    _write_json(decision_manifest, {
        "format_version": 1,
        "freeze_bundle_sha256": bundle_sha,
        "prereg_sha256": prereg_sha,
        "scorer_run_manifest_sha256": file_sha(run_dir / "run_manifest.json"),
        "main_arm_result_sha256": {
            method: worker_results[method][1] for method in ("D_KB", "D_INTERP")
        },
        "outputs_sha256": {"decision.json": file_sha(decision_json)},
    })
    decision_manifest_sha = file_sha(decision_manifest)
    main_arm_result_sha = {
        method: worker_results[method][1] for method in ("D_KB", "D_INTERP")
    }
    trigger = {
        "format_version": 1,
        "status": "APPROVED",
        "pending_sham_arms": ["D_SHAM_INTERP", "D_SHAM_KB"],
        "prereg_sha256": prereg_sha,
        "bundle_sha256": bundle_sha,
        "freeze_bundle_sha256": bundle_sha,
        "decision_manifest": str(decision_json.resolve()),
        "decision_sha256": file_sha(decision_json),
        "decide_output_sha256": file_sha(decision_json),
        "decision_artifact_manifest": str(decision_manifest.resolve()),
        "decision_artifact_manifest_sha256": decision_manifest_sha,
        "main_arm_result_sha256": main_arm_result_sha,
        "approved_by": "root",
    }
    trigger["approval_sha256"] = canonical_sha(trigger)
    trigger_path = result_root / "sham_trigger.json"
    _write_json(trigger_path, trigger)
    trigger_path.with_suffix(".sha256").write_text(
        f"{file_sha(trigger_path)}  {trigger_path.name}\n"
    )
    return trigger_path, ledger_events


def _make_s2b_bundle_fixture(
    temp_root: Path,
) -> tuple[Path, Path, Path, Path, str]:
    """Create an ephemeral frozen-input bundle accepted by the real S2B CLI."""
    s2b_dir = STAGE2 / "agents/S2B_routing/pilot_d"
    sys.path.insert(0, str(s2b_dir))
    import freeze_contract

    fixture = temp_root / "s2b-freeze"
    fixture.mkdir()
    prereg = fixture / "PREREG_V1P.md"
    prereg.write_text("# Temporary CPU-only V1P fixture\nSynthetic interface test only.\n")
    prereg_sidecar = fixture / "PREREG_V1P.sha256"
    prereg_sha = file_sha(prereg)
    prereg_sidecar.write_text(f"{prereg_sha}  PREREG_V1P.md\n")
    files = {
        relative: file_sha(REPO / relative)
        for relative in sorted(freeze_contract.REQUIRED_BUNDLE_FILES)
    }
    files[prereg.resolve().relative_to(REPO).as_posix()] = prereg_sha
    files[prereg_sidecar.resolve().relative_to(REPO).as_posix()] = file_sha(
        prereg_sidecar
    )
    bundle = {
        "format_version": 1,
        "bundle_id": "stage2-v1p-v4-cpu-interface-fixture",
        "status": "freeze_candidate",
        "preregistration": {
            "path": prereg.resolve().relative_to(REPO).as_posix(),
            "sha256": prereg_sha,
            "sidecar_path": prereg_sidecar.resolve().relative_to(REPO).as_posix(),
            "sidecar_sha256": file_sha(prereg_sidecar),
        },
        "files": dict(sorted(files.items())),
    }
    bundle["content_sha256"] = canonical_sha(bundle)
    bundle_path = fixture / "FREEZE_BUNDLE_V1P.json"
    _write_json(bundle_path, bundle)
    bundle_sidecar = bundle_path.with_suffix(".sha256")
    bundle_sha = file_sha(bundle_path)
    bundle_sidecar.write_text(f"{bundle_sha}  {bundle_path.name}\n")
    return bundle_path, bundle_sidecar, prereg, prereg_sidecar, bundle_sha


def _array_f64_sha(values: np.ndarray) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(values, dtype="<f8").view(np.uint8)
    ).hexdigest()


def _make_s2b_worker_result(
    result_root: Path,
    *,
    arm: str,
    bundle_sha: str,
    expected: dict,
) -> tuple[Path, str]:
    """Build score-cache fixtures with the real S2B pixel/recipe provenance."""
    cache_method = {
        "D_KB": "D_KB",
        "D_INTERP": "D_INTERP",
        "D_SHAM_KB": "D_KB_SHAM",
        "D_SHAM_INTERP": "D_INTERP_SHAM",
    }[arm]
    phase = "D_main" if arm in {"D_KB", "D_INTERP"} else "D_sham"
    result_dir = result_root / "worker-results" / arm
    result_dir.mkdir(parents=True)
    archive_path = result_dir / "repair_view_scores.npz"
    matrices: dict[str, np.ndarray] = {}
    provenance_rows = []
    expected_rows = sorted(expected.items())
    for (fold, base, condition, view), expected_provenance in expected_rows:
        cache_key = f"{cache_method}|{fold}|{base}|{condition}"
        matrix = matrices.setdefault(
            cache_key, np.zeros((21, 240), dtype="<f8")
        )
        provenance_rows.append({
            "fold": fold,
            "arm": arm,
            "view": int(view),
            "ref": "original_c_FINAL",
            "base": base,
            "condition": condition,
            "original_pixel_sha256": expected_provenance["original_pixel_sha256"],
            "pixel_sha256": expected_provenance["pixel_sha256"],
            "repair_recipe_sha256": expected_provenance["recipe_sha256"],
            "score_sha256": _array_f64_sha(matrix[int(view)]),
            "repair_view_score_cache_key": cache_key,
        })
    cache_shas = {
        key: _array_f64_sha(matrix)
        for key, matrix in matrices.items()
    }
    for row in provenance_rows:
        row["repair_view_score_cache_sha256"] = cache_shas[
            row["repair_view_score_cache_key"]
        ]
    np.savez_compressed(archive_path, **matrices)
    result_path = result_dir / "result_manifest.json"
    _write_json(result_path, {
        "format_version": 1,
        "status": "ok",
        "phase": phase,
        "arm": arm,
        "batch_id": f"cpu-fixture-{arm}",
        "bundle_sha256": bundle_sha,
        "n_forward": len(expected_rows),
        "output_sha256": {"repair_view_scores.npz": file_sha(archive_path)},
        "score_outputs": provenance_rows,
    })
    return result_path, file_sha(result_path)


def _s2b_cli_environment() -> dict[str, str]:
    import os

    return {
        **os.environ,
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }


def _run_s2b_score(
    *,
    bundle: Path,
    bundle_sidecar: Path,
    prereg: Path,
    prereg_sidecar: Path,
    result_inputs: list[tuple[Path, str]],
    out_dir: Path,
    include_sham: list[str] | None = None,
) -> dict:
    scorer = STAGE2 / "agents/S2B_routing/pilot_d/score_block_d.py"
    command = [
        sys.executable, str(scorer),
        "--prereg", str(prereg),
        "--prereg-sha", str(prereg_sidecar),
        "--bundle", str(bundle),
        "--bundle-sha", str(bundle_sidecar),
        "--out-dir", str(out_dir),
    ]
    for manifest, digest in result_inputs:
        command.extend((
            "--repair-result-manifest", str(manifest),
            "--repair-result-sha256", digest,
        ))
    for method in include_sham or []:
        command.extend(("--include-sham", method))
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False,
        env=_s2b_cli_environment(),
    )
    if completed.returncode != 0:
        raise AssertionError(
            "S2B score_block_d.py CPU interface failed:\n"
            f"{completed.stdout[-4000:]}\n{completed.stderr[-4000:]}"
        )
    manifest_path = out_dir / "run_manifest.json"
    run_manifest = json.loads(manifest_path.read_text())
    require(
        run_manifest.get("no_encode") is True
        and run_manifest.get("no_training") is True,
        "S2B scorer did not certify zero-encode CPU execution",
    )
    return run_manifest


def _force_pending_metrics(run_dir: Path) -> None:
    """Mark only the synthetic outcome table as a pending-trigger fixture."""
    import pandas as pd

    metrics_path = run_dir / "condition_metrics.csv"
    metrics = pd.read_csv(metrics_path)
    reference = metrics[metrics.method == "D_VIEWEX"].set_index(
        ["fold", "base", "cond", "group", "metric"]
    ).value
    for index, row in metrics.iterrows():
        if row.method not in {"D_KB", "D_INTERP"}:
            continue
        key = (row.fold, row.base, row.cond, row.group, row.metric)
        if key not in reference.index:
            raise AssertionError(f"S2B output lacks D_VIEWEX pairing row {key}")
        value = float(reference.loc[key])
        if row.group == "WS" and row.metric == "weak_local_ap":
            value += 0.1
        metrics.at[index, "value"] = value
    metrics.to_csv(metrics_path, index=False)
    run_manifest_path = run_dir / "run_manifest.json"
    run_manifest = json.loads(run_manifest_path.read_text())
    run_manifest["output_sha256"]["condition_metrics.csv"] = file_sha(metrics_path)
    run_manifest["cpu_dry_run_synthetic_outcomes_only"] = True
    _write_json(run_manifest_path, run_manifest)
    (run_dir / "run_manifest.sha256").write_text(
        f"{file_sha(run_manifest_path)}  run_manifest.json\n"
    )


def _run_s2b_decide(
    *,
    run_dir: Path,
    out_dir: Path,
    bundle: Path,
    bundle_sidecar: Path,
    prereg: Path,
    prereg_sidecar: Path,
    trigger: Path | None = None,
) -> dict:
    decider = STAGE2 / "agents/S2B_routing/pilot_d/decide_block_d.py"
    command = [
        sys.executable, str(decider),
        "--run-dir", str(run_dir),
        "--out-dir", str(out_dir),
        "--prereg", str(prereg),
        "--prereg-sha", str(prereg_sidecar),
        "--bundle", str(bundle),
        "--bundle-sha", str(bundle_sidecar),
    ]
    if trigger is not None:
        command.extend(("--trigger", str(trigger)))
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False,
        env=_s2b_cli_environment(),
    )
    if completed.returncode != 0:
        raise AssertionError(
            "S2B decide_block_d.py CPU interface failed:\n"
            f"{completed.stdout[-4000:]}\n{completed.stderr[-4000:]}"
        )
    decision_path = out_dir / "decision.json"
    return json.loads(decision_path.read_text())


def _approve_s2b_trigger(path: Path) -> None:
    trigger = json.loads(path.read_text())
    trigger["status"] = "APPROVED"
    trigger["approved_by"] = "root"
    trigger["approval_sha256"] = canonical_sha(
        {key: value for key, value in trigger.items() if key != "approval_sha256"}
    )
    _write_json(path, trigger)
    path.with_suffix(".sha256").write_text(
        f"{file_sha(path)}  {path.name}\n"
    )


def _run_real_s2b_cpu_interface(temp_root: Path) -> dict:
    """Exercise corrected S2B scorer/decider CLIs against CPU-only result packs."""
    s2b_dir = STAGE2 / "agents/S2B_routing/pilot_d"
    sys.path.insert(0, str(s2b_dir))
    import score_block_d as s2b_scorer

    fixture_root = temp_root / "real-s2b"
    fixture_root.mkdir()
    result_root = fixture_root / "S2_PILOT"
    result_root.mkdir()
    bundle, bundle_sidecar, prereg, prereg_sidecar, bundle_sha = (
        _make_s2b_bundle_fixture(fixture_root)
    )
    prereg_sha = file_sha(prereg)
    d_manifest, sham_manifest, masks = s2b_scorer._read_frozen_manifests()
    items, _labels, _condition_meta, _metadata = s2b_scorer.h.build_data()
    main_expected = s2b_scorer._expected_main_provenance(d_manifest)
    sham_expected = s2b_scorer._expected_sham_provenance(
        sham_manifest, masks, d_manifest, items
    )
    results = {}
    for arm, expected in (*main_expected.items(), *sham_expected.items()):
        results[arm] = _make_s2b_worker_result(
            result_root,
            arm=arm,
            bundle_sha=bundle_sha,
            expected=expected,
        )

    main_inputs = [results["D_KB"], results["D_INTERP"]]
    main_run = result_root / "s2b-main-run"
    _run_s2b_score(
        bundle=bundle,
        bundle_sidecar=bundle_sidecar,
        prereg=prereg,
        prereg_sidecar=prereg_sidecar,
        result_inputs=main_inputs,
        out_dir=main_run,
    )
    # First run the untouched S2B decision CLI on actual scorer output.
    observed_decision = _run_s2b_decide(
        run_dir=main_run,
        out_dir=main_run / "decision_observed",
        bundle=bundle,
        bundle_sidecar=bundle_sidecar,
        prereg=prereg,
        prereg_sidecar=prereg_sidecar,
    )
    # A separate explicitly synthetic metric fixture reaches the gated sham
    # branch without presenting fabricated values as scientific outcomes.
    _force_pending_metrics(main_run)
    signed_decision_dir = main_run / "decision_signed"
    signed_decision = _run_s2b_decide(
        run_dir=main_run,
        out_dir=signed_decision_dir,
        bundle=bundle,
        bundle_sidecar=bundle_sidecar,
        prereg=prereg,
        prereg_sidecar=prereg_sidecar,
    )
    trigger_path = signed_decision_dir / "sham_trigger.json"
    require(
        signed_decision.get("trigger_arms") == ["D_KB", "D_INTERP"]
        and trigger_path.is_file(),
        "synthetic S2B decision did not emit both pending sham arms",
    )
    _approve_s2b_trigger(trigger_path)

    ledger_events = []
    for arm in ("D_KB", "D_INTERP"):
        path, digest = results[arm]
        worker_result = json.loads(path.read_text())
        ledger_events.extend([
            {
                "event": "reservation",
                "batch_id": worker_result["batch_id"],
                "phase": "D_main",
                "arm": arm,
                "bundle_sha256": bundle_sha,
            },
            {
                "event": "result",
                "batch_id": worker_result["batch_id"],
                "status": "ok",
                "bundle_sha256": bundle_sha,
                "result_sha256": digest,
                "n_forward_completed": worker_result["n_forward"],
            },
        ])
    verify_sham_trigger(
        trigger_path,
        "D_SHAM_KB",
        bundle_sha,
        prereg_sha,
        result_root,
        ledger_events,
    )

    sham_inputs = [
        *main_inputs,
        results["D_SHAM_KB"],
        results["D_SHAM_INTERP"],
    ]
    sham_run = result_root / "s2b-sham-run"
    sham_run_manifest = _run_s2b_score(
        bundle=bundle,
        bundle_sidecar=bundle_sidecar,
        prereg=prereg,
        prereg_sidecar=prereg_sidecar,
        result_inputs=sham_inputs,
        out_dir=sham_run,
        include_sham=["D_KB_SHAM", "D_INTERP_SHAM"],
    )
    _force_pending_metrics(sham_run)
    final_decision = _run_s2b_decide(
        run_dir=sham_run,
        out_dir=sham_run / "decision",
        bundle=bundle,
        bundle_sidecar=bundle_sidecar,
        prereg=prereg,
        prereg_sidecar=prereg_sidecar,
        trigger=trigger_path,
    )
    supplied = {
        item["arm"] for item in sham_run_manifest["repair_result_provenance"]
    }
    require(
        supplied == {"D_KB", "D_INTERP", "D_SHAM_KB", "D_SHAM_INTERP"},
        "S2B scorer output does not record all four worker result manifests",
    )
    return {
        "status": "passed",
        "scorer_cli": "score_block_d.py",
        "decider_cli": "decide_block_d.py",
        "worker_result_arms": sorted(supplied),
        "synthetic_outcome_fixture": True,
        "observed_main_decision_status": observed_decision["status"],
        "synthetic_trigger_arms": signed_decision["trigger_arms"],
        "final_decision_status": final_decision["status"],
        "trigger_path_sha256": file_sha(trigger_path),
        "result_manifest_pixel_sha_fields": all(
            "pixel_sha256" in row
            for arm in ("D_KB", "D_INTERP", "D_SHAM_KB", "D_SHAM_INTERP")
            for row in json.loads(results[arm][0].read_text())["score_outputs"]
        ),
        "encode_or_gpu_calls": 0,
    }


def run_e2e(bundle_path: Path | None = None) -> dict:
    bundle_path = (
        bundle_path or (STAGE2 / "FREEZE_BUNDLE_V1P.json")
    ).resolve()
    runner = HERE / "runner.py"
    preflight = subprocess.run(
        [
            sys.executable, str(runner),
            "--mode", "cpu-preflight",
            "--stub-gpu",
            "--self-test-offline-ledger",
            "--bundle", str(bundle_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if preflight.returncode != 0:
        raise AssertionError(
            "formal CPU preflight with the supplied freeze bundle failed:\n"
            f"{preflight.stdout[-4000:]}\n{preflight.stderr[-4000:]}"
        )
    preflight_result = json.loads(preflight.stdout)
    require(
        preflight_result.get("status")
        == "bundle_verified_encode_not_authorized_by_this_check"
        and preflight_result.get("stub_gpu", {}).get("forward_calls") == 0
        and preflight_result.get("canonical_reservation_created") is False,
        "formal CPU preflight did not fail closed without a forward/reservation",
    )
    with tempfile.TemporaryDirectory(
        prefix=".dry-run-e2e-",
        dir=S2C,
    ) as temp:
        temp_root = Path(temp)
        policy = json.loads((STAGE2 / "ledger/canonical_policy.json").read_text())
        reconciliation = {
            "match": True,
            "policy": policy,
            "canonical_summary": {
                "history_import_forwards": 182,
                "confirmation_forwards": 0,
                "unfinished_jobs": [],
            },
        }
        history_events = [{
            "event": "history_import",
            "batch_id": "dry-run-history",
            "n_forward": 182,
        }]
        gate_result = verify_bundle(
            bundle_path, reconciliation, history_events
        )
        bundle_sha = gate_result["bundle_sha256"]
        prereg_sha = gate_result["prereg_sha256"]
        store = _store(temp_root / "ledger-success")

        smoke = _fake_success(store, bundle_sha, "smoke", "SMOKE", "smoke-ok", 54)
        require_smoke_success(store.snapshot()["events"])
        _fake_success(store, bundle_sha, "M", "M", "m-ok", 2139)
        _fake_success(store, bundle_sha, "D_main", "D_KB", "d-kb-ok", 676)
        _fake_success(store, bundle_sha, "D_main", "D_INTERP", "d-interp-ok", 676)

        result_root = temp_root / "S2_PILOT"
        result_root.mkdir()
        trigger_path, scorer_events = _make_signed_trigger(
            result_root, bundle_sha, prereg_sha
        )
        main_events = store.snapshot()["events"]
        combined_events = main_events + scorer_events
        verify_sham_trigger(
            trigger_path,
            "D_SHAM_KB",
            bundle_sha,
            prereg_sha,
            result_root,
            combined_events,
        )
        _fake_success(
            store, bundle_sha, "D_sham", "D_SHAM_KB", "sham-kb-ok", 676
        )
        _fake_success(
            store, bundle_sha, "D_sham", "D_SHAM_INTERP", "sham-interp-ok", 676
        )
        summary = store.snapshot()["summary"]

        # Smoke failure is terminal and cannot unlock M under the same bundle.
        failed_store = _store(temp_root / "ledger-smoke-failure")
        failed_reservation = failed_store.reserve(**_reservation(
            bundle_sha, "smoke", "SMOKE", "smoke-failed", 54
        ))
        failed_store.finish(
            batch_id=failed_reservation["row"]["batch_id"],
            status="failed",
            gpu_device_hours_actual=0.001,
        )
        try:
            failed_store.reserve(**_reservation(
                bundle_sha, "M", "M", "m-after-failed-smoke", 2139
            ))
        except CanonicalLedgerError:
            smoke_failure_rejected = True
        else:
            raise AssertionError("M reservation passed after a failed smoke")

        # A signed decision alone cannot exceed the atomic 700-forward arm cap.
        cap_store = _store(temp_root / "ledger-sham-over-cap")
        _fake_success(cap_store, bundle_sha, "smoke", "SMOKE", "cap-smoke", 54)
        cap_store.reserve(**_reservation(
            bundle_sha, "D_sham", "D_SHAM_KB", "cap-sham-676", 676
        ))
        try:
            cap_store.reserve(**_reservation(
                bundle_sha, "D_sham", "D_SHAM_KB", "cap-sham-over", 25
            ))
        except EncodeCapError:
            sham_over_cap_rejected = True
        else:
            raise AssertionError("D sham reservation exceeded its 700 arm cap")

        # An unsigned copy of the valid trigger is explicitly rejected.
        unsigned = json.loads(trigger_path.read_text())
        unsigned.pop("approved_by")
        unsigned.pop("approval_sha256")
        unsigned["approval_sha256"] = canonical_sha(unsigned)
        unsigned_path = result_root / "unsigned_trigger.json"
        _write_json(unsigned_path, unsigned)
        unsigned_path.with_suffix(".sha256").write_text(
            f"{file_sha(unsigned_path)}  {unsigned_path.name}\n"
        )
        try:
            verify_sham_trigger(
                unsigned_path,
                "D_SHAM_KB",
                bundle_sha,
                prereg_sha,
                result_root,
                combined_events,
            )
        except GateError:
            unsigned_trigger_rejected = True
        else:
            raise AssertionError("unsigned D sham trigger was accepted")

        # Altered bundle bytes fail before any ledger call.
        mismatch_path = temp_root / "bundle-mismatch.json"
        mismatch_path.write_text(bundle_path.read_text() + " ")
        mismatch_path.with_suffix(".sha256").write_text(
            bundle_path.with_suffix(".sha256").read_text()
        )
        try:
            verify_bundle(mismatch_path, reconciliation, history_events)
        except GateError:
            bundle_sha_mismatch_rejected = True
        else:
            raise AssertionError("bundle SHA mismatch was accepted")

        optimized = subprocess.run(
            [
                sys.executable, "-O", str(runner),
                "--mode", "cpu-preflight",
                "--self-test-fail-closed",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        optimized_rejected = (
            optimized.returncode == 2
            and "intentional fail-closed negative test" in optimized.stderr
        )
        if not optimized_rejected:
            raise AssertionError(
                f"python -O fail-closed check failed: {optimized.returncode} "
                f"{optimized.stderr}"
            )
        s2b_interface = _run_real_s2b_cpu_interface(temp_root)
        return {
            "status": "passed",
            "formal_bundle_path": str(bundle_path),
            "bundle_sha256": bundle_sha,
            "prereg_sha256": prereg_sha,
            "formal_cpu_preflight": {
                "status": preflight_result["status"],
                "ledger_source": preflight_result["ledger_source"],
                "stub_gpu_forward_calls": preflight_result["stub_gpu"]["forward_calls"],
                "cuda_queried": preflight_result["stub_gpu"]["cuda_queried"],
                "canonical_reservation_created": preflight_result[
                    "canonical_reservation_created"
                ],
            },
            "successful_phases": [
                "smoke", "M", "D_KB", "D_INTERP",
                "D_SHAM_KB", "D_SHAM_INTERP",
            ],
            "smoke_result_sha256": smoke["result_sha256"],
            "total_forwards_in_fake_ledger": summary["total_forwards"],
            "history_forwards": summary["history_import_forwards"],
            "encode_or_gpu_calls": 0,
            "negative_paths": {
                "smoke_failure_blocks_M": smoke_failure_rejected,
                "D_sham_arm_cap_700": sham_over_cap_rejected,
                "unsigned_sham_trigger": unsigned_trigger_rejected,
                "bundle_sha_mismatch": bundle_sha_mismatch_rejected,
                "python_O_explicit_gate": optimized_rejected,
            },
            "real_s2b_cpu_interface": s2b_interface,
        }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--bundle",
        type=Path,
        default=STAGE2 / "FREEZE_BUNDLE_V1P.json",
    )
    args = parser.parse_args()
    result = run_e2e(args.bundle)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (AssertionError, CanonicalLedgerError, GateError, OSError, ValueError) as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}, sort_keys=True), file=sys.stderr)
        raise SystemExit(2)

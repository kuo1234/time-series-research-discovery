#!/usr/bin/env python3
"""Fail-closed CPU preflight and reserved-batch orchestration for V1'."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable

from gate import (
    GateError,
    file_sha,
    read_json,
    require,
    repository_root,
    verify_bundle,
    require_smoke_success,
)


REPO_ROOT = Path(__file__).resolve().parents[6]
STAGE2 = REPO_ROOT / "research/core_synthesis_2026_12_02/stage2"
S2C = STAGE2 / "agents/S2C_forkenc"
PILOT = S2C / "pilot_v1p"
DEFAULT_ARTIFACTS = S2C / "manifests"
DEFAULT_LEDGER_MIRROR = STAGE2 / "ledger/canonical_stage2.jsonl"
DEFAULT_BUNDLE = STAGE2 / "FREEZE_BUNDLE_V1P.json"
DEFAULT_D_MANIFEST = STAGE2 / "agents/S2B_routing/pilot_d/d_manifest.json"
DEFAULT_SHAM_MANIFEST = STAGE2 / "agents/S2B_routing/pilot_d/sham_manifest.json"
LEDGER_MODULE_DIR = STAGE2 / "ledger"
sys.path.insert(0, str(LEDGER_MODULE_DIR))

from canonical_ledger import CanonicalLedgerClient  # noqa: E402


class StubGPU:
    """Fail if code attempts a model forward during CPU-only tests."""

    def __init__(self) -> None:
        self.forward_calls = 0

    def forward(self, *_args, **_kwargs):
        self.forward_calls += 1
        raise GateError("stub GPU forbids all ViT forwards in CPU preflight")


class DispatchFailure(GateError):
    """Dispatcher failure with optional measured GPU time."""

    def __init__(self, message: str, gpu_device_hours_actual: float | None = None):
        super().__init__(message)
        self.gpu_device_hours_actual = gpu_device_hours_actual


def canonical_sha(value: object) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def run_reserved_batch(
    ledger,
    reservation: dict,
    *,
    validate_after_reserve: Callable[[], dict],
    dispatch: Callable[[dict], dict],
) -> dict:
    """Reserve first; revalidate, dispatch, then terminally account the batch."""
    reserved = ledger.reserve(**reservation)
    row = reserved.get("row", {})
    batch_id = row.get("batch_id")
    require(isinstance(batch_id, str) and batch_id, "ledger returned no batch_id")
    dispatch_started = False
    try:
        verification = validate_after_reserve()
        require(isinstance(verification, dict), "post-reservation verification must return an object")
        dispatch_started = True
        result = dispatch(verification)
        require(isinstance(result, dict), "dispatcher must return a JSON object")
        require(result.get("status") == "ok", "dispatcher did not report status=ok")
        actual_hours = result.get("gpu_device_hours_actual")
        require(
            isinstance(actual_hours, (int, float))
            and not isinstance(actual_hours, bool)
            and math.isfinite(float(actual_hours))
            and float(actual_hours) >= 0,
            "dispatcher must report finite non-negative actual GPU-device hours",
        )
        require(
            float(actual_hours)
            <= float(reservation["gpu_device_hours_reserved"]) + 1e-12,
            "dispatcher actual GPU-device hours exceed reservation",
        )
        require(
            result.get("n_forward") == reservation["n_forward"],
            "dispatcher forward count differs from the canonical reservation",
        )
        ledger.finish(
            batch_id=batch_id,
            status="ok",
            gpu_device_hours_actual=float(actual_hours),
            result_metadata={
                "n_forward_completed": int(result["n_forward"]),
                "result_sha256": result.get("result_sha256"),
                "result_dir": result.get("result_dir"),
                "result_manifest": result.get("result_manifest"),
                "repair_result_manifest": result.get("repair_result_manifest"),
                "repair_result_sha256": result.get("repair_result_sha256"),
                "bundle_sha256": result.get("bundle_sha256"),
            },
        )
        return {
            "batch_id": batch_id,
            "verification": verification,
            "dispatch": result,
            "status": "ok",
        }
    except Exception as exc:
        actual_hours = getattr(exc, "gpu_device_hours_actual", None)
        # Before dispatch, zero device time is known. Once dispatch starts, keep
        # the reservation unfinished unless the worker reports actual usage;
        # this conservatively retains its full reserved GPU-hour accounting.
        if not dispatch_started:
            actual_hours = 0.0
        if actual_hours is not None:
            try:
                ledger.finish(
                    batch_id=batch_id,
                    status="failed",
                    gpu_device_hours_actual=float(actual_hours),
                    result_metadata={"failure": str(exc)},
                )
            except Exception as finish_exc:
                raise GateError(
                    f"batch failed ({exc}); terminal ledger accounting also failed "
                    f"({finish_exc}); reservation remains conservative"
                ) from finish_exc
        if dispatch_started and actual_hours is None:
            raise GateError(
                f"batch failed after dispatch started ({exc}); reservation {batch_id} "
                "left unfinished because actual GPU hours are unknown"
            ) from exc
        if isinstance(exc, GateError):
            raise
        raise GateError(f"reserved batch failed: {exc}") from exc


def _copy_relevant_args(args) -> list[str]:
    required = {
        "--i96-code": args.i96_code,
        "--p1-run": args.p1_run,
        "--i1-dir": args.i1_dir,
        "--verified-raw": args.verified_raw,
        "--fold-mask-npz": args.fold_mask_npz,
        "--fold-mask-source": args.fold_mask_source,
        "--prereg": args.prereg,
        "--s2b-d-manifest": args.d_manifest,
        "--s2b-sham-manifest": args.sham_manifest,
    }
    missing = [name for name, value in required.items() if value is None]
    require(not missing, f"CPU raw/render revalidation paths missing: {missing}")
    command: list[str] = []
    for name, value in required.items():
        command.extend((name, str(value)))
    return command


def rebuild_and_compare(args) -> dict:
    """Rebuild CPU manifests from verified raw inputs and compare exact bytes."""
    builder = args.builder.resolve()
    require(builder.is_file(), f"manifest builder is missing: {builder}")
    command = [
        sys.executable,
        str(builder),
        *_copy_relevant_args(args),
        "--out-dir",
    ]
    with tempfile.TemporaryDirectory(prefix="s2-v1p-recheck-") as temp:
        rebuilt_dir = Path(temp) / "artifacts"
        completed = subprocess.run(
            [*command, str(rebuilt_dir)],
            capture_output=True,
            text=True,
            check=False,
        )
        require(
            completed.returncode == 0,
            "CPU raw/render/repair rebuild failed: "
            + (completed.stderr[-3000:] or completed.stdout[-3000:]),
        )
        compare_names = (
            "m_manifest.json",
            "m_forward_counts.json",
            "m_view_manifest.jsonl",
            "m_token_masks.npz",
            "m_interp_view_manifest.jsonl",
            "m_interp_sequences.npz",
            "m_smoke_manifest.json",
            "d_manifest.json",
            "d_fold_conditions.jsonl",
            "d_fold_views.csv",
            "d_sham_summary.json",
            "d_sham_placements.jsonl",
            "d_sham_masks.npz",
            "d_sham_views.csv",
            "pilot_forward_counts.json",
        )
        verified = {}
        for name in compare_names:
            expected = args.artifacts / name
            actual = rebuilt_dir / name
            require(expected.is_file(), f"registered artifact missing: {expected}")
            require(actual.is_file(), f"CPU rebuild omitted artifact: {actual}")
            expected_sha = file_sha(expected)
            actual_sha = file_sha(actual)
            require(
                actual_sha == expected_sha,
                f"CPU rebuilt bytes differ for {name}: {actual_sha} != {expected_sha}",
            )
            verified[name] = actual_sha
        # These external source files are part of the renderer/repair contract.
        for path in (
            args.fold_mask_npz,
            args.fold_mask_source,
            args.verified_raw,
            args.p1_run / "plan.json",
            args.p1_run / "cache_manifest.json",
            args.i1_dir / "ledger.jsonl",
            args.d_manifest,
            args.sham_manifest,
        ):
            require(path.is_file(), f"raw/render source artifact missing: {path}")
        return {
            "status": "byte_exact_cpu_rebuild",
            "rebuilt_artifact_sha256": verified,
            "source_sha256": {
                str(path): file_sha(path)
                for path in (
                    args.fold_mask_npz,
                    args.fold_mask_source,
                    args.verified_raw,
                    args.p1_run / "plan.json",
                    args.p1_run / "cache_manifest.json",
                    args.i1_dir / "ledger.jsonl",
                    args.d_manifest,
                    args.sham_manifest,
                )
            },
        }


def batch_forward_count(phase: str, arm: str, artifacts: Path) -> int:
    m_counts = read_json(artifacts / "m_forward_counts.json")
    d_counts = read_json(artifacts / "d_manifest.json")["counts"]
    combined = read_json(artifacts / "pilot_forward_counts.json")
    if phase == "smoke":
        require(arm == "SMOKE", "smoke phase requires arm=SMOKE")
        return int(combined["smoke"]["planned_exact_forwards"])
    if phase == "M":
        require(arm in m_counts, f"unknown M arm {arm!r}")
        if arm == "INTERP":
            return int(m_counts["INTERP"]["scheduled_forwards"])
        return int(m_counts[arm]["exact_unique_forwards_by_image_bytes_plus_intervention"])
    if phase == "D_main":
        require(arm in {"D_KB", "D_INTERP"}, f"unknown D_main arm {arm!r}")
        field = "outer_lobo_unique_D_KB_forwards" if arm == "D_KB" else "outer_lobo_unique_D_INTERP_forwards"
        return int(d_counts[field])
    if phase == "D_sham":
        require(arm in {"D_SHAM_KB", "D_SHAM_INTERP"}, f"unknown D_sham arm {arm!r}")
        return int(combined["D_sham"]["exact_unique_forwards_per_arm"])
    raise GateError(f"unknown run phase {phase!r}")


def verify_smoke_receipt(path: Path, artifacts: Path, bundle_sha: str,
                         result_root: Path, ledger_events: list[dict]) -> dict:
    receipt = read_json(path)
    smoke = read_json(artifacts / "m_smoke_manifest.json")
    require(receipt.get("status") == "passed", "a passed smoke receipt is required before M/D")
    require(receipt.get("bundle_sha256") == bundle_sha, "smoke receipt bundle SHA mismatch")
    require(
        receipt.get("smoke_manifest_sha256") == file_sha(artifacts / "m_smoke_manifest.json"),
        "smoke receipt does not bind the current exact smoke manifest",
    )
    require(
        receipt.get("n_forward") == smoke["planned_exact_forwards"],
        "smoke receipt forward count differs from the exact smoke plan",
    )
    checks = receipt.get("checks", {})
    required_checks = {
        "no_intervention_p1_parity",
        "full_allow_noop_parity",
        "KB_ALL_finite_and_O_changed",
        "ID3_finite_and_O_changed",
    }
    require(required_checks == set(checks), "smoke receipt check list is incomplete or changed")
    require(all(value is True for value in checks.values()), "one or more frozen smoke checks failed")
    require(isinstance(receipt.get("ledger_batch_id"), str), "smoke receipt lacks ledger batch ID")
    result_manifest = Path(receipt.get("result_manifest", "")).resolve()
    require(
        result_manifest.is_relative_to(result_root.resolve())
        and result_manifest.is_file()
        and file_sha(result_manifest) == receipt.get("result_sha256"),
        "smoke receipt result manifest is missing, outside S2_PILOT, or has a bad SHA",
    )
    worker_result = read_json(result_manifest)
    require(
        worker_result.get("status") == "ok"
        and worker_result.get("phase") == "smoke"
        and worker_result.get("arm") == "SMOKE"
        and worker_result.get("bundle_sha256") == bundle_sha
        and worker_result.get("n_forward") == receipt["n_forward"]
        and worker_result.get("checks") == checks,
        "smoke worker result manifest differs from the approved receipt",
    )
    batch_id = receipt["ledger_batch_id"]
    reservations = [
        row for row in ledger_events
        if row.get("event") == "reservation" and row.get("batch_id") == batch_id
    ]
    results = [
        row for row in ledger_events
        if row.get("event") == "result" and row.get("batch_id") == batch_id
    ]
    require(len(reservations) == len(results) == 1,
            "smoke receipt is not backed by a unique canonical batch")
    require(
        reservations[0].get("phase") == "smoke"
        and reservations[0].get("n_forward") == receipt["n_forward"]
        and reservations[0].get("bundle_sha256") == bundle_sha
        and results[0].get("status") == "ok"
        and results[0].get("n_forward_completed") == receipt["n_forward"]
        and results[0].get("result_sha256") == receipt.get("result_sha256")
        and results[0].get("bundle_sha256") == bundle_sha,
        "smoke receipt is not backed by a successful canonical smoke result",
    )
    return receipt


def verify_sham_trigger(path: Path, arm: str, bundle_sha: str, prereg_sha: str,
                        result_root: Path, ledger_events: list[dict]) -> dict:
    trigger = read_json(path)
    require(
        trigger.get("status") == "APPROVED"
        and trigger.get("approved_by") == "root",
        "D sham trigger lacks root approval",
    )
    trigger_sidecar = path.with_suffix(".sha256")
    require(trigger_sidecar.is_file(), "D sham trigger SHA sidecar is missing")
    sidecar_parts = trigger_sidecar.read_text().strip().split()
    require(
        sidecar_parts and sidecar_parts[0] == file_sha(path),
        "D sham trigger SHA sidecar mismatch",
    )
    require(
        trigger.get("bundle_sha256") == bundle_sha
        and trigger.get("freeze_bundle_sha256") == bundle_sha
        and trigger.get("prereg_sha256") == prereg_sha,
        "D sham trigger bundle SHA mismatch",
    )
    pending_sham_arms = trigger.get("pending_sham_arms")
    require(
        isinstance(pending_sham_arms, list)
        and pending_sham_arms == sorted(set(pending_sham_arms))
        and set(pending_sham_arms) <= {"D_SHAM_KB", "D_SHAM_INTERP"},
        "D sham trigger has invalid pending_sham_arms list",
    )
    require(arm in pending_sham_arms,
            "requested sham arm is not in the approved pending set")
    decision_path = Path(trigger.get("decision_manifest", "")).resolve()
    decision_sha = trigger.get("decision_sha256")
    require(
        decision_path.is_relative_to(result_root.resolve())
        and decision_path.is_file()
        and isinstance(decision_sha, str)
        and file_sha(decision_path) == decision_sha,
        "trigger does not bind an existing decision.json under S2_PILOT",
    )
    require(
        trigger.get("decide_output_sha256") == decision_sha,
        "trigger decide_output_sha256 differs from decision_sha256",
    )
    decision_manifest_path = Path(
        trigger.get("decision_artifact_manifest", "")
    ).resolve()
    decision_manifest_sha = trigger.get("decision_artifact_manifest_sha256")
    require(
        decision_manifest_path.is_relative_to(result_root.resolve())
        and decision_manifest_path.is_file()
        and isinstance(decision_manifest_sha, str)
        and file_sha(decision_manifest_path) == decision_manifest_sha,
        "trigger does not bind the decision artifact manifest under S2_PILOT",
    )
    scorer_run_manifest = decision_path.parent.parent / "run_manifest.json"
    require(
        scorer_run_manifest.is_relative_to(result_root.resolve())
        and scorer_run_manifest.is_file(),
        "decision manifest is not under a verified S2B scorer run",
    )
    scorer = read_json(scorer_run_manifest)
    require(
        scorer.get("freeze_bundle_sha256") == bundle_sha
        and scorer.get("prereg_sha256") == prereg_sha
        and scorer.get("no_encode") is True
        and scorer.get("no_training") is True,
        "S2B scorer run is not bound to this bundle or zero-encode execution",
    )
    result_provenance = scorer.get("repair_result_provenance")
    require(isinstance(result_provenance, list),
            "S2B run manifest lacks repair-result provenance")
    main_provenance = {
        item.get("arm"): item for item in result_provenance
        if item.get("arm") in {"D_KB", "D_INTERP"}
    }
    require(
        set(main_provenance) == {"D_KB", "D_INTERP"}
        and sum(
            item.get("arm") in {"D_KB", "D_INTERP"}
            for item in result_provenance
        ) == 2,
        "S2B run manifest must bind exactly one result manifest per main arm",
    )
    main_arm_result_shas = {
        main_arm: item.get("result_manifest_sha256")
        for main_arm, item in main_provenance.items()
    }
    require(
        all(
            isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest)
            for digest in main_arm_result_shas.values()
        ),
        "S2B run manifest contains an invalid main-arm worker result SHA",
    )
    for main_arm, item in main_provenance.items():
        result_path = Path(item.get("result_manifest", "")).resolve()
        require(
            result_path.is_relative_to(result_root.resolve())
            and result_path.is_file()
            and file_sha(result_path) == main_arm_result_shas[main_arm],
            f"S2B run manifest has an invalid worker result for {main_arm}",
        )
        worker_result = read_json(result_path)
        require(
            worker_result.get("arm") == main_arm
            and worker_result.get("phase") == "D_main"
            and worker_result.get("status") == "ok"
            and worker_result.get("bundle_sha256") == bundle_sha,
            f"S2C worker result does not match {main_arm}",
        )
    require(
        trigger.get("main_arm_result_sha256") == main_arm_result_shas,
        "trigger does not bind both S2C main-arm result manifests",
    )

    decision = read_json(decision_path)
    decision_manifest = read_json(decision_manifest_path)
    require(
        decision.get("freeze_bundle_sha256") == bundle_sha
        and decision.get("prereg_sha256") == prereg_sha
        and decision_manifest.get("freeze_bundle_sha256") == bundle_sha
        and trigger.get("prereg_sha256") == prereg_sha
        and decision_manifest.get("prereg_sha256") == prereg_sha
        and decision_manifest.get("scorer_run_manifest_sha256")
        == file_sha(scorer_run_manifest)
        and decision_manifest.get("main_arm_result_sha256")
        == main_arm_result_shas
        and decision_manifest.get("outputs_sha256", {}).get("decision.json")
        == decision_sha,
        "trigger does not bind the frozen decide output and both main results",
    )
    arm_decisions = {
        row.get("arm"): row.get("status")
        for row in decision.get("arm_decisions", [])
    }
    expected_pending = sorted({
        f"D_SHAM_{main_arm.removeprefix('D_')}"
        for main_arm, status in arm_decisions.items()
        if status == "PENDING_CONDITIONAL_SHAM"
    })
    require(
        pending_sham_arms == expected_pending,
        "root trigger must include every and only PENDING_CONDITIONAL_SHAM arm",
    )
    require(
        sorted(decision.get("trigger_arms", []))
        == sorted(
            main_arm for main_arm, status in arm_decisions.items()
            if status == "PENDING_CONDITIONAL_SHAM"
        ),
        "decision trigger_arms differs from pending arm decisions",
    )
    reservations = {
        row.get("batch_id"): row
        for row in ledger_events
        if row.get("event") == "reservation"
        and row.get("phase") == "D_main"
    }
    results = {
        row.get("batch_id"): row
        for row in ledger_events
        if row.get("event") == "result"
    }
    for main_arm in ("D_KB", "D_INTERP"):
        matches = [
            result for batch_id, result in results.items()
            if result.get("status") == "ok"
            and reservations.get(batch_id, {}).get("arm") == main_arm
            and result.get("bundle_sha256") == bundle_sha
            and result.get("result_sha256") == main_arm_result_shas[main_arm]
        ]
        require(matches, f"trigger has no successful canonical result for {main_arm}")
    signature = trigger.get("approval_sha256")
    signed_payload = {key: value for key, value in trigger.items() if key != "approval_sha256"}
    require(signature == canonical_sha(signed_payload), "D sham approval signature/hash mismatch")
    return trigger


def _bundle_repo_path(bundle_path: Path, bundle: dict, key_suffix: str) -> Path:
    matches = [
        relative for relative in bundle["files"]
        if relative.endswith(key_suffix)
    ]
    require(len(matches) == 1, f"bundle must contain one {key_suffix}")
    root = repository_root(bundle_path)
    path = (root / matches[0]).resolve()
    require(path.is_relative_to(root), "bundle program path escapes repository")
    return path


def dispatcher_command(args, phase: str, arm: str, batch_id: str,
                       bundle_sha: str, input_sha: str, n_forward: int) -> list[str]:
    dispatcher = _bundle_repo_path(args.bundle, args.bundle_data, "/dispatcher.py")
    return [
        sys.executable, str(dispatcher),
        "--bundle", str(args.bundle.resolve()),
        "--bundle-sha256", bundle_sha,
        "--phase", phase,
        "--arm", arm,
        "--batch-id", batch_id,
        "--n-forward", str(n_forward),
        "--inputs-sha256", input_sha,
        "--artifacts", str(args.artifacts.resolve()),
        "--result-root", str(args.result_root.resolve()),
    ]


def run_mode(args) -> dict:
    client = CanonicalLedgerClient(args.ledger_mirror, host=args.ledger_host)
    reconcile = client.reconcile()
    ledger_snapshot = client.snapshot()
    ledger_events = ledger_snapshot.get("events", [])
    bundle_check = verify_bundle(args.bundle, reconcile, ledger_events)
    args.bundle_data = read_json(args.bundle)
    prereg_sha = bundle_check["prereg_sha256"]
    prereg_path = REPO_ROOT / args.bundle_data["preregistration"]["path"]
    args.prereg = prereg_path
    args.builder = _bundle_repo_path(args.bundle, args.bundle_data, "/build_pilot_manifests.py")
    args.d_manifest = _bundle_repo_path(
        args.bundle, args.bundle_data, "/pilot_d/d_manifest.json"
    )
    args.sham_manifest = _bundle_repo_path(
        args.bundle, args.bundle_data, "/pilot_d/sham_manifest.json"
    )
    require(args.gpu_job_id, "run requires a scheduler/GPU job ID")
    require(
        args.result_root.resolve().is_relative_to(
            (Path.home() / "core2612/S2_PILOT").resolve()
        ),
        "all pilot outputs must be written under ~/core2612/S2_PILOT/",
    )
    n_forward = batch_forward_count(args.phase, args.arm, args.artifacts)
    require(n_forward > 0, f"{args.phase}/{args.arm} has no scheduled forwards")

    smoke_receipt = None
    if args.phase != "smoke":
        require_smoke_success(ledger_events)
        smoke_receipt = verify_smoke_receipt(
            args.smoke_receipt, args.artifacts, bundle_check["bundle_sha256"],
            args.result_root, ledger_events,
        )
    sham_trigger = None
    if args.phase == "D_sham":
        require(args.trigger is not None, "D sham requires the root-approved trigger file")
        sham_trigger = verify_sham_trigger(
            args.trigger, args.arm, bundle_check["bundle_sha256"], prereg_sha,
            args.result_root, ledger_events,
        )

    dispatcher = _bundle_repo_path(args.bundle, args.bundle_data, "/dispatcher.py")
    worker = _bundle_repo_path(args.bundle, args.bundle_data, "/worker.py")
    bundle_files = args.bundle_data["files"]
    dispatcher_rel = dispatcher.relative_to(REPO_ROOT).as_posix()
    worker_rel = worker.relative_to(REPO_ROOT).as_posix()
    dispatcher_sha, worker_sha = bundle_files[dispatcher_rel], bundle_files[worker_rel]
    input_manifest = {
        "phase": args.phase,
        "arm": args.arm,
        "n_forward": n_forward,
        "bundle_sha256": bundle_check["bundle_sha256"],
        "manifest_sha256": {
            relative: digest for relative, digest in bundle_files.items()
            if "/manifests/" in relative
        },
        "smoke_receipt_sha256": file_sha(args.smoke_receipt) if smoke_receipt else None,
        "sham_trigger_sha256": file_sha(args.trigger) if sham_trigger else None,
    }
    inputs_sha = canonical_sha(input_manifest)
    reservation = {
        "agent": "S2C_forkenc_pilot_v1p",
        "scope": "exploration",
        "phase": args.phase,
        "n_forward": n_forward,
        "n_new_input_images": n_forward,
        "purpose": f"V1P {args.phase}/{args.arm} frozen manifest batch",
        "code_sha256": canonical_sha({
            "runner": file_sha(Path(__file__)),
            "gate": file_sha(Path(__file__).with_name("gate.py")),
            "dispatcher": dispatcher_sha,
            "worker": worker_sha,
        }),
        "inputs_sha256": inputs_sha,
        "gpu_job_id": args.gpu_job_id,
        "gpu_device_hours_reserved": args.gpu_device_hours_reserved,
        "batch_id": args.batch_id,
        "metadata": {
            "arm": args.arm,
            "bundle_sha256": bundle_check["bundle_sha256"],
            "input_manifest": input_manifest,
        },
    }

    def validate():
        return rebuild_and_compare(args)

    def dispatch(verification):
        command = dispatcher_command(
            args, args.phase, args.arm, args.batch_id,
            bundle_check["bundle_sha256"], inputs_sha, n_forward,
        )
        command.extend(("--verification-sha256", canonical_sha(verification)))
        try:
            completed = subprocess.run(command, capture_output=True, text=True, check=False)
        except (OSError, subprocess.SubprocessError) as exc:
            raise DispatchFailure(f"canonical dispatcher process failed: {exc}") from exc
        output = completed.stdout.strip().splitlines()
        try:
            payload = json.loads(output[-1]) if output else None
        except json.JSONDecodeError:
            payload = None
        if completed.returncode != 0 or not isinstance(payload, dict):
            actual_hours = payload.get("gpu_device_hours_actual") if isinstance(payload, dict) else None
            raise DispatchFailure(
                f"canonical dispatcher failed ({completed.returncode}): "
                f"{completed.stderr[-3000:]} {completed.stdout[-1000:]}",
                actual_hours if isinstance(actual_hours, (int, float)) else None,
            )
        require(payload.get("bundle_sha256") == bundle_check["bundle_sha256"],
                "dispatcher result bundle SHA mismatch")
        if args.phase == "smoke":
            required_checks = {
                "no_intervention_p1_parity",
                "full_allow_noop_parity",
                "KB_ALL_finite_and_O_changed",
                "ID3_finite_and_O_changed",
            }
            checks = payload.get("checks", {})
            require(set(checks) == required_checks and all(v is True for v in checks.values()),
                    "dispatcher did not pass every frozen §8.3 smoke check")
        require(
            Path(payload.get("result_dir", "")).resolve().is_relative_to(args.result_root.resolve()),
            "dispatcher result_dir is outside ~/core2612/S2_PILOT/",
        )
        result_manifest = Path(payload.get("result_manifest", "")).resolve()
        require(
            result_manifest.is_relative_to(Path(payload["result_dir"]).resolve())
            and result_manifest.is_relative_to(args.result_root.resolve())
            and result_manifest.is_file()
            and file_sha(result_manifest) == payload.get("result_sha256"),
            "dispatcher result manifest is missing, outside S2_PILOT, or has a bad SHA",
        )
        require(
            payload.get("repair_result_manifest") == str(result_manifest)
            and payload.get("repair_result_sha256") == payload.get("result_sha256"),
            "dispatcher omitted the S2B repair-result manifest path/SHA envelope",
        )
        worker_manifest = read_json(result_manifest)
        require(
            worker_manifest.get("format_version") == 1
            and worker_manifest.get("status") == "ok"
            and worker_manifest.get("phase") == args.phase
            and worker_manifest.get("arm") == args.arm
            and worker_manifest.get("batch_id") == args.batch_id
            and worker_manifest.get("bundle_sha256") == bundle_check["bundle_sha256"]
            and worker_manifest.get("inputs_sha256") == inputs_sha
            and worker_manifest.get("n_forward") == n_forward,
            "worker result manifest differs from the reserved canonical batch",
        )
        if args.phase in {"D_main", "D_sham"}:
            score_rows = worker_manifest.get("score_outputs")
            require(
                isinstance(score_rows, list)
                and score_rows
                and all(
                    row.get("arm") == args.arm
                    and row.get("ref") == "original_c_FINAL"
                    and isinstance(row.get("pixel_sha256"), str)
                    and re.fullmatch(r"[0-9a-f]{64}", row["pixel_sha256"])
                    and isinstance(row.get("repair_recipe_sha256"), str)
                    for row in score_rows
                ),
                "worker score provenance lacks arm/ref/encoded-pixel/recipe SHA",
            )
            score_archive_sha = worker_manifest.get("output_sha256", {}).get(
                "repair_view_scores.npz"
            )
            score_archive = result_manifest.parent / "repair_view_scores.npz"
            require(
                isinstance(score_archive_sha, str)
                and score_archive.is_file()
                and file_sha(score_archive) == score_archive_sha,
                "worker repair-view score archive is not SHA-bound",
            )
        return payload

    result = run_reserved_batch(
        client, reservation,
        validate_after_reserve=validate, dispatch=dispatch,
    )
    if args.phase == "smoke":
        dispatch_result = result["dispatch"]
        receipt = {
            "format_version": 1,
            "status": "passed",
            "phase": "smoke",
            "ledger_batch_id": result["batch_id"],
            "bundle_sha256": bundle_check["bundle_sha256"],
            "smoke_manifest_sha256": file_sha(args.artifacts / "m_smoke_manifest.json"),
            "n_forward": n_forward,
            "checks": dispatch_result["checks"],
            "result_dir": dispatch_result["result_dir"],
            "result_manifest": dispatch_result["result_manifest"],
            "result_sha256": dispatch_result["result_sha256"],
        }
        args.result_root.mkdir(parents=True, exist_ok=True)
        receipt_path = args.result_root / "smoke_receipt.json"
        temp_path = receipt_path.with_suffix(".json.tmp")
        temp_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        temp_path.replace(receipt_path)
    local_summary = {
        "format_version": 2,
        "status": "completed",
        "phase": args.phase,
        "arm": args.arm,
        "batch_id": result["batch_id"],
        "n_forward": n_forward,
        "bundle_sha256": bundle_check["bundle_sha256"],
        "inputs_sha256": inputs_sha,
        "result_sha256": result["dispatch"]["result_sha256"],
        "result_manifest": result["dispatch"]["result_manifest"],
        "repair_result_manifest": result["dispatch"]["repair_result_manifest"],
        "repair_result_sha256": result["dispatch"]["repair_result_sha256"],
        "result_dir": result["dispatch"]["result_dir"],
    }
    args.local_summary.parent.mkdir(parents=True, exist_ok=True)
    args.local_summary.write_text(json.dumps(local_summary, indent=2, sort_keys=True) + "\n")
    return local_summary


def _test_stub_run() -> dict:
    """Exercise success ordering with a CPU fake ledger/worker; no model imports."""
    calls = []

    class FakeLedger:
        def reserve(self, **kwargs):
            calls.append(("reserve", kwargs["n_forward"]))
            return {"row": {"batch_id": kwargs["batch_id"]}}

        def finish(self, **kwargs):
            calls.append(("finish", kwargs["status"]))
            return {"event": "result"}

    def validate():
        calls.append(("validate", None))
        return {"status": "byte_exact_cpu_rebuild"}

    def dispatch(verified):
        calls.append(("dispatch", verified["status"]))
        return {
            "status": "ok",
            "n_forward": 2,
            "gpu_device_hours_actual": 0.001,
            "result_sha256": "a" * 64,
            "result_dir": str(Path.home() / "core2612/S2_PILOT/stub"),
        }

    result = run_reserved_batch(
        FakeLedger(),
        {
            "batch_id": "cpu-stub-batch",
            "n_forward": 2,
            "gpu_device_hours_reserved": 0.01,
        },
        validate_after_reserve=validate,
        dispatch=dispatch,
    )
    require(
        [name for name, _ in calls] == ["reserve", "validate", "dispatch", "finish"],
        f"stub run order is invalid: {calls}",
    )
    return {"passed": result["status"] == "ok", "call_order": calls}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("cpu-preflight", "run"), required=True)
    parser.add_argument("--artifacts", type=Path, default=DEFAULT_ARTIFACTS)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--ledger-mirror", type=Path, default=DEFAULT_LEDGER_MIRROR)
    parser.add_argument("--ledger-host", default="kuo")
    parser.add_argument("--d-manifest", type=Path, default=DEFAULT_D_MANIFEST)
    parser.add_argument("--sham-manifest", type=Path, default=DEFAULT_SHAM_MANIFEST)
    parser.add_argument("--builder", type=Path,
                        default=S2C / "build_pilot_manifests.py")
    parser.add_argument("--stub-gpu", action="store_true")
    parser.add_argument("--self-test-fail-closed", action="store_true")
    parser.add_argument("--self-test-run-stub", action="store_true")
    parser.add_argument(
        "--self-test-offline-ledger",
        action="store_true",
        help="CPU-preflight only: use a synthetic read-only 182-forward ledger snapshot",
    )

    # Required for byte-exact raw/pixel/repair rebuild after reservation.
    parser.add_argument("--i96-code", type=Path)
    parser.add_argument("--p1-run", type=Path)
    parser.add_argument("--i1-dir", type=Path)
    parser.add_argument("--verified-raw", type=Path)
    parser.add_argument("--fold-mask-npz", type=Path)
    parser.add_argument("--fold-mask-source", type=Path)

    parser.add_argument("--phase", choices=("smoke", "M", "D_main", "D_sham"))
    parser.add_argument("--arm")
    parser.add_argument("--gpu-job-id")
    parser.add_argument("--batch-id")
    parser.add_argument("--gpu-device-hours-reserved", type=float, default=0.25)
    parser.add_argument("--smoke-receipt", type=Path,
                        default=Path.home() / "core2612/S2_PILOT/smoke_receipt.json")
    parser.add_argument("--trigger", type=Path)
    parser.add_argument("--result-root", type=Path,
                        default=Path.home() / "core2612/S2_PILOT")
    parser.add_argument("--local-summary", type=Path,
                        default=DEFAULT_ARTIFACTS / "pilot_run_summary.json")
    args = parser.parse_args()

    if args.self_test_fail_closed:
        require(False, "intentional fail-closed negative test")
    if args.self_test_run_stub:
        print(json.dumps(_test_stub_run(), indent=2, sort_keys=True))
        return 0
    if args.mode == "cpu-preflight":
        require(args.stub_gpu, "CPU preflight requires --stub-gpu")
        stub = StubGPU()
        if args.self_test_offline_ledger:
            local_policy = read_json(STAGE2 / "ledger/canonical_policy.json")
            reconcile = {
                "match": True,
                "policy": local_policy,
                "canonical_summary": {
                    "history_import_forwards": 182,
                    "confirmation_forwards": 0,
                    "unfinished_jobs": [],
                },
            }
            ledger_events = [{
                "event": "history_import",
                "batch_id": "cpu-preflight-offline-history",
                "n_forward": 182,
            }]
            ledger_source = "synthetic_read_only_fixture"
        else:
            client = CanonicalLedgerClient(args.ledger_mirror, host=args.ledger_host)
            reconcile = client.reconcile()
            snapshot = client.snapshot()
            ledger_events = snapshot.get("events", [])
            ledger_source = "canonical_read_only_reconcile"
        result = verify_bundle(args.bundle, reconcile, ledger_events)
        require(stub.forward_calls == 0, "CPU preflight unexpectedly dispatched a forward")
        result["stub_gpu"] = {
            "installed": True,
            "forward_calls": stub.forward_calls,
            "cuda_queried": False,
        }
        result["ledger_source"] = ledger_source
        result["canonical_reservation_created"] = False
        result["formal_runner_sha256"] = file_sha(Path(__file__))
        result["formal_gate_sha256"] = file_sha(Path(__file__).with_name("gate.py"))
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0

    require(args.phase is not None and args.arm is not None,
            "run requires --phase and --arm")
    require(args.batch_id is not None and args.gpu_job_id is not None,
            "run requires --batch-id and --gpu-job-id")
    result = run_mode(args)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except GateError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, sort_keys=True), file=sys.stderr)
        raise SystemExit(2)

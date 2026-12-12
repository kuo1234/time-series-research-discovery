#!/usr/bin/env python3
"""Execution record, single-retry store check and single formal run (PREREG S7-A6 items 3-5).

* ``build_run_record`` / ``verify_run_record``: every scheduler, supervisor, wrapper and
  watcher that ran outside the frozen ``S7_P1/`` tree is listed with its SHA-256 and
  its actual execution windows; resource pauses and their resumptions come from the
  slot-summary rows of the encode/H/parity ledgers and must all be accounted for;
  S7-A7 reports audit gaps as warnings, not an unlock condition.
* ``verify_store_single_retry``: all stores were written by one consistent code/input
  stack and none carries leftover partial (checkpoint/tmp) artifacts, so partial and
  final outputs of different retries cannot be mixed.
* ``begin_formal_run`` / ``complete_formal_run``: exactly one formal run, whose
  fingerprint file is created exclusively and made read-only before any candidate metric.
"""
from __future__ import annotations

import hashlib
import json
import os
import stat
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, Mapping, Sequence

sys.dont_write_bytecode = True

RUN_RECORD_SCHEMA = "s7-a6-run-record-v1"
FORMAL_FINGERPRINT_SCHEMA = "s7-a6-formal-run-fingerprint-v1"
FORMAL_COMPLETION_SCHEMA = "s7-a6-formal-run-completion-v1"
FINGERPRINT_FILE = "formal_run_fingerprint.json"
COMPLETION_FILE = "formal_run_completion.json"
ABORT_FILE = "formal_run_aborted.json"
OK_SUMMARY = {"complete", "pilot_complete"}
PER_ID_PROVENANCE_KEYS = frozenset({
    "raw_series_sha256", "s4_artifact_sha256", "s4_arm_profile", "s4_bench_code_sha256",
    "s4_bench_code_dependencies_sha256", "s4_scoring_blocks",
})
EXECUTION_KINDS = ("encode", "h_cpu", "parity", "supervisor", "watcher", "wrapper", "scheduler")


class RunRecordError(RuntimeError):
    """The execution record is incomplete, inconsistent, or stale."""


class FormalRunError(PermissionError):
    """A formal run was already started/finished, or its fingerprint cannot be written."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()


def parse_utc(value: object, what: str) -> datetime:
    if not isinstance(value, str) or not value:
        raise RunRecordError(f"{what}: timestamp missing")
    try:
        moment = datetime.fromisoformat(value)
    except ValueError as exc:
        raise RunRecordError(f"{what}: not an ISO timestamp: {value!r}") from exc
    if moment.tzinfo is None:
        raise RunRecordError(f"{what}: timestamp has no timezone: {value!r}")
    return moment.astimezone(timezone.utc)


def read_ledger(path: Path) -> list[dict]:
    rows = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except ValueError as exc:
            raise RunRecordError(f"{path}:{number}: ledger row is not JSON") from exc
    return rows


def _row_time(row: Mapping) -> datetime | None:
    for key in ("recorded_utc", "ended_utc", "started_utc"):
        if row.get(key):
            return parse_utc(row[key], f"ledger row {key}")
    return None


def build_run_record(
    *,
    controllers: Sequence[Mapping],
    executions: Sequence[Mapping],
    ledgers: Mapping[str, Sequence[Path]],
    required_ids: Mapping[str, Iterable[str]] | None = None,
    p1_tree_sha256: str,
    slack_seconds: float = 120.0,
    now_unix: float | None = None,
) -> dict:
    """Assemble the S7-A7 disclosure, retaining all audit findings."""
    errors: list[str] = []
    now = datetime.fromtimestamp(time.time() if now_unix is None else now_unix, timezone.utc)

    controller_rows = []
    known = set()
    for item in controllers:
        path = Path(item["path"])
        if not path.is_file():
            errors.append(f"controller not found: {path}")
            continue
        if "S7_P1" in path.resolve().parts:
            errors.append(f"{path} is inside the frozen S7_P1 tree (bound by its tree SHA)")
        known.add(str(item["path"]))
        stat_result = path.stat()
        controller_rows.append({
            "path": str(item["path"]), "role": str(item.get("role", "")),
            "sha256": sha256_file(path), "size": stat_result.st_size,
            "mtime_utc": datetime.fromtimestamp(stat_result.st_mtime, timezone.utc).isoformat(),
        })
    if not controller_rows:
        errors.append("no controller/supervisor/wrapper files were listed")

    windows: list[tuple[datetime, datetime]] = []
    execution_rows = []
    for index, item in enumerate(executions):
        label = f"execution[{index}]"
        controller = str(item.get("controller", ""))
        if controller not in known:
            errors.append(f"{label}: controller {controller!r} is not listed in controllers")
        if item.get("kind") not in EXECUTION_KINDS:
            errors.append(f"{label}: kind must be one of {EXECUTION_KINDS}")
        try:
            started = parse_utc(item.get("started_utc"), f"{label}.started_utc")
            ended = parse_utc(item.get("ended_utc"), f"{label}.ended_utc")
        except RunRecordError as exc:
            errors.append(str(exc))
            continue
        if ended < started:
            errors.append(f"{label}: ended before it started")
        if ended > now + timedelta(seconds=slack_seconds):
            errors.append(f"{label}: ends in the future")
        if not str(item.get("exit_status", "")):
            errors.append(f"{label}: exit_status is required")
        windows.append((started, ended))
        execution_rows.append({
            "controller": controller, "kind": item.get("kind"),
            "started_utc": started.isoformat(), "ended_utc": ended.isoformat(),
            "exit_status": str(item.get("exit_status")),
            "pause_reason": item.get("pause_reason"),
            "resumes_run_ids": list(item.get("resumes_run_ids", [])),
            "note": item.get("note", ""),
        })
    for row in controller_rows:
        if not any(e["controller"] == row["path"] for e in execution_rows):
            errors.append(f"controller {row['path']} has no recorded execution window")

    slack = timedelta(seconds=slack_seconds)
    checks = {
        "every_controller_has_an_execution": not errors,
        "no_ledger_activity_outside_declared_executions": True,
        "no_unresolved_pause": True,
        "required_ids_end_ok": bool(required_ids),
    }

    def covered(moment: datetime) -> bool:
        return any(a - slack <= moment <= b + slack for a, b in windows)

    ledger_rows = []
    pauses: list[dict] = []
    stage_last: dict[str, dict[str, tuple[datetime, str]]] = {}
    for stage, paths in ledgers.items():
        merged: list[tuple[datetime, dict]] = []
        for path in paths:
            path = Path(path)
            if not path.is_file():
                errors.append(f"ledger not found: {path}")
                checks["required_ids_end_ok"] = False
                continue
            rows = read_ledger(path)
            moments = [m for m in (_row_time(r) for r in rows) if m is not None]
            unexplained = [m for m in moments if not covered(m)]
            if unexplained:
                checks["no_ledger_activity_outside_declared_executions"] = False
                errors.append(
                    f"{path.name}: {len(unexplained)} ledger rows (first {min(unexplained).isoformat()}) "
                    "lie outside every declared controller execution"
                )
            statuses: dict[str, int] = {}
            for row in rows:
                statuses[str(row.get("status"))] = statuses.get(str(row.get("status")), 0) + 1
            ledger_rows.append({
                "stage": stage, "file": path.name, "sha256": sha256_file(path), "n_rows": len(rows),
                "first_utc": min(moments).isoformat() if moments else None,
                "last_utc": max(moments).isoformat() if moments else None,
                "run_ids": sorted({str(r["run_id"]) for r in rows if r.get("run_id")}),
                "status_counts": statuses,
            })
            for row in rows:
                moment = _row_time(row)
                if moment is not None:
                    merged.append((moment, row))
        merged.sort(key=lambda pair: pair[0])
        last_by_id: dict[str, tuple[datetime, str]] = {}
        last_summary: dict[tuple, tuple[datetime, dict]] = {}
        for moment, row in merged:
            if row.get("record_type") == "per_series" and row.get("id") is not None:
                last_by_id[str(row["id"])] = (moment, str(row.get("status")))
            if row.get("record_type") == "slot_summary":
                key = (row.get("slot"), row.get("shard"))
                status = str(row.get("status"))
                if status not in OK_SUMMARY:
                    pauses.append({
                        "stage": stage, "run_id": row.get("run_id"), "slot": row.get("slot"),
                        "shard": row.get("shard"), "status": status,
                        "recorded_utc": moment.isoformat(),
                    })
                last_summary[key] = (moment, row)
        for key, (moment, row) in last_summary.items():
            if str(row.get("status")) not in OK_SUMMARY:
                checks["no_unresolved_pause"] = False
                errors.append(
                    f"{stage}: slot/shard {key} ended as {row.get('status')!r} at "
                    f"{moment.isoformat()} with no later completed summary (unresolved pause)"
                )
        stage_last[stage] = last_by_id
        if required_ids and stage in required_ids:
            wanted = {str(i) for i in required_ids[stage]}
            missing = sorted(wanted - set(last_by_id))
            not_ok = sorted(i for i in wanted & set(last_by_id) if last_by_id[i][1] != "ok")
            if missing or not_ok:
                checks["required_ids_end_ok"] = False
            if missing:
                errors.append(f"{stage}: {len(missing)} required IDs have no ledger row")
            if not_ok:
                errors.append(f"{stage}: {len(not_ok)} required IDs do not end 'ok' (e.g. {not_ok[:3]})")

    # every pause must be followed by a declared execution (the resumption)
    for pause in pauses:
        paused_at = parse_utc(pause["recorded_utc"], "pause")
        pause["resumed_by_execution"] = next((
            i for i, e in enumerate(execution_rows)
            if parse_utc(e["started_utc"], "x") > paused_at - slack
            and (pause["run_id"] in e["resumes_run_ids"] or e["kind"] in {"supervisor", "scheduler"})
        ), None)
        if pause["resumed_by_execution"] is None:
            checks["no_unresolved_pause"] = False
            errors.append(
                f"pause of run {pause['run_id']} at {pause['recorded_utc']} has no recorded "
                "resumption (list it in an execution's resumes_run_ids)"
            )
    for stage in set(required_ids or {}) - set(ledgers):
        checks["required_ids_end_ok"] = False
        errors.append(f"{stage}: required stage has no ledger")
    return {
        "schema": RUN_RECORD_SCHEMA,
        "created_unix": now.timestamp(),
        "s7_p1_tree_sha256": p1_tree_sha256,
        "controllers": controller_rows,
        "executions": execution_rows,
        "ledgers": ledger_rows,
        "resource_pauses_and_resumptions": pauses,
        "checks": checks,
        "warnings": errors,
    }


def verify_run_record(record: Mapping, *, p1_tree_sha256: str, controller_root: Path | None = None) -> dict:
    """Re-verify at the formal run: schema, frozen tree, and the controller files as they are now."""
    if record.get("schema") != RUN_RECORD_SCHEMA:
        raise RunRecordError("run record has the wrong schema")
    if record.get("s7_p1_tree_sha256") != p1_tree_sha256:
        raise RunRecordError("run record was made under a different S7_P1 tree")
    checks = record.get("checks") or {}
    if not all(checks.get(k) is True for k in (
        "every_controller_has_an_execution", "no_ledger_activity_outside_declared_executions",
        "no_unresolved_pause", "required_ids_end_ok",
    )):
        raise RunRecordError("run record did not pass all of its own checks")
    if not record.get("controllers") or not record.get("executions"):
        raise RunRecordError("run record lists no controllers or executions")
    for item in record["controllers"]:
        path = Path(item["path"])
        if not path.is_absolute() and controller_root is not None:
            path = Path(controller_root) / path
        if not path.is_file() or sha256_file(path) != item["sha256"]:
            raise RunRecordError(
                f"controller {item['path']} differs from the execution record (changed or missing)"
            )
    return {"n_controllers": len(record["controllers"]), "n_executions": len(record["executions"])}


def verify_store_single_retry(store, *, expected_program_sha256: str) -> dict:
    """All stores come from one code/input stack and none holds leftover partial artifacts."""
    problems: list[str] = []
    shared_values: dict[str, set] = {}
    expert_shared: dict[str, set] = {}
    manifest_checks = 0
    leftovers = []
    for sid in store.valid_ids:
        meta = store.meta[sid]
        provenance = meta.get("provenance") or {}
        for key, value in provenance.items():
            if key not in PER_ID_PROVENANCE_KEYS:
                shared_values.setdefault(key, set()).add(json.dumps(value, sort_keys=True, default=str))
        for key, value in (meta.get("expert_provenance") or {}).items():
            if key == "raw_series_sha256":
                if not value or value != meta.get(key) or value != provenance.get(key):
                    problems.append(f"{sid}: expert raw_series_sha256 differs from store source")
            elif str(key).endswith("_sha256"):
                expert_shared.setdefault(key, set()).add(json.dumps(value, sort_keys=True, default=str))
        directory = store._directory(sid)
        expected_files = {"meta.json"} | {f"{entry['file']}" for entry in meta["point_scores"].values()}
        timing = directory / "visual_timing.jsonl"
        if timing.is_file() and not timing.is_symlink():
            expected_files.add(timing.name)
        checkpoint = meta.get("visual_checkpointing") or {}
        manifest_name = checkpoint.get("manifest_file")
        if manifest_name:
            expected_files.add(manifest_name)
            manifest_path = directory / manifest_name
            if not manifest_path.is_file() or sha256_file(manifest_path) != checkpoint.get("manifest_sha256"):
                problems.append(f"{sid}: checkpoint manifest is missing or differs from meta (final/partial mix)")
            else:
                manifest = json.loads(manifest_path.read_text())
                if manifest.get("program_sha256") != checkpoint.get("program_sha256"):
                    problems.append(f"{sid}: checkpoint manifest and meta disagree on the program SHA")
                manifest_checks += 1
        else:
            problems.append(f"{sid}: meta has no checkpoint manifest reference")
        if checkpoint.get("program_sha256") != expected_program_sha256:
            problems.append(f"{sid}: written under another S7_P1 tree")
        present = {p.name for p in directory.iterdir()}
        extra = sorted(present - expected_files)
        if extra:
            leftovers.append((sid, extra[:5]))
    for key, values in sorted(shared_values.items()):
        if len(values) != 1:
            problems.append(f"shared provenance {key} takes {len(values)} different values across stores")
    for key, values in sorted(expert_shared.items()):
        if len(values) != 1:
            problems.append(f"expert provenance {key} takes {len(values)} different values across stores")
    for sid, extra in leftovers[:10]:
        problems.append(f"{sid}: leftover non-final files {extra} (partial artifacts of a retry)")
    if len(leftovers) > 10:
        problems.append(f"... and {len(leftovers) - 10} more stores with leftover files")
    if problems:
        raise RunRecordError(f"{len(problems)} mixed-retry/partial problem(s): " + " | ".join(problems[:12]))
    return {
        "n_stores": len(store.valid_ids), "shared_provenance_keys": sorted(shared_values),
        "manifests_checked": manifest_checks,
    }


def _write_exclusive(path: Path, payload: Mapping) -> str:
    text = json.dumps(payload, indent=1, sort_keys=True, default=str) + "\n"
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    os.chmod(path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def begin_formal_run(
    registry_dir: Path, *, bindings: Mapping[str, str], receipts: Mapping[str, str],
    unlock: Mapping[str, str], run_record_sha256: str | None, forbidden_roots: Sequence[Path] = (),
) -> dict:
    """Create the one-and-only immutable fingerprint, before any candidate metric."""
    registry = Path(registry_dir).expanduser().resolve()
    for root in forbidden_roots:
        root = Path(root).resolve()
        if registry == root or root in registry.parents:
            raise FormalRunError(f"formal-run registry must live outside {root}")
    registry.mkdir(parents=True, exist_ok=True)
    existing = [name for name in (FINGERPRINT_FILE, COMPLETION_FILE, ABORT_FILE) if (registry / name).exists()]
    if existing:
        raise FormalRunError(
            f"a formal run was already started in {registry} ({existing}); only one formal "
            "run is allowed - a new run needs a new amendment and registry from the main model"
        )
    body = {
        "schema": FORMAL_FINGERPRINT_SCHEMA,
        "run_id": uuid.uuid4().hex,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "bindings": dict(bindings),
        "receipts": dict(receipts),
        "unlock": dict(unlock),
        "run_record_sha256": run_record_sha256,
        "python": sys.version,
        "pid": os.getpid(),
    }
    body["fingerprint_sha256"] = canonical_sha256(body)
    file_sha = _write_exclusive(registry / FINGERPRINT_FILE, body)
    return {"registry": str(registry), "run_id": body["run_id"],
            "fingerprint_sha256": body["fingerprint_sha256"], "file_sha256": file_sha}


def complete_formal_run(
    registry_dir: Path, fingerprint: Mapping, *, result_sha256: str, n_metric_calls: int,
    status: str = "completed", error: str | None = None,
) -> str:
    name = COMPLETION_FILE if status == "completed" else ABORT_FILE
    body = {
        "schema": FORMAL_COMPLETION_SCHEMA, "status": status, "run_id": fingerprint["run_id"],
        "fingerprint_sha256": fingerprint["fingerprint_sha256"],
        "ended_utc": datetime.now(timezone.utc).isoformat(),
        "result_json_sha256": result_sha256, "n_metric_calls": int(n_metric_calls),
        "error": error,
    }
    return _write_exclusive(Path(registry_dir) / name, body)


def selection_rules() -> dict:
    """The frozen nested-selection contract (S7-A6 item 3); its SHA is recorded in every result."""
    import s7_a4_eval as ev

    s7 = ev.s7
    return {
        "slot_order": ["R", "T", "H"],
        "candidates": {"R": list(ev.PRIMARY_R), "T": list(ev.PRIMARY_T), "H": list(ev.PRIMARY_H)},
        "tie_break": "first candidate in the preregistered order (stable max over Δ)",
        "accept": {"delta_min": 0.01, "ci95_low_gt": 0.0, "stratum_point_min": -0.02,
                   "strata": list(ev.STRATA)},
        "max_components": 3,
        "inner_bootstrap": {"replicates": s7.BOOTSTRAP_INNER, "seed": f"{s7.BOOTSTRAP_INNER_SEED}+fold"},
        "outer": {"folds": s7.OUTER_FOLDS, "salt": s7.FOLD_SALT, "bootstrap": s7.BOOTSTRAP_OUTER,
                  "seed": s7.BOOTSTRAP_OUTER_SEED, "interaction_seed": ev.INTERACTION_SEED},
        "inputs": {
            "inner": "outer-training series only (held-out groups never enter)",
            "outer": "held-out source-group fold scored with the combination chosen without it",
            "final": "all retained series, fold number 0",
        },
        "final_fold": s7.FINAL_SELECTION_FOLD,
        "h_admission": {"gap_min": ev.ADMISSION_GAP, "corr_below": ev.ADMISSION_CORRELATION,
                        "min_active_groups": ev.MIN_ACTIVE_GROUPS,
                        "fusion_weight": ev.PRIMARY_FUSION_WEIGHT},
        "validity": "retained set = pool minus zero-event (label) minus any-arm failure (status/finite); "
                    "fixed before selection and not determined by metric values",
    }

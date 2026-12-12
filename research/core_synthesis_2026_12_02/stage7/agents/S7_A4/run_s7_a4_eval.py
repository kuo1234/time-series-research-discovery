#!/usr/bin/env python3
"""S7-A4 evaluation entry (replaces the inert ``S7_P1/run_s7_phase1.py`` path).

Modes
-----
``--mode b0-only`` (default)  Loads and verifies the point-score store, then computes
    *only* B0 official metrics (parity scope).  Never needs an unlock file.
``--mode phase1``            Candidate metrics, selection, OOF, final, Eva-343 table.
    Refused unless ``--unlock-file`` points to a run-bound unlock file written by
    the Owner or the main model (see ``s7_a4_lock.EvaluationLock``).
``--print-fingerprints``     Print the values an unlock file must bind to; computes
    no metric.

Nothing here reads candidate metrics from any existing artefact.  CPU only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import check_s4_aliases as aliases  # noqa: E402
import s7_a4_data as data  # noqa: E402
import s7_a4_env as envmod  # noqa: E402
import s7_a4_run as runmod  # noqa: E402
import s7_a4_eval as ev  # noqa: E402
from s7_a4_eval import s7  # noqa: E402
from s7_a4_lock import (  # noqa: E402
    EvaluationLock, GatedMetric, Ledger, file_sha256, tree_sha256,
)

HERE = Path(__file__).resolve().parent
P1_DIR = HERE.parent / "S7_P1"
LEGACY_ALIASES = {k: (v,) for k, v in ev.LEGACY_EVA_METHODS.items()}


def load_s4_per_series(path: Path, ids: set[str]) -> dict[str, dict[str, dict]]:
    """S4_BENCH official per-series rows for the legacy Eva baselines (read-only)."""
    frame = pd.read_csv(path, dtype={"id": str})
    if not {"id", "method", "VUS-PR"} <= set(frame.columns):
        raise ValueError("S4 per-series table lacks id/method/VUS-PR")
    out: dict[str, dict[str, dict]] = {}
    for method, names in LEGACY_ALIASES.items():
        chosen = frame[frame["method"].astype(str).isin(names) & frame["id"].isin(ids)]
        rows = {}
        for _, r in chosen.iterrows():
            row = {"VUS-PR": float(r["VUS-PR"])}
            if "VUS-PR_status" in chosen.columns:  # S4: defined / undefined_no_positive_events
                status = str(r["VUS-PR_status"])
                row["metric_status"] = "ok" if status == "defined" else status
            rows[str(r["id"])] = row
        if rows:
            out[method] = rows
    return out


def full_eva350(manifest: Path, groups: Path) -> tuple[list[str], dict[str, str]]:
    """Historical Eva-350 IDs and groups (includes the 7 lineage-excluded IDs)."""
    dev = pd.read_csv(manifest, dtype={"id": str})
    eva = dev[dev["dataset"].eq("TSB-AD-U") & dev["eva_member"].astype(bool)].copy()
    eva["source_file"] = eva["source_file"].map(lambda v: Path(str(v)).name)
    frame = pd.read_csv(groups, usecols=["series_id", "dataset", "group_id"])
    frame["series_id"] = frame["series_id"].map(lambda v: Path(str(v)).name)
    lookup = {
        (str(r.dataset), str(r.series_id)): str(r.group_id)
        for r in frame.itertuples(index=False)
    }
    group_by_id = {
        str(r.id): lookup.get((str(r.dataset), str(r.source_file)), "")
        for r in eva.itertuples(index=False)
    }
    if len(group_by_id) != 350 or any(not g for g in group_by_id.values()):
        raise ValueError("expected 350 Eva IDs with complete source-group mappings")
    return sorted(group_by_id), group_by_id


def main(argv: list[str] | None = None) -> int:
    holder: dict = {}
    try:
        return _main(argv, holder)
    except BaseException as exc:
        if holder.get("formal") and not holder.get("formal_done"):
            directory, fingerprint, gate = holder["formal"]
            # the single formal run is consumed even when it aborts; it is never silently re-run
            runmod.complete_formal_run(
                directory, fingerprint, result_sha256="", n_metric_calls=gate.calls,
                status="aborted", error=repr(exc))
            holder["formal_done"] = True
        raise
    finally:
        if holder.get("ledger") is not None:
            holder["ledger"].close()


def _main(argv: list[str] | None, holder: dict) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--groups", type=Path, required=True)
    parser.add_argument("--lineage", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--harness-dir", type=Path, required=True)
    parser.add_argument("--metrics-dir", type=Path, required=True)
    parser.add_argument("--s4-artifact-manifest", type=Path, required=True)
    parser.add_argument("--lab-path", type=Path, required=True)
    parser.add_argument("--hydra-repo", type=Path, required=True)
    parser.add_argument("--alias-analyze", type=Path, default=aliases.DEFAULTS["analyze"])
    parser.add_argument("--alias-report", type=Path, default=aliases.DEFAULTS["report"])
    parser.add_argument("--alias-harness", type=Path, default=aliases.DEFAULTS["harness"])
    parser.add_argument("--official-per-series", type=Path, required=True)
    parser.add_argument("--parity-json", type=Path, required=True)
    parser.add_argument("--score-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("b0-only", "phase1"), default="b0-only")
    parser.add_argument("--unlock-file", type=Path)
    parser.add_argument(
        "--alias-check-record", type=Path,
        help="JSON written by check_s4_aliases.py (required for --mode phase1)",
    )
    parser.add_argument(
        "--data-receipt", type=Path,
        help="JSON from freeze_s7_data_receipt.py (required for --mode phase1)",
    )
    parser.add_argument(
        "--env-receipt", type=Path,
        help="JSON from freeze_s7_env_receipt.py: 10th binding (required for phase1)",
    )
    parser.add_argument(
        "--run-record", type=Path,
        help="Optional S7-A7 disclosure from build_s7_run_record.py",
    )
    parser.add_argument(
        "--formal-run-dir", type=Path,
        help="empty directory outside S7_P1/S7_A4 that records the single formal run (phase1)",
    )
    parser.add_argument("--print-fingerprints", action="store_true")
    parser.add_argument("--no-sensitivity", action="store_true")
    parser.add_argument("--no-mechanism", action="store_true")
    args = parser.parse_args(argv)

    if args.mode == "phase1" and not args.print_fingerprints and args.unlock_file is None:
        raise PermissionError(
            "phase1 requires --unlock-file from the Owner or main model; "
            "candidate metrics stay locked"
        )

    if (
        args.mode == "phase1" and not args.print_fingerprints
        and args.alias_check_record is None
    ):
        raise PermissionError(
            "phase1 requires --alias-check-record from check_s4_aliases.py (S7-A5 item 6)"
        )

    if args.mode == "phase1" and not args.print_fingerprints and args.data_receipt is None:
        raise PermissionError(
            "phase1 requires --data-receipt from freeze_s7_data_receipt.py (R11-5D)"
        )

    if args.mode == "phase1" and not args.print_fingerprints:
        for flag, value in (("--env-receipt", args.env_receipt),
                            ("--formal-run-dir", args.formal_run_dir)):
            if value is None:
                raise PermissionError(f"phase1 requires {flag} (S7-A6)")

    ledger = Ledger(args.output_dir / "s7_a4_ledger.jsonl")
    holder["ledger"] = ledger
    lock = EvaluationLock(ledger)
    ledger.record(
        "run_start", mode=args.mode, argv=sys.argv[1:],
        s7_p1_tree_sha256=tree_sha256(P1_DIR), s7_a4_tree_sha256=tree_sha256(HERE),
        lock_state="closed",
    )
    records, excluded_ids = s7.build_cohort_metadata(
        args.manifest, args.groups, args.lineage
    )
    if len(records) != ev.EXPECTED_ELIGIBLE or len(excluded_ids) != 11:
        raise ValueError("S7-A4 requires 589 eligible and 11 excluded IDs")
    # Phase 1 applies the 2 % cap in the common failure mask (after the label-based
    # zero-event removal); b0-only has no mask, so the store enforces it at load.
    store = ev.PointScoreStore(
        args.score_dir, records, enforce_cap=(args.mode == "b0-only")
    )
    parity = json.loads(args.parity_json.read_text())
    current_inputs = ev.current_parity_inputs(
        manifest=args.manifest, groups=args.groups, lineage=args.lineage,
        official_table=args.official_per_series, harness_dir=args.harness_dir,
        metrics_dir=args.metrics_dir, s4_artifact_manifest=args.s4_artifact_manifest,
        lab_path=args.lab_path, hydra_repo=args.hydra_repo,
    )
    ev.check_parity_against_store(
        parity, records, store, current_inputs=current_inputs,
        expected_n=ev.EXPECTED_ELIGIBLE if args.mode == "phase1" or args.print_fingerprints else None,
    )
    manifest_frame = pd.read_csv(args.manifest, dtype={"id": str}).set_index("id")
    ev.verify_store_provenance(
        store, current_inputs,
        {str(r["id"]): str(manifest_frame.loc[str(r["id"]), "sha256"]) for r in records},
        expected_program_sha256=tree_sha256(P1_DIR),
    )
    ledger.record("parity_and_store_provenance_verified", n_ids=len(records),
                  input_sha256=current_inputs)
    if args.mode != "b0-only":
        # S7-A6 item 5: no mixing of partial and final outputs of different retries
        retry = runmod.verify_store_single_retry(
            store, expected_program_sha256=tree_sha256(P1_DIR))
        ledger.record("store_single_retry_verified", **retry)

    # R11-5C: the s4_metrics that runs *is* the fingerprinted file, executed from the
    # very bytes that were hashed; evaluator and label loader share this one module.
    data.assert_single_metrics_source(args.metrics_dir, args.harness_dir)
    loaded = data.load_s4_metrics_module(
        args.metrics_dir, expected_sha256=current_inputs["s4_metrics"]
    )
    ledger.record("s4_metrics_module_loaded", path=str(loaded.path), sha256=loaded.sha256)

    # R11-5D: x/label bytes frozen after parity, re-verified before any candidate work.
    eva350_all, eva350_groups = full_eva350(args.manifest, args.groups)
    receipt_required_ids = {str(r["id"]) for r in records} | set(eva350_all)
    manifest_sha = file_sha256(args.manifest)
    record_loader = lambda sid: loaded.module.load_record(Path(args.data_dir), sid)  # noqa: E731
    receipt_sha = None
    if args.data_receipt is not None:
        receipt = json.loads(args.data_receipt.read_text())
        data.verify_receipt(
            receipt, loaded=loaded, data_dir=args.data_dir,
            required_ids=receipt_required_ids, manifest_sha256=manifest_sha,
            parity_json_sha256=file_sha256(args.parity_json),
            cohort_ids_sha256=ev.cohort_ids_sha256(records),
        )
        receipt_sha = file_sha256(args.data_receipt)
        record_loader = data.VerifiedRecordLoader(args.data_dir, loaded, receipt)
        ledger.record("data_receipt_verified", receipt=str(args.data_receipt),
                      receipt_sha256=receipt_sha, n_ids=receipt["n_ids"])

    # S7-A6 item 1: dependency/environment receipt = the 10th binding
    env_receipt_sha = None
    if args.env_receipt is not None:
        env_receipt = json.loads(args.env_receipt.read_text())
        env_summary = envmod.verify_env_receipt(env_receipt, loaded)
        env_receipt_sha = file_sha256(args.env_receipt)
        ledger.record("env_receipt_verified", receipt_sha256=env_receipt_sha, **env_summary)
    # S7-A7: the execution record is a disclosure, not an unlock condition.
    run_record_sha = None
    if args.run_record is not None:
        try:
            run_record_sha = file_sha256(args.run_record)
            run_record = json.loads(args.run_record.read_text())
            run_summary = runmod.verify_run_record(
                run_record, p1_tree_sha256=tree_sha256(P1_DIR),
                controller_root=args.run_record.parent)
        except (OSError, ValueError, TypeError, AttributeError, KeyError, runmod.RunRecordError) as exc:
            ledger.record("run_record_warning", run_record_sha256=run_record_sha, warning=str(exc))
        else:
            ledger.record("run_record_verified", run_record_sha256=run_record_sha, **run_summary)

    bindings = {
        "s7_p1_tree_sha256": tree_sha256(P1_DIR),
        "s7_a4_tree_sha256": tree_sha256(HERE),
        "store_fingerprint_sha256": store.fingerprint(),
        "parity_json_sha256": file_sha256(args.parity_json),
        "cohort_ids_sha256": ev.cohort_ids_sha256(records),
        "s4_metrics_module_sha256": loaded.sha256,
        "parity_inputs_sha256": ev._canonical_sha(current_inputs),
        "data_manifest_sha256": manifest_sha,
    }
    if receipt_sha is not None:
        bindings["data_receipt_sha256"] = receipt_sha
    if env_receipt_sha is not None:
        bindings["env_receipt_sha256"] = env_receipt_sha
    if args.print_fingerprints:
        out = {"bound": bindings}
        missing = [name for name, value in (("data_receipt_sha256", receipt_sha),
                                            ("env_receipt_sha256", env_receipt_sha)) if value is None]
        if missing:
            out["missing_bindings"] = missing
        if run_record_sha is not None:
            out["run_record_sha256"] = run_record_sha
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0

    records_by_id = {str(r["id"]): r for r in records}
    gate = ev.make_gated_official_metric(
        lock, records_by_id, expected_b0_sha256=store.expected_b0_sha256,
        s4_metrics=loaded.module, record_loader=record_loader,
    )

    if args.mode == "b0-only":
        s4 = load_s4_per_series(args.official_per_series, set(records_by_id))
        s4_b0 = {sid: row["VUS-PR"] for sid, row in s4.get("B0_PCW_x30", {}).items()}
        report = ev.run_b0_only(records, store, gate, s4_b0_vus=s4_b0)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "s7_a4_b0_only.json").write_text(
            json.dumps(ev.json_safe(report), indent=2, sort_keys=True) + "\n"
        )
        ledger.record("run_end", mode="b0-only", n_series=report["n_series"],
                      n_over_tolerance=report["n_over_tolerance"])
        print(json.dumps({k: v for k, v in report.items() if k != "rows"}))
        return 0

    alias_record = aliases.verify_record(
        args.alias_check_record, args.official_per_series,
        analyze=args.alias_analyze, report=args.alias_report, harness=args.alias_harness,
        manifest_ids=aliases.dev_core_ids(args.manifest),
        cohort_ids={str(r["id"]) for r in records},
    )
    ledger.record(
        "s4_alias_check_verified", record=str(args.alias_check_record),
        record_sha256=file_sha256(args.alias_check_record),
        inputs=alias_record["inputs"],
    )
    unlock_record = lock.unlock_from_file(
        args.unlock_file, required_bindings=bindings,
        forbidden_roots=(P1_DIR, HERE),
    )
    # S7-A6 item 4: the single formal run, fingerprinted immutably before any candidate metric
    formal = runmod.begin_formal_run(
        args.formal_run_dir, bindings=bindings,
        receipts={
            "parity_json_sha256": file_sha256(args.parity_json),
            "alias_check_record_sha256": file_sha256(args.alias_check_record),
            "data_receipt_sha256": receipt_sha, "env_receipt_sha256": env_receipt_sha,
            "run_record_sha256": run_record_sha,
        },
        unlock={"file_sha256": unlock_record.sha256, "authorized_by": unlock_record.authorized_by,
                "issued_at": unlock_record.issued_at},
        run_record_sha256=run_record_sha, forbidden_roots=(P1_DIR, HERE),
    )
    ledger.record("formal_run_started", **formal)
    holder["formal"] = (args.formal_run_dir, formal, gate)
    s4 = load_s4_per_series(args.official_per_series, set(records_by_id))
    s4_b0_only_eligible = {
        m: {sid: row for sid, row in rows.items() if sid in records_by_id}
        for m, rows in s4.items()
    }

    def label_fn(sid: str) -> np.ndarray:
        # same verified module and receipt-checked loader as the evaluator
        return np.asarray(record_loader(sid)["label"], dtype=np.uint8)

    result = ev.run_phase1(
        records, store, gate, lock,
        eva_baselines=s4_b0_only_eligible,
        expected_eva_population=ev.EXPECTED_EVA_POPULATION,
        label_fn=label_fn,
        include_sensitivity=not args.no_sensitivity,
        include_mechanism=not args.no_mechanism,
    )
    # Historical Eva-350 reference (same common-valid logic; not comparable to 343).
    eva350_zero = ev.zero_event_ids(eva350_all, label_fn)
    eva350_ids = [sid for sid in eva350_all if sid not in set(eva350_zero)]
    all_s4 = load_s4_per_series(args.official_per_series, set(eva350_ids))
    legacy_methods = [m for m in s7.OFFICIAL_EVA_METHODS if m in all_s4]
    if legacy_methods:
        result["eva350_historical_reference"] = ev.build_common_eva_table(
            all_s4, population_ids=eva350_ids, group_by_id=eva350_groups,
            methods=legacy_methods, reference_method=legacy_methods[0],
            population_label="Eva350_historical_reference",
            expected_population=350, comparable_to_eva343=False,
            zero_event_ids=eva350_zero,
        )
    paths = ev.write_result(result, args.output_dir)
    completion_sha = runmod.complete_formal_run(
        args.formal_run_dir, formal, result_sha256=file_sha256(paths["json"]),
        n_metric_calls=gate.calls)
    holder["formal_done"] = True
    ledger.record("formal_run_completed", completion_file_sha256=completion_sha,
                  result_json_sha256=file_sha256(paths["json"]))
    ledger.record(
        "run_end", mode="phase1", combination=result["final"]["combination"],
        decision=result["outer"]["summary"]["decision"],
        outputs={k: str(v) for k, v in paths.items()},
        metric_calls=gate.calls,
    )
    print(json.dumps({
        "final": result["final"]["combination"],
        "decision": result["outer"]["summary"]["decision"],
        "n_common_eva": result["eva343_table"]["n_common_valid"],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

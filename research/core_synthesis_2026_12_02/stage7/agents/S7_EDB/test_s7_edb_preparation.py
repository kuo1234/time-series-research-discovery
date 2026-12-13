from __future__ import annotations

import hashlib
import csv
from datetime import datetime, timedelta, timezone
import json
import os
import shutil
import subprocess
import sys
import tempfile
import inspect
import urllib.error
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import build_s7_edb_roster as roster_builder
import edb_annotation_core as core
import edb_s7_label_converter as converter
import run_s7_edb_audit as audit
import calculate_s7_edb_mdd as mdd_cli
import derive_s7_edb_dev_group_differences as dev_group_tool
import s7_edb_custody_evaluator as evaluator
import s7_edb_model_access_guard as access_guard
import s7_edb_custody_permission_check as permission_check
import s7_edb_signal_exporter as exporter
import s7_edb_system_selector as system_selector
import s7_edb_unseal_orchestrator as orchestrator


def _token(index: int) -> str:
    return "EDB-HMAC-SHA256:" + f"{index:064x}"


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _fake_github_result(**_kwargs) -> dict[str, str]:
    additional = _kwargs.get("additional_files", {})
    return {
        "commit_sha": "b" * 40,
        "commit_time_utc": "2026-12-10T00:00:00Z",
        "receipt_sha256": "1" * 64,
        "remote_receipt_read_at_utc": datetime.now(timezone.utc).isoformat(),
        "verified_files_sha256": json.dumps(
            {
                path: hashlib.sha256(data).hexdigest()
                for path, data in sorted(additional.items())
            },
            sort_keys=True,
        ),
    }


def _save_npy(path: Path, values: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        np.save(stream, values, allow_pickle=False)
    return _sha(path)


def _parser_provenance() -> dict[str, str]:
    return {
        "parser": "edb_annotation_core.parse_record",
        "codebook_sha256": "a" * 64,
        "annotation_core_sha256": "b" * 64,
        "converter_sha256": "c" * 64,
    }


def _label_disposition(token: str, disposition: str = "INCLUDE", reason: str | None = None):
    categories = [] if reason is None else [reason]
    return {
        "record_token": token,
        "disposition": disposition,
        "reason_category": reason,
        "reason_categories": categories,
        "parser_provenance": _parser_provenance(),
    }


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")


def _p3_fixture(phase1_result: dict) -> tuple[dict, dict]:
    """Minimal machine-readable P3 evaluation and INCART contract fixture."""
    arms = ("P3-RANK", "P3-PATH")
    raw_p = {"P3-RANK": 0.2, "P3-PATH": 0.3}
    ordered = sorted(arms, key=lambda arm: raw_p[arm])
    holm, running = {}, 0.0
    for rank, arm in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - rank) * raw_p[arm]))
        holm[arm] = {
            "raw_p": raw_p[arm],
            "holm_adjusted_p": running,
            "holm_reject_alpha_0_05": running <= 0.05,
            "holm_rank": rank + 1,
            "holm_family_size": 2,
        }
    oof = phase1_result["outer"]["oof"]

    def summary(delta, low, high):
        return {
            "delta": delta,
            "ci95_low": low,
            "ci95_high": high,
            "n_series": len(oof),
            "n_groups": len({row["group_id"] for row in oof}),
        }

    primary, secondary = {}, {}
    per_id = {method: {} for method in ("P1", "B0", "P2", *arms)}
    for row in oof:
        sid, base = row["id"], row["B0_VUS-PR"]
        per_id["B0"][sid] = {"VUS-PR": base}
        per_id["P1"][sid] = {"VUS-PR": row["combo_VUS-PR"]}
        per_id["P2"][sid] = {"VUS-PR": base + 0.01}
        per_id["P3-RANK"][sid] = {"VUS-PR": base + 0.02}
        per_id["P3-PATH"][sid] = {"VUS-PR": base + 0.03}
    for arm in arms:
        primary[arm] = {
            "left": arm,
            "metric": "VUS-PR",
            "overall": summary(0.01, -0.01, 0.03),
            "strata": {
                "UCR": summary(-0.01, -0.03, 0.01),
                "TSB-MULTI": summary(0.0, -0.01, 0.01),
                "TSB-SINGLE": summary(0.0, -0.01, 0.01),
            },
            "raw_p_centered_group_bootstrap": raw_p[arm],
            "holm": holm[arm],
            "decision": "P3_NO_GAIN",
        }
        secondary[arm] = {
            "minus_B0": {
                "left": arm,
                "metric": "VUS-PR",
                "overall": summary(0.03, 0.01, 0.05),
                "strata": {
                    "UCR": summary(-0.01, -0.03, 0.01),
                    "TSB-MULTI": summary(0.01, 0.0, 0.02),
                    "TSB-SINGLE": summary(0.0, -0.01, 0.01),
                },
            }
        }
    evaluation = {
        "schema": "s7-p3-oof-evaluation-v1",
        "cohort_n": len(oof),
        "primary_arm_minus_P2": primary,
        "holm_family": {
            "arms_in_fixed_order": list(arms),
            "alpha": 0.05,
            "adjusted_p_values": holm,
        },
        "secondary": secondary,
        "per_id_metrics": per_id,
    }
    incart = {
        arm: {
            "schema": "s7-p3-incart-transfer-v1",
            "contrast": f"{arm} - P2",
            "unit": "patient",
            "p5_db_bootstrap": {
                "scope": "INCART",
                "left": arm,
                "right": "P2",
                "n_units": 3,
                "difference": 0.0,
                "ci_low_2_5": -0.01,
                "ci_high_97_5": 0.01,
            },
            "custody_owner": "S7 INCART-only adaptation of frozen S5-P5 D-B evaluator",
        }
        for arm in arms
    }
    from test_s7_edb_system_selector import _phase4
    evaluation["phase4_result"] = _phase4(per_id)
    return evaluation, incart


def _orchestrator_prerequisites(root: Path) -> dict[str, Path | dict]:
    repository = root / "repo"
    repository.mkdir(parents=True)
    dependency_paths = {}
    dependency_roles = {}
    source_paths = {
        "streaming_scorer": None,
        "renderer": None,
        "b0_reference": None,
        "converter": Path(converter.__file__),
        "codebook": Path(converter.__file__).with_name("edb_s7_codebook_v1.json"),
        "annotation_core": Path(core.__file__),
        "custody_evaluator": Path(evaluator.__file__),
        "s4_metrics": (
            Path(__file__).resolve().parents[3] / "stage4" / "harness" / "s4_metrics.py"
        ),
        "signal_exporter": Path(exporter.__file__),
        "custody_permission_test": Path(permission_check.__file__),
        "custody_access_guard": Path(access_guard.__file__),
        "score_entrypoint": Path(
            Path(orchestrator.__file__).with_name("s7_edb_score_entrypoint.py")
        ),
    }
    for role, source in source_paths.items():
        target = repository / "deps" / f"{role}.artifact"
        target.parent.mkdir(parents=True, exist_ok=True)
        if source is None:
            target.write_text(f"synthetic {role}\n", encoding="utf-8")
        else:
            shutil.copyfile(source, target)
        digest = _sha(target)
        dependency_paths[target.relative_to(repository).as_posix()] = digest
        dependency_roles[role] = digest
    dependency_hashes = dependency_paths
    permission_receipt = {
        "schema_version": "S7_EDB_CUSTODY_BOUNDARY_V1",
        "status": "SAME_IDENTITY_DISCLOSED",
        "annotation_directory_read_denied_to_model": False,
        "canary_read_succeeded": True,
        "canary_read_errno": None,
        "canary_bytes_read": 32,
        "canary_sha256": "7" * 64,
        "canary_path_sha256": "8" * 64,
        "canary_relative_path": permission_check.CANARY_RELATIVE_PATH,
        "custody_root_path_sha256": hashlib.sha256(
            str((root / "custody").resolve()).encode()
        ).hexdigest(),
        "performed_at_utc": "2026-12-10T00:00:00Z",
        "permission_test_command_sha256": "4" * 64,
        "permission_test_tool_sha256": dependency_roles["custody_permission_test"],
        "annotation_directory_acl_sha256": "5" * 64,
        "same_account_or_agent": True,
        "same_identity_disclosed": True,
        "same_identity_compensating_controls_verified": None,
        "directory_open_succeeded": True,
        "directory_list_succeeded": True,
        "directory_open_errno": None,
        "directory_list_errno": None,
        "annotation_directory_path_sha256": "6" * 64,
    }
    permission_receipt_path = repository / "deps" / "custody-permission-receipt.json"
    _write_json(permission_receipt_path, permission_receipt)
    permission_receipt_rel = permission_receipt_path.relative_to(repository).as_posix()
    permission_receipt_sha256 = _sha(permission_receipt_path)
    dependency_hashes[permission_receipt_rel] = permission_receipt_sha256
    scorer_sha = dependency_roles["streaming_scorer"]
    final_commit = "a" * 40
    phase1_result = {
        "schema": "s7-a4-phase1-result-v1",
        "outer": {"summary": {"decision": "POSITIVE_SMALL"}},
        "final": {"combination": "COMB", "selected": {"combination": "COMB"}},
    }
    phase1_result["outer"]["oof"] = [
        {
            "id": f"synthetic-dev-record-{index}",
            "group_id": f"synthetic-dev-group-{index // 2}",
            "B0_VUS-PR": 0.3 + index / 100,
            "combo_VUS-PR": 0.4 + index / 80,
            "delta_VUS-PR": (0.4 + index / 80) - (0.3 + index / 100),
        }
        for index in range(6)
    ]
    phase1_result_path = repository / "phase1-result.json"
    _write_json(phase1_result_path, phase1_result)
    phase1_bytes = phase1_result_path.read_bytes()
    phase2_per_id = {
        method: {} for method in ("P2", "APP", "gate-only", "P1", "B0")
    }
    for row in phase1_result["outer"]["oof"]:
        record_id = row["id"]
        phase2_per_id["P1"][record_id] = {"VUS-PR": row["combo_VUS-PR"]}
        phase2_per_id["B0"][record_id] = {"VUS-PR": row["B0_VUS-PR"]}
        phase2_per_id["P2"][record_id] = {
            "VUS-PR": row["B0_VUS-PR"] + 0.01
        }
        phase2_per_id["APP"][record_id] = {"VUS-PR": 0.3}
        phase2_per_id["gate-only"][record_id] = {"VUS-PR": 0.31}
    phase2_result = {
        "schema": "s7-p2-oof-evaluation-v1",
        "cohort_n": len(phase1_result["outer"]["oof"]),
        "primary_P2_minus_P1": {
            "decision": "READOUT_NO_GAIN",
            "overall": {"delta": 0.0, "ci95_low": -0.01, "ci95_high": 0.01},
            "strata": {
                "UCR": {"delta": 0.0, "ci95_low": -0.01, "ci95_high": 0.01},
                "TSB-MULTI": {
                    "delta": 0.0,
                    "ci95_low": -0.01,
                    "ci95_high": 0.01,
                },
                "TSB-SINGLE": {
                    "delta": 0.0,
                    "ci95_low": -0.01,
                    "ci95_high": 0.01,
                },
            },
        },
        "secondary_P2_minus_B0": {
            "left": "P2",
            "right": "B0",
            "overall": {"delta": 0.01, "ci95_low": 0.0, "ci95_high": 0.02},
            "strata": {
                "UCR": {"delta": 0.01, "ci95_low": 0.0, "ci95_high": 0.02},
                "TSB-MULTI": {
                    "delta": 0.01,
                    "ci95_low": 0.0,
                    "ci95_high": 0.02,
                },
                "TSB-SINGLE": {
                    "delta": 0.01,
                    "ci95_low": 0.0,
                    "ci95_high": 0.02,
                },
            },
        },
        "incart_transfer": {
            "schema": "s7-p2-incart-transfer-v1",
            "contrast": "P2 - P1",
            "unit": "patient",
            "p5_db_bootstrap": {
                "point_estimate": 0.0,
                "ci_low_2_5": -0.01,
                "ci_high_97_5": 0.01,
            },
            "custody_owner": "S7 INCART-only adaptation of frozen S5-P5 D-B evaluator",
        },
        "per_id_metrics": phase2_per_id,
    }
    phase2_result_path = repository / "phase2-result.json"
    _write_json(phase2_result_path, phase2_result)
    phase2_bytes = phase2_result_path.read_bytes()
    phase3_result, phase3_incart = _p3_fixture(phase1_result)
    phase3_result_path = repository / "phase3-result.json"
    phase3_incart_path = repository / "phase3-incart-transfer.json"
    _write_json(phase3_result_path, phase3_result)
    _write_json(phase3_incart_path, phase3_incart)
    phase3_bytes = phase3_result_path.read_bytes()
    phase3_incart_bytes = phase3_incart_path.read_bytes()
    selection = system_selector.select_from_bytes(
        phase1_result=phase1_result,
        phase1_bytes=phase1_bytes,
        phase2_result=phase2_result,
        phase2_bytes=phase2_bytes,
        phase3_result=phase3_result,
        phase3_bytes=phase3_bytes,
        phase3_incart_transfer=phase3_incart,
        phase3_incart_transfer_bytes=phase3_incart_bytes,
        first_complete_dev_run={
            "complete": True,
            "run_ordinal": 1,
            "all_expected_folds_complete": True,
            "classification": "POSITIVE_SMALL",
            "run_id": "synthetic-first-complete-run",
            "runner_sha256": "d" * 64,
        },
    )
    system_selection_path = repository / "system-selection.json"
    _write_json(system_selection_path, selection)
    selection_bytes = system_selection_path.read_bytes()
    selection_sha256 = hashlib.sha256(selection_bytes).hexdigest()
    dev_group_differences_path = repository / "dev-group-differences.json"
    derived = dev_group_tool.derive_selected_system_group_differences(
        phase1_result,
        phase1_result_sha256=hashlib.sha256(phase1_bytes).hexdigest(),
        phase2_result=phase2_result,
        phase2_result_sha256=hashlib.sha256(phase2_bytes).hexdigest(),
        phase3_result=phase3_result,
        phase3_result_sha256=hashlib.sha256(phase3_bytes).hexdigest(),
        phase3_incart_transfer=phase3_incart,
        phase3_incart_transfer_sha256=hashlib.sha256(
            phase3_incart_bytes
        ).hexdigest(),
        selection=selection,
        selection_sha256=selection_sha256,
        derivation_tool_sha256=_sha(Path(dev_group_tool.__file__)),
    )
    _write_json(dev_group_differences_path, derived)
    mdd_receipt_path = repository / "mdd-receipt.json"
    mdd_cli.create_mdd_receipt(
        dev_group_differences_path=dev_group_differences_path,
        phase1_result_path=phase1_result_path,
        audit_summary_path=Path(orchestrator.__file__).with_name(
            "s7_edb_audit_summary_v1.json"
        ),
        output_path=mdd_receipt_path,
        phase2_result_path=phase2_result_path,
        selection_path=system_selection_path,
        phase3_result_path=phase3_result_path,
        phase3_incart_transfer_path=phase3_incart_path,
    )
    eligibility = {
        "schema_version": orchestrator.ELIGIBILITY_SCHEMA,
        "first_complete_dev_run": {
            "complete": True,
            "run_ordinal": 1,
            "all_expected_folds_complete": True,
            "classification": "POSITIVE_SMALL",
            "run_id": "synthetic-first-complete-run",
            "runner_sha256": "d" * 64,
        },
        "system_selection": selection,
        "final_combination": {
            "is_b0": False,
            "arm_name": "COMB",
            "combination": "COMB",
            "commit_sha": final_commit,
            "leave_one_out_arms": [],
        },
    }
    scorer_contract_path = repository / "scorer-contract.json"
    _write_json(
        scorer_contract_path,
        {
            "schema_version": "S7_EDB_FROZEN_SCORER_CONTRACT_V1",
            "status": "FROZEN",
            "system_id": "PHASE1_FINAL",
            "frozen_system_commit_sha": final_commit,
            "system_selection_sha256": selection_sha256,
            "score_entrypoint_sha256": dependency_roles["score_entrypoint"],
            "scorer_module_sha256": scorer_sha,
            "model_bundle_sha256": scorer_sha,
            "allowed_arms": ["B0", "COMB"],
            "primary_contrast": {
                "reference_arm": "B0",
                "contrast_arm": "COMB",
            },
            "score_receipt_bindings": {
                "dependency_hashes": dict(dependency_hashes)
            },
        },
    )
    final_freeze = {
        "schema_version": orchestrator.FINAL_FREEZE_SCHEMA,
        "status": "FROZEN",
        "system_selection": selection,
        "final_combination": {
            "is_b0": False,
            "arm_name": "COMB",
            "combination": "COMB",
            "commit_sha": final_commit,
        },
        "scorer_contract": {
            "path": scorer_contract_path.relative_to(repository).as_posix(),
            "sha256": _sha(scorer_contract_path),
        },
        "dependencies": [{"path": "scorer.py", "sha256": scorer_sha}],
        "dependency_roles": dependency_roles,
        "scorer": {
            "b0_compatibility_status": "VERIFIED",
            "renderer_frozen": True,
            "streaming_scorer_sha256": scorer_sha,
            "renderer_sha256": dependency_roles["renderer"],
            "b0_reference_sha256": dependency_roles["b0_reference"],
            "score_entrypoint_sha256": dependency_roles["score_entrypoint"],
        },
        "custody_boundary": {
            "schema_version": "S7_EDB_CUSTODY_BOUNDARY_V1",
            "status": "SAME_IDENTITY_DISCLOSED",
            "annotation_directory_read_denied_to_model": False,
            "permission_test_sha256": dependency_roles["custody_permission_test"],
            "permission_receipt_path": permission_receipt_rel,
            "permission_receipt_sha256": permission_receipt_sha256,
            "same_account_or_agent": True,
            "same_identity_disclosed": True,
            "same_identity_compensating_controls_verified": None,
        },
    }
    final_freeze["dependencies"] = [
        {"path": path, "sha256": digest}
        for path, digest in dependency_hashes.items()
    ]
    authorization = {
        "schema_version": "EDB_OWNER_AUTHORIZATION_V2_STAGE7",
        "authorization_status": "CONFIRMED",
        "owner_confirmed_at_utc": "2026-12-10",
        "research_purpose": "Academic research: Stage 7 final-combination transfer test (PREREG_S7_EDB.md)",
        "release_scope": "AGGREGATE_METRICS_AND_GROUP_LEVEL_DIFFERENCES",
        "no_redistribution": True,
        "stage7_reallocation": {
            "status": "VALID",
            "reallocated_before_any_stage6_w2_result": True,
        },
        "p5_development_gate": "STOP_NOT_APPLICABLE_TO_STAGE7",
    }
    auth_path = repository / "authorization.json"
    _write_json(auth_path, authorization)
    sanitized = json.loads(
        Path(orchestrator.__file__)
        .with_name("s7_edb_sanitized_receipt_chain_v1.json")
        .read_text(encoding="utf-8")
    )
    paths = {}
    for name, value in (
        ("eligibility.json", eligibility),
        ("final-freeze.json", final_freeze),
        ("sanitized.json", sanitized),
    ):
        path = repository / name
        _write_json(path, value)
        paths[name] = path
    readiness = {
        "schema_version": orchestrator.READINESS_SCHEMA,
        "status": "READY_TO_SCORE",
        "reviewer_model": "Claude Sonnet",
        "decision": "READY_TO_SCORE",
        "reviewed_sha256": {
            "orchestrator": _sha(Path(orchestrator.__file__)),
            "evaluator": _sha(Path(evaluator.__file__)),
            "converter": _sha(Path(converter.__file__)),
            "authorization": _sha(auth_path),
            "signal_exporter": dependency_roles["signal_exporter"],
            "streaming_scorer": dependency_roles["streaming_scorer"],
            "renderer": dependency_roles["renderer"],
            "b0_reference": dependency_roles["b0_reference"],
            "codebook": dependency_roles["codebook"],
            "annotation_core": dependency_roles["annotation_core"],
            "s4_metrics": dependency_roles["s4_metrics"],
            "custody_permission_test": dependency_roles["custody_permission_test"],
            "custody_access_guard": dependency_roles["custody_access_guard"],
            "score_entrypoint": dependency_roles["score_entrypoint"],
        },
    }
    readiness_path = repository / "readiness.json"
    _write_json(readiness_path, readiness)
    paths["readiness.json"] = readiness_path
    paths["authorization.json"] = auth_path
    paths["phase1-result.json"] = phase1_result_path
    paths["phase2-result.json"] = phase2_result_path
    paths["phase3-result.json"] = phase3_result_path
    paths["phase3-incart-transfer.json"] = phase3_incart_path
    paths["system-selection.json"] = system_selection_path
    paths["dev-group-differences.json"] = dev_group_differences_path
    paths["mdd-receipt.json"] = mdd_receipt_path
    paths["scorer-contract.json"] = scorer_contract_path
    paths["repository"] = repository
    paths["dependency_hashes"] = dependency_hashes
    paths["dependency_roles"] = dependency_roles
    paths["final_commit"] = final_commit
    paths["authorization"] = authorization
    return paths


class RosterPreparationTests(unittest.TestCase):
    def test_roster_is_metadata_only_and_selection_stays_unknown(self):
        rows = []
        for index in range(89):
            rows.append(
                {
                    "record_token": _token(index + 1),
                    "subject_group_token": _token(index % 78 + 1000),
                    "metadata_qualified": True,
                    "signal_index": 0,
                    "sampling_hz": 250.0,
                    "record_length_samples": 1_800_000,
                    "selection_lineage_status": "UNKNOWN",
                    "historical_development_exposure": (
                        "EXPOSED" if index == 12 else "UNKNOWN"
                    ),
                }
            )
        payload = {
            "schema_version": "S7_EDB_CUSTODIAN_ROSTER_EXPORT_V1",
            "source_sha256": {"metadata_roster": "a" * 64},
            "metadata_qualified_records": 89,
            "metadata_qualified_groups": 78,
            "records": rows,
            "selection_pool_lineage_assessment": {
                "selection_pool_edb_derived_content": "UNKNOWN",
                "known_qtdb_derived_members_retained": 0,
                "unresolved_ltstdbs_members_retained": 6,
                "unresolved_tsb_ltdb_members_retained": 1,
            },
        }
        roster_bytes, receipt = roster_builder.build_roster_artifacts(
            payload,
            input_filename="custodian_export.json",
            prereg_sha256="b" * 64,
            p5_exclusion_sha256="c" * 64,
            groups_manifest_sha256="d" * 64,
            dev_manifest_sha256="1" * 64,
            exposure_graph_sha256="e" * 64,
            exposure_status_sha256="f" * 64,
        )
        self.assertEqual(receipt["metadata_qualified_records"], 89)
        self.assertEqual(receipt["selection_lineage_status"], "UNKNOWN")
        self.assertEqual(
            receipt["selection_pool_lineage_assessment"][
                "selection_pool_edb_derived_content"
            ],
            "UNKNOWN",
        )
        self.assertEqual(
            receipt["historical_development_exposure_counts"],
            {"EXPOSED": 1, "UNKNOWN": 88},
        )
        self.assertNotIn(b"reason", roster_bytes.lower())
        self.assertNotIn(b"label", roster_bytes.lower())
        self.assertNotIn(b"e010", roster_bytes.lower())
        self.assertEqual(
            roster_bytes.splitlines()[0].decode().split(","),
            list(roster_builder.MODEL_FIELDS),
        )

    def test_roster_rejects_label_contract_fields(self):
        row = {
            "record_token": _token(1),
            "subject_group_token": _token(1000),
            "metadata_qualified": True,
            "signal_index": 0,
            "sampling_hz": 250.0,
            "record_length_samples": 1_800_000,
            "selection_lineage_status": "UNKNOWN",
            "historical_development_exposure": "UNKNOWN",
            "reason": "label-derived",
        }
        payload = {
            "schema_version": "S7_EDB_CUSTODIAN_ROSTER_EXPORT_V1",
            "source_sha256": {"metadata_roster": "a" * 64},
            "metadata_qualified_records": 89,
            "metadata_qualified_groups": 78,
            "records": [row] * 89,
            "selection_pool_lineage_assessment": {
                "selection_pool_edb_derived_content": "UNKNOWN",
                "known_qtdb_derived_members_retained": 0,
                "unresolved_ltstdbs_members_retained": 6,
                "unresolved_tsb_ltdb_members_retained": 1,
            },
        }
        with self.assertRaisesRegex(ValueError, "unexpected"):
            roster_builder._validate_custodian_payload(payload)


class ExporterPreparationTests(unittest.TestCase):
    def test_exact_segment_geometry_and_exporter_has_no_annotation_reader(self):
        values = np.zeros(1_800_000, dtype=np.float32)
        segments = exporter.segment_signal(values)
        self.assertEqual(len(segments), 45)
        self.assertTrue(all(segment.shape == (40_000,) for segment in segments))
        source = Path(exporter.__file__).read_text(encoding="utf-8")
        self.assertNotIn("rdann(", source)
        self.assertNotIn("wfdb.rdann", source)

    def test_exporter_requests_only_channel_zero_and_writes_nothing_in_test(self):
        fake_record = SimpleNamespace(
            fs=250.0,
            sig_len=1_800_000,
            n_sig=1,
            p_signal=np.zeros((1_800_000, 1), dtype=np.float64),
            units=["mV"],
        )

        class FakeWFDB:
            calls = []

            @classmethod
            def rdrecord(cls, *args, **kwargs):
                cls.calls.append((args, kwargs))
                return fake_record

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            record_base = root / "synthetic"
            header = root / "synthetic.hea"
            header.write_text(
                "synthetic 1 250 1800000\nsynthetic.dat 16 200/mV 16 0 0 0 0 I\n",
                encoding="ascii",
            )
            (root / "synthetic.dat").write_bytes(b"synthetic-only")
            output = root / "not-created"
            with (
                patch.object(exporter, "_write_npy", return_value=160_128),
                patch.object(exporter, "sha256_file", return_value="a" * 64),
            ):
                rows = exporter.export_one_record(
                    record_base=record_base,
                    record_token=_token(1),
                    output_dir=output,
                    wfdb_module=FakeWFDB,
                )
            self.assertEqual(len(rows), 45)
            self.assertEqual(FakeWFDB.calls[0][1]["channels"], [0])
            self.assertEqual(rows[0]["physical_unit"], "mV")
            self.assertFalse(output.exists())

    def test_export_receipt_requires_complete_grid_and_hashes_every_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "signal-export"
            output.mkdir()
            receipt_path = root / "export-receipt.json"
            rows = []
            for record_index in range(89):
                token = _token(record_index + 1)
                for segment_index in range(45):
                    relative = (
                        f"{token.split(':', 1)[1]}/segment-{segment_index:02d}.npy"
                    )
                    path = output / relative
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(b"synthetic")
                    file_sha = _sha(path)
                    rows.append(
                        {
                            "record_token": token,
                            "segment_index": segment_index,
                            "path": relative,
                            "sha256": file_sha,
                            "bytes": path.stat().st_size,
                            "sample_count": 40_000,
                            "signal_index": 0,
                            "sampling_hz": 250.0,
                        }
                    )
            receipt = exporter.write_export_receipt(
                receipt_path=receipt_path,
                output_dir=output,
                tool_sha256="a" * 64,
                export_rows=rows,
                source_metadata_sha256={"roster": "b" * 64},
                runtime_open_evidence={
                    "capture_status": "RUNTIME_OPEN_AUDIT_COMPLETE",
                    "mechanism": "python.audit.open",
                    "annotation_open_attempt_count": 0,
                    "opened_source_files": [
                        {
                            "record_token": _token(record_index + 1),
                            "extension": extension,
                            "sha256": "c" * 64,
                            "bytes": 1024,
                        }
                        for record_index in range(89)
                        for extension in (".hea", ".dat")
                    ],
                    "opened_source_file_count": 178,
                },
            )
            self.assertEqual(receipt["record_count"], 89)
            self.assertEqual(receipt["segment_file_count"], 4_005)
            self.assertEqual(len(receipt["export_directory_files"]), 4_005)
            self.assertEqual(
                receipt["export_directory_files"][0]["sha256"],
                _sha(output / receipt["export_directory_files"][0]["path"]),
            )
            self.assertFalse(receipt_path.is_relative_to(output))
            self.assertEqual(
                receipt["runtime_open_evidence"]["annotation_open_attempt_count"], 0
            )

    def test_runtime_open_guard_denies_atr_without_recording_path(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            capture = {
                "records_root": root.resolve(),
                "opened_paths": set(),
                "annotation_open_attempts": 0,
            }
            with patch.object(exporter, "_ACTIVE_OPEN_CAPTURE", capture):
                with self.assertRaisesRegex(PermissionError, "annotation"):
                    exporter._runtime_open_hook(
                        "open", (str(root / "e0001.atr"), "rb", os.O_RDONLY)
                    )
            self.assertEqual(capture["annotation_open_attempts"], 1)
            self.assertEqual(capture["opened_paths"], set())

    def test_runtime_open_audit_captures_header_data_and_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records_root = root / "records"
            records_root.mkdir()
            header = records_root / "e0001.hea"
            data = records_root / "e0001.dat"
            header.write_bytes(b"e0001 1 250 1800000\ne0001.dat 16 200(0)/mV 16 0 0 0 0\n")
            data.write_bytes(b"synthetic signal payload")
            token = _token(1)
            capture = exporter._begin_runtime_open_audit(records_root)
            try:
                header.read_bytes()
                data.read_bytes()
                evidence = exporter._runtime_open_evidence(
                    capture,
                    token_by_path={header.resolve(): token, data.resolve(): token},
                    expected_headers={header.resolve()},
                )
            finally:
                exporter._end_runtime_open_audit()
            self.assertEqual(evidence["opened_source_file_count"], 2)
            self.assertEqual(
                {row["extension"] for row in evidence["opened_source_files"]},
                {".hea", ".dat"},
            )
            self.assertEqual(
                {row["sha256"] for row in evidence["opened_source_files"]},
                {_sha(header), _sha(data)},
            )

    def test_signal_preflight_requires_runtime_data_file_evidence(self):
        token = _token(17)
        receipt = {
            "schema_version": evaluator.SIGNAL_RECEIPT_SCHEMA,
            "status": "COMPLETE",
            "signal_index": 0,
            "sampling_hz": 250,
            "record_length_samples": 1_800_000,
            "segment_length_samples": 40_000,
            "segments_per_record": 45,
            "record_count": 1,
            "segment_file_count": 45,
            "runtime_open_evidence": {
                "capture_status": "RUNTIME_OPEN_AUDIT_COMPLETE",
                "mechanism": "python.audit.open",
                "annotation_open_attempt_count": 0,
                "opened_source_files": [
                    {
                        "record_token": token,
                        "extension": ".hea",
                        "sha256": "a" * 64,
                        "bytes": 128,
                    }
                ],
                "opened_source_file_count": 1,
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(
                orchestrator.PrelabelGateError, "header and data file"
            ):
                orchestrator._validate_signal_receipt(
                    receipt,
                    signal_root=Path(directory),
                    record_tokens=[token],
                    expected_records=1,
                )

    def test_signal_preflight_rejects_out_of_roster_segment_key(self):
        token = _token(19)
        extra_token = _token(20)
        receipt = {
            "schema_version": evaluator.SIGNAL_RECEIPT_SCHEMA,
            "status": "COMPLETE",
            "signal_index": 0,
            "sampling_hz": 250,
            "record_length_samples": 40,
            "segment_length_samples": 40,
            "segments_per_record": 1,
            "record_count": 1,
            "segment_file_count": 1,
            "runtime_open_evidence": {
                "capture_status": "RUNTIME_OPEN_AUDIT_COMPLETE",
                "mechanism": "python.audit.open",
                "annotation_open_attempt_count": 0,
                "opened_source_files": [
                    {
                        "record_token": token,
                        "extension": ".hea",
                        "sha256": "a" * 64,
                        "bytes": 128,
                    },
                    {
                        "record_token": token,
                        "extension": ".dat",
                        "sha256": "b" * 64,
                        "bytes": 4096,
                    },
                ],
                "opened_source_file_count": 2,
            },
            "export_directory_files": [
                {
                    "record_token": extra_token,
                    "segment_index": 0,
                    "path": "unexpected/segment-00.npy",
                    "sha256": "c" * 64,
                }
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(
                orchestrator.PrelabelGateError, "exact roster segment grid"
            ):
                orchestrator._validate_signal_receipt(
                    receipt,
                    signal_root=Path(directory),
                    record_tokens=[token],
                    expected_records=1,
                    segment_count=1,
                    segment_length=40,
                )

    def test_model_access_guard_denies_any_open_under_custody_root(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "custody"
            root.mkdir()
            outside = Path(directory) / "model-input.bin"
            outside.write_bytes(b"synthetic model input")
            private_log = Path(directory) / "private-open-paths.log"
            audit_capture = access_guard.start_audit(
                root,
                path_roots={"model_root": Path(directory)},
                private_absolute_path_log=private_log,
            )
            try:
                with outside.open("rb") as stream:
                    self.assertEqual(stream.read(), b"synthetic model input")
                with self.assertRaises(access_guard.CustodyOpenDenied):
                    (root / "canary").open("rb")
                with self.assertRaises(access_guard.SubprocessDenied):
                    subprocess.run(["true"], check=True)
            finally:
                access_guard.stop_audit(audit_capture)
            evidence = audit_capture.evidence()
            self.assertEqual(evidence["custody_open_denied_attempt_count"], 1)
            self.assertEqual(evidence["subprocess_denied_attempt_count"], 1)
            self.assertEqual(evidence["audited_process_count"], 1)
            self.assertEqual(
                evidence["runtime_open_path_tokens"],
                ["model_root:model-input.bin"],
            )
            self.assertNotIn(str(root.resolve()), json.dumps(evidence))
            self.assertNotIn(str(outside.resolve()), json.dumps(evidence))
            self.assertIn(str(outside.resolve()), private_log.read_text(encoding="utf-8"))
            self.assertEqual(
                evidence["private_absolute_path_log_sha256"],
                hashlib.sha256(private_log.read_bytes()).hexdigest(),
            )
            self.assertEqual(
                evidence["custody_access_guard_sha256"],
                _sha(Path(access_guard.__file__)),
            )
            self.assertEqual(
                evidence["protected_custody_root_sha256"],
                hashlib.sha256(str(root.resolve()).encode()).hexdigest(),
            )

    def test_canonical_signal_and_score_roots_reject_custody_symlinks(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            custody = base / "custody"
            signal = base / "signal"
            score = base / "score"
            custody.mkdir()
            signal.mkdir()
            score.mkdir()
            roots = orchestrator._validate_io_roots_outside_custody(
                custody_root=custody,
                signal_root=signal,
                score_root=score,
            )
            self.assertEqual(roots["signal_root"], signal.resolve())
            link = base / "signal-link"
            link.symlink_to(custody, target_is_directory=True)
            with self.assertRaisesRegex(
                orchestrator.PrelabelGateError, "signal_root resolves inside"
            ):
                orchestrator._validate_io_roots_outside_custody(
                    custody_root=custody,
                    signal_root=link,
                    score_root=score,
                )
            with self.assertRaisesRegex(
                orchestrator.PrelabelGateError, "distinct non-overlapping"
            ):
                orchestrator._validate_io_roots_outside_custody(
                    custody_root=custody,
                    signal_root=signal,
                    score_root=signal / ".." / "signal",
                )

    def test_custody_permission_probe_discloses_same_identity_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            custody = root / "custody"
            annotations = custody / "annotations"
            annotations.mkdir(parents=True)
            (annotations / "synthetic-record.atr").write_bytes(b"synthetic")
            canary = custody / permission_check.CANARY_RELATIVE_PATH
            canary.parent.mkdir()
            canary.write_bytes(b"S7 EDB custody canary v1\n")
            receipt_path = root / "permission.json"
            receipt = permission_check.run_check(
                annotations, custody, canary, receipt_path
            )
            self.assertEqual(receipt["status"], "SAME_IDENTITY_DISCLOSED")
            self.assertTrue(receipt["same_identity_disclosed"])
            self.assertTrue(receipt["canary_read_succeeded"])
            self.assertEqual(receipt["canary_bytes_read"], len(canary.read_bytes()))
            self.assertEqual(receipt["canary_sha256"], _sha(canary))
            self.assertEqual(
                receipt["custody_root_path_sha256"],
                hashlib.sha256(str(custody.resolve()).encode()).hexdigest(),
            )
            self.assertIsNone(receipt["same_identity_compensating_controls_verified"])
            rendered = receipt_path.read_text(encoding="utf-8")
            self.assertNotIn("synthetic-record", rendered)
            self.assertNotIn(".atr", rendered)
            self.assertNotIn(str(canary), rendered)


def _synthetic_audit_annotations(index: int):
    if index < 62:
        return [
            core.Annotation(30, "s", 0, "(ST0+"),
            core.Annotation(50, "s", 0, "ST0-)"),
        ]
    if index < 78:
        return []
    if index < 84:
        annotations = [
            core.Annotation(2, '"', 0, "(ST0+"),
            core.Annotation(2, "s", 0, "(ST0-"),
            core.Annotation(6, "s", 0, "ST0-)"),
        ]
        if index < 82:
            annotations.append(core.Annotation(10, "T", 0, "(T0+"))
        return annotations
    if index < 86:
        return [
            core.Annotation(2, "s", 0, "(ST0+"),
            core.Annotation(7, "s", 0, "AST0+250"),
            core.Annotation(6, "s", 0, "ST0+)"),
        ]
    if index < 88:
        return [core.Annotation(3, "s", 0, "(ST0+")]
    return [core.Annotation(3, "T", 0, "(T0+")]


class UnsealOrchestratorTests(unittest.TestCase):
    def test_p2_final_freeze_requires_full_sequence_three_seed_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            repository = Path(directory)
            phase1_sha, phase2_sha, selection_sha = "1" * 64, "2" * 64, "3" * 64
            phase1_combination = "COMB"
            seed_ids = ("20261208", "20261209", "20261210")
            artifacts = {}
            dependencies = {}

            def add_artifact(role, relative, payload):
                path = repository / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(payload)
                descriptor = {"path": relative, "sha256": _sha(path)}
                artifacts[role] = descriptor
                if role != "scorer_contract":
                    dependencies[relative] = descriptor["sha256"]

            add_artifact("full_pool_training_data", "p2/train.bin", b"train")
            add_artifact("b0_expert", "p2/b0.bin", b"b0")
            add_artifact("phase1_expert", "p2/phase1.bin", b"phase1")
            for seed_id in seed_ids:
                add_artifact(
                    f"seed_{seed_id}_weights",
                    f"p2/seed-{seed_id}.bin",
                    f"seed-{seed_id}".encode(),
                )
            add_artifact("three_seed_ensemble_bundle", "p2/ensemble.bin", b"ensemble")
            add_artifact(
                "full_sequence_context", "p2/context.bin", b"full-sequence-context"
            )
            seed_hashes = {
                seed_id: artifacts[f"seed_{seed_id}_weights"]["sha256"]
                for seed_id in seed_ids
            }
            inference = {
                "schema_version": "S7_EDB_P2_EDB_INFERENCE_CONTRACT_V1",
                "status": "FROZEN",
                "system_id": "PHASE1_PLUS_P2_READOUT",
                "phase1_combination": phase1_combination,
                "phase1_result_sha256": phase1_sha,
                "phase2_result_sha256": phase2_sha,
                "system_selection_sha256": selection_sha,
                "sequence_context_scope": "FULL_SEQUENCE",
                "edb_segment_count": 45,
                "edb_segment_length_samples": 40_000,
                "seed_ids": list(seed_ids),
                "seed_ensemble": "mean_probability_of_three_frozen_seeds",
                "seed_weight_sha256_by_id": seed_hashes,
                "ensemble_bundle_sha256": artifacts[
                    "three_seed_ensemble_bundle"
                ]["sha256"],
                "full_sequence_context_sha256": artifacts[
                    "full_sequence_context"
                ]["sha256"],
            }
            inference_path = repository / "p2/inference-contract.json"
            _write_json(inference_path, inference)
            artifacts["edb_inference_contract"] = {
                "path": "p2/inference-contract.json",
                "sha256": _sha(inference_path),
            }
            dependencies["p2/inference-contract.json"] = _sha(inference_path)
            scorer_module_path = repository / "p2/scorer.py"
            scorer_module_path.write_text("# frozen adapter\n", encoding="utf-8")
            dependencies["p2/scorer.py"] = _sha(scorer_module_path)
            scorer_contract = {
                "schema_version": "S7_EDB_FROZEN_SCORER_CONTRACT_V1",
                "status": "FROZEN",
                "record_count": 89,
                "segments_per_record": 45,
                "segment_length_samples": 40_000,
                "system_id": "PHASE1_PLUS_P2_READOUT",
                "frozen_system_commit_sha": "a" * 40,
                "system_selection_sha256": selection_sha,
                "phase1_combination": phase1_combination,
                "phase1_result_sha256": phase1_sha,
                "phase2_result_sha256": phase2_sha,
                "sequence_context_scope": "FULL_SEQUENCE",
                "seed_ids": list(seed_ids),
                "seed_ensemble": "mean_probability_of_three_frozen_seeds",
                "model_bundle_path": artifacts["three_seed_ensemble_bundle"]["path"],
                "model_bundle_sha256": artifacts["three_seed_ensemble_bundle"]["sha256"],
                "full_sequence_context_sha256": artifacts["full_sequence_context"][
                    "sha256"
                ],
                "edb_inference_contract_sha256": artifacts[
                    "edb_inference_contract"
                ]["sha256"],
                "score_entrypoint_sha256": _sha(
                    Path(orchestrator.__file__).with_name(
                        "s7_edb_score_entrypoint.py"
                    )
                ),
                "scorer_module_path": "p2/scorer.py",
                "scorer_module_sha256": _sha(scorer_module_path),
                "allowed_arms": ["B0", "P2_FINAL"],
                "primary_contrast": {
                    "reference_arm": "B0",
                    "contrast_arm": "P2_FINAL",
                },
                "score_receipt_bindings": {"dependency_hashes": dict(dependencies)},
            }
            scorer_contract_path = repository / "p2/scorer-contract.json"
            _write_json(scorer_contract_path, scorer_contract)
            artifacts["scorer_contract"] = {
                "path": "p2/scorer-contract.json",
                "sha256": _sha(scorer_contract_path),
            }
            final_freeze = {
                "schema_version": orchestrator.FINAL_FREEZE_SCHEMA,
                "status": "FROZEN",
                "final_combination": {
                    "commit_sha": "a" * 40,
                    "arm_name": "P2_FINAL",
                },
                "dependencies": [
                    {"path": path, "sha256": digest}
                    for path, digest in sorted(dependencies.items())
                ],
                "p2_edb_contract": {
                    "schema_version": "S7_EDB_P2_FINAL_SYSTEM_FREEZE_V1",
                    "status": "FROZEN",
                    "system_id": "PHASE1_PLUS_P2_READOUT",
                    "phase1_combination": phase1_combination,
                    "phase1_result_sha256": phase1_sha,
                    "phase2_result_sha256": phase2_sha,
                    "system_selection_sha256": selection_sha,
                    "sequence_context_scope": "FULL_SEQUENCE",
                    "edb_segment_count": 45,
                    "edb_segment_length_samples": 40_000,
                    "seed_ids": list(seed_ids),
                    "seed_ensemble": "mean_probability_of_three_frozen_seeds",
                    "artifacts": artifacts,
                },
            }
            validated = orchestrator._validate_p2_final_freeze(
                final_freeze=final_freeze,
                repository=repository,
                expected_phase1_combination=phase1_combination,
                phase1_result_sha256=phase1_sha,
                phase2_result_sha256=phase2_sha,
                system_selection_sha256=selection_sha,
            )
            self.assertEqual(validated["system_id"], "PHASE1_PLUS_P2_READOUT")

            _write_json(
                inference_path, {**inference, "sequence_context_scope": "WINDOW_ONLY"}
            )
            with self.assertRaisesRegex(
                orchestrator.PrelabelGateError, "P2 final-system artifact hash differs"
            ):
                orchestrator._validate_p2_final_freeze(
                    final_freeze=final_freeze,
                    repository=repository,
                    expected_phase1_combination=phase1_combination,
                    phase1_result_sha256=phase1_sha,
                    phase2_result_sha256=phase2_sha,
                    system_selection_sha256=selection_sha,
                )

    def test_p3_final_freeze_requires_full_pool_three_seeds_and_45_segment_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            repository = Path(directory)
            phase1_sha, phase2_sha = "1" * 64, "2" * 64
            phase3_sha, incart_sha, selection_sha = "3" * 64, "4" * 64, "5" * 64
            phase1_combination = "COMB"
            selected_arm = "P3-RANK"
            seed_ids = ["20261208", "20261209", "20261210"]
            artifacts, dependencies = {}, {}

            def add_artifact(role, relative, payload):
                path = repository / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(payload)
                descriptor = {"path": relative, "sha256": _sha(path)}
                artifacts[role] = descriptor
                if role != "scorer_contract":
                    dependencies[relative] = descriptor["sha256"]

            add_artifact("full_pool_training_data", "p3/train.bin", b"train")
            add_artifact("b0_expert", "p3/b0.bin", b"b0")
            add_artifact("phase1_expert", "p3/phase1.bin", b"p1")
            for seed_id in seed_ids:
                add_artifact(
                    f"seed_{seed_id}_weights",
                    f"p3/seed-{seed_id}.bin",
                    seed_id.encode(),
                )
            add_artifact("three_seed_ensemble_bundle", "p3/ensemble.bin", b"ensemble")
            add_artifact(
                "full_sequence_context", "p3/context.bin", b"full-context"
            )
            module_path = repository / "p3/scorer.py"
            module_path.parent.mkdir(parents=True, exist_ok=True)
            module_path.write_text("# synthetic P3 adapter\n", encoding="utf-8")
            dependencies["p3/scorer.py"] = _sha(module_path)
            entrypoint_sha = _sha(
                Path(orchestrator.__file__).with_name("s7_edb_score_entrypoint.py")
            )
            dependencies["p3/score-entrypoint.py"] = entrypoint_sha
            inference = {
                "schema_version": "S7_EDB_P3_EDB_INFERENCE_CONTRACT_V1",
                "status": "FROZEN",
                "system_id": "PHASE1_PLUS_P3_READOUT",
                "selected_p3_arm": selected_arm,
                "phase1_combination": phase1_combination,
                "phase1_result_sha256": phase1_sha,
                "phase2_result_sha256": phase2_sha,
                "phase3_result_sha256": phase3_sha,
                "phase3_incart_transfer_sha256": incart_sha,
                "system_selection_sha256": selection_sha,
                "sequence_context_scope": "FULL_SEQUENCE",
                "edb_segment_count": 45,
                "edb_segment_length_samples": 40_000,
                "seed_ids": seed_ids,
                "seed_ensemble": "mean_probability_of_three_frozen_seeds",
                "seed_weight_sha256_by_id": {
                    seed_id: artifacts[f"seed_{seed_id}_weights"]["sha256"]
                    for seed_id in seed_ids
                },
                "ensemble_bundle_sha256": artifacts[
                    "three_seed_ensemble_bundle"
                ]["sha256"],
                "full_sequence_context_sha256": artifacts[
                    "full_sequence_context"
                ]["sha256"],
            }
            inference_path = repository / "p3/inference-contract.json"
            _write_json(inference_path, inference)
            artifacts["edb_inference_contract"] = {
                "path": "p3/inference-contract.json",
                "sha256": _sha(inference_path),
            }
            dependencies["p3/inference-contract.json"] = _sha(inference_path)
            selected_final_arm = f"{selected_arm}_FINAL"
            scorer_contract = {
                "schema_version": "S7_EDB_FROZEN_SCORER_CONTRACT_V1",
                "status": "FROZEN",
                "record_count": 89,
                "segments_per_record": 45,
                "segment_length_samples": 40_000,
                "system_id": "PHASE1_PLUS_P3_READOUT",
                "frozen_system_commit_sha": "a" * 40,
                "selected_p3_arm": selected_arm,
                "system_selection_sha256": selection_sha,
                "phase1_combination": phase1_combination,
                "phase1_result_sha256": phase1_sha,
                "phase2_result_sha256": phase2_sha,
                "phase3_result_sha256": phase3_sha,
                "phase3_incart_transfer_sha256": incart_sha,
                "sequence_context_scope": "FULL_SEQUENCE",
                "seed_ids": seed_ids,
                "seed_ensemble": "mean_probability_of_three_frozen_seeds",
                "model_bundle_path": "ensemble.bin",
                "model_bundle_sha256": artifacts["three_seed_ensemble_bundle"]["sha256"],
                "full_sequence_context_sha256": artifacts["full_sequence_context"][
                    "sha256"
                ],
                "edb_inference_contract_sha256": artifacts[
                    "edb_inference_contract"
                ]["sha256"],
                "score_entrypoint_sha256": entrypoint_sha,
                "scorer_module_path": "scorer.py",
                "scorer_module_sha256": _sha(module_path),
                "allowed_arms": ["B0", selected_final_arm],
                "primary_contrast": {
                    "reference_arm": "B0",
                    "contrast_arm": selected_final_arm,
                },
                "score_receipt_bindings": {
                    "dependency_hashes": dict(dependencies)
                },
            }
            scorer_contract_path = repository / "p3/scorer-contract.json"
            _write_json(scorer_contract_path, scorer_contract)
            artifacts["scorer_contract"] = {
                "path": "p3/scorer-contract.json",
                "sha256": _sha(scorer_contract_path),
            }
            final_freeze = {
                "schema_version": orchestrator.FINAL_FREEZE_SCHEMA,
                "status": "FROZEN",
                "final_combination": {
                    "commit_sha": "a" * 40,
                    "arm_name": selected_final_arm,
                },
                "dependencies": [
                    {"path": path, "sha256": digest}
                    for path, digest in sorted(dependencies.items())
                ],
                "p3_edb_contract": {
                    "schema_version": "S7_EDB_P3_FINAL_SYSTEM_FREEZE_V1",
                    "status": "FROZEN",
                    "system_id": "PHASE1_PLUS_P3_READOUT",
                    "selected_p3_arm": selected_arm,
                    "phase1_combination": phase1_combination,
                    "phase1_result_sha256": phase1_sha,
                    "phase2_result_sha256": phase2_sha,
                    "phase3_result_sha256": phase3_sha,
                    "phase3_incart_transfer_sha256": incart_sha,
                    "system_selection_sha256": selection_sha,
                    "sequence_context_scope": "FULL_SEQUENCE",
                    "edb_segment_count": 45,
                    "edb_segment_length_samples": 40_000,
                    "seed_ids": seed_ids,
                    "seed_ensemble": "mean_probability_of_three_frozen_seeds",
                    "artifacts": artifacts,
                },
            }
            validated = orchestrator._validate_p3_final_freeze(
                final_freeze=final_freeze,
                repository=repository,
                expected_phase1_combination=phase1_combination,
                selected_p3_arm=selected_arm,
                phase1_result_sha256=phase1_sha,
                phase2_result_sha256=phase2_sha,
                phase3_result_sha256=phase3_sha,
                phase3_incart_transfer_sha256=incart_sha,
                system_selection_sha256=selection_sha,
            )
            self.assertEqual(validated["selected_p3_arm"], selected_arm)

            p3_contract = final_freeze["p3_edb_contract"]
            for key, bad_value in (
                ("selected_p3_arm", "P3-PATH"),
                ("phase3_result_sha256", "f" * 64),
                ("sequence_context_scope", "WINDOW_ONLY"),
                ("edb_segment_count", 44),
                ("seed_ids", seed_ids[:2]),
                ("seed_ensemble", "single_seed"),
            ):
                original = p3_contract[key]
                p3_contract[key] = bad_value
                with self.subTest(freeze_field=key):
                    with self.assertRaisesRegex(
                        orchestrator.PrelabelGateError,
                        "P3 final-system freeze contract is incomplete or mismatched",
                    ):
                        orchestrator._validate_p3_final_freeze(
                            final_freeze=final_freeze,
                            repository=repository,
                            expected_phase1_combination=phase1_combination,
                            selected_p3_arm=selected_arm,
                            phase1_result_sha256=phase1_sha,
                            phase2_result_sha256=phase2_sha,
                            phase3_result_sha256=phase3_sha,
                            phase3_incart_transfer_sha256=incart_sha,
                            system_selection_sha256=selection_sha,
                        )
                p3_contract[key] = original

            _write_json(
                inference_path,
                {**inference, "sequence_context_scope": "WINDOW_ONLY"},
            )
            with self.assertRaisesRegex(
                orchestrator.PrelabelGateError,
                "P3 final-system artifact hash differs: edb_inference_contract",
            ):
                orchestrator._validate_p3_final_freeze(
                    final_freeze=final_freeze,
                    repository=repository,
                    expected_phase1_combination=phase1_combination,
                    selected_p3_arm=selected_arm,
                    phase1_result_sha256=phase1_sha,
                    phase2_result_sha256=phase2_sha,
                    phase3_result_sha256=phase3_sha,
                    phase3_incart_transfer_sha256=incart_sha,
                    system_selection_sha256=selection_sha,
                )

    def test_phase1_to_dev_differences_to_mdd_receipt_binds_both_source_shas(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            phase1_path = root / "phase1.json"
            _write_json(
                phase1_path,
                {
                    "schema": "s7-a4-phase1-result-v1",
                    "outer": {
                        "oof": [
                            {
                                "id": f"synthetic-{index}",
                                "group_id": f"group-{index // 2}",
                                "B0_VUS-PR": 0.2 + index / 100,
                                "combo_VUS-PR": 0.5 + index / 50,
                                "delta_VUS-PR": (0.5 + index / 50)
                                - (0.2 + index / 100),
                            }
                            for index in range(6)
                        ]
                    },
                },
            )
            derived_path = root / "dev-group-differences.json"
            derived = dev_group_tool.derive_from_file(phase1_path, derived_path)
            mdd_path = root / "mdd-receipt.json"
            mdd = mdd_cli.create_mdd_receipt(
                dev_group_differences_path=derived_path,
                phase1_result_path=phase1_path,
                audit_summary_path=Path(orchestrator.__file__).with_name(
                    "s7_edb_audit_summary_v1.json"
                ),
                output_path=mdd_path,
            )
            self.assertEqual(derived["group_count"], 3)
            self.assertEqual(mdd["phase1_result_sha256"], _sha(phase1_path))
            self.assertEqual(
                mdd["derived_group_differences_sha256"], _sha(derived_path)
            )
            self.assertEqual(mdd["effective_edb_groups"], 62)
            rendered = derived_path.read_text(encoding="utf-8")
            self.assertNotIn("synthetic-", rendered)
            self.assertNotIn("group-", rendered)
            tampered = json.loads(rendered)
            tampered["group_differences"][0] += 0.01
            _write_json(derived_path, tampered)
            with self.assertRaisesRegex(
                ValueError, "does not match Phase 1 outer OOF"
            ):
                mdd_cli.create_mdd_receipt(
                    dev_group_differences_path=derived_path,
                    phase1_result_path=phase1_path,
                    audit_summary_path=Path(orchestrator.__file__).with_name(
                        "s7_edb_audit_summary_v1.json"
                    ),
                    output_path=root / "tampered-mdd.json",
                )
            self.assertFalse((root / "tampered-mdd.json").exists())

    def test_github_push_verifier_checks_external_proof_bytes_ancestry_and_http(self):
        class Response:
            def __init__(self, payload):
                self.payload = payload

            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

            def read(self):
                return self.payload

        with tempfile.TemporaryDirectory() as directory:
            repository = Path(directory) / "repo"
            repository.mkdir()
            subprocess.run(
                ["git", "init", "-b", "main", str(repository)],
                check=True,
                capture_output=True,
            )
            subprocess.run(
                ["git", "-C", str(repository), "config", "user.email", "test@example.invalid"],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(repository), "config", "user.name", "Synthetic Test"],
                check=True,
            )
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(repository),
                    "remote",
                    "add",
                    "origin",
                    "https://github.com/example-owner/repo.with.dots.git",
                ],
                check=True,
            )
            score_path = repository / "receipts" / "score.v1.json"
            score_path.parent.mkdir()
            score_bytes = b'{"schema_version":"synthetic"}\n'
            score_path.write_bytes(score_bytes)
            extra_bytes = b'{"schema":"phase1"}\n'
            (repository / "phase1.json").write_bytes(extra_bytes)
            subprocess.run(["git", "-C", str(repository), "add", "."], check=True)
            subprocess.run(
                ["git", "-C", str(repository), "commit", "-m", "synthetic receipt"],
                check=True,
                capture_output=True,
            )
            commit = subprocess.run(
                ["git", "-C", str(repository), "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
            commit_time = datetime.fromisoformat(
                subprocess.run(
                    ["git", "-C", str(repository), "show", "-s", "--format=%cI", "HEAD"],
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout.strip()
            )
            attestation = {
                "schema_version": orchestrator.PUSH_ATTESTATION_SCHEMA,
                "score_receipt_path": "receipts/score.v1.json",
                "score_receipt_sha256": hashlib.sha256(score_bytes).hexdigest(),
                "github_commit_sha": commit,
                "attested_at_utc": (
                    commit_time.astimezone(timezone.utc) + timedelta(minutes=1)
                ).isoformat().replace("+00:00", "Z"),
            }
            mode = {
                "bytes_mismatch": False,
                "not_ancestor": False,
                "http_failure": False,
            }

            def opener(request, timeout):
                url = request.full_url
                if mode["http_failure"]:
                    raise urllib.error.URLError("synthetic HTTP failure")
                if url.endswith(f"/commits/{commit}"):
                    payload = {
                        "sha": commit,
                        "commit": {
                            "committer": {
                                "date": commit_time.isoformat().replace("+00:00", "Z")
                            }
                        },
                    }
                    return Response(json.dumps(payload).encode())
                if url.endswith("/repos/example-owner/repo.with.dots"):
                    return Response(b'{"default_branch":"main"}')
                if "/compare/" in url:
                    status = "diverged" if mode["not_ancestor"] else "identical"
                    return Response(json.dumps({"status": status}).encode())
                if "/contents/receipts/score.v1.json?" in url:
                    return Response(b"different" if mode["bytes_mismatch"] else score_bytes)
                if "/contents/phase1.json?" in url:
                    return Response(extra_bytes)
                raise AssertionError(f"unexpected GitHub URL: {url}")

            verified = orchestrator.verify_github_pushed_receipt(
                repository=repository,
                score_receipt_path=score_path,
                push_attestation=attestation,
                local_bytes=score_bytes,
                additional_files={"phase1.json": extra_bytes},
                opener=opener,
            )
            self.assertEqual(verified["commit_sha"], commit)
            self.assertIn("phase1.json", verified["verified_files_sha256"])
            mode["bytes_mismatch"] = True
            with self.assertRaisesRegex(
                orchestrator.PrelabelGateError, "differs from GitHub-pushed"
            ):
                orchestrator.verify_github_pushed_receipt(
                    repository=repository,
                    score_receipt_path=score_path,
                    push_attestation=attestation,
                    local_bytes=score_bytes,
                    opener=opener,
                )
            mode["bytes_mismatch"] = False
            mode["not_ancestor"] = True
            with self.assertRaisesRegex(orchestrator.PrelabelGateError, "not reachable"):
                orchestrator.verify_github_pushed_receipt(
                    repository=repository,
                    score_receipt_path=score_path,
                    push_attestation=attestation,
                    local_bytes=score_bytes,
                    opener=opener,
                )
            mode["not_ancestor"] = False
            mode["http_failure"] = True
            with self.assertRaisesRegex(
                orchestrator.PrelabelGateError, "verification failed"
            ):
                orchestrator.verify_github_pushed_receipt(
                    repository=repository,
                    score_receipt_path=score_path,
                    push_attestation=attestation,
                    local_bytes=score_bytes,
                    opener=opener,
                )

    def test_github_amendment_verifier_checks_pushed_evaluator_and_exact_diff_bytes(self):
        class Response:
            def __init__(self, payload):
                self.payload = payload

            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

            def read(self):
                return self.payload

        with tempfile.TemporaryDirectory() as directory:
            repository = Path(directory) / "repo"
            repository.mkdir()
            subprocess.run(
                ["git", "init", "-b", "main", str(repository)],
                check=True,
                capture_output=True,
            )
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(repository),
                    "remote",
                    "add",
                    "origin",
                    "https://github.com/example-owner/repo.with.dots.git",
                ],
                check=True,
            )
            commit = "a" * 40
            now = datetime.now(timezone.utc)
            commit_time = now - timedelta(minutes=5)
            attested_at = now - timedelta(minutes=2)
            remote_files = {
                "amendments/evaluator.py": b"reviewed evaluator bytes\n",
                "amendments/evaluator.diff": b"reviewed binary diff bytes\n",
            }
            attestation = {
                "schema_version": "S7_EDB_EVALUATOR_AMENDMENT_PUSH_V1",
                "github_commit_sha": commit,
                "attested_at_utc": attested_at.isoformat().replace("+00:00", "Z"),
                "files_sha256": {
                    path: hashlib.sha256(data).hexdigest()
                    for path, data in remote_files.items()
                },
            }
            mode = {"mismatch": False, "diverged": False}

            def opener(request, timeout):
                url = request.full_url
                if url.endswith(f"/commits/{commit}"):
                    return Response(
                        json.dumps(
                            {
                                "sha": commit,
                                "commit": {
                                    "committer": {
                                        "date": commit_time.isoformat().replace(
                                            "+00:00", "Z"
                                        )
                                    }
                                },
                            }
                        ).encode()
                    )
                if url.endswith("/repos/example-owner/repo.with.dots"):
                    return Response(b'{"default_branch":"main"}')
                if "/compare/" in url:
                    return Response(
                        json.dumps(
                            {
                                "status": "diverged" if mode["diverged"] else "ahead"
                            }
                        ).encode()
                    )
                for path, payload in remote_files.items():
                    if f"/contents/{path}?" in url:
                        return Response(
                            b"tampered" if mode["mismatch"] else payload
                        )
                raise AssertionError(f"unexpected GitHub URL: {url}")

            verified = orchestrator.verify_github_amendment_push(
                repository=repository,
                push_attestation=attestation,
                local_files=remote_files,
                opener=opener,
            )
            self.assertEqual(verified["commit_sha"], commit)
            self.assertEqual(
                json.loads(verified["verified_files_sha256"]),
                {
                    path: hashlib.sha256(data).hexdigest()
                    for path, data in remote_files.items()
                },
            )
            mode["mismatch"] = True
            with self.assertRaisesRegex(
                orchestrator.PrelabelGateError, "differs from GitHub"
            ):
                orchestrator.verify_github_amendment_push(
                    repository=repository,
                    push_attestation=attestation,
                    local_files=remote_files,
                    opener=opener,
                )
            mode["mismatch"] = False
            mode["diverged"] = True
            with self.assertRaisesRegex(
                orchestrator.PrelabelGateError, "not on GitHub default branch"
            ):
                orchestrator.verify_github_amendment_push(
                    repository=repository,
                    push_attestation=attestation,
                    local_files=remote_files,
                    opener=opener,
                )

    def test_real_committed_sanitized_chain_and_roster_binding_pass(self):
        module_dir = Path(orchestrator.__file__).parent
        chain_path = module_dir / "s7_edb_sanitized_receipt_chain_v1.json"
        roster_path = module_dir / "s7_edb_model_metadata_roster_v1.csv"
        roster_receipt_path = module_dir / "s7_edb_model_metadata_roster_receipt_v1.json"
        chain_bytes = chain_path.read_bytes()
        chain = json.loads(chain_bytes)
        groups = orchestrator._read_roster(roster_path, require_production=True)
        roster_receipt = json.loads(roster_receipt_path.read_text(encoding="utf-8"))
        self.assertEqual(
            orchestrator._group_pair_digest(groups),
            chain["roster_binding"]["sorted_record_group_pair_digest_sha256"],
        )
        orchestrator._validate_sanitized_chain(
            chain,
            chain_bytes=chain_bytes,
            model_roster_sha256=_sha(roster_path),
            model_roster_receipt_sha256=_sha(roster_receipt_path),
            group_pair_digest_sha256=orchestrator._group_pair_digest(groups),
        )
        self.assertEqual(
            chain["audit_tools"]["custody_wrapper_sha256"],
            "e905ecef6856f45cc25c89e2fb5b51b482db319dd7a7f7b5518c1bb467b4e2f6",
        )
        self.assertNotIn("wrapper_sha256", chain["successful_audit"])

    def test_ledger_reservation_rejects_a_future_github_commit_time(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = Path(directory) / "private" / "ledger.jsonl"
            with self.assertRaisesRegex(
                orchestrator.PrelabelGateError, "must follow the commit"
            ):
                orchestrator.reserve_one_time_ledger(
                    ledger,
                    run_id="synthetic-future-commit",
                    score_receipt_sha256="a" * 64,
                    frozen_input_hashes={"score": "b" * 64},
                    github_commit_sha="c" * 40,
                    github_commit_time_utc="2999-01-01T00:00:00Z",
                    remote_receipt_read_at_utc="2999-01-01T00:00:01Z",
                )
            self.assertEqual(ledger.read_text(encoding="utf-8"), "")

    def test_stranded_reservation_without_label_access_stays_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = Path(directory) / "private" / "ledger.jsonl"
            reservation = {
                "run_id": "synthetic-stranded-reservation",
                "score_receipt_sha256": "a" * 64,
                "frozen_input_hashes": {"score": "b" * 64},
                "github_commit_sha": "c" * 40,
                "github_commit_time_utc": "2026-12-10T00:00:00Z",
                "remote_receipt_read_at_utc": "2026-12-11T00:00:00Z",
            }
            orchestrator.reserve_one_time_ledger(ledger, **reservation)
            with self.assertRaisesRegex(
                orchestrator.PrelabelGateError,
                "ledger does not permit a retry after a pre-label failure",
            ):
                orchestrator.reserve_one_time_ledger(
                    ledger,
                    **{**reservation, "run_id": "synthetic-retry"},
                )
            events = [
                json.loads(line)
                for line in ledger.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(
                [event["event"] for event in events],
                ["UNSEAL_ATTEMPT_RESERVED"],
            )

    def test_audit_tripwire_matches_11_exclusions_62_groups_and_categories(self):
        summary = json.loads(
            Path(orchestrator.__file__)
            .with_name("s7_edb_audit_summary_v1.json")
            .read_text(encoding="utf-8")
        )
        categories = [
            ("AMBIGUOUS_NOTE_EPISODE", ["AMBIGUOUS_NOTE_EPISODE", "UNPAIRED_T_START"])
            for _ in range(4)
        ] + [
            ("AMBIGUOUS_NOTE_EPISODE", ["AMBIGUOUS_NOTE_EPISODE"])
            for _ in range(2)
        ] + [
            ("EXTREMUM_OUTSIDE_EPISODE", ["EXTREMUM_OUTSIDE_EPISODE"])
            for _ in range(2)
        ] + [
            ("UNPAIRED_ST_START", ["UNPAIRED_ST_START"]),
            ("UNPAIRED_ST_START", ["UNPAIRED_ST_START"]),
            ("UNPAIRED_T_START", ["UNPAIRED_T_START"]),
        ]
        receipt = {
            "contract_excluded_records": 11,
            "effective_subject_groups_with_signal0_intervals": 62,
            "record_dispositions": [
                {
                    "disposition": "CONTRACT_EXCLUDED",
                    "reason_category": primary,
                    "reason_categories": category_list,
                }
                for primary, category_list in categories
            ],
        }
        result = orchestrator._validate_audit_tripwire(
            receipt, audit_summary=summary
        )
        self.assertEqual(result["contract_excluded_records"], 11)
        self.assertEqual(
            result["ambiguous_exclusion_category_record_counts"],
            summary["ambiguous_exclusion_category_record_counts"],
        )
        broken = dict(receipt)
        broken["effective_subject_groups_with_signal0_intervals"] = 61
        with self.assertRaisesRegex(
            orchestrator.PostlabelIntegrityError, "effective-group"
        ):
            orchestrator._validate_audit_tripwire(broken, audit_summary=summary)

    def test_generated_label_file_inventory_is_exact_and_hash_bound(self):
        with tempfile.TemporaryDirectory() as directory:
            label_root = Path(directory) / "labels"
            token = _token(399)
            digest = _save_npy(
                label_root / "record" / "segment-00.npy",
                np.asarray([0, 1, 0, 1], dtype=np.uint8),
            )
            receipt = {
                "record_dispositions": [
                    {"record_token": token, "disposition": "INCLUDE"}
                ],
                "label_files": [
                    {
                        "record_token": token,
                        "segment_index": 0,
                        "path": "record/segment-00.npy",
                        "sha256": digest,
                        "sample_count": 4,
                    }
                ],
            }
            self.assertEqual(
                orchestrator._verify_label_files(
                    receipt,
                    label_root=label_root,
                    segment_count=1,
                    segment_length=4,
                ),
                {"record/segment-00.npy": digest},
            )
            (label_root / "unlisted.bin").write_bytes(b"not in receipt")
            with self.assertRaisesRegex(
                orchestrator.PostlabelIntegrityError, "inventory"
            ):
                orchestrator._verify_label_files(
                    receipt,
                    label_root=label_root,
                    segment_count=1,
                    segment_length=4,
                )

    def _write_preflight_bundle(
        self,
        root: Path,
        *,
        final_nan_segments=(),
        final_failed_segments=(),
        record_count=1,
        segment_count=45,
        segment_length=40_000,
    ):
        prereqs = _orchestrator_prerequisites(root)
        repository = prereqs["repository"]
        tokens = [_token(401 + index) for index in range(record_count)]
        groups = {
            token: _token(1401 + min(index, 77))
            for index, token in enumerate(tokens)
        }
        roster_path = repository / "roster.csv"
        fields = [
            "record_token",
            "subject_group_token",
            "metadata_qualified",
            "signal_index",
            "sampling_hz",
            "record_length_samples",
            "segment_length_samples",
            "segment_count",
            "selection_lineage_status",
            "historical_development_exposure",
        ]
        with roster_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            for token, group in groups.items():
                writer.writerow(
                    {
                        "record_token": token,
                        "subject_group_token": group,
                        "metadata_qualified": "True",
                        "signal_index": 0,
                        "sampling_hz": 250,
                        "record_length_samples": segment_length * segment_count,
                        "segment_length_samples": segment_length,
                        "segment_count": segment_count,
                        "selection_lineage_status": "UNKNOWN",
                        "historical_development_exposure": "UNKNOWN",
                    }
                )
        roster_receipt_path = repository / "roster-receipt.json"
        _write_json(
            roster_receipt_path,
            {
                "schema_version": "S7_EDB_ROSTER_RECEIPT_V1",
                "model_roster_sha256": _sha(roster_path),
                "metadata_qualified_records": record_count,
                "metadata_qualified_subject_groups": len(set(groups.values())),
            },
        )
        sanitized_path = prereqs["sanitized.json"]
        sanitized = json.loads(sanitized_path.read_text(encoding="utf-8"))
        sanitized["roster_binding"].update(
            {
                "model_metadata_roster_sha256": _sha(roster_path),
                "model_roster_receipt_sha256": _sha(roster_receipt_path),
                "sorted_record_group_pair_digest_sha256": (
                    orchestrator._group_pair_digest(groups)
                ),
            }
        )
        _write_json(sanitized_path, sanitized)
        signal_root, score_root = root / "signals", root / "scores"
        (root / "custody").mkdir()
        signal_entries, score_entries = [], []
        for token in tokens:
            for segment in range(segment_count):
                stem = f"{token.split(':', 1)[1]}/segment-{segment:02d}.npy"
                signal = np.linspace(-1, 1, segment_length, dtype=np.float32)
                signal_sha = _save_npy(signal_root / stem, signal)
                signal_entries.append(
                    {
                        "record_token": token,
                        "segment_index": segment,
                        "path": stem,
                        "sha256": signal_sha,
                        "bytes": (signal_root / stem).stat().st_size,
                        "sample_count": segment_length,
                        "signal_index": 0,
                        "sampling_hz": 250.0,
                        "physical_unit": "mV",
                    }
                )
                score_files = {}
                for arm in ("B0", "COMB"):
                    if arm == "COMB" and segment in final_failed_segments:
                        continue
                    values = np.linspace(0, 1, segment_length, dtype=np.float32)
                    if arm == "COMB" and segment in final_nan_segments:
                        values[0] = np.nan
                    rel = f"{arm}/{stem}"
                    score_sha = _save_npy(score_root / rel, values)
                    score_files[arm] = {"path": rel, "sha256": score_sha}
                score_entry = {
                    "record_token": token,
                    "segment_index": segment,
                    "window_length": min(10, segment_length),
                    "source_segment_sha256": signal_sha,
                    "scores": score_files,
                }
                if segment in final_failed_segments:
                    score_entry["failed_arms"] = ["COMB"]
                score_entries.append(score_entry)
        signal_receipt = {
            "schema_version": evaluator.SIGNAL_RECEIPT_SCHEMA,
            "status": "COMPLETE",
            "signal_index": 0,
            "sampling_hz": 250,
            "record_length_samples": segment_count * segment_length,
            "segment_length_samples": segment_length,
            "segments_per_record": segment_count,
            "record_count": record_count,
            "segment_file_count": record_count * segment_count,
            "tool_sha256": prereqs["dependency_roles"]["signal_exporter"],
            "source_metadata_sha256": {
                "model_roster_sha256": _sha(roster_path),
                "model_roster_receipt_sha256": _sha(roster_receipt_path),
            },
            "runtime_open_evidence": {
                "capture_status": "RUNTIME_OPEN_AUDIT_COMPLETE",
                "mechanism": "python.audit.open",
                "annotation_open_attempt_count": 0,
                "opened_source_files": [
                    {
                        "record_token": token,
                        "extension": ".hea",
                        "sha256": "e" * 64,
                        "bytes": 128,
                    }
                    for token in tokens
                ]
                + [
                    {
                        "record_token": token,
                        "extension": ".dat",
                        "sha256": "f" * 64,
                        "bytes": 4096,
                    }
                    for token in tokens
                ],
                "opened_source_file_count": record_count * 2,
            },
            "export_directory_files": signal_entries,
        }
        signal_receipt_path = repository / "signal-receipt.json"
        _write_json(signal_receipt_path, signal_receipt)

        final_freeze_path = prereqs["final-freeze.json"]
        score_receipt = {
            "schema_version": evaluator.SCORE_RECEIPT_SCHEMA,
            "status": "FROZEN",
            "signal_index": 0,
            "system_id": "PHASE1_FINAL",
            "system_selection_sha256": _sha(prereqs["system-selection.json"]),
            "allowed_arms": ["B0", "COMB"],
            "primary_contrast": {"reference_arm": "B0", "contrast_arm": "COMB"},
            "frozen_combination_commit_sha": prereqs["final_commit"],
            "final_freeze_receipt_sha256": _sha(final_freeze_path),
            "scorer_contract_sha256": _sha(prereqs["scorer-contract.json"]),
            "dependency_hashes": prereqs["dependency_hashes"],
            "signal_receipt_sha256": _sha(signal_receipt_path),
            "model_roster_sha256": _sha(roster_path),
            "model_roster_receipt_sha256": _sha(roster_receipt_path),
            "dev_result_artifact_path": "phase1-result.json",
            "phase2_result_artifact_path": "phase2-result.json",
            "phase3_result_artifact_path": "phase3-result.json",
            "phase3_incart_transfer_artifact_path": "phase3-incart-transfer.json",
            "system_selection_receipt_path": "system-selection.json",
            "eligibility_receipt_sha256": _sha(prereqs["eligibility.json"]),
            "dev_result_artifact_sha256": _sha(prereqs["phase1-result.json"]),
            "phase2_result_sha256": _sha(prereqs["phase2-result.json"]),
            "phase3_result_sha256": _sha(prereqs["phase3-result.json"]),
            "phase3_incart_transfer_sha256": _sha(
                prereqs["phase3-incart-transfer.json"]
            ),
            "system_selection_receipt_sha256": _sha(
                prereqs["system-selection.json"]
            ),
            "dev_group_differences_sha256": _sha(
                prereqs["dev-group-differences.json"]
            ),
            "readiness_receipt_sha256": _sha(prereqs["readiness.json"]),
            "authorization_sha256": _sha(prereqs["authorization.json"]),
            "sanitized_chain_sha256": _sha(prereqs["sanitized.json"]),
            "mdd_receipt_sha256": _sha(prereqs["mdd-receipt.json"]),
            "custody_access_guard_sha256": prereqs["dependency_roles"][
                "custody_access_guard"
            ],
            "score_entrypoint_sha256": prereqs["dependency_roles"][
                "score_entrypoint"
            ],
            "scorer_module_sha256": prereqs["dependency_roles"][
                "streaming_scorer"
            ],
            "model_bundle_sha256": prereqs["dependency_roles"][
                "streaming_scorer"
            ],
            "protected_custody_root_sha256": hashlib.sha256(
                str((repository.parent / "custody").resolve()).encode()
            ).hexdigest(),
            "custody_open_denied_attempt_count": 0,
            "subprocess_denied_attempt_count": 0,
            "audited_process_count": 1,
            "process_evidence": [
                {
                    "pid": os.getpid(),
                    "started_at_utc": "2026-12-11T00:00:00Z",
                    "stopped_at_utc": "2026-12-11T00:00:01Z",
                }
            ],
            "runtime_open_path_tokens": sorted(
                {
                    f"score_root:{score_descriptor['path']}"
                    for entry in score_entries
                    for score_descriptor in entry["scores"].values()
                }
                | {
                    f"signal_root:{entry['path']}"
                    for entry in signal_entries
                }
            ),
            "private_absolute_path_log_sha256": hashlib.sha256(
                "".join(
                    f"{path}\n"
                    for path in sorted(
                        {
                            str((score_root / descriptor["path"]).resolve())
                            for entry in score_entries
                            for descriptor in entry["scores"].values()
                        }
                        | {
                            str((signal_root / entry["path"]).resolve())
                            for entry in signal_entries
                        }
                    )
                ).encode()
            ).hexdigest(),
            "segments": score_entries,
        }
        score_receipt_path = repository / "score-receipt.json"
        _write_json(score_receipt_path, score_receipt)
        score_push_attestation_path = repository / "score-push-attestation.json"
        _write_json(
            score_push_attestation_path,
            {
                "schema_version": orchestrator.PUSH_ATTESTATION_SCHEMA,
                "score_receipt_path": "score-receipt.json",
                "score_receipt_sha256": _sha(score_receipt_path),
                "github_commit_sha": "b" * 40,
                "attested_at_utc": "2026-12-11T00:00:00Z",
            },
        )
        prereqs.update(
            {
                "token": token,
                "group": groups[token],
                "tokens": tokens,
                "groups": groups,
                "test_segment_count": segment_count,
                "test_segment_length": segment_length,
                "roster_path": roster_path,
                "roster_receipt_path": roster_receipt_path,
                "signal_root": signal_root,
                "score_root": score_root,
                "signal_receipt_path": signal_receipt_path,
                "score_receipt_path": score_receipt_path,
                "score_push_attestation_path": score_push_attestation_path,
                "custody_root": root / "custody",
                "label_root": root / "custody" / "stage7_s7_unsealed" / "labels",
                "label_receipt_output_path": (
                    root / "custody" / "stage7_s7_unsealed" / "s7_edb_label_receipt_v2.json"
                ),
                "ledger_path": (
                    root / "custody" / "private" / "s7_edb_unseal_ledger.jsonl"
                ),
                "output_path": root / "summary.json",
                "score_receipt": score_receipt,
            }
        )
        return prereqs

    def _run_kwargs(self, prereqs, loader, github_verifier):
        return {
            "eligibility_path": prereqs["eligibility.json"],
            "final_freeze_path": prereqs["final-freeze.json"],
            "authorization_path": prereqs["authorization.json"],
            "readiness_path": prereqs["readiness.json"],
            "sanitized_chain_path": prereqs["sanitized.json"],
            "phase1_result_path": prereqs["phase1-result.json"],
            "phase2_result_path": prereqs["phase2-result.json"],
            "phase3_result_path": prereqs["phase3-result.json"],
            "phase3_incart_transfer_path": prereqs["phase3-incart-transfer.json"],
            "system_selection_path": prereqs["system-selection.json"],
            "dev_group_differences_path": prereqs["dev-group-differences.json"],
            "mdd_receipt_path": prereqs["mdd-receipt.json"],
            "score_push_attestation_path": prereqs["score_push_attestation_path"],
            "score_receipt_path": prereqs["score_receipt_path"],
            "signal_receipt_path": prereqs["signal_receipt_path"],
            "roster_path": prereqs["roster_path"],
            "roster_receipt_path": prereqs["roster_receipt_path"],
            "score_root": prereqs["score_root"],
            "signal_root": prereqs["signal_root"],
            "label_root": prereqs["label_root"],
            "label_receipt_output_path": prereqs["label_receipt_output_path"],
            "ledger_path": prereqs["ledger_path"],
            "output_path": prereqs["output_path"],
            "group_table_path": prereqs["repository"] / "groups.csv",
            "harness_dir": (
                Path(__file__).resolve().parents[3] / "stage4" / "harness"
            ),
            "repository": prereqs["repository"],
            "custody_root": prereqs["custody_root"],
            "annotation_loader": loader,
            "github_verifier": github_verifier,
            "expected_records": len(prereqs["tokens"]),
            "expected_groups": len(set(prereqs["groups"].values())),
            "segment_count": prereqs["test_segment_count"],
            "segment_length": prereqs["test_segment_length"],
        }

    def test_fixed_production_api_has_no_injection_parameters(self):
        parameters = inspect.signature(orchestrator.run_unseal).parameters
        self.assertNotIn("annotation_loader", parameters)
        self.assertNotIn("github_verifier", parameters)
        self.assertNotIn("evaluate_one", parameters)
        self.assertNotIn("expected_records", parameters)
        self.assertNotIn("custody_root", parameters)
        self.assertNotIn("repository", parameters)

    def test_two_final_nan_segments_fail_score_gate_before_label_loader(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prereqs = self._write_preflight_bundle(root, final_nan_segments={0, 1})
            label_calls = []
            github_calls = []

            def loader(groups):
                label_calls.append(groups)
                return []

            def github_verifier(**kwargs):
                github_calls.append(kwargs)
                return _fake_github_result(**kwargs)

            with self.assertRaisesRegex(
                orchestrator.PrelabelGateError, "non-finite"
            ):
                orchestrator._run_unseal_for_tests(
                    **self._run_kwargs(prereqs, loader, github_verifier)
                )
            self.assertEqual(len(github_calls), 1)
            self.assertEqual(label_calls, [])
            failure_event = json.loads(
                prereqs["ledger_path"].read_text(encoding="utf-8").splitlines()[0]
            )
            self.assertEqual(failure_event["event"], "PRELABEL_GATE_FAILED")
            self.assertEqual(failure_event["exception_type"], "PrelabelGateError")
            self.assertFalse(failure_event["label_access_started"])
            self.assertFalse(prereqs["label_root"].exists())
            self.assertFalse(prereqs["label_receipt_output_path"].exists())

    def test_incomplete_sanitized_chain_stops_before_github_or_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prereqs = self._write_preflight_bundle(root)
            incomplete_chain = json.loads(
                prereqs["sanitized.json"].read_text(encoding="utf-8")
            )
            incomplete_chain["status"] = "INCOMPLETE"
            _write_json(prereqs["sanitized.json"], incomplete_chain)
            label_calls, github_calls = [], []
            with self.assertRaisesRegex(
                orchestrator.PrelabelGateError, "sanitized custody receipt chain"
            ):
                orchestrator._run_unseal_for_tests(
                    **self._run_kwargs(
                        prereqs,
                        lambda groups: label_calls.append(groups) or [],
                        lambda **kwargs: github_calls.append(kwargs) or {},
                    )
                )
            self.assertEqual(label_calls, [])
            self.assertEqual(github_calls, [])
            failure_event = json.loads(
                prereqs["ledger_path"].read_text(encoding="utf-8").splitlines()[0]
            )
            self.assertEqual(failure_event["event"], "PRELABEL_GATE_FAILED")
            self.assertFalse(failure_event["label_access_started"])

    def test_prelabel_gate_negative_matrix_fails_closed_and_is_logged(self):
        scenarios = (
            (
                "DEV NO_GAIN",
                "eligibility",
                lambda value: value["first_complete_dev_run"].update(
                    classification="NO_GAIN"
                ),
                "first complete DEV decision",
            ),
            (
                "DEV run ordinal",
                "eligibility",
                lambda value: value["first_complete_dev_run"].update(run_ordinal=2),
                "first complete DEV decision",
            ),
            (
                "B0 final combination",
                "eligibility",
                lambda value: value["final_combination"].update(is_b0=True),
                "final combination is B0",
            ),
            (
                "Phase 1 final combination mismatch",
                "phase1-result",
                lambda value: value["final"].update(combination="OTHER"),
                "system-selection receipt differs",
            ),
            (
                "authorization mutation",
                "authorization",
                lambda value: value.update(no_redistribution=False),
                "authorization V2 is invalid",
            ),
            (
                "readiness role hash mutation",
                "readiness",
                lambda value: value["reviewed_sha256"].update(codebook="0" * 64),
                "READY_TO_SCORE review",
            ),
            (
                "dependency mutation",
                "dependency",
                None,
                "frozen dependency changed",
            ),
            (
                "dependency role hash mutation",
                "final-freeze",
                lambda value: value["dependency_roles"].update(
                    custody_access_guard="0" * 64
                ),
                "lacks complete scorer/renderer/dependency bindings",
            ),
            (
                "MDD Phase 1 binding mutation",
                "mdd",
                lambda value: value.update(phase1_result_sha256="f" * 64),
                "MDD receipt does not bind",
            ),
            (
                "MDD effective-group count mutation",
                "mdd",
                lambda value: value.update(effective_edb_groups=61),
                "MDD receipt does not bind",
            ),
            (
                "score receipt missing MDD binding",
                "score-binding",
                lambda value: value.pop("mdd_receipt_sha256"),
                "score receipt does not bind mdd_receipt_sha256",
            ),
            (
                "score receipt missing custody-root binding",
                "score-binding",
                lambda value: value.pop("protected_custody_root_sha256"),
                "lacks sanitized process-local custody audit evidence",
            ),
            (
                "score receipt self-referential GitHub fields",
                "github-fields",
                lambda value: value.update(github_commit_sha="b" * 40),
                "GitHub commit/path must remain outside",
            ),
        )
        for name, target, mutate, message in scenarios:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                prereqs = self._write_preflight_bundle(
                    Path(directory), segment_count=45, segment_length=40
                )
                if target == "dependency":
                    (prereqs["repository"] / "deps" / "streaming_scorer.artifact").write_text(
                        "mutated frozen scorer\n", encoding="utf-8"
                    )
                else:
                    path = {
                        "eligibility": prereqs["eligibility.json"],
                        "final-freeze": prereqs["final-freeze.json"],
                        "phase1-result": prereqs["phase1-result.json"],
                        "authorization": prereqs["authorization.json"],
                        "readiness": prereqs["readiness.json"],
                        "mdd": prereqs["mdd-receipt.json"],
                    }.get(target)
                    if target == "score-binding" or target == "github-fields":
                        path = prereqs["score_receipt_path"]
                    value = json.loads(path.read_text(encoding="utf-8"))
                    mutate(value)
                    _write_json(path, value)
                    if target in {"score-binding", "github-fields"}:
                        attestation = json.loads(
                            prereqs["score_push_attestation_path"].read_text(
                                encoding="utf-8"
                            )
                        )
                        attestation["score_receipt_sha256"] = _sha(path)
                        _write_json(prereqs["score_push_attestation_path"], attestation)

                label_calls = []
                with patch.object(evaluator, "SEGMENT_LENGTH", 40):
                    with self.assertRaisesRegex(
                        orchestrator.PrelabelGateError, message
                    ):
                        orchestrator._run_unseal_for_tests(
                            **self._run_kwargs(
                                prereqs,
                                lambda groups, **kwargs: label_calls.append(groups) or [],
                                lambda **kwargs: {
                                    **_fake_github_result(**kwargs),
                                },
                            )
                        )
                self.assertEqual(label_calls, [])
                failure = json.loads(
                    prereqs["ledger_path"].read_text(encoding="utf-8").splitlines()[0]
                )
                self.assertEqual(failure["event"], "PRELABEL_GATE_FAILED")
                self.assertFalse(failure["label_access_started"])

    def test_same_identity_canary_failure_is_not_accepted_as_disclosed(self):
        with tempfile.TemporaryDirectory() as directory:
            prereqs = self._write_preflight_bundle(
                Path(directory), segment_count=45, segment_length=40
            )
            final_freeze_path = prereqs["final-freeze.json"]
            final_freeze = json.loads(final_freeze_path.read_text(encoding="utf-8"))
            permission_path = (
                prereqs["repository"]
                / final_freeze["custody_boundary"]["permission_receipt_path"]
            )
            permission = json.loads(permission_path.read_text(encoding="utf-8"))
            permission["canary_read_succeeded"] = False
            permission["canary_bytes_read"] = 0
            permission["canary_sha256"] = None
            _write_json(permission_path, permission)
            permission_sha = _sha(permission_path)
            final_freeze["custody_boundary"]["permission_receipt_sha256"] = permission_sha
            for row in final_freeze["dependencies"]:
                if row["path"] == permission_path.relative_to(
                    prereqs["repository"]
                ).as_posix():
                    row["sha256"] = permission_sha
            _write_json(final_freeze_path, final_freeze)
            dependency_rel = permission_path.relative_to(
                prereqs["repository"]
            ).as_posix()
            prereqs["dependency_hashes"][dependency_rel] = permission_sha
            score_receipt = json.loads(
                prereqs["score_receipt_path"].read_text(encoding="utf-8")
            )
            score_receipt["final_freeze_receipt_sha256"] = _sha(final_freeze_path)
            score_receipt["dependency_hashes"] = prereqs["dependency_hashes"]
            _write_json(prereqs["score_receipt_path"], score_receipt)
            attestation = json.loads(
                prereqs["score_push_attestation_path"].read_text(encoding="utf-8")
            )
            attestation["score_receipt_sha256"] = _sha(prereqs["score_receipt_path"])
            _write_json(prereqs["score_push_attestation_path"], attestation)
            label_calls = []
            with patch.object(evaluator, "SEGMENT_LENGTH", 40):
                with self.assertRaisesRegex(
                    orchestrator.PrelabelGateError, "canary probe is incomplete"
                ):
                    orchestrator._run_unseal_for_tests(
                        **self._run_kwargs(
                            prereqs,
                            lambda groups, **kwargs: label_calls.append(groups) or [],
                            lambda **kwargs: {
                                **_fake_github_result(**kwargs),
                            },
                        )
                    )
            self.assertEqual(label_calls, [])

    def test_prelabel_failure_is_logged_and_allows_same_bundle_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            prereqs = self._write_preflight_bundle(Path(directory))

            def fail_before_open(groups, *, on_annotation_access):
                raise RuntimeError("synthetic key/configuration preflight failure")

            fake_github = _fake_github_result
            for _ in range(2):
                with self.assertRaisesRegex(RuntimeError, "preflight failure"):
                    orchestrator._run_unseal_for_tests(
                        **self._run_kwargs(prereqs, fail_before_open, fake_github)
                    )
            events = [
                json.loads(line)
                for line in prereqs["ledger_path"].read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(
                [event["event"] for event in events],
                [
                    "UNSEAL_ATTEMPT_RESERVED",
                    "UNSEAL_ATTEMPT_FAILED",
                    "RETRY_AFTER_PRELABEL_FAILURE",
                    "UNSEAL_ATTEMPT_FAILED",
                ],
            )
            self.assertTrue(
                all(
                    event["label_access_started"] is False
                    for event in events
                    if event["event"] == "UNSEAL_ATTEMPT_FAILED"
                )
            )
            self.assertFalse(prereqs["label_receipt_output_path"].exists())

    def test_pre_reservation_gate_failure_is_logged_and_corrected_bundle_can_reserve(self):
        with tempfile.TemporaryDirectory() as directory:
            prereqs = self._write_preflight_bundle(Path(directory))
            original_chain = prereqs["sanitized.json"].read_bytes()
            broken_chain = json.loads(original_chain)
            broken_chain["status"] = "INCOMPLETE"
            _write_json(prereqs["sanitized.json"], broken_chain)
            fake_github = _fake_github_result
            with self.assertRaisesRegex(
                orchestrator.PrelabelGateError, "sanitized custody receipt chain"
            ):
                orchestrator._run_unseal_for_tests(
                    **self._run_kwargs(
                        prereqs,
                        lambda groups, **kwargs: [],
                        fake_github,
                    )
                )
            first_event = json.loads(
                prereqs["ledger_path"].read_text(encoding="utf-8").splitlines()[0]
            )
            self.assertEqual(first_event["event"], "PRELABEL_GATE_FAILED")
            prereqs["sanitized.json"].write_bytes(original_chain)

            def transient_loader(groups, *, on_annotation_access):
                raise RuntimeError("synthetic pre-annotation environment failure")

            with self.assertRaisesRegex(RuntimeError, "environment failure"):
                orchestrator._run_unseal_for_tests(
                    **self._run_kwargs(prereqs, transient_loader, fake_github)
                )
            events = [
                json.loads(line)
                for line in prereqs["ledger_path"]
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual(
                [event["event"] for event in events],
                [
                    "PRELABEL_GATE_FAILED",
                    "RETRY_AFTER_PRELABEL_GATE_FAILURE",
                    "UNSEAL_ATTEMPT_FAILED",
                ],
            )
            self.assertFalse(events[-1]["label_access_started"])

    def test_postlabel_failure_consumes_unseal_and_requires_recompute_route(self):
        with tempfile.TemporaryDirectory() as directory:
            prereqs = self._write_preflight_bundle(Path(directory))
            calls = []

            def fail_after_open(groups, *, on_annotation_access):
                on_annotation_access()
                calls.append("annotation-access-started")
                raise RuntimeError("synthetic post-label failure")

            fake_github = _fake_github_result
            with self.assertRaisesRegex(RuntimeError, "post-label failure"):
                orchestrator._run_unseal_for_tests(
                    **self._run_kwargs(prereqs, fail_after_open, fake_github)
                )
            events = [
                json.loads(line)
                for line in prereqs["ledger_path"].read_text(encoding="utf-8").splitlines()
            ]
            failure = next(event for event in events if event["event"] == "UNSEAL_ATTEMPT_FAILED")
            self.assertTrue(failure["label_access_started"])
            self.assertEqual(calls, ["annotation-access-started"])
            with self.assertRaisesRegex(
                orchestrator.PrelabelGateError, "label access already started"
            ):
                orchestrator._run_unseal_for_tests(
                    **self._run_kwargs(
                        prereqs,
                        lambda groups, **kwargs: [],
                        fake_github,
                    )
                )
            self.assertEqual(calls, ["annotation-access-started"])

    def test_transient_postlabel_io_failure_recomputes_from_persisted_labels(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(
            evaluator, "SEGMENT_LENGTH", 40
        ):
            root = Path(directory)
            prereqs = self._write_preflight_bundle(
                root,
                record_count=89,
                segment_count=45,
                segment_length=40,
            )

            def annotation_loader(groups, *, on_annotation_access):
                on_annotation_access()
                return [
                    converter.LabelRecordInput(
                        token,
                        group,
                        _synthetic_audit_annotations(index),
                        1_800,
                    )
                    for index, (token, group) in enumerate(groups.items())
                ]

            def synthetic_metric(row, label, raw_signal, scores):
                return [
                    {
                        "method": arm,
                        "metric": "VUS-PR",
                        "value": 0.4 if arm == "B0" else 0.6,
                        "scope": "whole_series",
                    }
                    for arm in scores
                ]

            with patch.object(
                evaluator,
                "_evaluate_score_receipt",
                side_effect=OSError("synthetic transient metric I/O failure"),
            ):
                with self.assertRaisesRegex(OSError, "transient metric I/O"):
                    orchestrator._run_unseal_for_tests(
                        **self._run_kwargs(
                            prereqs, annotation_loader, _fake_github_result
                        ),
                        evaluate_one=synthetic_metric,
                    )

            self.assertTrue(prereqs["label_receipt_output_path"].is_file())
            failed_event = next(
                json.loads(line)
                for line in prereqs["ledger_path"]
                .read_text(encoding="utf-8")
                .splitlines()
                if json.loads(line)["event"] == "UNSEAL_ATTEMPT_FAILED"
            )
            self.assertTrue(failed_event["label_access_started"])
            self.assertEqual(failed_event["exception_type"], "OSError")

            recompute_dir = (
                prereqs["custody_root"]
                / "stage7_s7_unsealed"
                / "recomputations"
            )
            result = orchestrator._recompute_from_persisted_labels_impl(
                eligibility_path=prereqs["eligibility.json"],
                final_freeze_path=prereqs["final-freeze.json"],
                authorization_path=prereqs["authorization.json"],
                readiness_path=prereqs["readiness.json"],
                sanitized_chain_path=prereqs["sanitized.json"],
                phase1_result_path=prereqs["phase1-result.json"],
                phase2_result_path=prereqs["phase2-result.json"],
                phase3_result_path=prereqs["phase3-result.json"],
                phase3_incart_transfer_path=prereqs[
                    "phase3-incart-transfer.json"
                ],
                system_selection_path=prereqs["system-selection.json"],
                dev_group_differences_path=prereqs["dev-group-differences.json"],
                mdd_receipt_path=prereqs["mdd-receipt.json"],
                score_push_attestation_path=prereqs["score_push_attestation_path"],
                score_receipt_path=prereqs["score_receipt_path"],
                signal_receipt_path=prereqs["signal_receipt_path"],
                roster_path=prereqs["roster_path"],
                roster_receipt_path=prereqs["roster_receipt_path"],
                score_root=prereqs["score_root"],
                signal_root=prereqs["signal_root"],
                output_path=recompute_dir / "summary-transient-recompute.json",
                group_table_path=recompute_dir / "groups-transient-recompute.csv",
                repository=prereqs["repository"],
                harness_dir=Path(__file__).resolve().parents[3]
                / "stage4"
                / "harness",
                custody_root=prereqs["custody_root"],
                github_verifier=_fake_github_result,
                evaluate_one=synthetic_metric,
                expected_records=89,
                expected_groups=78,
                segment_count=45,
                segment_length=40,
                reason="TRANSIENT_FAILURE",
                reason_detail="Temporary I/O failure while computing the frozen evaluation.",
            )
            self.assertEqual(
                result["orchestrator_status"], "RECOMPUTED_FROM_PERSISTED_LABELS"
            )
            self.assertEqual(result["recompute_reason"], "TRANSIENT_FAILURE")
            self.assertEqual(result["previous_attempt_failure_type"], "OSError")
            self.assertEqual(result["effective_subject_groups"], 62)
            events = [
                json.loads(line)
                for line in prereqs["ledger_path"]
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual(
                [event["event"] for event in events],
                [
                    "UNSEAL_ATTEMPT_RESERVED",
                    "LABEL_ACCESS_STARTED",
                    "UNSEAL_ATTEMPT_FAILED",
                    "RECOMPUTE_STARTED",
                    "RECOMPUTE_COMPLETED",
                ],
            )

    def test_score_computation_failures_over_two_percent_fail_before_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prereqs = self._write_preflight_bundle(
                root, final_failed_segments={7, 8}
            )
            label_calls = []
            with self.assertRaisesRegex(
                orchestrator.PrelabelGateError, "exceeds 2%"
            ):
                orchestrator._run_unseal_for_tests(
                    **self._run_kwargs(
                        prereqs,
                        lambda groups: label_calls.append(groups) or [],
                        lambda **kwargs: {
                            **_fake_github_result(**kwargs),
                        },
                    )
                )
            self.assertEqual(label_calls, [])
            prelabel_failure = json.loads(
                prereqs["ledger_path"].read_text(encoding="utf-8").splitlines()[0]
            )
            self.assertEqual(prelabel_failure["event"], "PRELABEL_GATE_FAILED")

    def test_synthetic_orchestrator_success_reserves_once_and_emits_aggregate_outputs(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(
            evaluator, "SEGMENT_LENGTH", 40
        ):
            root = Path(directory)
            prereqs = self._write_preflight_bundle(
                root,
                record_count=89,
                segment_count=45,
                segment_length=40,
            )
            calls = []

            def annotation_loader(groups, *, on_annotation_access):
                calls.append("labels-opened")
                on_annotation_access()
                return [
                    converter.LabelRecordInput(
                        token,
                        groups[token],
                        _synthetic_audit_annotations(index),
                        1_800,
                    )
                    for index, token in enumerate(groups)
                ]

            def synthetic_metric(row, label, raw_signal, scores):
                return [
                    {
                        "method": arm,
                        "metric": "VUS-PR",
                        "value": 0.4 if arm == "B0" else 0.6,
                        "scope": "whole_series",
                    }
                    for arm in scores
                ] + [
                    {
                        "method": arm,
                        "metric": "AUC-PR",
                        "value": 0.3 if arm == "B0" else 0.5,
                        "scope": "whole_series",
                    }
                    for arm in scores
                ]

            fake_github = _fake_github_result
            result = orchestrator._run_unseal_for_tests(
                **self._run_kwargs(prereqs, annotation_loader, fake_github),
                evaluate_one=synthetic_metric,
            )
            self.assertEqual(calls, ["labels-opened"])
            self.assertEqual(result["orchestrator_status"], "UNSEALED_ONCE")
            self.assertEqual(result["evaluation_status"], "TRANSFER_SUPPORTED")
            self.assertEqual(result["effective_subject_groups"], 62)
            self.assertEqual(result["included_records"], 78)
            self.assertEqual(result["contract_excluded_records"], 11)
            self.assertEqual(result["primary_contrast"]["common_successful_definable_segments"], 124)
            self.assertEqual(result["boundary_split_event_count"], 62)
            self.assertEqual(len(result["group_level_primary_differences"]), 62)
            self.assertIsNotNone(
                result["descriptive_metrics_by_arm"]["B0"]["mean_average_precision"]
            )
            self.assertTrue(prereqs["output_path"].is_file())
            group_table = prereqs["repository"] / "groups.csv"
            self.assertTrue(group_table.is_file())
            with group_table.open(newline="", encoding="utf-8") as stream:
                table_rows = list(csv.DictReader(stream))
            self.assertEqual(len(table_rows), 62)
            self.assertEqual(group_table.stat().st_mode & 0o777, 0o600)
            self.assertTrue(
                {
                    "mean_difference",
                    "effective_n",
                    "included_records",
                    "definable_segments",
                    "positive_rate",
                }.issubset(table_rows[0])
            )
            self.assertEqual({row["effective_n"] for row in table_rows}, {"62"})
            completed_event = next(
                json.loads(line)
                for line in prereqs["ledger_path"]
                .read_text(encoding="utf-8")
                .splitlines()
                if json.loads(line)["event"] == "UNSEAL_COMPLETED"
            )
            with self.assertRaisesRegex(
                orchestrator.PrelabelGateError, "label access already started"
            ):
                orchestrator.reserve_one_time_ledger(
                    prereqs["ledger_path"],
                    run_id="synthetic-second-unseal",
                    score_receipt_sha256=_sha(prereqs["score_receipt_path"]),
                    frozen_input_hashes=completed_event["frozen_input_hashes"],
                    github_commit_sha="b" * 40,
                    github_commit_time_utc="2026-12-10T00:00:00Z",
                    remote_receipt_read_at_utc=datetime.now(timezone.utc).isoformat(),
                )
            recompute_dir = (
                prereqs["custody_root"]
                / "stage7_s7_unsealed"
                / "recomputations"
            )
            recompute_output = recompute_dir / "summary-recompute-001.json"
            recompute_table = recompute_dir / "groups-recompute-001.csv"
            changed_evaluator_path = prereqs["repository"] / "amended-evaluator.py"
            changed_evaluator_path.write_bytes(
                Path(evaluator.__file__).read_bytes()
                + b"\nSEGMENT_LENGTH = 40\n"
                + b"_original_synthetic_evaluator = _evaluate_score_receipt\n"
                + b"def _evaluate_score_receipt(**kwargs):\n"
                + b"    result = _original_synthetic_evaluator(**kwargs)\n"
                + b"    result['synthetic_amendment_loaded'] = True\n"
                + b"    return result\n"
            )
            frozen_evaluator_artifact = (
                prereqs["repository"] / "deps" / "custody_evaluator.artifact"
            )
            amendment_diff_path = prereqs["repository"] / "S7-EDB-A4-RECOMPUTE-TEST.diff"
            relative_changed = changed_evaluator_path.relative_to(
                prereqs["repository"]
            ).as_posix()
            relative_frozen = frozen_evaluator_artifact.relative_to(
                prereqs["repository"]
            ).as_posix()
            diff = subprocess.run(
                [
                    "git",
                    "-C",
                    str(prereqs["repository"]),
                    "diff",
                    "--no-index",
                    "--binary",
                    "--no-ext-diff",
                    "--",
                    relative_frozen,
                    relative_changed,
                ],
                check=False,
                capture_output=True,
            )
            self.assertEqual(diff.returncode, 1)
            amendment_diff_path.write_bytes(diff.stdout)
            amendment_commit_time = datetime.now(timezone.utc) - timedelta(minutes=3)
            amendment_reviewed_at = amendment_commit_time + timedelta(minutes=1)
            amendment_attested_at = amendment_commit_time + timedelta(minutes=2)
            amendment_commit = "c" * 40
            amendment_push_path = (
                prereqs["repository"] / "S7-EDB-A4-RECOMPUTE-TEST-push.json"
            )
            amendment_files = {
                relative_changed: _sha(changed_evaluator_path),
                amendment_diff_path.relative_to(prereqs["repository"]).as_posix(): _sha(
                    amendment_diff_path
                ),
            }
            _write_json(
                amendment_push_path,
                {
                    "schema_version": "S7_EDB_EVALUATOR_AMENDMENT_PUSH_V1",
                    "github_commit_sha": amendment_commit,
                    "attested_at_utc": amendment_attested_at.isoformat().replace(
                        "+00:00", "Z"
                    ),
                    "files_sha256": amendment_files,
                },
            )
            amendment_receipt_path = (
                prereqs["repository"] / "S7-EDB-A4-RECOMPUTE-TEST-review.json"
            )
            _write_json(
                amendment_receipt_path,
                {
                    "schema_version": "S7_EDB_EVALUATOR_AMENDMENT_REVIEW_V1",
                    "amendment_id": "S7-EDB-A4-RECOMPUTE-TEST",
                    "status": "REVIEWED_READ_ONLY",
                    "reviewer_model": "Sonnet",
                    "review_decision": "APPROVED",
                    "reviewed_at_utc": amendment_reviewed_at.isoformat().replace(
                        "+00:00", "Z"
                    ),
                    "base_evaluator_path": relative_frozen,
                    "base_evaluator_sha256": _sha(frozen_evaluator_artifact),
                    "evaluator_path": relative_changed,
                    "new_evaluator_sha256": _sha(changed_evaluator_path),
                    "diff_path": amendment_diff_path.relative_to(
                        prereqs["repository"]
                    ).as_posix(),
                    "diff_sha256": _sha(amendment_diff_path),
                    "github_commit_sha": amendment_commit,
                },
            )

            def fake_amendment_github(**kwargs):
                return {
                    "commit_sha": amendment_commit,
                    "commit_time_utc": amendment_commit_time.isoformat().replace(
                        "+00:00", "Z"
                    ),
                    "attested_at_utc": amendment_attested_at.isoformat().replace(
                        "+00:00", "Z"
                    ),
                    "remote_receipt_read_at_utc": datetime.now(timezone.utc)
                    .isoformat()
                    .replace("+00:00", "Z"),
                    "verified_files_sha256": json.dumps(
                        {
                            path: hashlib.sha256(data).hexdigest()
                            for path, data in sorted(
                                kwargs["local_files"].items()
                            )
                        },
                        sort_keys=True,
                    ),
                }

            recompute_kwargs = {
                "eligibility_path": prereqs["eligibility.json"],
                "final_freeze_path": prereqs["final-freeze.json"],
                "authorization_path": prereqs["authorization.json"],
                "readiness_path": prereqs["readiness.json"],
                "sanitized_chain_path": prereqs["sanitized.json"],
                "phase1_result_path": prereqs["phase1-result.json"],
                "phase2_result_path": prereqs["phase2-result.json"],
                "phase3_result_path": prereqs["phase3-result.json"],
                "phase3_incart_transfer_path": prereqs[
                    "phase3-incart-transfer.json"
                ],
                "system_selection_path": prereqs["system-selection.json"],
                "dev_group_differences_path": prereqs["dev-group-differences.json"],
                "mdd_receipt_path": prereqs["mdd-receipt.json"],
                "score_push_attestation_path": prereqs["score_push_attestation_path"],
                "score_receipt_path": prereqs["score_receipt_path"],
                "signal_receipt_path": prereqs["signal_receipt_path"],
                "roster_path": prereqs["roster_path"],
                "roster_receipt_path": prereqs["roster_receipt_path"],
                "score_root": prereqs["score_root"],
                "signal_root": prereqs["signal_root"],
                "output_path": recompute_output,
                "group_table_path": recompute_table,
                "repository": prereqs["repository"],
                "harness_dir": Path(__file__).resolve().parents[3] / "stage4" / "harness",
                "custody_root": prereqs["custody_root"],
                "github_verifier": fake_github,
                "amendment_github_verifier": fake_amendment_github,
                "evaluate_one": synthetic_metric,
                "expected_records": 89,
                "expected_groups": 78,
                "segment_count": 45,
                "segment_length": 40,
                "reason": "EVALUATOR_DEFECT",
                "reason_detail": "Synthetic test of the named evaluator-only amendment path.",
                "amendment_id": "S7-EDB-A4-RECOMPUTE-TEST",
                "amendment_diff_path": amendment_diff_path,
                "evaluator_amendment_receipt_path": amendment_receipt_path,
                "evaluator_amendment_push_attestation_path": amendment_push_path,
                "evaluator_path_override": changed_evaluator_path,
            }
            with self.assertRaisesRegex(
                orchestrator.PrelabelGateError,
                "TRANSIENT_FAILURE requires a recorded transient post-label failure",
            ):
                orchestrator._recompute_from_persisted_labels_impl(
                    **{
                        **recompute_kwargs,
                        "output_path": recompute_dir
                        / "summary-recompute-invalid-transient.json",
                        "group_table_path": recompute_dir
                        / "groups-recompute-invalid-transient.csv",
                        "reason": "TRANSIENT_FAILURE",
                        "reason_detail": "The preceding run completed successfully.",
                        "amendment_id": None,
                        "amendment_diff_path": None,
                        "evaluator_amendment_receipt_path": None,
                        "evaluator_amendment_push_attestation_path": None,
                        "evaluator_path_override": None,
                    }
                )
            recomputed = orchestrator._recompute_from_persisted_labels_impl(
                **recompute_kwargs
            )
            self.assertEqual(
                recomputed["orchestrator_status"],
                "RECOMPUTED_FROM_PERSISTED_LABELS",
            )
            self.assertEqual(recomputed["previous_summary_sha256"], _sha(prereqs["output_path"]))
            self.assertEqual(recomputed["effective_subject_groups"], 62)
            self.assertEqual(recomputed["recompute_reason"], "EVALUATOR_DEFECT")
            self.assertTrue(recomputed["synthetic_amendment_loaded"])
            self.assertEqual(
                recomputed["amendment_diff_sha256"], _sha(amendment_diff_path)
            )
            self.assertTrue(
                recomputed["frozen_control_confirmation"]["score_receipt_unchanged"]
            )
            self.assertTrue(
                recomputed["frozen_control_confirmation"]["label_receipt_unchanged"]
            )
            self.assertTrue(recompute_table.is_file())
            sanitized_bytes = prereqs["sanitized.json"].read_bytes()
            prereqs["sanitized.json"].write_bytes(sanitized_bytes + b"\n")
            with self.assertRaisesRegex(
                orchestrator.PrelabelGateError,
                "recomputation inputs differ from the ledger-frozen bundle",
            ):
                orchestrator._recompute_from_persisted_labels_impl(
                    **{
                        **recompute_kwargs,
                        "output_path": recompute_dir / "summary-recompute-mutated.json",
                        "group_table_path": recompute_dir
                        / "groups-recompute-mutated.csv",
                    }
                )
            prereqs["sanitized.json"].write_bytes(sanitized_bytes)
            orchestrator._append_ledger(
                prereqs["ledger_path"],
                {
                    "event": "RECOMPUTE_STARTED",
                    "run_id": "synthetic-limit-reservation",
                },
                create=False,
            )
            blocked_output = recompute_dir / "summary-recompute-003.json"
            with self.assertRaisesRegex(
                orchestrator.PrelabelGateError, "TRANSFER_BLOCKED_COMPUTE"
            ):
                orchestrator._recompute_from_persisted_labels_impl(
                    **{
                        **recompute_kwargs,
                        "output_path": blocked_output,
                        "group_table_path": recompute_dir
                        / "groups-recompute-003.csv",
                    }
                )
            ledger_events = [
                json.loads(line)
                for line in prereqs["ledger_path"].read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(
                [event["event"] for event in ledger_events],
                [
                    "UNSEAL_ATTEMPT_RESERVED",
                    "LABEL_ACCESS_STARTED",
                    "UNSEAL_COMPLETED",
                    "RECOMPUTE_REJECTED",
                    "RECOMPUTE_STARTED",
                    "RECOMPUTE_COMPLETED",
                    "RECOMPUTE_REJECTED",
                    "RECOMPUTE_STARTED",
                    "RECOMPUTE_BLOCKED",
                ],
            )
            reservation = ledger_events[0]
            self.assertEqual(reservation["github_commit_sha"], "b" * 40)
            self.assertEqual(
                reservation["github_commit_time_utc"], "2026-12-10T00:00:00Z"
            )
            self.assertGreaterEqual(
                datetime.fromisoformat(
                    reservation["ledger_reserved_at_utc"].replace("Z", "+00:00")
                ),
                datetime.fromisoformat("2026-12-10T00:00:00+00:00"),
            )
            recompute_started = next(
                event for event in ledger_events if event["event"] == "RECOMPUTE_STARTED"
                and event.get("reason") == "EVALUATOR_DEFECT"
            )
            self.assertEqual(
                recompute_started["new_evaluator_sha256"], _sha(changed_evaluator_path)
            )
            self.assertEqual(
                recompute_started["amendment_diff_sha256"], _sha(amendment_diff_path)
            )
            self.assertEqual(
                prereqs["label_receipt_output_path"].stat().st_mode & 0o777,
                0o600,
            )
            self.assertEqual(prereqs["label_root"].parent.stat().st_mode & 0o777, 0o700)

    def test_mdd_uses_sample_sd_and_reports_preregistered_sigma_grid(self):
        result = orchestrator.calculate_mdd(
            dev_group_differences=[-0.1, 0.0, 0.1],
            effective_edb_groups=49,
        )
        self.assertAlmostEqual(result["sigma_dev"], 0.1)
        self.assertAlmostEqual(result["mdd_from_sigma_dev"], 2.8 * 0.1 / 7)
        self.assertEqual(set(result["sensitivity_grid"]), {"0.05", "0.10", "0.15", "0.20"})
        self.assertIn("may not transfer", result["limitation"])

    def test_two_percent_score_failure_boundary_is_80_pass_81_block(self):
        tokens = [_token(9000 + index) for index in range(89)]
        signal_map = {}
        score_entries_80 = []
        all_score_paths = set()
        for record_index, token in enumerate(tokens):
            for segment in range(45):
                key = (token, segment)
                signal_sha = hashlib.sha256(
                    f"signal-{record_index}-{segment}".encode()
                ).hexdigest()
                signal_map[key] = {"sha256": signal_sha}
                failed = record_index * 45 + segment < 80
                scores = {}
                for arm in ("B0", "COMB"):
                    if arm == "COMB" and failed:
                        continue
                    relative = f"{record_index:03d}/{segment:02d}-{arm}.npy"
                    all_score_paths.add(relative)
                    scores[arm] = {
                        "path": relative,
                        "sha256": "a" * 64 if arm == "B0" else "b" * 64,
                    }
                entry = {
                    "record_token": token,
                    "segment_index": segment,
                    "window_length": 1,
                    "source_segment_sha256": signal_sha,
                    "scores": scores,
                }
                if failed:
                    entry["failed_arms"] = ["COMB"]
                score_entries_80.append(entry)

        score_receipt = {
            "schema_version": evaluator.SCORE_RECEIPT_SCHEMA,
            "status": "FROZEN",
            "signal_index": 0,
            "allowed_arms": ["B0", "COMB"],
            "primary_contrast": {"reference_arm": "B0", "contrast_arm": "COMB"},
            "segments": score_entries_80,
        }
        signal_receipt = {"schema_version": evaluator.SIGNAL_RECEIPT_SCHEMA}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            score_root = root / "scores"
            signal_root = root / "signals"
            score_root.mkdir()
            signal_root.mkdir()
            with (
                patch.object(
                    orchestrator,
                    "_validate_signal_receipt",
                    return_value=signal_map,
                ),
                patch.object(
                    orchestrator,
                    "_actual_file_inventory",
                    return_value=all_score_paths,
                ),
                patch.object(
                    evaluator,
                    "_read_npy",
                    return_value=np.zeros(1, dtype=np.float32),
                ),
            ):
                passed = orchestrator.validate_score_preflight(
                    score_receipt=score_receipt,
                    signal_receipt=signal_receipt,
                    roster_groups={token: _token(10000 + index % 78)
                                   for index, token in enumerate(tokens)},
                    score_root=score_root,
                    signal_root=signal_root,
                    final_arm="COMB",
                    leave_one_out_arms=[],
                    expected_records=89,
                    segment_count=45,
                    segment_length=1,
                )
                self.assertEqual(passed["failed_arm_segments_by_arm"]["COMB"], 80)
                self.assertLessEqual(
                    passed["failed_arm_segment_fraction_by_arm"]["COMB"], 0.02
                )
                score_receipt["segments"][80]["failed_arms"] = ["COMB"]
                all_score_paths.remove("001/35-COMB.npy")
                score_receipt["segments"][80]["scores"] = {
                    "B0": {
                        "path": "001/35-B0.npy",
                        "sha256": "a" * 64,
                    }
                }
                with self.assertRaisesRegex(
                    orchestrator.PrelabelGateError, "exceeds 2%"
                ):
                    orchestrator.validate_score_preflight(
                        score_receipt=score_receipt,
                        signal_receipt=signal_receipt,
                        roster_groups={token: _token(10000 + index % 78)
                                       for index, token in enumerate(tokens)},
                        score_root=score_root,
                        signal_root=signal_root,
                        final_arm="COMB",
                        leave_one_out_arms=[],
                        expected_records=89,
                        segment_count=45,
                        segment_length=1,
                    )


class SyntheticCustodyEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.codebook = core.load_codebook(
            Path(converter.__file__).with_name("edb_s7_codebook_v1.json")
        )

    def test_effective_group_decision_boundaries_29_30_39_40(self):
        self.assertEqual(
            evaluator._decision(
                effective_groups=29, contrast=0.10, ci=(0.05, 0.15)
            ),
            "INSUFFICIENT_UNITS",
        )
        self.assertEqual(
            evaluator._decision(
                effective_groups=30, contrast=0.10, ci=(0.05, 0.15)
            ),
            "EXPLORATORY_TRANSFER_SUPPORTED",
        )
        self.assertEqual(
            evaluator._decision(
                effective_groups=39, contrast=0.10, ci=(0.05, 0.15)
            ),
            "EXPLORATORY_TRANSFER_SUPPORTED",
        )
        self.assertEqual(
            evaluator._decision(
                effective_groups=40, contrast=0.10, ci=(0.05, 0.15)
            ),
            "TRANSFER_SUPPORTED",
        )

    def test_complete_evaluation_json_is_stable_across_python_hash_seeds(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            signal_root, score_root, label_root = (
                root / "signals",
                root / "scores",
                root / "labels",
            )
            tokens = [_token(index + 3000) for index in range(30)]
            groups = {token: _token(index + 5000) for index, token in enumerate(tokens)}
            signal_entries, label_entries, score_entries = [], [], []
            dispositions = []
            for index, token in reversed(list(enumerate(tokens))):
                stem = f"{token.split(':', 1)[1]}/segment-00.npy"
                signal = np.linspace(-1, 1, 40_000, dtype=np.float32)
                label = np.zeros(40_000, dtype=np.uint8)
                label[100 + index : 200 + index] = 1
                signal_sha = _save_npy(signal_root / stem, signal)
                label_sha = _save_npy(label_root / stem, label)
                signal_entries.append(
                    {
                        "record_token": token,
                        "segment_index": 0,
                        "path": stem,
                        "sha256": signal_sha,
                    }
                )
                label_entries.append(
                    {
                        "record_token": token,
                        "segment_index": 0,
                        "path": stem,
                        "sha256": label_sha,
                    }
                )
                score_files = {}
                for arm, values in (
                    ("B0", np.linspace(0, 1, 40_000, dtype=np.float32)),
                    ("COMB", np.linspace(1, 0, 40_000, dtype=np.float32)),
                ):
                    relative = f"{arm}/{stem}"
                    score_sha = _save_npy(
                        score_root / relative,
                        values + np.float32(index / 1000),
                    )
                    score_files[arm] = {"path": relative, "sha256": score_sha}
                score_entries.append(
                    {
                        "record_token": token,
                        "segment_index": 0,
                        "window_length": 100,
                        "source_segment_sha256": signal_sha,
                        "scores": score_files,
                    }
                )
                dispositions.append(_label_disposition(token))
            bundle_path = root / "bundle.json"
            _write_json(
                bundle_path,
                {
                    "groups": [
                        {"token": token, "group": groups[token]}
                        for token in reversed(tokens)
                    ],
                    "score_receipt": {
                        "schema_version": evaluator.SCORE_RECEIPT_SCHEMA,
                        "status": "FROZEN",
                        "signal_index": 0,
                        "allowed_arms": ["B0", "COMB"],
                        "primary_contrast": {
                            "reference_arm": "B0",
                            "contrast_arm": "COMB",
                        },
                        "segments": score_entries,
                    },
                    "signal_receipt": {
                        "schema_version": evaluator.SIGNAL_RECEIPT_SCHEMA,
                        "export_directory_files": signal_entries,
                    },
                    "label_receipt": {
                        "schema_version": evaluator.LABEL_RECEIPT_SCHEMA,
                        "status": "COMPLETE",
                        "record_dispositions": dispositions,
                        "metadata_qualified_records": 30,
                        "included_records": 30,
                        "contract_excluded_records": 0,
                        "label_files": label_entries,
                    },
                    "score_root": str(score_root),
                    "signal_root": str(signal_root),
                    "label_root": str(label_root),
                },
            )
            program = r'''
import hashlib, json, sys
from pathlib import Path
import s7_edb_custody_evaluator as evaluator
bundle = json.loads(Path(sys.argv[1]).read_text())
groups = {row["token"]: row["group"] for row in bundle["groups"]}
def metric(row, label, signal, scores):
    marker = int(round(float(scores["B0"][0]) * 1000))
    base = 0.2 + (marker % 7) * 0.02
    delta = -0.03 if marker % 3 == 0 else 0.02 + (marker % 5) * 0.015
    return [
        {"method": arm, "metric": "VUS-PR",
         "value": base if arm == "B0" else base + delta,
         "scope": "whole_series"}
        for arm in scores
    ]
result = evaluator._evaluate_score_receipt(
    score_receipt=bundle["score_receipt"],
    signal_receipt=bundle["signal_receipt"],
    label_receipt=bundle["label_receipt"],
    roster_groups=groups,
    score_root=Path(bundle["score_root"]),
    signal_root=Path(bundle["signal_root"]),
    label_root=Path(bundle["label_root"]),
    harness_dir=Path("unused"),
    evaluate_one=metric,
    expected_segment_count=1,
)
payload = json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
print(hashlib.sha256(payload).hexdigest())
'''
            digests = []
            for hash_seed in ("1", "8675309"):
                environment = dict(os.environ)
                environment["PYTHONHASHSEED"] = hash_seed
                completed = subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        "-c",
                        program,
                        str(bundle_path),
                    ],
                    cwd=Path(__file__).parent,
                    env=environment,
                    check=True,
                    capture_output=True,
                    text=True,
                )
                digests.append(completed.stdout.strip())
            self.assertEqual(digests[0], digests[1])

    def test_converter_to_segments_to_aggregate_and_shared_parser(self):
        annotations = [
            core.Annotation(100, "s", 0, "(ST0+"),
            core.Annotation(200, "s", 0, "ST0-)"),
            core.Annotation(39_990, "T", 0, "(T0+"),
            core.Annotation(40_010, "T", 0, "T0+)"),
            core.Annotation(80_000, "s", 0, "(ST0+"),
            core.Annotation(81_000, "T", 0, "(T0+"),
            core.Annotation(82_000, "T", 0, "T0+)"),
            core.Annotation(90_000, "s", 0, "ST0-)"),
            core.Annotation(120_000, "s", 0, "(ST0+"),
            core.Annotation(160_000, "s", 0, "ST0-)"),
        ]
        parsed, masks = converter.convert_record(
            annotations, record_length=1_800_000, codebook=self.codebook
        )
        expected = np.zeros(1_800_000, dtype=np.uint8)
        for start, end in (
            (100, 200),
            (39_990, 40_010),
            (80_000, 90_000),
            (120_000, 160_000),
        ):
            expected[start:end] = 1
        converted = np.frombuffer(masks[0], dtype=np.uint8)
        np.testing.assert_array_equal(converted, expected)
        segmented = converter.segment_mask(masks[0])
        self.assertEqual(len(segmented), 45)
        self.assertTrue(all(len(segment) == 40_000 for segment in segmented))
        self.assertTrue(any(np.all(segment) for segment in segmented))
        self.assertTrue(any(not np.any(segment) for segment in segmented))

        # The audit entry and converter import the same frozen parser module.
        self.assertEqual(audit.audit_record.__module__, core.__name__)
        self.assertEqual(converter.parse_record.__module__, core.__name__)
        self.assertGreater(len(parsed.intervals), 0)

        with self.assertRaises(core.EDBRecordError):
            converter.convert_record(
                [core.Annotation(300, "s", 0, "ST0+)")],
                record_length=1_800_000,
                codebook=self.codebook,
            )

        token = _token(7)
        groups = {token: _token(1007)}
        raw_signal = np.sin(
            np.arange(1_800_000, dtype=np.float32) * np.float32(0.003)
        )
        arm0 = np.linspace(0, 1, 40_000, dtype=np.float32)
        arm1 = np.linspace(1, 0, 40_000, dtype=np.float32)
        calls = []

        def synthetic_evaluate_one(row, label, raw_x, scores):
            calls.append((len(label), row["train_end"], tuple(sorted(scores))))
            rows = []
            for arm in scores:
                if not np.any(label):
                    rows.extend(
                        [
                            {
                                "method": arm,
                                "metric": "official_vus_pr_status",
                                "value": "undefined_no_positive_events",
                                "scope": "whole_series",
                            },
                            {
                                "method": arm,
                                "metric": "VUS-PR",
                                "value": float("nan"),
                                "scope": "whole_series",
                            },
                        ]
                    )
                else:
                    rows.append(
                        {
                            "method": arm,
                            "metric": "VUS-PR",
                            "value": 0.6 if arm == "B0" else 0.65,
                            "scope": "whole_series",
                        }
                    )
            return rows

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            signal_root = root / "signal"
            label_root = root / "labels"
            score_root = root / "scores"
            signal_manifest = []
            label_manifest = []
            score_segments = []
            for index, (signal_piece, label_piece) in enumerate(
                zip(
                    np.split(raw_signal, 45),
                    segmented,
                    strict=True,
                )
            ):
                stem = f"{token.split(':', 1)[1]}/segment-{index:02d}.npy"
                signal_path = signal_root / stem
                label_path = label_root / stem
                signal_sha = _save_npy(signal_path, signal_piece)
                label_sha = _save_npy(
                    label_path, np.frombuffer(label_piece, dtype=np.uint8)
                )
                signal_manifest.append(
                    {
                        "record_token": token,
                        "segment_index": index,
                        "path": stem,
                        "sha256": signal_sha,
                    }
                )
                label_manifest.append(
                    {
                        "record_token": token,
                        "segment_index": index,
                        "path": stem,
                        "sha256": label_sha,
                    }
                )
                score_map = {}
                for arm, values in (("B0", arm0), ("COMB", arm1)):
                    score_path = score_root / arm / stem
                    score_sha = _save_npy(score_path, values)
                    score_map[arm] = {"path": f"{arm}/{stem}", "sha256": score_sha}
                score_segments.append(
                    {
                        "record_token": token,
                        "segment_index": index,
                        "window_length": 100,
                        "source_segment_sha256": signal_sha,
                        "scores": score_map,
                    }
                )
            result = evaluator._evaluate_score_receipt(
                score_receipt={
                    "schema_version": evaluator.SCORE_RECEIPT_SCHEMA,
                    "status": "FROZEN",
                    "signal_index": 0,
                    "allowed_arms": ["B0", "COMB"],
                    "primary_contrast": {
                        "reference_arm": "B0",
                        "contrast_arm": "COMB",
                    },
                    "segments": score_segments,
                },
                signal_receipt={
                    "schema_version": evaluator.SIGNAL_RECEIPT_SCHEMA,
                    "export_directory_files": signal_manifest,
                },
                label_receipt={
                    "schema_version": evaluator.LABEL_RECEIPT_SCHEMA,
                    "status": "COMPLETE",
                    "record_dispositions": [_label_disposition(token)],
                    "metadata_qualified_records": 1,
                    "included_records": 1,
                    "contract_excluded_records": 0,
                    "label_files": label_manifest,
                },
                roster_groups=groups,
                score_root=score_root,
                signal_root=signal_root,
                label_root=label_root,
                harness_dir=Path("unused"),
                evaluate_one=synthetic_evaluate_one,
            )
        self.assertEqual(len(calls), 3 * 3)
        self.assertTrue(all(length == 40_000 and cut == 0 for length, cut, _ in calls))
        self.assertEqual(result["metadata_qualified_records"], 1)
        self.assertEqual(result["score_segment_count"], 45)
        self.assertEqual(result["definable_segment_count"], 3)
        self.assertEqual(result["single_class_segment_count"], 42)
        self.assertEqual(result["all_normal_segment_count"], 41)
        self.assertEqual(result["all_abnormal_segment_count"], 1)
        self.assertEqual(
            result["computation_failure_counts_by_arm"]["B0"][
                "undefined_no_positive_events"
            ],
            0,
        )
        self.assertEqual(result["effective_subject_groups"], 1)
        self.assertEqual(result["evaluation_status"], "INSUFFICIENT_UNITS")
        self.assertEqual(
            set(result["fixed_window_sensitivity"]),
            {"100", "250"},
        )
        self.assertEqual(result["evaluate_one_calls_including_test_only_metrics"], 9)
        self.assertNotIn("record_token", json.dumps(result))

    def test_receipt_arm_allowlist_and_failure_states_fail_closed(self):
        token = _token(9)
        groups = {token: _token(1009)}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            label = np.zeros(40_000, dtype=np.uint8)
            label[100:200] = 1
            signal = np.sin(np.arange(40_000, dtype=np.float32) * 0.01)
            signal_path = root / "signal.npy"
            label_path = root / "label.npy"
            signal_sha = _save_npy(signal_path, signal)
            label_sha = _save_npy(label_path, label)
            score_files = {}
            for arm in ("B0", "COMB"):
                score_path = root / f"{arm}.npy"
                score_sha = _save_npy(
                    score_path, np.linspace(0, 1, 40_000, dtype=np.float32)
                )
                score_files[arm] = {"path": score_path.name, "sha256": score_sha}

            def status_fixture(row, label, raw_x, scores):
                rows = []
                for arm in scores:
                    if arm == "B0":
                        rows.append(
                            {
                                "method": arm,
                                "metric": "official_error",
                                "value": "fixture",
                                "scope": "whole_series",
                            }
                        )
                    else:
                        # A non-empty row list without a whole-series VUS-PR
                        # row must be counted as a missing metric row.
                        rows.append(
                            {
                                "method": arm,
                                "metric": "AUC-PR",
                                "value": 0.5,
                                "scope": "whole_series",
                            }
                        )
                return rows

            score_receipt = {
                "schema_version": evaluator.SCORE_RECEIPT_SCHEMA,
                "status": "FROZEN",
                "signal_index": 0,
                "allowed_arms": ["B0", "COMB"],
                "primary_contrast": {
                    "reference_arm": "B0",
                    "contrast_arm": "COMB",
                },
                "segments": [
                    {
                        "record_token": token,
                        "segment_index": 0,
                        "window_length": 100,
                        "source_segment_sha256": signal_sha,
                        "scores": score_files,
                    }
                ],
            }
            common = dict(
                score_receipt=score_receipt,
                signal_receipt={
                    "schema_version": evaluator.SIGNAL_RECEIPT_SCHEMA,
                    "export_directory_files": [
                        {
                            "record_token": token,
                            "segment_index": 0,
                            "path": signal_path.name,
                            "sha256": signal_sha,
                        }
                    ],
                },
                label_receipt={
                    "schema_version": evaluator.LABEL_RECEIPT_SCHEMA,
                    "status": "COMPLETE",
                    "record_dispositions": [_label_disposition(token)],
                    "metadata_qualified_records": 1,
                    "included_records": 1,
                    "contract_excluded_records": 0,
                    "label_files": [
                        {
                            "record_token": token,
                            "segment_index": 0,
                            "path": label_path.name,
                            "sha256": label_sha,
                        }
                    ],
                },
                roster_groups=groups,
                score_root=root,
                signal_root=root,
                label_root=root,
                harness_dir=Path("unused"),
            )
            result = evaluator._evaluate_score_receipt(
                **common, evaluate_one=status_fixture, expected_segment_count=1
            )
            self.assertEqual(result["evaluation_status"], "TRANSFER_BLOCKED_COMPUTE")
            self.assertEqual(
                result["computation_failure_counts_by_arm"]["B0"]["official_error"],
                1,
            )
            self.assertEqual(
                result["computation_failure_counts_by_arm"]["COMB"][
                    "missing_VUS-PR_row"
                ],
                1,
            )

            score_receipt["segments"][0]["scores"]["UNLISTED"] = {
                "path": "COMB.npy",
                "sha256": score_files["COMB"]["sha256"],
            }
            with self.assertRaisesRegex(ValueError, "unlisted or missing arm"):
                evaluator._evaluate_score_receipt(
                    **common,
                    evaluate_one=status_fixture,
                    expected_segment_count=1,
                )

    def test_converter_exclusions_flow_through_evaluator_without_zero_fill(self):
        records = [
            converter.LabelRecordInput(
                _token(201),
                _token(1201),
                [
                    core.Annotation(30, "s", 0, "(ST0+"),
                    core.Annotation(50, "s", 0, "ST0-)"),
                ],
                80,
            ),
            converter.LabelRecordInput(
                _token(202),
                _token(1202),
                [
                    core.Annotation(2, '"', 0, "(ST0+"),
                    core.Annotation(2, "s", 0, "(ST0-"),
                    core.Annotation(6, "s", 0, "ST0-)"),
                ],
                80,
            ),
            converter.LabelRecordInput(
                _token(203),
                _token(1203),
                [core.Annotation(3, "s", 0, "(ST0+")],
                80,
            ),
            converter.LabelRecordInput(_token(204), _token(1204), [], 80),
            converter.LabelRecordInput(
                _token(205),
                _token(1205),
                [
                    core.Annotation(0, "s", 0, "(ST0+"),
                    core.Annotation(40, "s", 0, "ST0-)"),
                ],
                80,
            ),
        ]
        groups = {row.record_token: row.subject_group_token for row in records}
        with tempfile.TemporaryDirectory() as directory, patch.object(
            evaluator, "SEGMENT_LENGTH", 40
        ):
            root = Path(directory)
            label_root = root / "labels"
            label_receipt = converter.build_label_bundle(
                records,
                label_root=label_root,
                codebook_path=Path(converter.__file__).with_name(
                    "edb_s7_codebook_v1.json"
                ),
                segment_length=40,
                enforce_global_gate=False,
            )
            dispositions = {
                row["record_token"]: row for row in label_receipt["record_dispositions"]
            }
            self.assertEqual(dispositions[_token(201)]["disposition"], "INCLUDE")
            self.assertEqual(
                dispositions[_token(202)]["reason_category"],
                "AMBIGUOUS_NOTE_EPISODE",
            )
            self.assertEqual(
                dispositions[_token(203)]["reason_category"],
                "UNPAIRED_ST_START",
            )
            self.assertEqual(dispositions[_token(204)]["disposition"], "INCLUDE")
            self.assertEqual(dispositions[_token(205)]["disposition"], "INCLUDE")
            excluded = {_token(202), _token(203)}
            self.assertFalse(
                any(row["record_token"] in excluded for row in label_receipt["label_files"])
            )
            self.assertEqual(len(label_receipt["label_files"]), 6)

            signal_root, score_root = root / "signals", root / "scores"
            signal_entries, score_entries = [], []
            for token in groups:
                for segment in range(2):
                    stem = f"{token.split(':', 1)[1]}/segment-{segment:02d}.npy"
                    signal = np.linspace(-1, 1, 40, dtype=np.float32)
                    signal_sha = _save_npy(signal_root / stem, signal)
                    signal_entries.append(
                        {
                            "record_token": token,
                            "segment_index": segment,
                            "path": stem,
                            "sha256": signal_sha,
                        }
                    )
                    score_files = {}
                    for arm, values in (
                        ("B0", np.linspace(0, 1, 40, dtype=np.float32)),
                        ("COMB", np.linspace(1, 0, 40, dtype=np.float32)),
                    ):
                        score_path = score_root / arm / stem
                        score_sha = _save_npy(score_path, values)
                        score_files[arm] = {
                            "path": f"{arm}/{stem}",
                            "sha256": score_sha,
                        }
                    score_entries.append(
                        {
                            "record_token": token,
                            "segment_index": segment,
                            "window_length": 10,
                            "source_segment_sha256": signal_sha,
                            "scores": score_files,
                        }
                    )

            def synthetic_metric(row, label, raw_signal, scores):
                return [
                    {
                        "method": arm,
                        "metric": "VUS-PR",
                        "scope": "whole_series",
                        "value": 0.4 if arm == "B0" else 0.6,
                    }
                    for arm in scores
                ]

            result = evaluator._evaluate_score_receipt(
                score_receipt={
                    "schema_version": evaluator.SCORE_RECEIPT_SCHEMA,
                    "status": "FROZEN",
                    "signal_index": 0,
                    "allowed_arms": ["B0", "COMB"],
                    "primary_contrast": {
                        "reference_arm": "B0",
                        "contrast_arm": "COMB",
                    },
                    "segments": score_entries,
                },
                signal_receipt={
                    "schema_version": evaluator.SIGNAL_RECEIPT_SCHEMA,
                    "export_directory_files": signal_entries,
                },
                label_receipt=label_receipt,
                roster_groups=groups,
                score_root=score_root,
                signal_root=signal_root,
                label_root=label_root,
                harness_dir=Path("unused"),
                evaluate_one=synthetic_metric,
                expected_segment_count=2,
            )
        self.assertEqual(result["contract_excluded_records"], 2)
        self.assertEqual(
            result["contract_exclusion_counts_by_reason"],
            {"AMBIGUOUS_NOTE_EPISODE": 1, "UNPAIRED_ST_START": 1},
        )
        self.assertEqual(result["included_records"], 3)
        self.assertEqual(result["definable_segment_count"], 2)
        self.assertEqual(result["all_normal_segment_count"], 3)
        self.assertEqual(result["all_abnormal_segment_count"], 1)
        self.assertEqual(result["single_class_segment_count"], 4)
        self.assertEqual(result["boundary_split_event_count"], 1)
        self.assertEqual(
            result["primary_contrast"]["common_successful_definable_segments"], 2
        )
        self.assertNotIn(_token(202), json.dumps(result))
        self.assertNotIn(_token(203), json.dumps(result))

    def test_primary_five_percent_gate_uses_b0_final_union_not_leave_one_out(self):
        token = _token(301)
        group = _token(1301)
        with tempfile.TemporaryDirectory() as directory, patch.object(
            evaluator, "SEGMENT_LENGTH", 40
        ):
            root = Path(directory)
            signal_root, label_root, score_root = (
                root / "signals",
                root / "labels",
                root / "scores",
            )
            signal_entries, label_entries, score_entries = [], [], []
            for segment in range(45):
                stem = f"{token.split(':', 1)[1]}/segment-{segment:02d}.npy"
                signal_sha = _save_npy(
                    signal_root / stem, np.linspace(0, 1, 40, dtype=np.float32)
                )
                label_sha = _save_npy(
                    label_root / stem,
                    np.r_[np.uint8(1), np.zeros(39, dtype=np.uint8)],
                )
                signal_entries.append(
                    {
                        "record_token": token,
                        "segment_index": segment,
                        "path": stem,
                        "sha256": signal_sha,
                    }
                )
                label_entries.append(
                    {
                        "record_token": token,
                        "segment_index": segment,
                        "path": stem,
                        "sha256": label_sha,
                    }
                )
                scores = {}
                for arm in ("B0", "COMB", "LOO"):
                    score_path = score_root / arm / stem
                    score_sha = _save_npy(
                        score_path, np.linspace(0, 1, 40, dtype=np.float32)
                    )
                    scores[arm] = {
                        "path": f"{arm}/{stem}",
                        "sha256": score_sha,
                    }
                score_entries.append(
                    {
                        "record_token": token,
                        "segment_index": segment,
                        "window_length": 10,
                        "source_segment_sha256": signal_sha,
                        "scores": scores,
                    }
                )

            def disjoint_failure_metric(row, label, raw_signal, scores):
                segment = int(row["id"].rsplit("-", 1)[1])
                failed = set()
                if segment in {0, 1}:
                    failed.add("B0")
                if segment in {2, 3}:
                    failed.add("COMB")
                if 4 <= segment < 14:
                    failed.add("LOO")
                rows = []
                for arm in scores:
                    if arm in failed:
                        rows.append(
                            {
                                "method": arm,
                                "metric": "official_error",
                                "value": "synthetic failure",
                                "scope": "whole_series",
                            }
                        )
                    else:
                        rows.append(
                            {
                                "method": arm,
                                "metric": "VUS-PR",
                                "value": 0.5 if arm == "B0" else 0.6,
                                "scope": "whole_series",
                            }
                        )
                return rows

            result = evaluator._evaluate_score_receipt(
                score_receipt={
                    "schema_version": evaluator.SCORE_RECEIPT_SCHEMA,
                    "status": "FROZEN",
                    "signal_index": 0,
                    "allowed_arms": ["B0", "COMB", "LOO"],
                    "primary_contrast": {
                        "reference_arm": "B0",
                        "contrast_arm": "COMB",
                    },
                    "segments": score_entries,
                },
                signal_receipt={
                    "schema_version": evaluator.SIGNAL_RECEIPT_SCHEMA,
                    "export_directory_files": signal_entries,
                },
                label_receipt={
                    "schema_version": evaluator.LABEL_RECEIPT_SCHEMA,
                    "status": "COMPLETE",
                    "record_dispositions": [_label_disposition(token)],
                    "metadata_qualified_records": 1,
                    "included_records": 1,
                    "contract_excluded_records": 0,
                    "label_files": label_entries,
                },
                roster_groups={token: group},
                score_root=score_root,
                signal_root=signal_root,
                label_root=label_root,
                harness_dir=Path("unused"),
                evaluate_one=disjoint_failure_metric,
                expected_segment_count=45,
            )
        self.assertEqual(result["computation_failure_fraction_by_arm"]["B0"], 2 / 45)
        self.assertEqual(result["computation_failure_fraction_by_arm"]["COMB"], 2 / 45)
        self.assertEqual(result["primary_failed_segment_union_count"], 4)
        self.assertAlmostEqual(result["primary_failed_segment_union_fraction"], 4 / 45)
        self.assertEqual(result["evaluation_status"], "TRANSFER_BLOCKED_COMPUTE")
        self.assertEqual(
            result["primary_contrast"]["common_successful_definable_segments"], 41
        )
        self.assertEqual(
            result["leave_one_out_vs_B0"]["LOO"][
                "common_successful_definable_segments"
            ],
            33,
        )
        self.assertEqual(result["effective_subject_groups"], 1)

    def test_default_path_calls_shared_stage4_evaluate_one_with_receipt_window(self):
        captured = []

        def fake_get_metrics(signal, label, *, slidingWindow, pred):
            captured.append(slidingWindow)
            return {
                "VUS-PR": 0.31,
                "VUS-ROC": 0.41,
                "AUC-PR": 0.51,
                "AUC-ROC": 0.61,
                "Standard-F1": 0.71,
                "PA-F1": 0.81,
                "Event-based-F1": 0.91,
                "R-based-F1": 0.21,
                "Affiliation-F": 0.11,
            }

        class FakeBasicMetricor:
            def metric_PR(self, label, signal):
                return 0.5

        def fake_generate_curve(label, signal, window, mode, rate):
            return [0.0] * 7 + [0.42]

        tsb = types.ModuleType("TSB_AD")
        tsb.__path__ = []
        evaluation_package = types.ModuleType("TSB_AD.evaluation")
        evaluation_package.__path__ = []
        metrics_module = types.ModuleType("TSB_AD.evaluation.metrics")
        metrics_module.get_metrics = fake_get_metrics
        basic_module = types.ModuleType("TSB_AD.evaluation.basic_metrics")
        basic_module.basic_metricor = FakeBasicMetricor
        basic_module.generate_curve = fake_generate_curve
        utils_package = types.ModuleType("TSB_AD.utils")
        utils_package.__path__ = []
        sliding_module = types.ModuleType("TSB_AD.utils.slidingWindows")
        sliding_module.find_length_rank = lambda *args, **kwargs: 999
        utils_package.slidingWindows = sliding_module

        injected = {
            "TSB_AD": tsb,
            "TSB_AD.evaluation": evaluation_package,
            "TSB_AD.evaluation.metrics": metrics_module,
            "TSB_AD.evaluation.basic_metrics": basic_module,
            "TSB_AD.utils": utils_package,
            "TSB_AD.utils.slidingWindows": sliding_module,
        }
        harness_dir = (
            Path(__file__).resolve().parents[3] / "stage4" / "harness"
        )
        with patch.dict(sys.modules, injected):
            rows = evaluator._invoke_evaluate_one(
                harness_dir=harness_dir,
                row={
                    "id": "synthetic-only",
                    "dataset": "European-ST-T",
                    "family": "EDB",
                    "train_end": 0,
                },
                label=np.r_[np.zeros(20_000, dtype=np.uint8), np.ones(20_000, dtype=np.uint8)],
                raw_signal=np.sin(np.arange(40_000, dtype=np.float64) * 0.01),
                scores={"B0": np.linspace(0, 1, 40_000, dtype=np.float32)},
                window_length=137,
                evaluate_one=None,
            )
        self.assertIn(137, captured)
        whole_series_vus = [
            row for row in rows
            if row["method"] == "B0"
            and row["metric"] == "VUS-PR"
            and row["scope"] == "whole_series"
        ]
        self.assertEqual(len(whole_series_vus), 1)
        self.assertEqual(whole_series_vus[0]["value"], 0.31)
        self.assertEqual(sliding_module.find_length_rank(), 999)


if __name__ == "__main__":
    unittest.main()

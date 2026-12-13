from __future__ import annotations

import hashlib
import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import s7_edb_score_entrypoint as entrypoint


def _token(index: int) -> str:
    return f"EDB-HMAC-SHA256:{index:064x}"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class SyntheticScoringAdapter:
    @staticmethod
    def score_segment(signal, _model):
        return 4, {
            "B0": np.asarray(signal, dtype=np.float64),
            "COMB": np.asarray(signal, dtype=np.float64) + 0.125,
        }


class ScoreEntrypointTests(unittest.TestCase):
    def test_p3_scorer_contract_binds_full_sequence_three_seed_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            repository = Path(directory)
            artifacts, dependencies = {}, {}
            seeds = ["20261208", "20261209", "20261210"]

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
            add_artifact("phase1_expert", "p3/p1.bin", b"p1")
            for seed in seeds:
                add_artifact(f"seed_{seed}_weights", f"p3/{seed}.bin", seed.encode())
            add_artifact("three_seed_ensemble_bundle", "p3/ensemble.bin", b"ensemble")
            add_artifact("full_sequence_context", "p3/context.bin", b"context")
            selected_arm = "P3-PATH"
            shared = {
                "system_id": "PHASE1_PLUS_P3_READOUT",
                "selected_p3_arm": selected_arm,
                "phase1_combination": "COMB",
                "phase1_result_sha256": "1" * 64,
                "phase2_result_sha256": "2" * 64,
                "phase3_result_sha256": "3" * 64,
                "phase3_incart_transfer_sha256": "4" * 64,
                "system_selection_sha256": "5" * 64,
                "sequence_context_scope": "FULL_SEQUENCE",
                "seed_ids": seeds,
                "seed_ensemble": "mean_probability_of_three_frozen_seeds",
            }
            inference = {
                "schema_version": "S7_EDB_P3_EDB_INFERENCE_CONTRACT_V1",
                "status": "FROZEN",
                **shared,
                "edb_segment_count": entrypoint.SEGMENT_COUNT,
                "edb_segment_length_samples": entrypoint.SEGMENT_LENGTH,
                "seed_weight_sha256_by_id": {
                    seed: artifacts[f"seed_{seed}_weights"]["sha256"]
                    for seed in seeds
                },
                "ensemble_bundle_sha256": artifacts[
                    "three_seed_ensemble_bundle"
                ]["sha256"],
                "full_sequence_context_sha256": artifacts[
                    "full_sequence_context"
                ]["sha256"],
            }
            inference_path = repository / "p3/inference.json"
            inference_path.parent.mkdir(parents=True, exist_ok=True)
            inference_path.write_text(json.dumps(inference), encoding="utf-8")
            artifacts["edb_inference_contract"] = {
                "path": "p3/inference.json",
                "sha256": _sha(inference_path),
            }
            dependencies["p3/inference.json"] = _sha(inference_path)
            module_path = repository / "p3/adapter.py"
            module_path.write_text("# adapter\n", encoding="utf-8")
            dependencies["p3/adapter.py"] = _sha(module_path)
            contract = {
                **shared,
                "model_bundle_path": "ensemble.bin",
                "model_bundle_sha256": artifacts["three_seed_ensemble_bundle"]["sha256"],
                "full_sequence_context_sha256": artifacts["full_sequence_context"][
                    "sha256"
                ],
                "edb_inference_contract_sha256": artifacts[
                    "edb_inference_contract"
                ]["sha256"],
                "score_entrypoint_sha256": _sha(Path(entrypoint.__file__)),
                "scorer_module_path": "adapter.py",
                "scorer_module_sha256": _sha(module_path),
                "allowed_arms": ["B0", f"{selected_arm}_FINAL"],
                "primary_contrast": {
                    "reference_arm": "B0",
                    "contrast_arm": f"{selected_arm}_FINAL",
                },
                "score_receipt_bindings": {
                    "dependency_hashes": dict(dependencies)
                },
            }
            contract_path = repository / "p3/scorer-contract.json"
            contract_path.write_text(json.dumps(contract), encoding="utf-8")
            artifacts["scorer_contract"] = {
                "path": "p3/scorer-contract.json",
                "sha256": _sha(contract_path),
            }
            final_freeze = {
                "p3_edb_contract": {
                    "schema_version": "S7_EDB_P3_FINAL_SYSTEM_FREEZE_V1",
                    "status": "FROZEN",
                    **shared,
                    "edb_segment_count": entrypoint.SEGMENT_COUNT,
                    "edb_segment_length_samples": entrypoint.SEGMENT_LENGTH,
                    "artifacts": artifacts,
                }
            }
            entrypoint._validate_p3_score_contract(
                contract=contract,
                final_freeze=final_freeze,
                repository=repository,
                dependency_hashes=dependencies,
            )
            for key, bad_value, message in (
                (
                    "selected_p3_arm",
                    "P3-RANK",
                    "P3 scorer contract does not bind the full-sequence",
                ),
                (
                    "phase3_result_sha256",
                    "f" * 64,
                    "P3 scorer contract does not bind the full-sequence",
                ),
                (
                    "model_bundle_path",
                    "../ensemble.bin",
                    "P3 scorer contract does not bind its selected ensemble",
                ),
                (
                    "allowed_arms",
                    ["B0", "P3-RANK_FINAL"],
                    "P3 scorer contract does not bind its selected ensemble",
                ),
            ):
                original = contract[key]
                contract[key] = bad_value
                with self.subTest(contract_field=key):
                    with self.assertRaisesRegex(
                        entrypoint.ScoreEntrypointError, message
                    ):
                        entrypoint._validate_p3_score_contract(
                            contract=contract,
                            final_freeze=final_freeze,
                            repository=repository,
                            dependency_hashes=dependencies,
                        )
                contract[key] = original
            inference_path.write_text(
                json.dumps({**inference, "sequence_context_scope": "WINDOW_ONLY"}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                entrypoint.ScoreEntrypointError,
                "P3 artifact hash differs: edb_inference_contract",
            ):
                entrypoint._validate_p3_score_contract(
                    contract=contract,
                    final_freeze=final_freeze,
                    repository=repository,
                    dependency_hashes=dependencies,
                )

    def test_grid_rejects_nonfinite_scores_wrong_window_and_missing_cell(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            signal_root = root / "signals"
            signal_root.mkdir()
            token = _token(1)
            signal_path = signal_root / "segment.npy"
            np.save(signal_path, np.arange(8, dtype=np.float32), allow_pickle=False)
            rows = {(token, 0): {"_resolved_path": signal_path, "sha256": _sha(signal_path)}}
            class NonFinite:
                @staticmethod
                def score_segment(signal, _model):
                    return 4, {"B0": signal, "COMB": np.full(8, np.nan)}

            class WrongWindow:
                @staticmethod
                def score_segment(signal, _model):
                    return 0, {"B0": signal, "COMB": signal}

            class MissingArm:
                @staticmethod
                def score_segment(signal, _model):
                    return 4, {"B0": signal}

            for index, (adapter, message) in enumerate(
                (
                    (NonFinite, "non-finite"),
                    (WrongWindow, "window length"),
                    (MissingArm, "arms/window length"),
                )
            ):
                output = root / f"scores-{index}"
                with self.subTest(adapter=adapter.__name__):
                    with self.assertRaisesRegex(
                        entrypoint.ScoreEntrypointError, message
                    ):
                        entrypoint.score_grid(
                            record_groups={token: _token(1000)},
                            signal_entries=rows,
                            signal_root=signal_root,
                            score_root=output,
                            scoring_adapter=adapter,
                            model=None,
                            allowed_arms=("B0", "COMB"),
                            expected_records=1,
                            expected_groups=1,
                            segment_count=1,
                            segment_length=8,
                        )
                    self.assertTrue(output.is_dir())
                    self.assertEqual(list(output.rglob("*.npy")), [])

    def test_fixed_entrypoint_installs_guard_before_loading_scorer_and_writes_receipt(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(entrypoint, "EXPECTED_RECORDS", 1),
            patch.object(entrypoint, "EXPECTED_GROUPS", 1),
            patch.object(entrypoint, "SEGMENT_COUNT", 1),
            patch.object(entrypoint, "SEGMENT_LENGTH", 8),
        ):
            root = Path(directory)
            custody = root / "custody"
            custody.mkdir()
            model_root = root / "model"
            model_root.mkdir()
            signal_root = root / "signals"
            signal_root.mkdir()
            token, group = _token(1), _token(1001)
            signal_relative = f"{token.split(':', 1)[1]}/segment-00.npy"
            signal_path = signal_root / signal_relative
            signal_path.parent.mkdir()
            np.save(signal_path, np.arange(8, dtype=np.float32), allow_pickle=False)
            signal_receipt_path = root / "signal-receipt.json"
            signal_receipt = {
                "schema_version": "S7_EDB_SIGNAL_EXPORT_RECEIPT_V1",
                "status": "COMPLETE",
                "signal_index": 0,
                "sampling_hz": 250,
                "record_length_samples": 8,
                "segment_length_samples": 8,
                "segments_per_record": 1,
                "record_count": 1,
                "segment_file_count": 1,
                "export_directory_files": [
                    {
                        "record_token": token,
                        "segment_index": 0,
                        "path": signal_relative,
                        "sha256": _sha(signal_path),
                        "sample_count": 8,
                    }
                ],
            }
            signal_receipt_path.write_text(
                json.dumps(signal_receipt, sort_keys=True), encoding="utf-8"
            )
            roster_path = root / "roster.csv"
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
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerow(
                    {
                        "record_token": token,
                        "subject_group_token": group,
                        "metadata_qualified": "True",
                        "signal_index": 0,
                        "sampling_hz": 250,
                        "record_length_samples": 8,
                        "segment_length_samples": 8,
                        "segment_count": 1,
                        "selection_lineage_status": "UNKNOWN",
                        "historical_development_exposure": "UNKNOWN",
                    }
                )
            module_path = model_root / "adapter.py"
            module_path.write_text(
                "import numpy as np\n"
                "import s7_edb_model_access_guard as guard\n"
                "assert guard.audit_is_active()\n"
                "def load_model(path):\n"
                "    assert guard.audit_is_active()\n"
                "    return path.read_bytes()\n"
                "def score_segment(signal, model):\n"
                "    return 4, {'B0': np.asarray(signal), "
                "'COMB': np.asarray(signal) + 0.25}\n",
                encoding="utf-8",
            )
            bundle_path = model_root / "ensemble.bin"
            bundle_path.write_bytes(b"synthetic frozen model bundle")
            entrypoint_artifact = model_root / "score-entrypoint.py"
            entrypoint_artifact.write_bytes(Path(entrypoint.__file__).read_bytes())
            entrypoint_sha = _sha(entrypoint_artifact)
            selection_sha = "e" * 64
            bindings = {
                "final_freeze_receipt_sha256": "1" * 64,
                "dependency_hashes": {"model/ensemble.bin": _sha(bundle_path)},
                "model_roster_receipt_sha256": "2" * 64,
                "eligibility_receipt_sha256": "3" * 64,
                "dev_result_artifact_sha256": "4" * 64,
                "dev_result_artifact_path": "phase1.json",
                "phase2_result_sha256": "5" * 64,
                "phase2_result_artifact_path": "phase2.json",
                "phase3_result_sha256": "b" * 64,
                "phase3_result_artifact_path": "phase3.json",
                "phase3_incart_transfer_sha256": "c" * 64,
                "phase3_incart_transfer_artifact_path": "phase3-incart.json",
                "system_selection_receipt_sha256": selection_sha,
                "system_selection_receipt_path": "selection.json",
                "dev_group_differences_sha256": "6" * 64,
                "readiness_receipt_sha256": "7" * 64,
                "authorization_sha256": "8" * 64,
                "sanitized_chain_sha256": "9" * 64,
                "mdd_receipt_sha256": "a" * 64,
            }
            contract_path = model_root / "scorer-contract.json"
            phase1_path = root / "phase1.json"
            phase1_path.write_text('{"schema":"synthetic"}\n', encoding="utf-8")
            phase2_path = root / "phase2.json"
            phase2_path.write_text('{"schema":"synthetic"}\n', encoding="utf-8")
            phase3_path = root / "phase3.json"
            phase3_path.write_text('{"schema":"synthetic"}\n', encoding="utf-8")
            incart_path = root / "phase3-incart.json"
            incart_path.write_text('{"schema":"synthetic"}\n', encoding="utf-8")
            selection_path = root / "selection.json"
            selection = {
                "system_id": "PHASE1_FINAL",
                "contrast_arm": "COMB",
            }
            selection_path.write_text(
                json.dumps(selection), encoding="utf-8"
            )
            selection_sha = _sha(selection_path)
            bindings["system_selection_receipt_sha256"] = selection_sha
            contract = {
                "schema_version": entrypoint.SCORER_CONTRACT_SCHEMA,
                "status": "FROZEN",
                "record_count": 1,
                "segments_per_record": 1,
                "segment_length_samples": 8,
                "signal_root_sha256": _sha(signal_receipt_path),
                "scorer_module_path": "adapter.py",
                "model_bundle_path": "ensemble.bin",
                "scorer_module_sha256": _sha(module_path),
                "model_bundle_sha256": _sha(bundle_path),
                "score_entrypoint_sha256": entrypoint_sha,
                "system_selection_sha256": selection_sha,
                "system_id": "PHASE1_FINAL",
                "frozen_system_commit_sha": "b" * 40,
                "allowed_arms": ["B0", "COMB"],
                "primary_contrast": {
                    "reference_arm": "B0",
                    "contrast_arm": "COMB",
                },
                "score_receipt_bindings": bindings,
            }
            bindings.pop("final_freeze_receipt_sha256")
            bindings["dependency_hashes"] = {
                "model/adapter.py": _sha(module_path),
                "model/ensemble.bin": _sha(bundle_path),
                "model/score-entrypoint.py": entrypoint_sha,
            }
            bindings["dev_result_artifact_sha256"] = _sha(phase1_path)
            bindings["phase2_result_sha256"] = _sha(phase2_path)
            bindings["phase3_result_sha256"] = _sha(phase3_path)
            bindings["phase3_incart_transfer_sha256"] = _sha(incart_path)
            bindings["system_selection_receipt_sha256"] = _sha(selection_path)
            contract_path.write_text(
                json.dumps(contract, sort_keys=True), encoding="utf-8"
            )
            freeze_path = root / "final-freeze.json"
            final_freeze = {
                "schema_version": "S7_EDB_FINAL_FREEZE_RECEIPT_V1",
                "status": "FROZEN",
                "final_combination": {
                    "commit_sha": "b" * 40,
                    "arm_name": "COMB",
                },
                "system_selection": selection,
                "dependency_roles": {"score_entrypoint": entrypoint_sha},
                "scorer": {"score_entrypoint_sha256": entrypoint_sha},
                "dependencies": [
                    {"path": path, "sha256": digest}
                    for path, digest in bindings["dependency_hashes"].items()
                ],
                "scorer_contract": {
                    "path": contract_path.relative_to(root).as_posix(),
                    "sha256": _sha(contract_path),
                },
            }
            freeze_path.write_text(
                json.dumps(final_freeze, sort_keys=True), encoding="utf-8"
            )
            output_root = root / "scores"
            receipt_path = root / "score-receipt.json"
            private_log = root / "private-open-paths.log"
            receipt = entrypoint.run_score_process(
                repository_root=root,
                contract_path=contract_path,
                final_freeze_receipt_path=freeze_path,
                custody_root=custody,
                signal_root=signal_root,
                score_root=output_root,
                signal_receipt_path=signal_receipt_path,
                roster_path=roster_path,
                output_receipt_path=receipt_path,
                private_absolute_path_log=private_log,
            )
            self.assertEqual(receipt["status"], "FROZEN")
            self.assertEqual(receipt["final_freeze_receipt_sha256"], _sha(freeze_path))
            self.assertEqual(len(receipt["segments"]), 1)
            self.assertEqual(receipt["audited_process_count"], 1)
            self.assertEqual(receipt["system_selection_sha256"], selection_sha)
            self.assertIn(
                f"signal_root:{signal_relative}",
                receipt["runtime_open_path_tokens"],
            )
            self.assertNotIn(str(custody.resolve()), receipt_path.read_text(encoding="utf-8"))
            self.assertTrue(private_log.is_file())

    def test_two_independent_processes_replay_89_by_45_grid_bitwise(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            signal_root = root / "signals"
            signal_root.mkdir()
            groups = {
                _token(index + 1): _token(1000 + index % 78)
                for index in range(89)
            }
            signal_rows = []
            for token in sorted(groups):
                for segment in range(45):
                    relative = (
                        f"{token.split(':', 1)[1]}/segment-{segment:02d}.npy"
                    )
                    path = signal_root / relative
                    path.parent.mkdir(parents=True, exist_ok=True)
                    values = np.arange(8, dtype=np.float32) + segment / 100
                    np.save(path, values, allow_pickle=False)
                    signal_rows.append(
                        {
                            "token": token,
                            "segment": segment,
                            "path": relative,
                            "sha256": _sha(path),
                        }
                    )
            input_manifest = root / "input.json"
            input_manifest.write_text(
                json.dumps(
                    {
                        "groups": groups,
                        "signal_rows": signal_rows,
                        "signal_root": str(signal_root),
                    },
                    sort_keys=True,
                ),
                encoding="utf-8",
            )

            child = r"""
import hashlib, json, os, sys
from pathlib import Path
import numpy as np
import s7_edb_model_access_guard as guard
import s7_edb_score_entrypoint as scorer

root = Path(sys.argv[1])
manifest = json.loads((root / "input.json").read_text())
signal_root = Path(manifest["signal_root"]).resolve()
output = root / sys.argv[2]
signal_rows = {}
for row in manifest["signal_rows"]:
    path = signal_root / row["path"]
    signal_rows[(row["token"], row["segment"])] = {
        "_resolved_path": path,
        "sha256": row["sha256"],
    }
audit = guard.start_audit(
    root / "custody",
    path_roots={"signal_root": signal_root, "score_root": output.resolve()},
)
class Adapter:
    @staticmethod
    def score_segment(signal, model):
        return 4, {
            "B0": np.asarray(signal, dtype=np.float64),
            "COMB": np.asarray(signal, dtype=np.float64) + 0.125,
        }
scorer.score_grid(
    record_groups=manifest["groups"],
    signal_entries=signal_rows,
    signal_root=signal_root,
    score_root=output,
    scoring_adapter=Adapter,
    model=None,
    allowed_arms=("B0", "COMB"),
    expected_records=89,
    expected_groups=78,
    segment_count=45,
    segment_length=8,
)
guard.stop_audit(audit)
evidence = audit.evidence()
assert evidence["audited_process_count"] == 1
assert evidence["subprocess_denied_attempt_count"] == 0
print(json.dumps(evidence, sort_keys=True))
"""
            (root / "custody").mkdir()
            outputs = []
            evidences = []
            for index, hash_seed in enumerate(("1", "777")):
                output_name = f"score-{index}"
                environment = dict(os.environ)
                environment["PYTHONHASHSEED"] = hash_seed
                completed = subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        child,
                        str(root),
                        output_name,
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                    env=environment,
                    cwd=Path(entrypoint.__file__).parent,
                )
                outputs.append(root / output_name)
                evidences.append(json.loads(completed.stdout))

            hashes = []
            for output in outputs:
                paths = sorted(output.rglob("*.npy"))
                self.assertEqual(len(paths), 89 * 45 * 2)
                hashes.append(
                    {
                        path.relative_to(output).as_posix(): _sha(path)
                        for path in paths
                    }
                )
                for path in paths:
                    values = np.load(path, allow_pickle=False)
                    self.assertEqual(values.shape, (8,))
                    self.assertTrue(np.isfinite(values).all())
            self.assertEqual(hashes[0], hashes[1])
            expected_tokens = {
                f"signal_root:{row['path']}" for row in signal_rows
            }
            self.assertTrue(
                expected_tokens.issubset(set(evidences[0]["runtime_open_path_tokens"]))
            )
            self.assertEqual(evidences[0]["process_evidence"][0]["pid"] !=
                             evidences[1]["process_evidence"][0]["pid"], True)


if __name__ == "__main__":
    unittest.main()

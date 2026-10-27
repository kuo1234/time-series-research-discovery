"""Independent run-control barrier tests for the O1-H4 CPU harness.

These tests exercise only the authorized run's control flow.  All paths are
temporary, the committed-seal verifier and stage functions are mocked, and no
private inputs, labels, model code, or scoring functions are run.
"""
from __future__ import annotations

import json
import pathlib
import tempfile
import unittest
from contextlib import ExitStack
from unittest import mock

import h4_cpu_harness as h4


class H4RunBarrierTests(unittest.TestCase):
    def _isolated_run(self, root: pathlib.Path, *, failing_stage: str):
        """Patch every run input/root to temp paths and inject one stage failure."""
        project = root / "project"
        project.mkdir()
        source_root = root / "fixed-input-root"
        source_root.mkdir()
        output_parent = root / "outputs"
        output_parent.mkdir()
        upstream_root = root / "upstream"
        cache_root = root / "cache"
        for directory in (upstream_root, cache_root):
            directory.mkdir()

        p0_path = root / "p0.py"
        fc_path = root / "fc.py"
        inventory_path = root / "inventory.json"
        seal_path = root / "seal.json"
        protocol_path = root / "protocol.md"
        p0_path.write_bytes(b"test-only P0 source placeholder\n")
        fc_path.write_bytes(b"test-only FC source placeholder\n")
        inventory_path.write_bytes(b"{}\n")
        seal_path.write_text(json.dumps({"expected_cache_sha256": {}}) + "\n")
        protocol_path.write_text("test-only protocol placeholder\n")

        patches = ExitStack()
        patches.enter_context(mock.patch.object(h4, "PROJECT_ROOT", project))
        patches.enter_context(mock.patch.object(h4, "SOURCE_ROOT", source_root))
        patches.enter_context(mock.patch.object(h4, "UPSTREAM_ROOT", upstream_root))
        patches.enter_context(mock.patch.object(h4, "CACHE_ROOT", cache_root))
        patches.enter_context(mock.patch.object(h4, "P0_PATH", p0_path))
        patches.enter_context(mock.patch.object(h4, "FC_PATH", fc_path))
        patches.enter_context(mock.patch.object(h4, "INVENTORY_PATH", inventory_path))
        patches.enter_context(mock.patch.object(h4, "SEAL_PATH", seal_path))
        patches.enter_context(mock.patch.object(h4, "PROTOCOL_PATH", protocol_path))
        patches.enter_context(
            mock.patch.object(
                h4,
                "verify_committed_seal",
                return_value=(
                    {"authorization_id": "test-only-grant"},
                    "a" * 40,
                    "b" * 64,
                    "c" * 64,
                ),
            )
        )
        patches.enter_context(mock.patch.object(h4, "_check_fixed_upstream", return_value="test-upstream"))
        patches.enter_context(mock.patch.object(h4, "_check_fixed_orion", return_value={"test": True}))
        patches.enter_context(mock.patch.object(h4, "_peak_memory_bytes", return_value=0))

        all_records = {series: {} for series in h4.SERIES}
        if failing_stage == "geometry":
            patches.enter_context(
                mock.patch.object(
                    h4, "_load_all_preflight", side_effect=h4.RunBlocked("injected geometry preflight failure")
                )
            )
        else:
            patches.enter_context(mock.patch.object(h4, "_load_all_preflight", return_value=all_records))

        runtime = (object(), object(), object(), object())
        if failing_stage == "cache":
            patches.enter_context(mock.patch.object(h4, "_load_cpu_scoring", return_value=runtime))
            patches.enter_context(
                mock.patch.object(
                    h4,
                    "_validate_all_cache_tensors",
                    side_effect=h4.RunBlocked("injected cache preflight failure"),
                )
            )
        elif failing_stage == "score":
            patches.enter_context(mock.patch.object(h4, "_load_cpu_scoring", return_value=runtime))
            patches.enter_context(
                mock.patch.object(
                    h4,
                    "_validate_all_cache_tensors",
                    return_value={series: {} for series in h4.SERIES},
                )
            )
            patches.enter_context(
                mock.patch.object(
                    h4, "_score_all_series", side_effect=h4.RunBlocked("injected score preflight failure")
                )
            )

        label_loader = patches.enter_context(
            mock.patch.object(h4, "_load_five_labels", side_effect=AssertionError("label loader crossed barrier"))
        )
        return patches, output_parent, source_root, label_loader

    def test_authorization_denial_precedes_output_and_private_run_root_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            output = root / "already-present-output"
            output.mkdir()
            sentinel = output / "sentinel.txt"
            sentinel.write_text("untouched\n")
            run_root = root / "fixed-input-root"
            run_root.mkdir()

            with ExitStack() as patches:
                patches.enter_context(mock.patch.object(h4, "SOURCE_ROOT", run_root))
                patches.enter_context(
                    mock.patch.object(
                        h4,
                        "verify_committed_seal",
                        side_effect=h4.AuthorizationError("simulated authorization denial"),
                    )
                )
                claim = patches.enter_context(mock.patch.object(h4, "create_one_run_marker"))
                upstream_check = patches.enter_context(mock.patch.object(h4, "_check_fixed_upstream"))
                orion_check = patches.enter_context(mock.patch.object(h4, "_check_fixed_orion"))
                geometry = patches.enter_context(mock.patch.object(h4, "_load_all_preflight"))
                cache = patches.enter_context(mock.patch.object(h4, "_validate_all_cache_tensors"))
                score = patches.enter_context(mock.patch.object(h4, "_score_all_series"))
                labels = patches.enter_context(mock.patch.object(h4, "_load_five_labels"))

                with self.assertRaisesRegex(h4.AuthorizationError, "simulated authorization denial"):
                    h4.run_authorized(root / "owner-grant.json", output)

            self.assertEqual(sentinel.read_text(), "untouched\n")
            self.assertFalse((run_root / h4.RUN_CLAIM_NAME).exists())
            claim.assert_not_called()
            upstream_check.assert_not_called()
            orion_check.assert_not_called()
            geometry.assert_not_called()
            cache.assert_not_called()
            score.assert_not_called()
            labels.assert_not_called()

    def test_geometry_preflight_failure_keeps_claim_and_blocks_new_output_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            patches, output_parent, source_root, labels = self._isolated_run(root, failing_stage="geometry")
            with patches:
                grant_path = root / "owner-grant.json"
                output = output_parent / "first"
                self.assertEqual(h4.run_authorized(grant_path, output), 3)

                marker = source_root / h4.RUN_CLAIM_NAME
                saved_marker = json.loads(marker.read_text())
                failure = json.loads((output / "partial_failure.json").read_text())
                self.assertEqual(saved_marker["status"], "H4_TECH_BLOCKED")
                self.assertEqual(saved_marker["failure_stage"], "all_five_geometry_and_memory_preflight")
                self.assertEqual(failure["stage"], "all_five_geometry_and_memory_preflight")
                self.assertEqual(failure["labels_read"], 0)
                self.assertFalse(failure["retry_allowed"])
                self.assertTrue(marker.is_file())
                self.assertFalse(grant_path.exists())
                labels.assert_not_called()

                retry_output = output_parent / "second"
                with self.assertRaisesRegex(h4.RunBlocked, "one-run claim already exists"):
                    h4.run_authorized(grant_path, retry_output)

                self.assertFalse(retry_output.exists())
                self.assertEqual(json.loads(marker.read_text()), saved_marker)
                self.assertFalse(grant_path.exists())
                labels.assert_not_called()

    def test_cache_preflight_failure_blocks_label_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            patches, output_parent, source_root, labels = self._isolated_run(root, failing_stage="cache")
            with patches:
                output = output_parent / "cache-failure"
                grant_path = root / "owner-grant.json"
                self.assertEqual(h4.run_authorized(grant_path, output), 3)

                failure = json.loads((output / "partial_failure.json").read_text())
                marker = json.loads((source_root / h4.RUN_CLAIM_NAME).read_text())
                self.assertEqual(failure["stage"], "all_five_cache_shape_and_finite_preflight")
                self.assertIn("injected cache preflight failure", failure["error"])
                self.assertEqual(failure["labels_read"], 0)
                self.assertEqual(marker["status"], "H4_TECH_BLOCKED")
                self.assertFalse(grant_path.exists())
                labels.assert_not_called()

    def test_score_preflight_failure_blocks_label_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            patches, output_parent, source_root, labels = self._isolated_run(root, failing_stage="score")
            with patches:
                output = output_parent / "score-failure"
                grant_path = root / "owner-grant.json"
                self.assertEqual(h4.run_authorized(grant_path, output), 3)

                failure = json.loads((output / "partial_failure.json").read_text())
                marker = json.loads((source_root / h4.RUN_CLAIM_NAME).read_text())
                self.assertEqual(failure["stage"], "all_five_no_label_score_and_parity_preflight")
                self.assertIn("injected score preflight failure", failure["error"])
                self.assertEqual(failure["labels_read"], 0)
                self.assertEqual(marker["status"], "H4_TECH_BLOCKED")
                self.assertFalse(grant_path.exists())
                labels.assert_not_called()


if __name__ == "__main__":
    unittest.main()

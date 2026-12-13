#!/usr/bin/env python3
"""Synthetic-only regressions for the frozen Stage 7 Phase 1 specification."""
from __future__ import annotations

import unittest
import tempfile
import importlib.util
import os
import sys
import json
import copy
import time
from types import SimpleNamespace
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

import s7_p1 as s7
import run_s7_phase1 as s7_runner
import encode_s7_tokens as s7_encoder
import encode_s7_stream as stream_encoder
import s7_streaming_scores as stream_scores
from token_cache_format import (
    read_token_cache,
    read_token_cache_memmap,
    write_token_cache,
)


class S7SyntheticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if importlib.util.find_spec("torch") is not None:
            import torch

            if torch.cuda.is_available():
                torch.cuda.set_per_process_memory_fraction(0.08)

    @staticmethod
    def s4_dev_core_meta_shapes():
        fixture = (
            Path(__file__).resolve().parent
            / "fixtures"
            / "s4_dev_core_meta_shapes.json"
        )
        return json.loads(fixture.read_text())["samples"]

    def test_stage7_token_cache_lossless_real_shape(self):
        rng = np.random.default_rng(227)
        tokens = rng.normal(size=(6, 225, 896)).astype(np.float32)
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "token12.s7tok"
            written_sha = write_token_cache(path, tokens)
            loaded = read_token_cache(path)
            decoded, decoded_sha = read_token_cache_memmap(
                path, Path(work) / "decoded.npy"
            )
            decoded_copy = np.array(decoded)
            file_bytes = path.stat().st_size
        self.assertEqual(loaded.shape, tokens.shape)
        self.assertEqual(loaded.dtype, np.float32)
        np.testing.assert_array_equal(loaded, tokens)
        np.testing.assert_array_equal(decoded_copy, tokens)
        expected_sha = __import__("hashlib").sha256(
            np.ascontiguousarray(tokens).view(np.uint8)
        ).hexdigest()
        self.assertEqual(written_sha, expected_sha)
        self.assertEqual(decoded_sha, expected_sha)
        self.assertLessEqual(
            file_bytes,
            s7_encoder.token_cache_upper_bound(len(tokens)),
        )

    def test_stage7_token_loader_checks_provenance_hash_and_starts(self):
        sid = "stage7-cache-loader"
        tokens = np.arange(4 * 225 * 896, dtype=np.float32).reshape(
            4, 225, 896
        )
        with tempfile.TemporaryDirectory() as work:
            path = s7.stage7_token_path(Path(work), sid)
            path.parent.mkdir(parents=True)
            token_sha = write_token_cache(path, tokens)
            meta = {
                "id": sid,
                "token_source": "S4_BENCH.s4_vit4ts.encode_image.layer12.P",
                "token_dtype": "float32",
                "cache_codec": "byte-shuffle+zlib-level1",
                "token_shape": list(tokens.shape),
                "n_views": 4,
                "view_starts": [0, 60, 120, 180],
                "token_sha256": token_sha,
            }
            path.with_name("meta.json").write_text(json.dumps(meta))
            loaded, starts, got_meta = s7.load_stage7_token(Path(work), sid)
            np.testing.assert_array_equal(loaded, tokens)
            np.testing.assert_array_equal(starts, [0, 60, 120, 180])
            self.assertEqual(got_meta["id"], sid)

            meta["token_sha256"] = "0" * 64
            path.with_name("meta.json").write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                s7.load_stage7_token(Path(work), sid)

    def test_runner_parity_gate_rejects_stale_tokens_and_metric_errors(self):
        sid = "parity-gate-synthetic"
        input_hashes = {"manifest": "a" * 64}
        with tempfile.TemporaryDirectory() as work:
            cache = Path(work) / "cache"
            token_path = s7.stage7_token_path(cache, sid)
            token_path.parent.mkdir(parents=True)
            meta_path = token_path.with_name("meta.json")
            meta_path.write_text(json.dumps({
                "token_sha256": "b" * 64,
                "image_sha256": "c" * 64,
            }))
            parity_path = Path(work) / "parity.json"
            row = {
                "id": sid,
                "status": "ok",
                "both_undefined": False,
                "absolute_difference": 0.0,
                "metric_status": "ok",
                "token_sha256": "b" * 64,
                "image_sha256": "c" * 64,
                "input_sha256": input_hashes,
            }
            result = {
                "status": "passed",
                "n_compared_ids": 1,
                "n_over_tolerance": 0,
                "n_pending_ids": 0,
                "tolerance": 1e-6,
                "max_absolute_difference": 0.0,
                "input_sha256": input_hashes,
                "per_series_B0_only": [row],
            }
            parity_path.write_text(json.dumps(result))
            self.assertEqual(
                s7_runner._check_parity(
                    parity_path, [{"id": sid}], cache, input_hashes
                )["status"],
                "passed",
            )

            meta_path.write_text(json.dumps({
                "token_sha256": "d" * 64,
                "image_sha256": "c" * 64,
            }))
            with self.assertRaisesRegex(RuntimeError, "stale"):
                s7_runner._check_parity(
                    parity_path, [{"id": sid}], cache, input_hashes
                )
            meta_path.write_text(json.dumps({
                "token_sha256": "b" * 64,
                "image_sha256": "c" * 64,
            }))
            row["both_undefined"] = True
            row["metric_status"] = "official_error"
            parity_path.write_text(json.dumps(result))
            with self.assertRaisesRegex(RuntimeError, "zero-event status"):
                s7_runner._check_parity(
                    parity_path, [{"id": sid}], cache, input_hashes
                )

    def test_encoder_resume_requires_current_s4_provenance(self):
        sid = "encoder-resume-synthetic"
        with tempfile.TemporaryDirectory() as work:
            cache = Path(work) / "cache"
            token_path = s7.stage7_token_path(cache, sid)
            token_path.parent.mkdir(parents=True)
            token_path.write_bytes(b"token")
            expected = {
                "image_sha256": "a" * 64,
                "s4_bench_image_sha256": "a" * 64,
                "s4_bench_code_sha256": "b" * 64,
                "s4_vit4ts_sha256": "b" * 64,
                "upstream_commit": "0be0fc5abcdef",
                "s4_bench_upstream_commit": "0be0fc5abcdef",
                "weights_sha256": "c" * 64,
                "s4_bench_weights_sha256": "c" * 64,
                "raw_series_sha256": "d" * 64,
                "encode_batch_size": 32,
                "token_shape": [1, 225, 896],
                "token_sha256": "e" * 64,
                "n_views": 1,
                "view_starts": [0],
            }
            meta = {
                "id": sid,
                "token_source": s7_encoder.TOKEN_SOURCE,
                "token_dtype": "float32",
                "cache_codec": s7_encoder.CODEC,
                "token_file_bytes": token_path.stat().st_size,
                "token_shape": [1, 225, 896],
                "view_starts": [0],
                **expected,
            }
            token_path.with_name("meta.json").write_text(json.dumps(meta))
            self.assertTrue(
                s7_encoder.verified_existing(
                    cache, sid, expected=expected
                )
            )
            stale = dict(expected, image_sha256="e" * 64)
            self.assertFalse(
                s7_encoder.verified_existing(cache, sid, expected=stale)
            )

    def test_encoder_provenance_gate_uses_manifest_and_allows_mixed_profiles(self):
        with tempfile.TemporaryDirectory() as work:
            vit_dir = Path(work)
            samples = self.s4_dev_core_meta_shapes()
            rows = []
            versions = s7_encoder.package_versions()
            dependencies = samples[0]["code_dependencies_sha256"]
            profile_counts = {"dev_core": 1, "all_plus_rarity": 1}
            manifest_rows = []
            artifact_paths = {}
            for index, sample in enumerate(samples):
                sid = f"artifact-{index}"
                series_length = 300 if index == 0 else 240 + 60 * 1500
                row = {
                    "id": sid,
                    "dataset": "TSB-AD-U",
                    "series_length": series_length,
                }
                rows.append(row)
                profile = "dev_core" if index == 0 else "all_plus_rarity"
                path = vit_dir / "manifest-selected" / f"{sid}.npz"
                path.parent.mkdir(parents=True, exist_ok=True)
                meta = copy.deepcopy(sample)
                meta["id"] = sid
                meta["arm_profile"] = profile
                meta["package_versions"] = versions
                meta["code_sha256"] = ("b" if index == 0 else "f") * 64
                meta["code_dependencies_sha256"] = (
                    dependencies if profile == "dev_core" else None
                )
                meta["scoring_matmul"] = "ieee_fp32"
                meta["score_readouts"] = {
                    "AP_x30_ovl_PCW": (
                        ["PONLY"]
                        if profile == "dev_core"
                        else ["LMP", "PONLY"]
                    )
                }
                meta["geometry_arms"] = {
                    "AP_x30_ovl_PCW": (
                        {
                            "geometry": (
                                "per-position centered P tokens followed by "
                                "global P-scale ZCA (shrinkage lambda=0.1)"
                            ),
                            "statistic": (
                                "mean of the smallest ceil(0.30*m_q) "
                                "allowed reference distances"
                            ),
                        }
                        if profile == "dev_core"
                        else {
                            "X": 0.3,
                            "geometry": (
                                "mean of the smallest ceil(X*m_q) finite "
                                "per-window patch distances after "
                                "temporal-overlap exclusion"
                            ),
                            "token_geometry": (
                                "per-position centering then per-scale "
                                "global ZCA (lambda=0.1)"
                            ),
                            "m_q": (
                                "number of allowed reference windows for this "
                                "query; clamped to at least 1"
                            ),
                        }
                    )
                }
                render = meta["render_settings"]
                n_views = max(0, (series_length - 240) // 60 + 1)
                refs = (
                    np.arange(n_views, dtype=np.int64)
                    if n_views <= 1500
                    else np.unique(
                        np.linspace(0, n_views - 1, 1500, dtype=np.int64)
                    )
                )
                render.update({
                    "n_views": n_views,
                    "view_starts": list(range(0, series_length - 240 + 1, 60)),
                    "reference_ids": refs.tolist(),
                    "window": 240,
                    "stride": 60,
                    "marker": "*",
                    "dpi": 100,
                    "color": "black",
                    "linewidth": 1,
                    "canvas": [240, 240],
                    "normalization": (
                        "upstream preprocess_time_series: full-series "
                        "scipy detrend + minmax"
                    ),
                    "ylim": [0, 1],
                    "tail": (
                        "upstream align_anomaly_vector linear interpolation "
                        "+ slope extrapolation"
                    ),
                    "overlap_exclusion": (
                        None
                        if profile == "dev_core"
                        else "abs(start_i-start_j) >= 240"
                    ),
                })
                np.savez(
                    path,
                    meta_json=np.asarray(json.dumps(meta)),
                    score_AP_x30_ovl_PCW_PONLY=np.zeros(series_length),
                )
                artifact_paths[sid] = path
                manifest_rows.append({
                    "id": sid,
                    "arm_profile": profile,
                    "path": str(path),
                    "output_sha256": __import__("hashlib").sha256(
                        path.read_bytes()
                    ).hexdigest(),
                    "status": "ok",
                    "source_id": None,
                })
            artifact_manifest = vit_dir / "dev_core_manifest.json"
            artifact_manifest.write_text(json.dumps({
                "schema": s7_encoder.S4_ARTIFACT_MANIFEST_SCHEMA,
                "status": "complete",
                "scope": "all",
                "logical_series_count": len(manifest_rows),
                "gpu_profile_counts": profile_counts,
                "series": manifest_rows,
            }))
            artifact_manifest_sha = s7_encoder.file_sha256(artifact_manifest)
            result = s7_encoder.validate_s4_artifact_cohort(
                rows,
                vit_dir,
                artifact_manifest_path=artifact_manifest,
                expected_commit="0be0fc5",
                expected_weight_sha256=samples[0]["weights_sha256"],
                expected_package_versions=versions,
                expected_code_dependencies=dependencies,
                verify_artifact_ids={row["id"] for row in rows},
                expected_manifest_sha256=artifact_manifest_sha,
                expected_manifest_series_count=2,
            )
            self.assertEqual(result["n_verified_image_hashes"], 2)
            self.assertEqual(result["artifact_manifest_sha256"], artifact_manifest_sha)
            self.assertEqual(result["artifact_profile_counts"], profile_counts)
            self.assertNotEqual(
                result["provenance_by_id"]["artifact-0"]["code_sha256"],
                result["provenance_by_id"]["artifact-1"]["code_sha256"],
            )
            self.assertIsNone(
                result["provenance_by_id"]["artifact-1"][
                    "code_dependencies_sha256"
                ]
            )
            self.assertEqual(
                result["scoring_blocks_by_id"]["artifact-0"]["reference_batch"],
                512,
            )
            self.assertEqual(
                result["scoring_blocks_by_id"]["artifact-1"]["query_batch"],
                48,
            )
            bad_meta_path = artifact_paths["artifact-0"]
            with np.load(bad_meta_path, allow_pickle=False) as archive:
                bad_meta = json.loads(str(archive["meta_json"].item()))
                bad_score = np.asarray(
                    archive["score_AP_x30_ovl_PCW_PONLY"]
                )
            bad_meta["geometry_arms"]["AP_x30_ovl_PCW"]["statistic"] = (
                "mean of all reference distances"
            )
            np.savez(
                bad_meta_path,
                meta_json=np.asarray(json.dumps(bad_meta)),
                score_AP_x30_ovl_PCW_PONLY=bad_score,
            )
            with self.assertRaisesRegex(RuntimeError, "geometry mismatch"):
                s7_encoder.validate_s4_artifact_cohort(
                    rows[:1],
                    vit_dir,
                    artifact_manifest_path=artifact_manifest,
                    expected_commit="0be0fc5",
                    expected_weight_sha256=samples[0]["weights_sha256"],
                    expected_package_versions=versions,
                    expected_code_dependencies=dependencies,
                    verify_artifact_ids=set(),
                    expected_manifest_sha256=artifact_manifest_sha,
                    expected_manifest_series_count=2,
                )

    def test_saved_s4_fp16_token_diagnostic_is_fail_closed(self):
        s7_encoder.require_saved_s4_token12_equivalence({
            "status": "compared",
            "fraction_equal_after_fp16_rounding": 1.0,
        })
        with self.assertRaisesRegex(RuntimeError, "do not exactly match"):
            s7_encoder.require_saved_s4_token12_equivalence({
                "status": "compared",
                "fraction_equal_after_fp16_rounding": 0.999,
            })
        with self.assertRaisesRegex(RuntimeError, "do not exactly match"):
            s7_encoder.require_saved_s4_token12_equivalence({
                "status": "not_available",
            })

    def test_encoder_partial_progress_requires_current_provenance(self):
        expected = {
            "id": "resume-id",
            "image_sha256": "a" * 64,
            "batch_size": 32,
            "token_shape": [9, 225, 896],
        }
        progress = {
            **expected,
            "next_view": 8,
            "encode_gpu_seconds": 12.5,
        }
        self.assertTrue(
            s7_encoder.valid_partial_progress(progress, expected, 9)
        )
        self.assertFalse(
            s7_encoder.valid_partial_progress(
                dict(progress, image_sha256="b" * 64), expected, 9
            )
        )
        self.assertFalse(
            s7_encoder.valid_partial_progress(
                dict(progress, next_view=10), expected, 9
            )
        )

    def test_canonical_gpu_slot_lock_stale_pid_and_disk_reservation(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work) / "S4_LEDGER"
            root.mkdir()
            central = root / "stage4_ledger.jsonl"
            stale = root / "gpu_slot2.lock"
            stale.mkdir()
            (stale / "owner.json").write_text(json.dumps({
                "agent": "S7_P1_STREAM",
                "host": s7_encoder.socket.gethostname(),
                "pid": 2_000_000_000,
                "run_id": "stale",
                "slot": 2,
            }))
            lock = s7_encoder.acquire_shared_gpu_slot(
                central, 2, agent="S7_TEST", run_id="test-run",
                max_runtime_seconds=3300,
            )
            self.assertEqual(lock, root / "gpu_slot2.lock")
            scratch = Path(work) / "scratch"
            cache = Path(work) / "cache"
            scratch.mkdir()
            cache.mkdir()
            gate = s7_encoder.reserve_disk_space(
                central_ledger=central,
                lock_dir=lock,
                run_id="test-run",
                cache_dir=cache,
                scratch_dir=scratch,
                required_cache_bytes=0,
                scratch_reserve_bytes=4096,
            )
            self.assertEqual(gate["this_slot_scratch_reserve_bytes"], 4096)
            self.assertEqual(
                json.loads((lock / "owner.json").read_text())
                ["scratch_reserve_bytes"],
                4096,
            )
            s7_encoder.release_shared_gpu_slot(lock, run_id="test-run")
            self.assertFalse(lock.exists())

    def test_expert_continuation_shard_lock_excludes_concurrent_worker(self):
        with tempfile.TemporaryDirectory() as work:
            score_dir = Path(work) / "scores"
            first = stream_encoder._acquire_shard_lock(
                score_dir, shard_key="shard-3", run_id="first"
            )
            try:
                with self.assertRaisesRegex(
                    RuntimeError, "work shard shard-3 is already locked"
                ):
                    stream_encoder._acquire_shard_lock(
                        score_dir, shard_key="shard-3", run_id="second"
                    )
            finally:
                stream_encoder._release_shard_lock(first)

            next_worker = stream_encoder._acquire_shard_lock(
                score_dir, shard_key="shard-3", run_id="after-release"
            )
            stream_encoder._release_shard_lock(next_worker)

    def test_expert_continuation_memory_and_thread_gates(self):
        with mock.patch.object(
            stream_encoder.common, "free_available_gib", return_value=19
        ):
            with self.assertRaisesRegex(
                RuntimeError, "free -g available=19 GiB"
            ):
                stream_encoder._require_expert_memory("synthetic-long")
        with mock.patch.object(
            stream_encoder.common, "free_available_gib", return_value=20
        ):
            self.assertEqual(
                stream_encoder._require_expert_memory("synthetic-long"), 20
            )

        threadpool_limits = mock.Mock(return_value=object())
        fake_threadpoolctl = SimpleNamespace(
            threadpool_limits=threadpool_limits
        )
        env = {name: "32" for name in stream_encoder.CPU_THREAD_ENV_VARS}
        numba_get_threads = mock.Mock(side_effect=(16, 8))
        numba_set_threads = mock.Mock()
        fake_numba = SimpleNamespace(
            get_num_threads=numba_get_threads,
            set_num_threads=numba_set_threads,
        )
        with (
            mock.patch.dict("os.environ", env, clear=False),
            mock.patch.dict(
                sys.modules,
                {
                    "threadpoolctl": fake_threadpoolctl,
                    "numba": fake_numba,
                },
            ),
        ):
            limits = stream_encoder._apply_cpu_thread_limits()
            self.assertEqual(limits["limit"], 8)
            self.assertEqual(limits["numba_threads"], 8)
            self.assertEqual(os.environ["NUMBA_NUM_THREADS"], "8")
            self.assertTrue(
                all(
                    int(os.environ[name]) <= 8
                    for name in stream_encoder.CPU_THREAD_ENV_VARS
                )
            )
        threadpool_limits.assert_called_once_with(limits=8)
        numba_get_threads.assert_has_calls([mock.call(), mock.call()])
        numba_set_threads.assert_called_once_with(8)

    def test_shared_slot_foreign_owner_formats_are_read_only_and_identified(self):
        foreign_owners = (
            (
                "owner",
                json.dumps({
                    "agent": "S6_W0",
                    "pid": 2468,
                    "host": "spark-3994",
                }) + "\n",
                ("S6_W0", "2468", "spark-3994"),
            ),
            (
                "owner",
                "agent=S5_P5\npid=1357\nhost=kuo\nstarted_utc=now\n",
                ("S5_P5", "1357", "kuo"),
            ),
            (
                "owner.json",
                json.dumps({
                    "agent": "S4_BENCH",
                    "pid": 9876,
                    "host": "kuo",
                    "run_id": "foreign-stale",
                    "slot": 3,
                }) + "\n",
                ("S4_BENCH", "9876", "kuo"),
            ),
        )
        for index, (name, content, expected) in enumerate(foreign_owners):
            with self.subTest(owner_format=name, agent=expected[0]), tempfile.TemporaryDirectory() as work:
                root = Path(work) / "S4_LEDGER"
                root.mkdir()
                central = root / "stage4_ledger.jsonl"
                central.write_text("")
                lock = root / f"gpu_slot{index}.lock"
                lock.mkdir()
                owner_path = lock / name
                owner_path.write_text(content)
                before = owner_path.read_bytes()
                with self.assertRaises(RuntimeError) as caught:
                    s7_encoder.acquire_shared_gpu_slot(
                        central,
                        index,
                        agent="S7_TEST",
                        run_id="must-not-acquire",
                        max_runtime_seconds=3300,
                    )
                message = str(caught.exception)
                for field in expected:
                    self.assertIn(field, message)
                self.assertEqual(owner_path.read_bytes(), before)
                self.assertTrue(lock.is_dir())
                self.assertEqual(list(root.glob(f".gpu_slot{index}.lock.stale.*")), [])

    def test_release_without_own_owner_marker_leaves_lock_untouched(self):
        with tempfile.TemporaryDirectory() as work:
            lock = Path(work) / "gpu_slot4.lock"
            lock.mkdir()
            s7_encoder.release_shared_gpu_slot(lock, run_id="not-owner")
            self.assertTrue(lock.is_dir())

    def test_gpu_fraction_gate_uses_fallback_and_refuses_over_095(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work) / "S4_LEDGER"
            root.mkdir()
            central = root / "stage4_ledger.jsonl"
            central.write_text("")
            fake_smi = SimpleNamespace(stdout="101\n202\n")
            with mock.patch.object(
                s7_encoder.subprocess, "run", return_value=fake_smi
            ):
                report = s7_encoder.gpu_process_fraction_report(
                    central, requested_fraction=0.25
                )
            self.assertEqual(report["existing_fraction_sum"], 0.50)
            self.assertTrue(report["allowed"])
            self.assertEqual(
                report["fractions_by_pid"]["101"],
                {"fraction": 0.25, "source": "fallback"},
            )

            owner_lock = root / "gpu_slot4.lock"
            owner_lock.mkdir()
            (owner_lock / "owner.json").write_text(json.dumps({
                "agent": "S6_W3",
                "host": s7_encoder.socket.gethostname(),
                "pid": 101,
                "memory_fraction": 0.70,
            }))
            with (
                mock.patch.object(
                    s7_encoder.subprocess, "run", return_value=fake_smi
                ),
                mock.patch.object(
                    s7_encoder, "_pid_is_running", return_value=True
                ),
            ):
                with self.assertRaisesRegex(
                    RuntimeError, "GPU memory-fraction sum gate"
                ):
                    s7_encoder.acquire_shared_gpu_slot(
                        central,
                        0,
                        agent="S7_TEST",
                        run_id="over-budget",
                        max_runtime_seconds=3300,
                        memory_fraction=0.25,
                    )
            self.assertFalse((root / "gpu_slot0.lock").exists())
            self.assertTrue(owner_lock.exists())

    def test_central_ledger_must_be_existing_canonical_path(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            canonical = root / "S4_LEDGER" / "stage4_ledger.jsonl"
            canonical.parent.mkdir()
            canonical.write_text("")
            private = root / "private" / "stage4_ledger.jsonl"
            private.parent.mkdir()
            private.write_text("")
            with mock.patch.object(
                s7_encoder,
                "canonical_central_ledger_path",
                return_value=canonical,
            ):
                self.assertEqual(
                    s7_encoder.validate_central_ledger(canonical),
                    canonical.resolve(),
                )
                with self.assertRaisesRegex(ValueError, "canonical shared ledger"):
                    s7_encoder.validate_central_ledger(private)
                with self.assertRaises(FileNotFoundError):
                    s7_encoder.validate_central_ledger(private.parent / "missing")

    def test_full_mode_requires_current_five_id_pilot_parity(self):
        pilot_ids = {f"pilot-{index}" for index in range(5)}
        fingerprint = {"manifest": "a" * 64, "encoder": "b" * 64}
        token_meta = {
            sid: {
                "token_sha256": f"{index + 1:x}" * 64,
                "image_sha256": f"{index + 6:x}" * 64,
            }
            for index, sid in enumerate(sorted(pilot_ids))
        }
        rows = [
            {
                "record_type": "per_series",
                "id": sid,
                "status": "ok",
                "official_S4_BENCH_PCW_x30_VUS-PR": 0.5,
                "recomputed_S7_B0_VUS-PR": 0.5,
                "absolute_difference": 0.0,
                "both_undefined": False,
                "metric_status": "ok",
                "token_sha256": token_meta[sid]["token_sha256"],
                "image_sha256": token_meta[sid]["image_sha256"],
                "input_sha256": fingerprint,
            }
            for sid in sorted(pilot_ids)
        ]
        summary = {
            "status": "pilot",
            "pilot_only": True,
            "n_compared_ids": 5,
            "n_pending_ids": 0,
            "failed_ids": [],
            "pilot_ids": sorted(pilot_ids),
            "input_sha256": fingerprint,
            "per_series_B0_only": rows,
        }
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "pilot.json"
            path.write_text(json.dumps(summary))
            self.assertEqual(
                s7_encoder.validate_pilot_parity_summary(
                    path,
                    pilot_ids=pilot_ids,
                    expected_input_sha256=fingerprint,
                    token_meta_by_id=token_meta,
                )["status"],
                "pilot",
            )
            stale = dict(summary, input_sha256={"manifest": "stale"})
            path.write_text(json.dumps(stale))
            with self.assertRaisesRegex(RuntimeError, "current inputs"):
                s7_encoder.validate_pilot_parity_summary(
                    path,
                    pilot_ids=pilot_ids,
                    expected_input_sha256=fingerprint,
                    token_meta_by_id=token_meta,
                )

    def test_parity_official_table_preflight_covers_all_600_ids(self):
        import check_s7_b0_parity as parity

        records = [{"id": f"eligible-{index:03d}"} for index in range(589)]
        excluded = [f"excluded-{index:03d}" for index in range(11)]
        all_ids = [row["id"] for row in records] + excluded
        official = pd.DataFrame({
            "id": all_ids + all_ids,
            "method": ["PCW_x30"] * len(all_ids) + ["RAW_x30"] * len(all_ids),
            "VUS-PR": [0.5] * (2 * len(all_ids)),
        })
        expected_ids, official_by_id = parity.validate_official_reference_table(
            records, excluded, official
        )
        self.assertEqual(len(expected_ids), 589)
        self.assertEqual(set(official_by_id), set(all_ids))
        with self.assertRaisesRegex(ValueError, "full 600-ID"):
            parity.validate_official_reference_table(
                records, excluded, official.iloc[1:]
            )

    def test_parity_query_chunks_align_to_s4_query_batches(self):
        import check_s7_b0_parity as parity

        for query_batch, expected in ((48, 240), (64, 256), (300, 300)):
            chunk = parity.parity_query_chunk_size(query_batch)
            self.assertEqual(chunk, expected)
            self.assertEqual(chunk % query_batch, 0)
        with self.assertRaisesRegex(ValueError, "positive"):
            parity.parity_query_chunk_size(0)

    def test_parity_full_mode_refuses_to_start_without_pilot_summary(self):
        import check_s7_b0_parity as parity

        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            central = root / "S4_LEDGER" / "stage4_ledger.jsonl"
            central.parent.mkdir()
            central.write_text("")
            with (
                mock.patch.object(
                    s7_encoder, "assert_kuo_host", return_value="kuo"
                ),
                mock.patch.object(
                    s7_encoder,
                    "canonical_central_ledger_path",
                    return_value=central,
                ),
            ):
                with self.assertRaisesRegex(
                    ValueError, "requires --pilot-parity-summary"
                ):
                    parity.check(
                        manifest=root / "manifest.csv",
                        groups=root / "groups.csv",
                        lineage=root / "lineage.csv",
                        data_dir=root / "data",
                        s4_vit_dir=root / "s4-vit",
                        s7_cache_dir=root / "s7-cache",
                        official_table=root / "official.csv",
                        harness_dir=root / "harness",
                        metrics_dir=root / "metrics",
                        scratch_dir=root / "scratch",
                        progress_jsonl=root / "progress.jsonl",
                        ledger=root / "ledger.jsonl",
                        central_ledger=central,
                        slot=3,
                        max_runtime_seconds=60,
                    )
            self.assertFalse(
                (central.parent / "gpu_slot3.lock").exists()
            )

    def test_disk_reservations_include_other_live_s7_slots(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work) / "S4_LEDGER"
            root.mkdir()
            central = root / "stage4_ledger.jsonl"
            cache = Path(work) / "cache"
            scratch = Path(work) / "scratch"
            cache.mkdir()
            scratch.mkdir()
            locks = [
                s7_encoder.acquire_shared_gpu_slot(
                    central, slot, agent="S7_TEST", run_id=f"run-{slot}",
                    max_runtime_seconds=3300,
                )
                for slot in (0, 1)
            ]
            try:
                s7_encoder.reserve_disk_space(
                    central_ledger=central,
                    lock_dir=locks[0],
                    run_id="run-0",
                    cache_dir=cache,
                    scratch_dir=scratch,
                    required_cache_bytes=0,
                    scratch_reserve_bytes=4096,
                )
                gate = s7_encoder.reserve_disk_space(
                    central_ledger=central,
                    lock_dir=locks[1],
                    run_id="run-1",
                    cache_dir=cache,
                    scratch_dir=scratch,
                    required_cache_bytes=0,
                    scratch_reserve_bytes=8192,
                )
                self.assertEqual(
                    gate["other_s7_scratch_reserved_bytes"], 4096
                )
            finally:
                for slot, lock in enumerate(locks):
                    s7_encoder.release_shared_gpu_slot(
                        lock, run_id=f"run-{slot}"
                    )

    def test_deterministic_pilot_includes_long_and_fp16_diagnostic_ids(self):
        self.assertEqual(s7_encoder.MEMORY_FRACTION, 0.25)
        self.assertEqual(s7_encoder.S4_ARTIFACT_MEMORY_FRACTION, 0.08)
        records = [
            {"id": f"TSB-{i:03}", "dataset": "TSB-AD-U"}
            for i in range(10)
        ]
        records.extend(
            {"id": f"UCR-{i:03}", "dataset": "UCR-Archive-2021"}
            for i in range(5)
        )
        lengths = {row["id"]: 10_000 for row in records}
        lengths["TSB-009"] = 90_000
        lengths["UCR-000"] = 25_000
        selected = s7_encoder.deterministic_pilot_ids(records, lengths)
        self.assertEqual(len(selected), 5)
        self.assertIn("TSB-009", selected)
        self.assertIn("UCR-000", selected)
        self.assertIn("TSB-004", selected)
        self.assertIn("TSB-007", selected)
        self.assertIn("UCR-001", selected)
        self.assertEqual(
            selected,
            s7_encoder.deterministic_pilot_ids(records, lengths),
        )
        self.assertEqual(s7_encoder.assert_kuo_host("kuo.example"), "kuo")
        self.assertEqual(
            s7_encoder.assert_kuo_host("spark-3994.cluster"), "spark-3994"
        )
        for hostname in ("lab", "local-dev", "other-compute"):
            with self.subTest(hostname=hostname), self.assertRaisesRegex(
                RuntimeError, "spark-3994"
            ):
                s7_encoder.assert_kuo_host(hostname)

    def test_pilot_assignment_uses_any_canonical_slot(self):
        records = [{"id": f"id-{index}"} for index in range(18)]
        pilot_ids = {"id-1", "id-4", "id-9", "id-12", "id-17"}
        expected = [row["id"] for row in records if row["id"] in pilot_ids]
        for slot in range(6):
            self.assertEqual(
                [row["id"] for row in s7_encoder.records_for_slot(
                    records, slot, pilot_ids=pilot_ids
                )],
                expected,
            )
        shards = [
            {row["id"] for row in s7_encoder.records_for_slot(records, slot)}
            for slot in range(6)
        ]
        self.assertEqual(set.union(*shards), {row["id"] for row in records})
        self.assertEqual(sum(map(len, shards)), len(records))
        self.assertEqual(
            [row["id"] for row in s7_encoder.records_for_slot(
                records, 5, shard=0
            )],
            [row["id"] for row in records if int(row["id"].split("-")[1]) % 6 == 0],
        )
        self.assertEqual(
            [row["id"] for row in s7_encoder.records_for_slot(
                records, None, pilot_ids=pilot_ids
            )],
            expected,
        )

    def test_saved_s4_token_loader_accepts_4d_and_3d_layouts(self):
        for layout in ("grid4d", "flat3d"):
            sid = f"s4-saved-{layout}"
            tokens = np.arange(3 * 225 * 896, dtype=np.float32).reshape(
                3, 225, 896
            )
            raw = (
                tokens.reshape(3, 15, 15, 896)
                if layout == "grid4d" else tokens
            )
            with tempfile.TemporaryDirectory() as work:
                path = s7.saved_token12_path(Path(work), sid)
                path.parent.mkdir(parents=True)
                meta = {
                    "id": sid,
                    "render_settings": {"view_starts": [0, 60, 120]},
                }
                np.savez(path, token12=raw, meta_json=np.asarray(json.dumps(meta)))
                loaded, starts, _ = s7.load_saved_token12(Path(work), sid)
            np.testing.assert_array_equal(loaded, tokens)
            np.testing.assert_array_equal(starts, [0, 60, 120])

    def test_gap_boundary_and_r1a_fallback(self):
        starts = np.array([0, 239, 240, 479, 480, 720])
        refs = np.arange(len(starts))
        legal = s7.overlap_safe_reference_indices(starts, 0, refs, 480)
        np.testing.assert_array_equal(legal, [4, 5])

        # Only two R1a-legal references: use the exact supplied B0 scores.
        distances = np.tile(
            np.arange(225 * len(refs), dtype=np.float32).reshape(
                1, 225, len(refs)
            ),
            (len(starts), 1, 1),
        )
        baseline = np.full(225, 0.125, dtype=np.float32)
        got = s7.score_reference_scheme(
            distances, starts, refs, scheme="R1a", query_index=0,
            baseline_patch_scores=baseline,
        )
        np.testing.assert_array_equal(got, baseline)

    def test_block_min_boundaries_and_order_statistics(self):
        # Starts at 959 and 960 belong to different half-open 960-point blocks.
        starts = np.array([0, 239, 959, 960, 1199, 1920])
        refs = np.array([0, 1, 2, 3, 4, 5])
        d = np.tile(
            np.array([[9, 1, 7, 6, 2, 3]], dtype=np.float32), (225, 1)
        )
        blocks, ids = s7.block_min_patch_distances(
            d, starts, 0, refs, block_width=960, overlap_gap=240
        )
        np.testing.assert_array_equal(ids, [0, 1, 2])
        # Block 0 has start=0/239/959 but only start=959 is legal;
        # block 1 min is min(6,2)=2; block 2 is 3.
        np.testing.assert_array_equal(
            blocks, np.tile(np.array([[7, 2, 3]], dtype=np.float32), (225, 1))
        )
        baseline = np.full(225, 0.4, dtype=np.float32)
        fallback = s7.apply_fallback(
            s7.x30_patch_reduce(blocks), baseline, eligible_count=2
        )
        np.testing.assert_array_equal(fallback, baseline)
        self.assertEqual(float(s7.kth_patch_reduce(blocks, 3)[0]), 7.0)

    def test_vectorized_block_min_is_bitwise_equal_to_reference_loop(self):
        rng = np.random.default_rng(20261210)
        starts = np.arange(61, dtype=np.int64) * 60
        refs = np.sort(rng.choice(len(starts), size=47, replace=False))
        distances = rng.normal(size=(225, len(refs))).astype(np.float64)
        distances[:, 3] = np.inf

        def reference(query_index, width, gap):
            legal = s7.legal_reference_mask(starts, query_index, refs, gap)
            block_ids = starts[refs] // width
            present = np.unique(block_ids[legal])
            mins = np.full((distances.shape[0], len(present)), np.inf)
            for column, block_id in enumerate(present):
                members = legal & (block_ids == block_id)
                if np.any(members):
                    mins[:, column] = np.min(distances[:, members], axis=1)
            mins[~np.isfinite(mins)] = np.inf
            return mins.astype(np.float32), present.astype(np.int64)

        for width in (480, 960, 1920):
            for query_index, gap in ((0, 240), (19, 480), (60, 240)):
                with self.subTest(width=width, query=query_index, gap=gap):
                    expected, expected_ids = reference(query_index, width, gap)
                    actual, actual_ids = s7.block_min_patch_distances(
                        distances,
                        starts,
                        query_index,
                        refs,
                        block_width=width,
                        overlap_gap=gap,
                    )
                    np.testing.assert_array_equal(actual_ids, expected_ids)
                    np.testing.assert_array_equal(actual, expected)

    def test_r2_removal_and_query_local_fallback(self):
        starts = np.array([0, 240, 480, 720, 960])
        refs = np.array([0, 1, 2, 3, 4])
        raw_scores = np.array([0.1, 0.2, 0.3, 0.4, 10.0])
        kept = s7.sp_ref_keep_ids(raw_scores, refs, q=0.10)
        np.testing.assert_array_equal(kept, [0, 1, 2, 3])
        # Query at 0 has only refs 1/2 after overlap; <3 must fall back.
        baseline = np.full(225, 0.7, dtype=np.float32)
        np.testing.assert_array_equal(
            s7.sp_ref_query_fallback(
                np.full(225, 0.01, dtype=np.float32), baseline,
                starts, query_index=0, kept_refs=kept[:3],
            ),
            baseline,
        )

    def test_pool_boundaries_normalize_then_refit_pcw(self):
        rng = np.random.default_rng(7)
        tokens = rng.normal(size=(6, 225, 896)).astype(np.float32)
        # Make each 3x3 block distinguishable to catch any stride/boundary shift.
        grid = tokens.reshape(6, 15, 15, 896)
        grid[:, :3, :3] += 10
        grid[:, :3, 3:6] -= 10
        pooled = s7.pool_tokens_nonoverlap(tokens, 3)
        self.assertEqual(pooled.shape, (6, 25, 896))
        np.testing.assert_allclose(
            pooled[:, 0], grid[:, :3, :3].mean(axis=(1, 2))
        )
        np.testing.assert_allclose(
            pooled[:, 1], grid[:, :3, 3:6].mean(axis=(1, 2))
        )
        normalized = s7.l2_normalize_tokens(pooled)
        expected = s7.fit_pcw(normalized)
        scales = s7.prepare_t7_scales(tokens)
        self.assertEqual(scales[1].shape, (6, 225, 896))
        self.assertEqual(scales[3].shape, (6, 25, 896))
        np.testing.assert_allclose(scales[3], expected, atol=1e-6)
        # Re-estimating PCW after pooling is not equivalent to pooling PCW tokens.
        wrong_order = s7.pool_tokens_nonoverlap(s7.fit_pcw(tokens), 3)
        self.assertGreater(float(np.max(np.abs(scales[3] - wrong_order))), 1e-3)

    def test_acf_gate_and_period_expert(self):
        period = 32
        t = np.arange(2048)
        signal = np.sin(2 * np.pi * t / period) + 0.02 * np.random.default_rng(3).normal(size=len(t))

        def period_fn(_):
            return period

        enabled, found_period, value = s7.acf_gate(signal, period_fn)
        self.assertTrue(enabled)
        self.assertEqual(found_period, period)
        self.assertGreaterEqual(value, 0.5)
        fake_stumpy = mock.Mock()
        fake_stumpy.stump.side_effect = lambda values, m, ignore_trivial: (
            np.column_stack((
                np.arange(len(values) - m + 1),
                np.zeros(len(values) - m + 1),
            ))
        )
        fake_baselines = mock.Mock()
        fake_baselines._cover_subsequence.side_effect = (
            lambda values, _m, length: np.resize(values, length)
        )
        with mock.patch.dict(
            "sys.modules",
            {"stumpy": fake_stumpy, "s4_baselines": fake_baselines},
        ):
            score, meta = s7.h1_matrix_profile_score(signal, period_fn)
        self.assertTrue(meta["gate_open"])
        self.assertEqual(score.shape, signal.shape)
        self.assertTrue(np.isfinite(score).all())

        constant = np.ones(200)
        score, meta = s7.h1_matrix_profile_score(constant, lambda _: -1)
        self.assertIsNone(score)
        self.assertFalse(meta["gate_open"])

    def test_rank_fusion_and_external_admission(self):
        visual = np.array([0, 1, 2, 3, 4], dtype=float)
        expert = np.array([4, 3, 2, 1, 0], dtype=float)
        fused = s7.fuse_rank_scores(visual, expert)
        np.testing.assert_allclose(fused, np.full(5, 0.6))
        corr_scores = {
            f"s{i}": np.array([0, 1, 2, 3], dtype=float)
            for i in range(4)
        }
        inv_scores = {
            f"s{i}": np.array([3, 2, 1, 0], dtype=float)
            for i in range(4)
        }
        visual_vus = {f"s{i}": 0.50 for i in range(4)}
        expert_vus = {f"s{i}": 0.56 for i in range(4)}
        groups = {f"s{i}": f"g{i}" for i in range(4)}
        admitted = s7.admission_diagnostics(
            visual_vus, expert_vus, corr_scores, inv_scores, groups
        )
        self.assertTrue(admitted["admitted"])
        self.assertAlmostEqual(admitted["group_macro_oracle_gap"], 0.06)
        self.assertLess(admitted["median_series_pearson"], 0.5)
        rejected = s7.admission_diagnostics(
            visual_vus, visual_vus, corr_scores, corr_scores, groups
        )
        self.assertFalse(rejected["admitted"])
        current = np.linspace(0, 1, 2400, dtype=np.float32)
        np.testing.assert_array_equal(
            s7.fuse_gated_expert_score(current, None), current
        )

    def test_halo_profile_and_fixed_candidate_budget(self):
        n = 2400
        labels = np.zeros(n, dtype=np.uint8)
        labels[1200:1210] = 1
        point_scores = np.zeros(n, dtype=np.float32)
        point_scores[1140:1200] = 1.0
        point_scores[1210:1270] = 1.0
        profile = s7.halo_distance_profile(point_scores, labels)
        self.assertEqual(profile["status"], "defined")
        self.assertEqual(profile["bins"]["1-16"]["n_normal_points"], 32)
        self.assertGreater(profile["primary_halo"], 0)

        short_labels = np.zeros(600, dtype=np.uint8)
        short_labels[10:20] = 1
        short_labels[300:310] = 1
        tied_scores = np.zeros(600, dtype=np.float32)
        budget = s7.fixed_candidate_budget_recall(
            tied_scores, short_labels, window=120, stride=60,
            proportions=(0.1,),
        )[0]
        self.assertEqual(budget["selected_starts"], [0])
        self.assertEqual(budget["n_selected_after_nms"], 1)
        self.assertAlmostEqual(budget["event_recall"], 0.5)
        self.assertEqual(budget["tie_break"], "earlier start")

    def test_greedy_gates_ties_strata_and_bootstrap(self):
        groups = {f"s{i}": f"g{i}" for i in range(12)}
        strata_names = ("UCR", "TSB-MULTI", "TSB-SINGLE")
        strata = {
            f"s{i}": strata_names[i % 3] for i in range(12)
        }
        equal_gain = {f"s{i}": 0.03 for i in range(12)}
        result = s7.accept_greedy_candidate(
            {"R1a": equal_gain, "R2": equal_gain},
            groups, strata, fold=2, candidates_in_order=("R1a", "R2"),
        )
        self.assertEqual(result["selected"], "R1a")
        self.assertGreater(result["evaluated"][0]["ci95_low"], 0)

        small_gain = {f"s{i}": 0.005 for i in range(12)}
        result = s7.accept_greedy_candidate(
            {"T7": small_gain}, groups, strata, fold=2,
            candidates_in_order=("T7",),
        )
        self.assertIsNone(result["selected"])

        harmful_stratum = {
            f"s{i}": (-0.03 if strata[f"s{i}"] == "UCR" else 0.05)
            for i in range(12)
        }
        result = s7.accept_greedy_candidate(
            {"R2": harmful_stratum}, groups, strata, fold=2,
            candidates_in_order=("R2",),
        )
        self.assertIsNone(result["selected"])

    def test_folds_classification_and_eva_table(self):
        records = [
            {"id": f"s{i}", "group_id": f"g{i}", "stratum": "UCR"}
            for i in range(100)
        ]
        folds = s7.make_outer_folds(records)
        self.assertEqual(sum(map(len, folds.values())), len(records))
        self.assertEqual(
            s7.fold_for_group("known-group"),
            int(
                __import__("hashlib").sha256(
                    b"known-group|S7|20261209"
                ).hexdigest()[:8],
                16,
            ) % 5 + 1,
        )
        self.assertEqual(
            s7.classify_primary_result(
                0.025, 0.001, 0.05,
                {"UCR": -0.01, "TSB-MULTI": 0.0, "TSB-SINGLE": 0.01},
            ),
            "COMBINATION_EFFECTIVE",
        )
        self.assertEqual(
            s7.classify_primary_result(
                -0.01, -0.02, 0.01,
                {"UCR": 0, "TSB-MULTI": 0, "TSB-SINGLE": 0},
            ),
            "NO_ZERO_SHOT_GAIN",
        )
        self.assertEqual(
            s7.classify_primary_result(
                -0.03, -0.05, -0.01,
                {"UCR": 0, "TSB-MULTI": 0, "TSB-SINGLE": 0},
            ),
            "HARMFUL",
        )
        ids = ("eva1", "eva2")
        table = s7.build_official_eva_table(
            {
                "B0_PCW_x30": {
                    "eva1": {"VUS-PR": 0.6}, "eva2": {"VUS-PR": 0.8},
                },
                "Final_R1a": {
                    "eva1": {"VUS-PR": 0.7}, "eva2": {"VUS-PR": 0.9},
                },
            },
            {"eva1": {}, "eva2": {}},
            eva_ids=ids,
            group_by_id={"eva1": "g1", "eva2": "g2"},
            final_combo_name="R1a",
            hydra_available=False,
        )
        by_method = {row["method"]: row for row in table}
        self.assertAlmostEqual(by_method["B0_PCW_x30"]["series_mean_VUS-PR"], 0.7)
        self.assertAlmostEqual(by_method["Final_R1a"]["source_group_macro_VUS-PR"], 0.8)
        self.assertNotIn("HYDRA", by_method)

    def test_nested_outer_selection_uses_training_groups_only(self):
        records = []
        for i in range(30):
            records.append({
                "id": f"synthetic-{i}",
                "group_id": f"group-{i}",
                "stratum": ("UCR", "TSB-MULTI", "TSB-SINGLE")[i % 3],
            })

        score_calls = {}
        metric_calls = {}

        def score_fn(sid, reference_component, use_t7):
            key = (sid, reference_component, use_t7)
            score_calls[key] = score_calls.get(key, 0) + 1
            if use_t7:
                value = 0.60 if reference_component == "R1a" else 0.53
            else:
                value = {
                    None: 0.50,
                    "R1a": 0.55,
                    "R1b-x30": 0.52,
                    "R1b-k3": 0.53,
                    "R2": 0.51,
                }[reference_component]
            return np.full(2400, value, dtype=np.float32)

        def metric_fn(sid, score):
            metric_calls[sid] = metric_calls.get(sid, 0) + 1
            return {"VUS-PR": float(score[0]), "AUC-PR": float(score[0] * 0.9)}

        result = s7.nested_outer_evaluate(
            records, score_fn, metric_fn, lambda _sid, _expert: None,
            hydra_available=False,
        )
        self.assertEqual(len(result["oof"]), 30)
        self.assertEqual(result["component_selection_counts"]["R1a"], 5)
        self.assertEqual(result["component_selection_counts"]["T7"], 5)
        self.assertTrue(all(row["selected_R"] == "R1a" for row in result["oof"]))
        self.assertTrue(all(row["selected_T"] == "T7" for row in result["oof"]))
        self.assertTrue(all(abs(row["delta_VUS-PR"] - 0.10) < 1e-6 for row in result["oof"]))
        self.assertEqual(len(result["single_component_oof"]), 30 * 6)
        self.assertTrue(all(count == 1 for count in score_calls.values()))
        self.assertLessEqual(len(score_calls), 30 * 7)
        self.assertLessEqual(sum(metric_calls.values()), 30 * 8)
        summary = s7.summarize_oof(result["oof"])
        self.assertEqual(summary["decision"], "COMBINATION_EFFECTIVE")

    def test_x30_uses_s4_float32_ceil_and_prefix_mean(self):
        for count, expected_capacity, expected_k in (
            (50, 15, 16),
            (100, 30, 31),
            (1500, 450, 451),
        ):
            distances = np.tile(
                np.arange(count, dtype=np.float32), (225, 1)
            )
            got = s7.x30_patch_reduce(distances)
            expected_sum = np.sum(
                np.arange(expected_capacity, dtype=np.float32),
                dtype=np.float32,
            )
            self.assertTrue(
                np.all(got == expected_sum / np.float32(expected_k))
            )
            self.assertEqual(s7.x30_topk_capacity(count), expected_capacity)

    @unittest.skipUnless(
        importlib.util.find_spec("torch") is not None,
        "PyTorch is not installed",
    )
    def test_b0_over_1500_windows_is_bitwise_s4_original_path(self):
        import torch

        harness = Path(__file__).resolve().parents[3] / "stage4" / "harness"
        sys.path.insert(0, str(harness))
        import s4_vit4ts

        # The selected query is outside the 1,500-reference subset, so all
        # 1,500 references are legal. float32 ceil(1500 * .30) is 451 while
        # S4's Python-float topk capacity is 450; this is the production edge.
        n_views = 2501
        refs = np.arange(1500, dtype=np.int64)
        starts = np.arange(n_views, dtype=np.int64) * 60
        features = np.zeros((n_views, 1, 2), dtype=np.float32)
        features[:, 0, 1] = 1.0
        features[:450, 0, 0] = 1.0
        features[:450, 0, 1] = 0.0
        features[2500, 0] = (1.0, 0.0)

        reference = s4_vit4ts.disjoint_knn_many(
            features,
            starts,
            refs,
            ks=(3,),
            query_batch=48,
            ref_batch=512,
            xs=(0.30,),
            device="cpu",
        )["x30"]
        actual = s7.score_patch_grid_variant_specs(
            features,
            starts,
            refs,
            variant_specs={"B0": {"scheme": "B0"}},
            raw_x30_window_scores=np.zeros(n_views, dtype=np.float32),
            query_batch=48,
            ref_batch=512,
            device="cpu",
        )["B0"]

        self.assertEqual(len(features), 2501)
        self.assertEqual(
            s7.x30_topk_capacity(len(refs), 0.30),
            450,
        )
        self.assertEqual(
            int(torch.ceil(torch.tensor(1500, dtype=torch.float32) * 0.30)),
            451,
        )
        np.testing.assert_array_equal(actual, reference)
        self.assertEqual(float(reference[2500, 0]), 0.0)

    @unittest.skipUnless(
        importlib.util.find_spec("torch") is not None,
        "PyTorch is not installed",
    )
    def test_x30_batched_reduction_matches_s4_torch_implementation(self):
        import torch
        harness = Path(__file__).resolve().parents[3] / "stage4" / "harness"
        sys.path.insert(0, str(harness))
        import s4_vit4ts

        rng = np.random.default_rng(3917)
        q_count, patches, refs = 7, 31, 41
        distances = rng.random((q_count, patches, refs), dtype=np.float32)
        masks = rng.random((q_count, refs)) > 0.15
        masks[:, 0] = False
        max_selected = int(np.ceil(0.30 * refs))

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            got = s7.x30_patch_reduce_many(
                distances, masks, fraction=0.30, device=device
            )
            d = torch.as_tensor(distances, dtype=torch.float32, device=device)
            mask = torch.as_tensor(masks, dtype=torch.bool, device=device)
            masked = d.masked_fill(~mask[:, None, :], float("inf"))
            order = torch.topk(
                masked, k=max_selected, dim=-1, largest=False, sorted=True
            ).values
            valid_count = mask.sum(dim=-1)
            expected = s4_vit4ts.proportional_rarity_means(
                order, valid_count, (0.30,), refs
            )["x30"].reshape(q_count, patches)
            if device == "cuda":
                np.testing.assert_array_equal(got, expected.cpu().numpy())
            else:
                np.testing.assert_allclose(
                    got, expected.cpu().numpy(), rtol=0, atol=1e-7
                )

    @unittest.skipUnless(
        importlib.util.find_spec("torch") is not None,
        "PyTorch is not installed",
    )
    def test_cuda_b0_patch_grid_matches_s4_geometry_path(self):
        import torch

        harness = Path(__file__).resolve().parents[3] / "stage4" / "harness"
        sys.path.insert(0, str(harness))
        import s4_vit4ts

        if not torch.cuda.is_available():
            self.skipTest("CUDA is not available")
        rng = np.random.default_rng(8901)
        n = 80
        features = rng.normal(size=(n, 225, 896)).astype(np.float32)
        starts = np.arange(n, dtype=np.int64) * 60
        refs = np.arange(n, dtype=np.int64)
        old_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        length = (n - 1) * 60 + 240
        try:
            reference = s4_vit4ts.score_memory_geometry(
                {"P": features},
                {},
                starts,
                refs,
                query_batch=48,
                ref_batch=64,
                ks=(3,),
                xs=(0.30,),
                scales=("P",),
                readouts=("PONLY",),
                device="cuda",
            )["x30"]
            expected = reference[0]["P"].reshape(n, 225).cpu().numpy()
            expected_vectors = reference[1]["PONLY"]
            got = s7.score_patch_grid(
                features,
                starts,
                refs,
                scheme="B0",
                query_batch=48,
                ref_batch=64,
                device="cuda",
            )
            resumed = s7.score_patch_grid(
                features,
                starts,
                refs,
                scheme="B0",
                query_start=48,
                query_stop=n,
                query_batch=48,
                ref_batch=64,
                device="cuda",
            )
            got_points = s7.patch_grids_to_official_points(
                got,
                starts,
                length,
                harness,
                device="cuda",
                interpolation_batch=128,
            )
        finally:
            torch.backends.cuda.matmul.allow_tf32 = old_tf32
        np.testing.assert_array_equal(got, expected)
        np.testing.assert_array_equal(resumed, expected[48:])
        stitched = s4_vit4ts.stitch_vectors(expected_vectors, starts, length)
        expected_points = s4_vit4ts.align_upstream(
            None, stitched, length, len(starts)
        ).astype(np.float32)
        self.assertEqual(got_points.dtype, np.float32)
        np.testing.assert_array_equal(got_points, expected_points)

    @unittest.skipUnless(
        importlib.util.find_spec("torch") is not None,
        "PyTorch is not installed",
    )
    def test_point_readout_interpolation_batching_is_exact(self):
        rng = np.random.default_rng(7203)
        grids = rng.random((5, 225), dtype=np.float32)
        starts = np.arange(5, dtype=np.int64) * 60
        harness = Path(__file__).resolve().parents[3] / "stage4" / "harness"
        single = s7.patch_grids_to_official_points(
            grids, starts, 480, harness, device="cpu", interpolation_batch=1
        )
        batched = s7.patch_grids_to_official_points(
            grids, starts, 480, harness, device="cpu", interpolation_batch=128
        )
        np.testing.assert_array_equal(single, batched)

    def test_parity_progress_rejects_stale_and_invalid_undefined_rows(self):
        import check_s7_b0_parity as parity

        token_meta = {
            "token_sha256": "a" * 64,
            "image_sha256": "b" * 64,
            "visual_checkpointing": {
                "schema": "s7-visual-query-chunk-v2",
                "query_chunk_views": 48,
                "query_batch": 48,
                "query_chunk_alignment_multiple": 1,
            },
        }
        input_hashes = {"s7_p1": "c" * 64}
        base = {
            "record_type": "per_series",
            "id": "parity-row",
            "status": "ok",
            "metric_status": "ok",
            "both_undefined": False,
            "absolute_difference": 0.0,
            "official_S4_BENCH_PCW_x30_VUS-PR": 0.5,
            "recomputed_S7_B0_VUS-PR": 0.5,
            "token_sha256": "a" * 64,
            "image_sha256": "b" * 64,
            "input_sha256": input_hashes,
            "query_chunk_views": 48,
            "s4_query_batch": 48,
            "query_chunk_alignment_multiple": 1,
            "query_chunk_aligned": True,
        }
        self.assertTrue(
            parity.valid_progress_row(
                base, "parity-row", token_meta, input_hashes, 1e-6
            )
        )
        failed = dict(
            base,
            status="failed",
            absolute_difference=0.125,
            **{"recomputed_S7_B0_VUS-PR": 0.625},
        )
        self.assertTrue(
            parity.valid_progress_row(
                failed, "parity-row", token_meta, input_hashes, 1e-6
            )
        )
        self.assertFalse(
            parity.valid_progress_row(
                dict(failed, absolute_difference=0.0,
                     **{"recomputed_S7_B0_VUS-PR": 0.5}),
                "parity-row",
                token_meta,
                input_hashes,
                1e-6,
            )
        )
        stale = dict(base, input_sha256={"s7_p1": "d" * 64})
        self.assertFalse(
            parity.valid_progress_row(
                stale, "parity-row", token_meta, input_hashes, 1e-6
            )
        )
        undefined = dict(
            base,
            metric_status="undefined_no_positive_events",
            both_undefined=True,
            absolute_difference=0.0,
            **{
                "official_S4_BENCH_PCW_x30_VUS-PR": float("nan"),
                "recomputed_S7_B0_VUS-PR": float("nan"),
            },
        )
        self.assertTrue(
            parity.valid_progress_row(
                undefined, "parity-row", token_meta, input_hashes, 1e-6
            )
        )
        undefined["metric_status"] = "official_error"
        self.assertFalse(
            parity.valid_progress_row(
                undefined, "parity-row", token_meta, input_hashes, 1e-6
            )
        )

    def test_pilot_stream_summary_records_and_checks_query_chunk_alignment(self):
        pilot_ids = {f"pilot-{index}" for index in range(5)}
        input_hashes = {"manifest": "f" * 64}
        score_meta = {
            sid: {
                "token_sha256": f"{index + 1:x}" * 64,
                "image_sha256": f"{index + 6:x}" * 64,
                "visual_checkpointing": {
                    "schema": "s7-visual-query-chunk-v2",
                    "query_chunk_views": 48,
                    "query_batch": 48,
                    "query_chunk_alignment_multiple": 1,
                },
            }
            for index, sid in enumerate(sorted(pilot_ids))
        }
        rows = [
            {
                "id": sid,
                "status": "ok",
                "metric_status": "ok",
                "both_undefined": False,
                "absolute_difference": 0.0,
                "official_S4_BENCH_PCW_x30_VUS-PR": 0.5,
                "recomputed_S7_B0_VUS-PR": 0.5,
                "token_sha256": score_meta[sid]["token_sha256"],
                "image_sha256": score_meta[sid]["image_sha256"],
                "query_chunk_views": 48,
                "s4_query_batch": 48,
                "query_chunk_alignment_multiple": 1,
                "query_chunk_aligned": True,
            }
            for sid in sorted(pilot_ids)
        ]
        alignment = {
            sid: {
                "query_chunk_views": 48,
                "s4_query_batch": 48,
                "alignment_multiple": 1,
                "aligned": True,
            }
            for sid in sorted(pilot_ids)
        }
        summary = {
            "status": "pilot",
            "pilot_only": True,
            "n_compared_ids": 5,
            "n_pending_ids": 0,
            "failed_ids": [],
            "pilot_ids": sorted(pilot_ids),
            "input_sha256": input_hashes,
            "per_series_B0_only": rows,
            "query_chunk_alignment_by_id": alignment,
        }
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "pilot-parity.json"
            path.write_text(json.dumps(summary))
            self.assertEqual(
                stream_encoder.validate_pilot_stream_summary(
                    path,
                    pilot_ids=pilot_ids,
                    expected_input_sha256=input_hashes,
                    score_meta_by_id=score_meta,
                )["status"],
                "pilot",
            )
            stale = copy.deepcopy(summary)
            stale["per_series_B0_only"][0]["query_chunk_views"] = 32
            path.write_text(json.dumps(stale))
            with self.assertRaisesRegex(RuntimeError, "stale or failed"):
                stream_encoder.validate_pilot_stream_summary(
                    path,
                    pilot_ids=pilot_ids,
                    expected_input_sha256=input_hashes,
                    score_meta_by_id=score_meta,
                )

    def test_parity_failure_marker_is_keyed_to_exact_inputs(self):
        import check_s7_b0_parity as parity

        with tempfile.TemporaryDirectory() as work:
            progress = Path(work) / "progress.jsonl"
            inputs = {"checker": "a" * 64}
            parity.write_failure_marker(
                progress, inputs, {"id": "failed-id", "status": "failed"}
            )
            with self.assertRaisesRegex(RuntimeError, "concurrent"):
                parity.fail_if_parity_failed(progress, inputs)
            parity.fail_if_parity_failed(
                progress, {"checker": "b" * 64}
            )

    def test_score_patch_grid_formal_path_matches_reference_reductions(self):
        rng = np.random.default_rng(3107)
        n = 40
        # S4_BENCH layer-12 token geometry: [views, 15*15 patches, 896 dims].
        features = rng.normal(size=(n, 225, 896)).astype(np.float32)
        starts = np.arange(n, dtype=np.int64) * 60
        refs = np.arange(n, dtype=np.int64)
        distance_bank = rng.random((n, 225, n), dtype=np.float32)
        raw_scores = np.linspace(0, 1, n, dtype=np.float32)

        def fake_distances(_features, ref_ids, *, query_ids=None, **_kwargs):
            qids = np.arange(n) if query_ids is None else np.asarray(query_ids)
            return distance_bank[qids][:, :, np.asarray(ref_ids)]

        with mock.patch.object(s7, "patch_distance_matrix", side_effect=fake_distances):
            for scheme in ("B0", "R1a", "R1b-x30", "R1b-k3", "R2"):
                kwargs = (
                    {"raw_x30_window_scores": raw_scores}
                    if scheme == "R2" else {}
                )
                got = s7.score_patch_grid(
                    features, starts, refs, scheme=scheme,
                    query_batch=4, ref_batch=7, **kwargs,
                )
                chunk = s7.score_patch_grid(
                    features, starts, refs, scheme=scheme,
                    query_batch=4, ref_batch=7,
                    query_start=7, query_stop=22, **kwargs,
                )
                np.testing.assert_array_equal(chunk, got[7:22])
                expected = np.empty((n, 225), dtype=np.float32)
                for q in range(n):
                    baseline = s7.x30_patch_reduce(
                        distance_bank[q],
                        s7.legal_reference_mask(starts, q, refs, s7.W),
                    )
                    if scheme == "R2":
                        kept = s7.sp_ref_keep_ids(raw_scores, refs)
                        allowed = s7.legal_reference_mask(
                            starts, q, kept, s7.W
                        )
                        candidate = s7.x30_patch_reduce(
                            distance_bank[q][:, kept], allowed
                        )
                        expected[q] = s7.apply_fallback(
                            candidate, baseline, eligible_count=int(allowed.sum())
                        )
                    else:
                        expected[q] = s7.score_reference_scheme(
                            distance_bank, starts, refs, scheme=scheme,
                            query_index=q, baseline_patch_scores=baseline,
                        )
                np.testing.assert_array_equal(got, expected)

    def test_patch_grid_variants_share_one_distance_pass(self):
        rng = np.random.default_rng(2113)
        n = 40
        features = rng.normal(size=(n, 225, 896)).astype(np.float32)
        starts = np.arange(n, dtype=np.int64) * 60
        refs = np.arange(n, dtype=np.int64)
        distance_bank = rng.random((n, 225, n), dtype=np.float32)
        raw_scores = np.linspace(0, 1, n, dtype=np.float32)
        calls = []

        def fake_distances(_features, ref_ids, *, query_ids=None, **_kwargs):
            qids = np.arange(n) if query_ids is None else np.asarray(query_ids)
            calls.append(qids.copy())
            return distance_bank[qids][:, :, np.asarray(ref_ids)]

        schemes = ("B0", "R1a", "R1b-x30", "R1b-k3", "R2")
        with mock.patch.object(s7, "patch_distance_matrix", side_effect=fake_distances):
            variants = s7.score_patch_grid_variants(
                features,
                starts,
                refs,
                schemes=schemes,
                raw_x30_window_scores=raw_scores,
                query_batch=4,
                ref_batch=7,
            )
        self.assertEqual(len(calls), 1)
        self.assertEqual(set(variants), set(schemes))
        for scheme in schemes:
            kwargs = (
                {"raw_x30_window_scores": raw_scores}
                if scheme == "R2" else {}
            )
            with mock.patch.object(
                s7, "patch_distance_matrix", side_effect=fake_distances
            ):
                individual = s7.score_patch_grid(
                    features, starts, refs, scheme=scheme,
                    query_batch=4, ref_batch=7, **kwargs,
                )
            np.testing.assert_array_equal(variants[scheme], individual)

        calls.clear()
        specifications = stream_scores.preregistered_reference_variants()
        with mock.patch.object(
            s7, "patch_distance_matrix", side_effect=fake_distances
        ):
            streamed = s7.score_patch_grid_variant_specs(
                features,
                starts,
                refs,
                variant_specs=specifications,
                raw_x30_window_scores=raw_scores,
                query_batch=4,
                ref_batch=7,
            )
        self.assertEqual(len(calls), 2)  # 40 queries in two bounded chunks
        self.assertEqual(set(streamed), set(specifications))
        for scheme, arm in (
            ("B0", "B0"),
            ("R1a", "R1a"),
            ("R1b-x30", "R1b-x30"),
            ("R1b-k3", "R1b-k3"),
            ("R2", "R2"),
        ):
            np.testing.assert_array_equal(streamed[arm], variants[scheme])

    def test_variant_query_chunk_is_aligned_for_nonstandard_query_batch(self):
        n = 40
        features = np.zeros((n, 225, 8), dtype=np.float32)
        starts = np.arange(n, dtype=np.int64) * 60
        refs = np.arange(n, dtype=np.int64)
        calls = []

        def fake_distances(_features, ref_ids, *, query_ids=None, **_kwargs):
            qids = np.arange(n) if query_ids is None else np.asarray(query_ids)
            calls.append(qids.copy())
            return np.ones((len(qids), 225, len(ref_ids)), dtype=np.float32)

        with mock.patch.object(
            s7, "patch_distance_matrix", side_effect=fake_distances
        ):
            s7.score_patch_grid_variant_specs(
                features,
                starts,
                refs,
                variant_specs={"B0": {"scheme": "B0"}},
                raw_x30_window_scores=np.zeros(n, dtype=np.float32),
                query_batch=6,
            )
        self.assertEqual([len(call) for call in calls], [30, 10])
        self.assertTrue(all(len(call) % 6 == 0 for call in calls[:-1]))

    def test_query_batch_48_default_and_quota_chunk_bound(self):
        estimate = stream_scores.visual_query_chunk_memory_estimate(
            total_gpu_bytes=80 << 30,
            memory_fraction=0.25,
            n_views=9000,
            n_references=1500,
            query_batch=48,
            ref_batch=128,
        )
        self.assertGreaterEqual(estimate["max_query_chunk_views"], 48)
        self.assertEqual(estimate["max_query_chunk_views"] % 48, 0)
        self.assertLessEqual(
            estimate["max_query_chunk_views"],
            ((9000 + 47) // 48) * 48,
        )
        self.assertEqual(estimate["memory_fraction"], 0.25)
        with self.assertRaisesRegex(ValueError, "integer multiple"):
            stream_scores.score_variant_grid_chunks(
                np.zeros((48, 225, 2), dtype=np.float32),
                np.arange(48, dtype=np.int64),
                np.arange(48, dtype=np.int64),
                variant_specs={"B0": {"scheme": "B0"}},
                raw_x30_window_scores=np.zeros(48, dtype=np.float32),
                store=stream_scores.VisualScoreChunkStore(
                    Path(tempfile.gettempdir()) / "unused-s7-test",
                    input_sha256="a" * 64,
                    program_sha256="b" * 64,
                    chunk_views=32,
                ),
                scale="test",
                query_batch=48,
                ref_batch=8,
                device="cpu",
                query_chunk_views=32,
            )

    def test_checkpoint_chunk_packs_all_visual_arms_in_one_archive(self):
        n_views = 4
        features = np.arange(
            n_views * 225 * 3, dtype=np.float32
        ).reshape(n_views, 225, 3)
        starts = np.arange(n_views, dtype=np.int64) * 60
        references = np.arange(n_views, dtype=np.int64)
        specs = stream_scores.preregistered_reference_variants()
        with tempfile.TemporaryDirectory() as work:
            store = stream_scores.VisualScoreChunkStore(
                Path(work),
                input_sha256="e" * 64,
                program_sha256="f" * 64,
                chunk_views=4,
            )
            stream_scores.score_variant_grid_chunks(
                features,
                starts,
                references,
                variant_specs=specs,
                raw_x30_window_scores=np.zeros(n_views, dtype=np.float32),
                store=store,
                scale="pcw_k1",
                query_batch=4,
                ref_batch=2,
                device="cpu",
                query_chunk_views=4,
            )
            chunks = list(Path(work).rglob("*.npz"))
            self.assertEqual(len(chunks), 1)
            self.assertEqual(list(Path(work).rglob("*.json")), [])
            self.assertEqual(list(Path(work).rglob("*.npy")), [])
            arrays, metadata = store.read_chunk("pcw_k1", 0, 4)
            self.assertEqual(set(arrays), set(specs))
            self.assertEqual(set(metadata["arms"]), set(specs))
            self.assertTrue(metadata["chunk_sha256"])
            self.assertEqual(list(Path(work).rglob("*.tmp*")), [])

    def test_visual_query_checkpoints_resume_twice_bitwise_at_90k(self):
        n_views = 1 + (90_000 - 240) // 60
        self.assertEqual(n_views, 1497)
        rng = np.random.default_rng(20261210)
        features = rng.normal(size=(n_views, 4, 4)).astype(np.float32)
        starts = np.arange(n_views, dtype=np.int64) * 60
        refs = np.arange(0, n_views, 64, dtype=np.int64)
        raw_scores = rng.normal(size=n_views).astype(np.float32)
        specs = stream_scores.preregistered_reference_variants()
        chunk_views = 32
        boundaries = np.arange(
            chunk_views * 3,
            n_views - chunk_views,
            chunk_views,
        )
        stop_points = sorted(
            int(value)
            for value in rng.choice(boundaries, size=2, replace=False)
        )
        input_sha = stream_scores._canonical_sha256({
            "synthetic_tokens": stream_scores.sha256_array(features),
            "starts": stream_scores.sha256_array(starts),
            "raw_scores": stream_scores.sha256_array(raw_scores),
            "series_length": 90_000,
        })
        program_sha = "a" * 64

        def run(root, stop_at=None):
            store = stream_scores.VisualScoreChunkStore(
                root,
                input_sha256=input_sha,
                program_sha256=program_sha,
                chunk_views=chunk_views,
            )
            last_committed = {"stop": None}

            def pause_requested():
                if stop_at is not None and last_committed["stop"] == stop_at:
                    return "synthetic interruption"
                return None

            def on_chunk(event):
                if event["stage"] == "checkpoint_committed":
                    last_committed["stop"] = int(event["query_stop"])

            stream_scores.score_variant_grid_chunks(
                features,
                starts,
                refs,
                variant_specs=specs,
                raw_x30_window_scores=raw_scores,
                store=store,
                scale="pcw_k1",
                query_batch=4,
                ref_batch=8,
                device="cpu",
                query_chunk_views=chunk_views,
                pause_requested=pause_requested,
                chunk_callback=on_chunk,
            )
            return store

        with tempfile.TemporaryDirectory() as work:
            resume_root = Path(work) / "resume"
            uninterrupted_root = Path(work) / "uninterrupted"
            for stop_at in stop_points:
                with self.assertRaises(stream_scores.ScoreCheckpointPause):
                    run(resume_root, stop_at=stop_at)
            resumed = run(resume_root)
            uninterrupted = run(uninterrupted_root)
            representative = "R1b-x30"
            resumed_grid = stream_scores.load_checkpointed_grid(
                resumed,
                scale="pcw_k1",
                arm=representative,
                n_views=n_views,
                query_chunk_views=chunk_views,
                n_patches=4,
            )
            complete_grid = stream_scores.load_checkpointed_grid(
                uninterrupted,
                scale="pcw_k1",
                arm=representative,
                n_views=n_views,
                query_chunk_views=chunk_views,
                n_patches=4,
            )
            np.testing.assert_array_equal(resumed_grid, complete_grid)
            if importlib.util.find_spec("torch") is not None:
                harness = (
                    Path(__file__).resolve().parents[3]
                    / "stage4"
                    / "harness"
                )
                resumed_points = s7.patch_grids_to_official_points(
                    resumed_grid,
                    starts,
                    90_000,
                    harness,
                    device="cpu",
                )
                complete_points = s7.patch_grids_to_official_points(
                    complete_grid,
                    starts,
                    90_000,
                    harness,
                    device="cpu",
                )
            else:
                # The local lightweight environment omits PyTorch; this still
                # compares the final deterministic per-query reduction.
                resumed_points = resumed_grid.mean(axis=1, dtype=np.float32)
                complete_points = complete_grid.mean(axis=1, dtype=np.float32)
            np.testing.assert_array_equal(resumed_points, complete_points)
            self.assertEqual(
                resumed_points.tobytes(),
                complete_points.tobytes(),
            )

    def test_corrupt_visual_query_chunk_is_rejected_and_recomputed(self):
        n_views = 64
        rng = np.random.default_rng(711)
        features = rng.normal(size=(n_views, 4, 3)).astype(np.float32)
        starts = np.arange(n_views, dtype=np.int64) * 60
        refs = np.arange(n_views, dtype=np.int64)
        raw_scores = rng.normal(size=n_views).astype(np.float32)
        specs = {"B0": {"scheme": "B0"}}
        input_sha = "b" * 64
        program_sha = "c" * 64
        calls = []
        original = s7.score_patch_grid_variant_specs

        def record_calls(*args, **kwargs):
            calls.append((kwargs["query_start"], kwargs["query_stop"]))
            return original(*args, **kwargs)

        with tempfile.TemporaryDirectory() as work:
            root = Path(work) / "chunks"

            def run():
                store = stream_scores.VisualScoreChunkStore(
                    root,
                    input_sha256=input_sha,
                    program_sha256=program_sha,
                    chunk_views=32,
                )
                stream_scores.score_variant_grid_chunks(
                    features,
                    starts,
                    refs,
                    variant_specs=specs,
                    raw_x30_window_scores=raw_scores,
                    store=store,
                    scale="pcw_k1",
                    query_batch=4,
                    ref_batch=8,
                    device="cpu",
                    query_chunk_views=32,
                )
                return store

            with mock.patch.object(
                s7, "score_patch_grid_variant_specs", side_effect=record_calls
            ):
                first = run()
                saved = first._paths("pcw_k1", 0, 32)
                saved.write_bytes(saved.read_bytes()[:-64])
                calls.clear()
                repaired = run()
            self.assertEqual(calls, [(0, 32)])
            self.assertTrue(any(
                row["scale"] == "pcw_k1" and row["query_start"] == 0
                for row in repaired.rejections
            ))
            rebuilt, metadata = repaired.read("pcw_k1", "B0", 0, 32)
            self.assertIsNotNone(rebuilt)
            self.assertEqual(metadata["array_sha256"], stream_scores.sha256_array(rebuilt))
            rebuilt_arrays, chunk_metadata = repaired.read_chunk(
                "pcw_k1", 0, 32
            )
            self.assertEqual(rebuilt_arrays["B0"].shape, (32, 4))
            self.assertEqual(chunk_metadata["input_sha256"], input_sha)
            self.assertEqual(chunk_metadata["program_sha256"], program_sha)
            self.assertEqual(chunk_metadata["query_start"], 0)
            self.assertEqual(chunk_metadata["query_stop"], 32)

    def test_streamed_point_score_store_real_token_shape_and_no_tokens_or_metrics(self):
        rng = np.random.default_rng(20271210)
        n_views = 24
        series_length = 240 + (n_views - 1) * 60
        tokens = rng.normal(size=(n_views, 225, 896)).astype(np.float32)
        starts = np.arange(n_views, dtype=np.int64) * 60

        def fake_grid_variants(features, _starts, _refs, *, variant_specs, **kw):
            start = int(kw.get("query_start", 0))
            stop = int(kw.get("query_stop", n_views))
            return {
                name: np.full(
                    (stop - start, features.shape[1]),
                    index / 20.0,
                    dtype=np.float32,
                )
                for index, name in enumerate(variant_specs)
            }

        def fake_points(grid, _starts, length, _harness, **_kw):
            return np.full(length, float(grid[0, 0]), dtype=np.float32)

        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            with (
                mock.patch.object(
                    s7, "score_patch_grid",
                    return_value=np.zeros((n_views, 225), dtype=np.float32),
                ),
                mock.patch.object(
                    s7, "fit_pcw_official",
                    side_effect=lambda values, **_kw: np.asarray(
                        values, dtype=np.float32
                    ),
                ),
                mock.patch.object(
                    s7, "score_patch_grid_variant_specs",
                    side_effect=fake_grid_variants,
                ),
                mock.patch.object(
                    s7, "patch_grids_to_official_points",
                    side_effect=fake_points,
                ),
            ):
                metadata = stream_scores.score_preregistered_points(
                    tokens,
                    starts,
                    series_id="real-shape-stream-test",
                    series_length=series_length,
                    image_sha256="a" * 64,
                    score_dir=root / "scores",
                    scratch_dir=root / "tmp",
                    harness_dir=root,
                    query_batch=4,
                    ref_batch=8,
                    device="cpu",
                    provenance={"fixture": "real-token-shape"},
                )
            loaded_meta, b0 = stream_scores.load_score_store(
                root / "scores",
                "real-shape-stream-test",
                expected_image_sha256="a" * 64,
                expected_token_sha256=stream_scores.token_sha256(tokens),
            )
            score_directory = stream_scores.score_store_dir(
                root / "scores", "real-shape-stream-test"
            )
            self.assertEqual(metadata["n_point_score_arms"], 48)
            self.assertEqual(len(metadata["grid_sha256_by_variant_and_scale"]), 48)
            self.assertEqual(
                len(metadata["per_visual_arm_gpu_seconds"]), 48
            )
            self.assertIn("pcw_k1_seconds", metadata["timing_seconds"])
            self.assertEqual(
                metadata["visual_checkpointing"]["n_chunk_records"],
                6 * (1 + 4),
            )
            self.assertEqual(
                metadata["visual_checkpointing"]["n_arm_chunk_records"],
                6 * (1 + 48),
            )
            self.assertEqual(
                metadata["visual_checkpointing"]["query_batch"], 4
            )
            self.assertEqual(
                metadata["visual_checkpointing"][
                    "query_chunk_alignment_multiple"
                ],
                1,
            )
            self.assertEqual(b0.dtype, np.float32)
            self.assertEqual(b0.shape, (series_length,))
            self.assertEqual(loaded_meta["official_metrics_computed"], False)
            self.assertTrue(
                (score_directory / "visual_checkpoint_manifest.json").is_file()
            )
            self.assertNotIn("metrics", loaded_meta)
            files = list(score_directory.iterdir())
            self.assertEqual(sum(path.suffix == ".npy" for path in files), 48)
            self.assertEqual(sum(path.name == "meta.json" for path in files), 1)
            matched_visual, visual_meta = stream_encoder._visual_layer_complete(
                root / "scores",
                "real-shape-stream-test",
                image_sha256="a" * 64,
                provenance={"fixture": "real-token-shape"},
            )
            self.assertTrue(matched_visual)
            self.assertEqual(
                visual_meta["expert_scores_present"], False
            )
            mismatch, _mismatch_meta = stream_encoder._visual_layer_complete(
                root / "scores",
                "real-shape-stream-test",
                image_sha256="a" * 64,
                provenance={"fixture": "different-input"},
            )
            self.assertFalse(mismatch)
            expert_points = np.linspace(
                1, 0, series_length, dtype=np.float32
            )
            with (
                mock.patch.object(
                    s7,
                    "h1_matrix_profile_score",
                    return_value=(None, {"gate_open": False}),
                ) as h1,
                mock.patch.object(
                    s7,
                    "official_hydra_score",
                    return_value=(expert_points, {"all_finite": True}),
                ) as h2,
            ):
                completed_meta = stream_encoder._append_expert_scores(
                    np.arange(series_length, dtype=np.float64),
                    series_id="real-shape-stream-test",
                    args=SimpleNamespace(
                        score_dir=root / "scores",
                        hydra_repo=root,
                    ),
                    period_acf_fn=lambda _x: 10,
                    expert_provenance={
                        "host": "spark-3994",
                        "hydra_available": True,
                    },
                )
            h1.assert_called_once()
            h2.assert_called_once()
            completed_meta, _completed_b0 = stream_scores.load_score_store(
                root / "scores", "real-shape-stream-test",
                require_expert_scores=True,
            )
            before_retry = {
                path.name: path.read_bytes()
                for path in sorted(score_directory.iterdir())
                if path.suffix == ".npy" or path.name == "meta.json"
            }
            with mock.patch.object(
                stream_encoder,
                "encode_stream_one",
                side_effect=AssertionError(
                    "GPU resume must skip an H-complete visual store"
                ),
            ) as encode_stream_one:
                already_done, retry_meta, retry_result = (
                    stream_encoder._encode_visual_if_incomplete(
                        root / "scores",
                        "real-shape-stream-test",
                        image_sha256="a" * 64,
                        provenance={"fixture": "real-token-shape"},
                        encode_callback=lambda: stream_encoder.encode_stream_one(
                            None, None
                        ),
                    )
                )
                encode_stream_one.assert_not_called()
            self.assertTrue(already_done)
            self.assertTrue(retry_meta["expert_scores_present"])
            self.assertIsNone(retry_result)
            after_retry = {
                path.name: path.read_bytes()
                for path in sorted(score_directory.iterdir())
                if path.suffix == ".npy" or path.name == "meta.json"
            }
            self.assertEqual(before_retry, after_retry)
            self.assertEqual(
                completed_meta["expert_scores_present"], True
            )
            with mock.patch.object(
                stream_encoder.common,
                "assert_kuo_host",
                return_value="spark-3994",
            ):
                matched_complete, _complete_meta = (
                    stream_encoder._score_store_matches(
                        root / "scores",
                        "real-shape-stream-test",
                        image_sha256="a" * 64,
                        provenance={"fixture": "real-token-shape"},
                    )
                )
            self.assertTrue(matched_complete)
            self.assertEqual(completed_meta["n_point_score_arms"], 338)
            self.assertEqual(
                completed_meta["expert_fusion_weights"], [0.3, 0.5, 0.7]
            )
            self.assertEqual(
                len(list(score_directory.glob("*.npy"))), 338
            )
            self.assertGreaterEqual(
                stream_scores.point_score_storage_upper_bound(series_length),
                338 * series_length * 4,
            )

    def test_visual_layer_complete_ignores_h_and_rejects_invalid_visual_store(self):
        series_id = "visual-layer-gate-synthetic"
        image_sha = "b" * 64
        provenance = {"fixture": "visual-layer-gate"}
        series_length = 8
        visual_names = set(stream_scores.preregistered_reference_variants())
        visual_names.update(
            f"{name}__T7_k{k}"
            for name in stream_scores.preregistered_reference_variants()
            for k in stream_scores.T7_POOL_SENSITIVITY
        )
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            directory = stream_scores.score_store_dir(root, series_id)
            directory.mkdir(parents=True)
            point_scores = {}
            for index, arm in enumerate(sorted(visual_names)):
                values = np.full(series_length, index, dtype=np.float32)
                point_scores[arm] = stream_scores._write_point_score(
                    directory / f"{arm}.npy",
                    values,
                    n_points=series_length,
                )
            metadata = {
                "schema": "s7-streamed-point-scores-v1",
                "status": "complete",
                "id": series_id,
                "series_length": series_length,
                "point_score_dtype": "float32",
                "official_metrics_computed": False,
                "image_sha256": image_sha,
                "provenance": provenance,
                "point_scores": point_scores,
                "per_visual_arm_gpu_seconds": {
                    name: 0.0 for name in visual_names
                },
                "timing_seconds": {},
                "visual_checkpointing": {
                    "schema": "s7-visual-query-chunk-v2",
                    "query_batch": 4,
                    "query_chunk_views": 4,
                    "query_chunk_alignment_multiple": 1,
                    "query_chunk_aligned": True,
                    "manifest_file": "visual_checkpoint_manifest.json",
                    "manifest_sha256": None,
                },
                # Visual completeness must not depend on H metadata/artifacts.
                "expert_scores_present": True,
                "available_experts": ["malformed-on-purpose"],
            }
            checkpoint_manifest = directory / "visual_checkpoint_manifest.json"
            checkpoint_manifest.write_text("{}\n")
            metadata["visual_checkpointing"]["manifest_sha256"] = (
                __import__("hashlib").sha256(
                    checkpoint_manifest.read_bytes()
                ).hexdigest()
            )
            meta_path = directory / "meta.json"

            def check(*, metadata_override=None, image=image_sha, source=provenance):
                meta_path.write_text(json.dumps(
                    metadata if metadata_override is None else metadata_override
                ))
                return stream_encoder._visual_layer_complete(
                    root,
                    series_id,
                    image_sha256=image,
                    provenance=source,
                )

            complete, _meta = check()
            self.assertTrue(complete)
            self.assertFalse(check(image="c" * 64)[0])
            self.assertFalse(check(source={"fixture": "stale"})[0])

            missing_arm = copy.deepcopy(metadata)
            missing_arm["point_scores"].pop("B0")
            self.assertFalse(check(metadata_override=missing_arm)[0])

            b0_path = directory / point_scores["B0"]["file"]
            original_b0 = b0_path.read_bytes()
            try:
                corrupt_variants = (
                    np.full(series_length, -1, dtype=np.float32),
                    np.zeros(series_length, dtype=np.float64),
                    np.zeros(series_length + 1, dtype=np.float32),
                )
                for corrupt in corrupt_variants:
                    with b0_path.open("wb") as stream:
                        np.save(stream, corrupt, allow_pickle=False)
                    self.assertFalse(check()[0])
            finally:
                b0_path.write_bytes(original_b0)

            with_metrics = copy.deepcopy(metadata)
            with_metrics["metrics"] = {"forbidden": 1}
            self.assertFalse(check(metadata_override=with_metrics)[0])

    def test_official_metric_guard_allows_only_b0_parity(self):
        s7.assert_official_metric_allowed("b0_parity", "B0")
        for scope, arm in (
            ("selection", "B0"),
            ("b0_parity", "R1a"),
            ("b0_parity", "B0__T7_k3"),
        ):
            with self.assertRaisesRegex(PermissionError, "locked to B0"):
                s7.assert_official_metric_allowed(scope, arm)
        with self.assertRaisesRegex(PermissionError, "until R10"):
            s7_runner.run(object())

    def test_h_fusion_sensitivity_is_point_score_only(self):
        visual = np.linspace(0, 1, 32, dtype=np.float32)
        expert = np.linspace(1, 0, 32, dtype=np.float32)
        fused = stream_scores.fuse_expert_sensitivity_points(
            {"B0": visual}, {"H1": expert}
        )
        self.assertEqual(
            set(fused),
            {"B0__H1_fusion_w30", "B0__H1_fusion_w50", "B0__H1_fusion_w70"},
        )
        self.assertTrue(all(value.dtype == np.float32 for value in fused.values()))
        self.assertTrue(all(value.shape == visual.shape for value in fused.values()))

    def test_h2_unavailable_is_recorded_without_fabricated_scores(self):
        sid = "h2-unavailable-score-store"
        length = 32
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            directory = stream_scores.score_store_dir(root, sid)
            directory.mkdir(parents=True)
            point_scores = {}
            visual_names = set(stream_scores.preregistered_reference_variants())
            visual_names.update(
                f"{name}__T7_k{k}"
                for name in stream_scores.preregistered_reference_variants()
                for k in stream_scores.T7_POOL_SENSITIVITY
            )
            for index, arm in enumerate(sorted(visual_names)):
                values = np.full(length, index / 100.0, dtype=np.float32)
                point_scores[arm] = stream_scores._write_point_score(
                    directory / f"{arm}.npy", values, n_points=length
                )
            (directory / "meta.json").write_text(json.dumps({
                "schema": "s7-streamed-point-scores-v1",
                "status": "complete",
                "id": sid,
                "series_length": length,
                "point_scores": point_scores,
                "expert_scores_present": False,
                "official_metrics_computed": False,
                "point_score_dtype": "float32",
            }))
            metadata = stream_scores.append_expert_point_scores(
                root,
                sid,
                expert_points={"H1": None, "H2": None},
                expert_gate_info={
                    "H1": {"gate_open": False},
                    "H2": {"status": "unavailable", "reason": "missing source"},
                },
            )
            checked, _b0 = stream_scores.load_score_store(
                root, sid, require_expert_scores=True
            )
        self.assertEqual(metadata["n_point_score_arms"], 193)
        self.assertEqual(metadata["available_experts"], ["H1"])
        self.assertEqual(metadata["expert_availability"]["H2"], "unavailable")
        self.assertNotIn("H2", checked["point_scores"])
        self.assertFalse(any("__H2_fusion_" in name for name in checked["point_scores"]))

    def test_cpu_hydra_unavailability_is_global_and_does_not_need_slot_deadline(self):
        x = np.arange(64, dtype=np.float64)
        unavailable = {
            "available": False,
            "reason": "HYDRA import unavailable on this host",
        }
        expected_meta = {"status": "saved"}
        with (
            mock.patch.object(
                s7,
                "h1_matrix_profile_score",
                return_value=(None, {"gate_open": False}),
            ),
            mock.patch.object(
                s7, "official_hydra_score",
                side_effect=AssertionError("unavailable H2 must not run"),
            ),
            mock.patch.object(
                stream_encoder,
                "append_expert_point_scores",
                return_value=expected_meta,
            ) as append,
        ):
            result = stream_encoder._append_expert_scores(
                x,
                series_id="cpu-h-only",
                args=SimpleNamespace(
                    score_dir=Path("unused"),
                    hydra_repo=Path("unused"),
                ),
                period_acf_fn=lambda _values: 8,
                expert_provenance={"host": "spark-3994"},
                hydra_status=unavailable,
            )
        self.assertIs(result, expected_meta)
        append.assert_called_once()
        kwargs = append.call_args.kwargs
        self.assertIsNone(kwargs["expert_points"]["H2"])
        self.assertEqual(
            kwargs["expert_gate_info"]["H2"],
            {
                "status": "unavailable",
                "reason": "HYDRA import unavailable on this host",
            },
        )
        self.assertEqual(
            kwargs["expert_provenance"]["host"], "spark-3994"
        )

    def test_score_visual_component_official_path_real_shape(self):
        rng = np.random.default_rng(721)
        n = 40
        tokens = rng.normal(size=(n, 225, 896)).astype(np.float32)
        starts = np.arange(n, dtype=np.int64) * 60
        refs = np.arange(n, dtype=np.int64)
        distance_bank = rng.random((n, 225, n), dtype=np.float32)

        def fake_distances(features, ref_ids, *, query_ids=None, **_kwargs):
            qids = np.arange(len(features)) if query_ids is None else np.asarray(query_ids)
            return distance_bank[qids][:, :features.shape[1], :][
                :, :, np.asarray(ref_ids)
            ]

        def fake_readout(grids, _starts, length, _harness_dir, **_kwargs):
            values = np.asarray(grids).mean(axis=1)
            return np.resize(values, length).astype(np.float32)

        with (
            mock.patch.object(s7, "patch_distance_matrix", side_effect=fake_distances),
            mock.patch.object(s7, "patch_grids_to_official_points", side_effect=fake_readout),
            tempfile.TemporaryDirectory() as work,
        ):
            for reference, use_t7 in (
                (None, False),
                (None, True),
                ("R1a", False),
                ("R1b-x30", False),
                ("R1b-k3", False),
                ("R2", False),
            ):
                score = s7.score_visual_component(
                    tokens, starts, refs, series_length=2600,
                    reference_component=reference, use_t7=use_t7,
                    harness_dir=Path(work), device="cpu",
                    raw_x30_window_scores=np.arange(n, dtype=np.float32),
                    scratch_dir=Path(work) / f"{reference}-{use_t7}",
                )
                self.assertEqual(score.shape, (2600,))
                self.assertTrue(np.isfinite(score).all())

    @unittest.skipUnless(
        importlib.util.find_spec("torch") is not None,
        "PyTorch is not installed",
    )
    def test_s4_point_readout_adapter_matches_reference_path(self):
        import torch
        import torch.nn.functional as F

        harness = (
            Path(__file__).resolve().parents[5]
            / "research/core_synthesis_2026_12_02/stage4/harness"
        )
        sys.path.insert(0, str(harness))
        import s4_vit4ts

        rng = np.random.default_rng(718)
        starts = np.array([0, 60, 120, 180], dtype=np.int64)
        grids = rng.random((len(starts), 225), dtype=np.float32)
        length = 420
        actual = s7.patch_grids_to_official_points(
            grids, starts, length, harness, device="cpu"
        )
        image = F.interpolate(
            torch.from_numpy(grids.reshape(-1, 15, 15)).unsqueeze(1),
            size=(240, 240),
            mode="bilinear",
        ).squeeze(1)
        expected_views = s4_vit4ts.view_reduce(image, torch, F).numpy()
        stitched = s4_vit4ts.stitch_vectors(expected_views, starts, length)
        expected = s4_vit4ts.align_upstream(
            None, stitched, length, len(starts)
        ).astype(np.float32)
        self.assertEqual(actual.dtype, np.float32)
        np.testing.assert_array_equal(actual, expected)

    @unittest.skipUnless(
        importlib.util.find_spec("torch") is not None,
        "PyTorch is not installed",
    )
    def test_cuda_distance_matches_cpu_with_non_query_references(self):
        import torch

        if not torch.cuda.is_available():
            self.skipTest("CUDA is not available")
        rng = np.random.default_rng(901)
        tokens = rng.normal(size=(8, 225, 896)).astype(np.float32)
        query_ids = np.array([6, 7], dtype=np.int64)
        ref_ids = np.array([0, 1, 2], dtype=np.int64)
        cpu = s7.patch_distance_matrix(
            tokens, ref_ids, query_ids=query_ids,
            query_batch=1, ref_batch=2, device="cpu",
        )
        gpu = s7.patch_distance_matrix(
            tokens, ref_ids, query_ids=query_ids,
            query_batch=1, ref_batch=2, device="cuda",
        )
        np.testing.assert_allclose(gpu, cpu, rtol=2e-5, atol=2e-5)
        ref_bank = torch.as_tensor(
            tokens[ref_ids], dtype=torch.float32, device="cuda"
        )
        ref_bank = ref_bank / ref_bank.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        gpu_preloaded = s7.patch_distance_matrix(
            tokens,
            ref_ids,
            query_ids=query_ids,
            query_batch=1,
            ref_batch=2,
            device="cuda",
            normalized_reference_bank=ref_bank,
        )
        np.testing.assert_array_equal(gpu_preloaded, gpu)

    def test_fail_closed_common_exclusion_and_two_percent_limit(self):
        records = [
            {"id": f"s{i}", "group_id": f"g{i}", "stratum": "UCR"}
            for i in range(100)
        ]
        good = {row["id"]: {"VUS-PR": 0.5, "metric_status": "ok"} for row in records}
        bad = dict(good)
        bad["s1"] = {
            "VUS-PR": np.nan,
            "metric_status": "undefined_no_positive_events",
        }
        retained, excluded = s7.fail_closed_common_cohort(
            records, {"B0": good, "R1": bad}
        )
        self.assertEqual(len(retained), 99)
        self.assertEqual(excluded[0]["id"], "s1")
        too_many = dict(bad)
        too_many["s2"] = {"VUS-PR": np.nan, "metric_status": "official_error"}
        too_many["s3"] = {"VUS-PR": np.nan, "metric_status": "official_error"}
        with self.assertRaisesRegex(RuntimeError, "fail-closed exclusion limit"):
            s7.fail_closed_common_cohort(
                records, {"B0": good, "R1": too_many}
            )

    def test_official_metric_callback_preserves_failure_status(self):
        sys.path.insert(
            0,
            str(
                Path(__file__).resolve().parents[5]
                / "research/core_synthesis_2026_12_02/stage4/harness"
            ),
        )
        import hashlib
        import s4_metrics

        sid = "metric-status-series"
        with tempfile.TemporaryDirectory() as work:
            data_dir = Path(work)
            key = hashlib.sha256(sid.encode()).hexdigest()[:24]
            np.savez(
                data_dir / f"{key}.npz",
                id=np.asarray(sid),
                x=np.arange(2400, dtype=np.float64),
                label=np.r_[np.zeros(1200, dtype=np.uint8), np.ones(1200, dtype=np.uint8)],
            )
            evaluator = s7.official_metric_fn(
                data_dir,
                {
                    sid: {
                        "dataset": "TSB-AD-U",
                        "family": "TSB",
                        "train_end": 1200,
                    }
                },
                expected_b0_score_sha256={
                    sid: hashlib.sha256(
                        np.zeros(2400, dtype=np.float32).view(np.uint8)
                    ).hexdigest()
                },
                harness_dir=Path(s4_metrics.__file__).parent,
                metric_scope="b0_parity",
                method_name="M5_test",
            )
            with self.assertRaisesRegex(PermissionError, "does not match stored B0"):
                evaluator(sid, np.ones(2400, dtype=np.float32), arm="B0")
            with mock.patch.object(
                s4_metrics,
                "evaluate_one",
                return_value=[
                    {
                        "method": "M5_test", "scope": "whole_series",
                        "metric": "official_error", "value": "fixture error",
                    },
                    {
                        "method": "M5_test", "scope": "whole_series",
                        "metric": "VUS-PR", "value": np.nan,
                    },
                ],
            ):
                failed = evaluator(
                    sid, np.zeros(2400, dtype=np.float32), arm="B0"
                )
            self.assertEqual(failed["metric_status"], "official_error")
            self.assertIn("fixture error", failed["official_error"])

    def test_final_selection_uses_amendment_fold_zero(self):
        with mock.patch.object(s7, "nested_select", return_value={"fold": 0}) as select:
            got = s7.select_final_combination(
                [], lambda *_: np.empty(0), lambda *_: {},
                lambda *_: None, hydra_available=False,
            )
        self.assertEqual(got["fold"], 0)
        self.assertEqual(select.call_args.kwargs["fold"], 0)

    def test_r2_empty_reference_input_fails_closed(self):
        features = np.zeros((2, 225, 896), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "nonempty"):
            s7.score_patch_grid(
                features,
                np.array([0, 60]),
                np.array([], dtype=np.int64),
                scheme="R2",
                raw_x30_window_scores=np.zeros(2, dtype=np.float32),
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)


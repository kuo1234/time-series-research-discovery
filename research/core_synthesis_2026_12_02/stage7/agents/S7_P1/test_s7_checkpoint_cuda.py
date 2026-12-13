#!/usr/bin/env python3
"""CUDA checkpoint regressions using S4 token and query-batch shapes."""
from __future__ import annotations

import importlib.util
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np

import encode_s7_tokens as common
import s7_p1 as s7
import s7_streaming_scores as stream_scores


HAS_CUDA = False
if importlib.util.find_spec("torch") is not None:
    import torch as _torch

    HAS_CUDA = bool(_torch.cuda.is_available())


@unittest.skipUnless(HAS_CUDA, "requires a CUDA-capable S4 host")
class S7CheckpointCudaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        torch.cuda.set_per_process_memory_fraction(common.MEMORY_FRACTION)

    @staticmethod
    def make_tokens(n_views: int = 96) -> tuple[np.ndarray, np.ndarray, int]:
        rng = np.random.default_rng(20261210)
        tokens = rng.normal(
            size=(n_views, 225, 896)
        ).astype(np.float32)
        starts = np.arange(n_views, dtype=np.int64) * 60
        return tokens, starts, 240 + 60 * (n_views - 1)

    @staticmethod
    def harness_dir() -> Path:
        return Path(__file__).resolve().parents[3] / "stage4" / "harness"

    def run_complete_score(
        self,
        tokens: np.ndarray,
        starts: np.ndarray,
        series_length: int,
        score_dir: Path,
        *,
        pause_after_first_visual_chunk: bool = False,
        provenance: dict | None = None,
    ) -> dict:
        import torch

        stop = threading.Event()
        estimate = stream_scores.visual_query_chunk_memory_estimate(
            total_gpu_bytes=int(torch.cuda.get_device_properties(0).total_memory),
            memory_fraction=common.MEMORY_FRACTION,
            n_views=len(tokens),
            n_references=len(s7.reference_ids(len(tokens))),
            query_batch=48,
            ref_batch=512,
        )

        def pause_requested():
            return "CUDA checkpoint test interruption" if stop.is_set() else None

        def timing_callback(event):
            if (
                pause_after_first_visual_chunk
                and event.get("stage") == "checkpoint_committed"
                and event.get("scale") == "pcw_k1"
            ):
                stop.set()

        return stream_scores.score_preregistered_points(
            tokens,
            starts,
            series_id="cuda-real-shape-checkpoint",
            series_length=series_length,
            image_sha256="a" * 64,
            score_dir=score_dir,
            scratch_dir=score_dir / "scratch",
            harness_dir=self.harness_dir(),
            query_batch=48,
            ref_batch=512,
            device="cuda",
            provenance={
                "memory_fraction": common.MEMORY_FRACTION,
                **dict(provenance or {}),
            },
            # None exercises the one-S4-batch default.
            query_chunk_views=None,
            pause_requested=pause_requested,
            timing_callback=timing_callback,
            query_chunk_memory_estimate=estimate,
        )

    def test_query_batch_48_stop_resume_is_bitwise_equal_for_all_point_arms(self):
        import torch

        tokens, starts, series_length = self.make_tokens(96)
        estimate = stream_scores.visual_query_chunk_memory_estimate(
            total_gpu_bytes=int(torch.cuda.get_device_properties(0).total_memory),
            memory_fraction=common.MEMORY_FRACTION,
            n_views=len(tokens),
            n_references=len(s7.reference_ids(len(tokens))),
            query_batch=48,
            ref_batch=512,
        )
        self.assertGreaterEqual(estimate["max_query_chunk_views"], 48)
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            baseline_dir = root / "baseline"
            resumed_dir = root / "resumed"
            self.run_complete_score(
                tokens, starts, series_length, baseline_dir
            )
            with self.assertRaises(stream_scores.ScoreCheckpointPause):
                self.run_complete_score(
                    tokens,
                    starts,
                    series_length,
                    resumed_dir,
                    pause_after_first_visual_chunk=True,
                )
            partial_root = (
                stream_scores.score_store_dir(
                    resumed_dir, "cuda-real-shape-checkpoint"
                )
                / "visual_checkpoints"
            )
            self.assertTrue(any(partial_root.rglob("*.npz")))
            self.assertEqual(list(partial_root.rglob("*.tmp*")), [])
            resumed_meta = self.run_complete_score(
                tokens, starts, series_length, resumed_dir
            )
            self.assertEqual(
                resumed_meta["visual_checkpointing"][
                    "query_chunk_views"
                ],
                48,
            )
            self.assertEqual(
                resumed_meta["visual_checkpointing"]["query_batch"], 48
            )
            self.assertTrue(
                resumed_meta["visual_checkpointing"]["query_chunk_aligned"]
            )
            self.assertEqual(
                resumed_meta["visual_checkpointing"][
                    "n_rejected_chunks_recomputed"
                ],
                0,
            )
            baseline_scores = stream_scores.score_store_dir(
                baseline_dir, "cuda-real-shape-checkpoint"
            )
            resumed_scores = stream_scores.score_store_dir(
                resumed_dir, "cuda-real-shape-checkpoint"
            )
            baseline_files = sorted(baseline_scores.glob("*.npy"))
            resumed_files = sorted(resumed_scores.glob("*.npy"))
            self.assertEqual(
                [path.name for path in baseline_files],
                [path.name for path in resumed_files],
            )
            self.assertEqual(len(baseline_files), 48)
            for baseline_path, resumed_path in zip(
                baseline_files, resumed_files
            ):
                with self.subTest(arm=baseline_path.stem):
                    baseline = np.load(baseline_path, allow_pickle=False)
                    resumed = np.load(resumed_path, allow_pickle=False)
                    self.assertEqual(baseline.dtype, np.float32)
                    self.assertEqual(baseline.tobytes(), resumed.tobytes())

    def test_real_shape_cuda_chunk_rejects_program_input_and_quota_fingerprints(self):
        tokens, starts, _series_length = self.make_tokens(48)
        features = s7.normalize_features(tokens)
        references = np.arange(48, dtype=np.int64)
        raw = np.zeros(48, dtype=np.float32)
        input_sha = stream_scores._canonical_sha256({
            "token_sha256": stream_scores.token_sha256(tokens),
            "memory_fraction": common.MEMORY_FRACTION,
        })
        with tempfile.TemporaryDirectory() as work:
            root = Path(work) / "visual_checkpoints"
            base_store = stream_scores.VisualScoreChunkStore(
                root,
                input_sha256=input_sha,
                program_sha256="1" * 64,
                chunk_views=48,
            )
            stream_scores.score_variant_grid_chunks(
                features,
                starts,
                references,
                variant_specs={"B0": {"scheme": "B0"}},
                raw_x30_window_scores=raw,
                store=base_store,
                scale="pcw_k1",
                query_batch=48,
                ref_batch=512,
                device="cuda",
                query_chunk_views=48,
            )
            for name, changed_input, changed_program in (
                ("program", input_sha, "2" * 64),
                (
                    "input",
                    stream_scores._canonical_sha256({
                        "token_sha256": "changed",
                        "memory_fraction": common.MEMORY_FRACTION,
                    }),
                    "1" * 64,
                ),
                (
                    "quota",
                    stream_scores._canonical_sha256({
                        "token_sha256": stream_scores.token_sha256(tokens),
                        "memory_fraction": 0.24,
                    }),
                    "1" * 64,
                ),
            ):
                with self.subTest(fingerprint=name):
                    changed_store = stream_scores.VisualScoreChunkStore(
                        root,
                        input_sha256=changed_input,
                        program_sha256=changed_program,
                        chunk_views=48,
                    )
                    arrays, metadata = changed_store.read_chunk(
                        "pcw_k1", 0, 48
                    )
                    self.assertIsNone(arrays)
                    self.assertIsNone(metadata)
                    self.assertEqual(len(changed_store.rejections), 1)
            self.assertEqual(list(root.rglob("*.tmp*")), [])

    def test_cuda_stop_commits_one_file_and_releases_only_its_locks(self):
        tokens, starts, _series_length = self.make_tokens(48)
        features = s7.normalize_features(tokens)
        references = np.arange(48, dtype=np.int64)
        stop = threading.Event()
        specs = stream_scores.preregistered_reference_variants()
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            central_root = root / "S4_LEDGER"
            central_root.mkdir()
            central = central_root / "stage4_ledger.jsonl"
            central.write_text("")
            foreign = central_root / "gpu_slot1.lock"
            foreign.mkdir()
            (foreign / "owner").write_text(json.dumps({
                "agent": "S6_W3",
                "host": common.socket.gethostname(),
                "pid": 2_000_000_000,
                "memory_fraction": 0.08,
            }))
            own_lock = common.acquire_shared_gpu_slot(
                central,
                0,
                agent="S7_TEST",
                run_id="cuda-stop",
                max_runtime_seconds=3300,
                memory_fraction=common.MEMORY_FRACTION,
            )
            store = stream_scores.VisualScoreChunkStore(
                root / "score" / "visual_checkpoints",
                input_sha256="c" * 64,
                program_sha256="d" * 64,
                chunk_views=48,
            )

            def pause_requested():
                return "SIGTERM simulation" if stop.is_set() else None

            def on_chunk(event):
                if event.get("stage") == "checkpoint_committed":
                    stop.set()

            try:
                with self.assertRaises(stream_scores.ScoreCheckpointPause):
                    stream_scores.score_variant_grid_chunks(
                        features,
                        starts,
                        references,
                        variant_specs=specs,
                        raw_x30_window_scores=np.zeros(48, dtype=np.float32),
                        store=store,
                        scale="pcw_k1",
                query_batch=48,
                ref_batch=512,
                        device="cuda",
                        query_chunk_views=48,
                        pause_requested=pause_requested,
                        chunk_callback=on_chunk,
                    )
            finally:
                common.release_shared_gpu_slot(own_lock, run_id="cuda-stop")
            chunk_files = list(store.root.rglob("*.npz"))
            self.assertEqual(len(chunk_files), 1)
            self.assertEqual(list(store.root.rglob("*.tmp*")), [])
            loaded, metadata = store.read_chunk("pcw_k1", 0, 48)
            self.assertEqual(set(loaded), set(specs))
            self.assertEqual(metadata["schema"], store.SCHEMA)
            self.assertFalse(own_lock.exists())
            self.assertTrue(foreign.is_dir())


if __name__ == "__main__":
    unittest.main()

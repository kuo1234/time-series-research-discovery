from __future__ import annotations

import json
import hashlib
import tempfile
import types
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

import run_s6_w1
import run_s6_w1c
import run_s6_w1_cross_backbones as run_cross
from prepare_w1c_materials import fixed_view_starts
from s6_analysis import (
    analyze_w1a,
    analyze_w1b,
    fit_method_scale_floor,
    route_from_analyses,
)
from s6_probe_backbones import w1a_effects_from_scores
from s6_scoring import fit_pcw_state, state_sha256

try:
    import torch

    CUDA_AVAILABLE = torch.cuda.is_available()
except Exception:
    torch = None
    CUDA_AVAILABLE = False


def p_only_mean_readout(grid, starts, length, window):
    return np.full(length, float(np.asarray(grid).mean()), dtype=np.float64)


def periodic_series(length=10_000):
    t = np.arange(length, dtype=np.float64)
    return np.sin(t / 11.0) + 0.1 * np.cos(t / 37.0)


class FakeLabEncoder:
    def __init__(self):
        self.bs = 8
        self.device = "cuda"
        self.visual = object()
        self.calls = 0

    def tokens(self, images, layers=(12,)):
        self.calls += 1
        rng = np.random.default_rng(8000 + self.calls)
        values = rng.standard_normal(
            (len(images), 225, 896), dtype=np.float32
        )
        return {12: torch.from_numpy(values).to("cuda")}


def fake_lab_module(encoder=None):
    encoder = encoder or FakeLabEncoder()

    def draw(values):
        scalar = np.uint8(np.clip(np.mean(values) * 127 + 127, 0, 255))
        return np.full((240, 240), scalar, dtype=np.uint8)

    return types.SimpleNamespace(
        enc=lambda: encoder,
        draw=draw,
        own=lambda values: np.asarray(values, dtype=np.float64),
        resample=lambda values: np.resize(np.asarray(values), 240),
        readout=p_only_mean_readout,
        encoder=encoder,
    )


class S6RunnerIntegrationSyntheticTests(unittest.TestCase):
    def setUp(self):
        self.lock_patchers = [
            patch.object(module, "kuo_gpu_slot_guard", side_effect=lambda **_: nullcontext())
            for module in (run_s6_w1, run_s6_w1c, run_cross)
        ]
        for patcher in self.lock_patchers:
            patcher.start()
        self.env_patcher = patch.dict("os.environ", {"S4LAB_DEVICE": "cuda"})
        self.env_patcher.start()

    def tearDown(self):
        self.env_patcher.stop()
        for patcher in reversed(self.lock_patchers):
            patcher.stop()

    def test_w1_runner_orchestrates_two_passes_and_writes_json(self):
        rows = [
            {
                "group_id": f"g{index:02d}",
                "series_id": f"s{index:02d}.csv",
                "material_class": "UCR" if index < 16 else "MULTI",
                "copy_group_index": index,
            }
            for index in range(40)
        ]
        lab = fake_lab_module()
        clean = periodic_series(1740)
        anchors = np.linspace(0.1, 1.1, 11)
        state = (np.zeros((1, 225, 2)), np.zeros(2), np.eye(2))
        diagnostics = {"state_sha256": "synthetic-state"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "materials.csv"
            pd.DataFrame(rows).to_csv(manifest, index=False)
            args = SimpleNamespace(
                materials=manifest,
                data_dir=root,
                output=root / "out",
            )
            with (
                patch.dict("sys.modules", {"lab": lab}),
                patch.object(run_s6_w1, "_load_clean", return_value=clean),
                patch.object(run_s6_w1, "_clear_parity_check", return_value={"pass": True}),
                patch.object(
                    run_s6_w1,
                    "_clean_base_tokens",
                    return_value=(np.zeros((22, 225, 2), dtype=np.float32), {}),
                ),
                patch.object(
                    run_s6_w1,
                    "_method_anchor",
                    return_value=({"scores": anchors.tolist()}, state, diagnostics),
                ) as anchor_call,
                patch.object(run_s6_w1, "_save_state"),
                patch.object(run_s6_w1, "_load_state", return_value=state),
                patch.object(
                    run_s6_w1,
                    "_score_method_group",
                    return_value=([], {"synthetic": True}, {"synthetic": True}),
                ) as score_call,
                patch.object(
                    run_s6_w1,
                    "analyze_w1a",
                    return_value={"synthetic": "w1a"},
                ),
                patch.object(
                    run_s6_w1,
                    "analyze_w1b",
                    return_value={
                        "primary": {"n_groups": 1},
                        "all_applicable": {"n_groups": 1},
                        "quality_pass_groups": 1,
                    },
                ),
                patch.object(
                    run_s6_w1,
                    "route_from_analyses",
                    return_value={"status": "SYNTHETIC_ROUTE"},
                ),
            ):
                report = run_s6_w1.run(args)
            self.assertEqual(anchor_call.call_count, 120)
            self.assertEqual(score_call.call_count, 120)
            self.assertEqual(report["status"], "SCORED")
            saved = json.loads((root / "out" / "S6_W1_scores_analysis.json").read_text())
            self.assertIn("no P5 result files", saved["contract"]["p5_inputs"])
            self.assertEqual(saved["results"]["pcw_k3"]["routing"]["status"], "SYNTHETIC_ROUTE")

    def test_w1c_runner_orchestrates_frozen_groups_and_requires_hydra(self):
        lab = fake_lab_module()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repo = root / "official"
            (repo / "HYDRA" / "models").mkdir(parents=True)
            (repo / "HYDRA" / "HYDRA_loader.py").write_text("# synthetic fixture\n")
            (repo / "HYDRA" / "models" / "HYDRA_approx.py").write_text("# synthetic fixture\n")
            (repo / "HYDRA" / "models" / "HYDRA_exact.py").write_text("# synthetic fixture\n")
            manifest = root / "w1c.json"
            manifest.write_text(
                json.dumps(
                    {
                        "status": "FROZEN_BEFORE_SCORING",
                        "group_count": 24,
                        "seed": 20261215,
                        "groups": [
                            {"group_id": f"g{index:02d}", "series_id": f"s{index:02d}.csv"}
                            for index in range(24)
                        ],
                    }
                )
            )
            args = SimpleNamespace(
                materials=manifest,
                data_dir=root,
                output=root / "out.json",
                hydra_repo=repo,
            )
            synthetic_group = {
                "hydra": {"status": "CALLED"},
                "group_id": "synthetic",
                "events": [],
            }
            with (
                patch.dict("sys.modules", {"lab": lab}),
                patch.object(run_s6_w1c, "_load_group", return_value=(np.zeros(10), np.zeros(10))),
                patch.object(run_s6_w1c, "_score_group", return_value=synthetic_group) as score_call,
                patch.object(run_s6_w1c, "summarize_w1c", return_value={"synthetic": True}),
            ):
                report = run_s6_w1c.run(args)
            self.assertEqual(score_call.call_count, 24)
            self.assertEqual(report["status"], "DESCRIPTIVE_ONLY")
            self.assertEqual(report["hydra_status_counts"]["CALLED"], 24)
            self.assertTrue(json.loads(args.output.read_text())["analysis"]["synthetic"])

            args.hydra_repo = None
            with self.assertRaisesRegex(RuntimeError, "HYDRA is required"):
                run_s6_w1c.run(args)

    @unittest.skipUnless(CUDA_AVAILABLE, "requires remote CUDA for cross-backbone runner")
    def test_cross_backbone_runner_orchestrates_all_methods_descriptively(self):
        rows = [
            {
                "group_id": f"g{index:02d}",
                "series_id": f"s{index:02d}.csv",
                "material_class": "UCR" if index < 16 else "MULTI",
                "copy_group_index": str(index),
            }
            for index in range(40)
        ]
        lab = fake_lab_module()
        state = (np.zeros((1, 225, 2)), np.zeros(2), np.eye(2))
        anchor_score = np.linspace(0.0, 1.0, 11)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            materials = root / "materials.csv"
            pd.DataFrame(rows).to_csv(materials, index=False)
            args = SimpleNamespace(
                materials=materials,
                data_dir=root,
                output=root / "out",
                host="kuo",
            )

            def synthetic_effects(group_id, target):
                return {
                    **w1a_effects_from_scores(
                    group_id,
                    target,
                    {"A": 1.0, "B": 0.8, "C": 1.2, "D": 1.1},
                    epsilon_m=0.1,
                    anchor_iqr=0.5,
                    ),
                    "q1_spike_clipped_fraction": 0.0,
                    "q1_spike_truncated": False,
                }

            score_group = lambda **kwargs: (
                [
                    synthetic_effects(kwargs["group_id"], "normal"),
                    synthetic_effects(kwargs["group_id"], "weak"),
                ],
                None,
                {"synthetic": True},
            )
            with (
                patch.dict("sys.modules", {"lab": lab}),
                patch.object(run_cross, "_load_clean", return_value=periodic_series(1740)),
                patch.object(run_cross, "_visual_encoder", return_value=(lambda images: None, object())),
                patch.object(
                    run_cross,
                    "_clean_tokens",
                    side_effect=lambda **kwargs: (
                        np.zeros((22, 15, 24), dtype=np.float32)
                        if kwargs["method"] == "raw"
                        else np.zeros((22, 225, 896), dtype=np.float32),
                        {"synthetic": True},
                    ),
                ),
                patch.object(
                    run_cross,
                    "score_common_anchor_bank",
                    return_value=({"scores": anchor_score.tolist()}, state),
                ),
                patch.object(run_cross, "_save_state"),
                patch.object(run_cross, "_load_state", return_value=state),
                patch.object(run_cross, "_score_group", side_effect=score_group) as score_call,
            ):
                report = run_cross.run(args)
            self.assertEqual(score_call.call_count, 40 * 5)
            self.assertEqual(report["status"], "DESCRIPTIVE_ONLY")
            self.assertEqual(report["routing"], "not computed; these representation comparisons never enter W1 routing")
            self.assertEqual(set(report["methods"]), {"clip", "dino_v1", "random_vit_seed20261213", "random_vit_seed20261214", "raw"})
            json.loads((root / "out" / "S6_W1_cross_backbone_descriptive.json").read_text())

    @unittest.skipUnless(CUDA_AVAILABLE, "requires remote CUDA scoring")
    def test_w1_score_method_group_uses_real_grid_and_cuda_scoring(self):
        rng = np.random.default_rng(20261219)
        clean_tokens = rng.standard_normal((22, 225, 896), dtype=np.float32)
        state = fit_pcw_state(clean_tokens)
        token_map = {}
        arm_keys = {}
        for target in ("normal", "weak"):
            arm_keys[target] = {}
            for arm_name in ("A", "B", "C", "D"):
                query_key = f"{target}/{arm_name}/query"
                ref_keys = [
                    f"{target}/{arm_name}/ref/{index}" for index in range(22)
                ]
                token_map[query_key] = rng.standard_normal(
                    (225, 896), dtype=np.float32
                )
                ref_bank = (
                    clean_tokens
                    if target == "normal" and arm_name == "A"
                    else rng.standard_normal((22, 225, 896), dtype=np.float32)
                )
                token_map.update(zip(ref_keys, ref_bank))
                arm_keys[target][arm_name] = {
                    "query": query_key,
                    "references": ref_keys,
                }
        calibration = {
            "epsilon_m": 0.01,
            "groups": {
                "synthetic": {
                    "iqr": 0.5,
                    "mad_scaled": 0.3,
                    "anchor_scores": np.linspace(0.0, 1.0, 11).tolist(),
                }
            },
        }
        with (
            patch.object(
                run_s6_w1,
                "_prepare_group",
                return_value=(
                    {},
                    arm_keys,
                    {
                        "applicable": False,
                        "w1a_q1_clipping": {
                            target: {
                                "clipped_fraction": 0.0,
                                "clipped_point_count": 0,
                                "point_count": 240,
                            }
                            for target in ("normal", "weak")
                        },
                    },
                ),
            ),
            patch.object(
                run_s6_w1,
                "_tokens_by_key",
                return_value=(token_map, {"requested_image_count": 0}),
            ),
        ):
            records, w1b, audit = run_s6_w1._score_method_group(
                method="pcw_k3",
                clean=periodic_series(1740),
                group_index=0,
                group_id="synthetic",
                draw=lambda x: x,
                readout=p_only_mean_readout,
                encode=lambda x: x,
                state=state,
                expected_state_hash=state_sha256(state),
                calibration=calibration,
            )
        self.assertEqual(len(records), 2)
        self.assertIsNone(w1b)
        self.assertTrue(audit["pcw_state_pass_comparison"]["pass"])
        self.assertLessEqual(audit["pcw_state_pass_comparison"]["max_abs_difference"], 1e-6)
        self.assertAlmostEqual(records[0]["sigma_seg"], np.std(periodic_series(1740)))
        self.assertAlmostEqual(
            records[0]["sigma_window"],
            np.std(periodic_series(1740)[1500:1740]),
        )

    @unittest.skipUnless(CUDA_AVAILABLE, "requires remote CUDA end-to-end analysis")
    def test_w1_real_group_scores_flow_through_analysis_route_and_json(self):
        clean = 0.5 + 0.35 * np.sin(
            2.0 * np.pi * np.arange(1740, dtype=np.float64) / 30.0
        )

        def draw(values):
            row = np.asarray(
                np.clip(np.asarray(values) * 200.0 + 27.0, 0, 255),
                dtype=np.uint8,
            )
            return np.tile(row, (240, 1))

        def encode(images):
            tokens = []
            for image in images:
                digest = hashlib.sha256(
                    np.ascontiguousarray(image).view(np.uint8)
                ).digest()
                rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
                values = rng.standard_normal((225, 896), dtype=np.float32)
                values += np.float32(np.asarray(image).mean() / 255.0)
                tokens.append(values.reshape(15, 15, 896))
            return np.stack(tokens)

        clean_tokens, _ = run_s6_w1._clean_base_tokens(
            clean, 0, draw, encode
        )
        state = fit_pcw_state(clean_tokens)
        anchor_scores = np.linspace(0.1, 1.1, 11).tolist()
        calibration = {
            "epsilon_m": 0.05,
            "groups": {
                "e2e-periodic": {
                    "iqr": 0.5,
                    "mad_scaled": 0.3,
                    "anchor_scores": anchor_scores,
                }
            },
        }
        records, w1b_record, diagnostics = run_s6_w1._score_method_group(
            method="denoise_pcw_k3",
            clean=clean,
            group_index=0,
            group_id="e2e-periodic",
            draw=draw,
            readout=p_only_mean_readout,
            encode=encode,
            state=state,
            expected_state_hash=state_sha256(state),
            calibration=calibration,
        )

        # An aperiodic construction follows the same real preparation path and
        # confirms the non-applicable W1b branch without affecting the analysis.
        noise = np.random.default_rng(20261223).normal(size=1740)
        _images, _keys, non_applicable = run_s6_w1._prepare_group(
            noise, 1, draw
        )
        self.assertFalse(non_applicable["applicable"])

        self.assertEqual(len(records), 2)
        by_target = {record["target"]: record for record in records}
        self.assertTrue({"DF_Q0", "DF_Q1", "DELETE"}.issubset(
            by_target["weak"]["raw_scores"]
        ))
        self.assertIn("DELETE", by_target["normal"]["raw_scores"])
        self.assertIsNotNone(w1b_record)
        self.assertTrue(w1b_record["quality_pass"])
        self.assertTrue(
            all(value <= 0.5 for value in w1b_record["render_clipping_fractions"].values())
        )
        self.assertTrue(diagnostics["pcw_state_pass_comparison"]["pass"])

        w1a = analyze_w1a(records, replicates=64)
        w1b = analyze_w1b([w1b_record], replicates=64)
        route = route_from_analyses(w1a, w1b)
        payload = {
            "method": "denoise_pcw_k3",
            "w1a_records": records,
            "w1b_record": w1b_record,
            "w1a_analysis": w1a,
            "w1b_analysis": w1b,
            "routing": route,
        }
        serialized = json.dumps(payload, allow_nan=False, sort_keys=True)
        self.assertIn('"routing"', serialized)

    @unittest.skipUnless(CUDA_AVAILABLE, "requires remote CUDA scoring")
    def test_w1c_score_group_connects_fake_encoder_to_cuda_scoring(self):
        rng = np.random.default_rng(20261220)
        encoder = FakeLabEncoder()
        lab = fake_lab_module(encoder)
        length = 10_000
        starts = fixed_view_starts(length).tolist()
        event = {
            "event_index": 0,
            "event_span": [995, 1005],
            "event_point": 1000,
            "query_start": 900,
            "covering_views": [{"start": 900, "contains_other_event": False}],
            "random_normal_replacement_starts": [3000, 3060, 3120, 3180, 3240],
            "other_event_replacement_starts": [6000, 6060, 6120, 6180, 6240],
            "left_random_normal_replacement_starts": [3000, 3060, 3120, 3180, 3240],
            "left_other_event_replacement_starts": [6000, 6060, 6120, 6180, 6240],
            "normal_replay_available": False,
            "other_event_replay_available": False,
            "left_normal_replay_available": False,
            "left_other_event_replay_available": False,
        }
        group = {
            "group_id": "synthetic",
            "series_id": "synthetic.csv",
            "sequence_length": length,
            "window_starts": starts,
            "w1_clean_interval": [3000, 4740],
            "events": [event],
        }
        values = periodic_series(length)
        labels = np.zeros(length, dtype=np.uint8)
        labels[995:1005] = 1
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory) / "official"
            (repo / "HYDRA" / "models").mkdir(parents=True)
            (repo / "HYDRA" / "HYDRA_loader.py").write_text("# synthetic fixture\n")
            (repo / "HYDRA" / "models" / "HYDRA_approx.py").write_text("# synthetic fixture\n")
            (repo / "HYDRA" / "models" / "HYDRA_exact.py").write_text("# synthetic fixture\n")
            ledger = Path(directory) / "ledger.jsonl"

            def fake_clear_tokens(_visual, images, **_kwargs):
                return encoder.tokens(images)[12]

            actual_view = run_s6_w1c.score_w1c_view
            cuda_calls = []

            def mostly_synthetic_view(**kwargs):
                cuda_calls.append(kwargs["device"])
                if kwargs["method"] == "pcw":
                    return actual_view(**kwargs)
                return {
                    "status": "SCORED",
                    "method": kwargs["method"],
                    "query_start": kwargs["query_start"],
                    "score": 0.25,
                    "reference_count": 22,
                    "pcw_state_sha256": "synthetic",
                }

            with (
                patch.object(run_s6_w1c, "clearclip_visual_tokens", side_effect=fake_clear_tokens),
                patch.object(run_s6_w1c, "score_w1c_view", side_effect=mostly_synthetic_view),
                patch.object(
                    run_s6_w1c,
                    "score_w1c_replays",
                    return_value={"pcw": {"baseline": 0.25}},
                ),
                patch("hydra_adapter.run_official_hydra", return_value=np.zeros(length, dtype=np.float32)),
            ):
                result = run_s6_w1c._score_group(
                    group,
                    values,
                    labels,
                    lab=lab,
                    encoder=encoder,
                    hydra_repo=repo,
                    ledger=ledger,
                )
        self.assertEqual(result["hydra"]["status"], "CALLED")
        self.assertIn("cuda", cuda_calls)
        self.assertEqual(result["event_count"], 1)
        json.dumps(result, allow_nan=False)

    @unittest.skipUnless(CUDA_AVAILABLE, "requires remote CUDA for score parity")
    def test_cross_backbone_score_group_uses_real_grid_and_cuda_scoring(self):
        rng = np.random.default_rng(20261221)
        token_map = {}
        arm_keys = {}
        for target in ("normal", "weak"):
            arm_keys[target] = {}
            for arm_name in ("A", "B", "C", "D"):
                query_key = f"{target}/{arm_name}/query"
                ref_keys = [f"{target}/{arm_name}/r{index}" for index in range(22)]
                token_map[query_key] = rng.standard_normal((225, 896), dtype=np.float32)
                token_map.update(
                    {
                        key: rng.standard_normal((225, 896), dtype=np.float32)
                        for key in ref_keys
                    }
                )
                arm_keys[target][arm_name] = {
                    "query": query_key,
                    "references": ref_keys,
                }
        state = fit_pcw_state(
            np.stack([token_map[key] for key in arm_keys["normal"]["A"]["references"]])
        )
        calibration = {
            "epsilon_m": 0.05,
            "groups": {
                "synthetic": {
                    "iqr": 0.5,
                    "anchor_scores": np.linspace(0.0, 1.0, 11).tolist(),
                }
            },
        }
        with patch.object(
            run_cross,
            "_encode_group",
            return_value=(
                token_map,
                arm_keys,
                {
                    "applicable": False,
                    "w1a_q1_clipping": {
                        target: {
                            "clipped_fraction": 0.0,
                            "clipped_point_count": 0,
                            "point_count": 240,
                        }
                        for target in ("normal", "weak")
                    },
                },
                {"synthetic": True},
            ),
        ):
            records, w1b, audit = run_cross._score_group(
                method="clip",
                clean=periodic_series(1740),
                group_id="synthetic",
                group_index=0,
                draw=lambda x: x,
                readout=p_only_mean_readout,
                encode=lambda x: x,
                ledger=Path("unused-ledger.jsonl"),
                state=state,
                calibration=calibration,
            )
        self.assertEqual(len(records), 2)
        self.assertIsNone(w1b)
        self.assertTrue(audit["w1b_applicable"] is False)
        self.assertTrue(
            all("q1_spike_clipped_fraction" in record for record in records)
        )
        self.assertTrue(np.isfinite([record["interaction"] for record in records]).all())


if __name__ == "__main__":
    unittest.main()

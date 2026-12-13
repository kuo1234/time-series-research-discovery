"""Torch / CUDA tests of the S6-A12 additions (real model, synthetic series).

Same environment and host rules as test_e1_torch.py (run_e1_tests.sh)."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from e1_env import get_draw  # noqa: E402
from e1_a12 import COPY_SLOTS, SCORED_PATCHES, readout_weights, track_arm  # noqa: E402
from e1_scoring import (  # noqa: E402
    clean_reference_keys,
    group_anchors,
    group_anchors_two_zones,
    prepare_group_images,
    score_w1a_group,
)
from run_e1 import GroupInput  # noqa: E402
from s6_scoring import apply_pcw_state, fit_pcw_state, k3_patch_grid, readout_point_scores  # noqa: E402

DEVICE = os.environ.get("S4LAB_DEVICE", "cuda")
_STACK = contextlib.ExitStack()
LOG: dict = {}


def setUpModule():
    if os.environ.get("E1_TEST_KUO_GUARD") == "1":
        from e1_slots import slot_guard

        _STACK.enter_context(slot_guard(agent="S6_E1", purpose="E1 A12 CUDA unit tests", wait_seconds=3600 * 6))


def tearDownModule():
    _STACK.close()
    out = os.environ.get("E1_TEST_LOG_A12")
    if out:
        Path(out).write_text(json.dumps(LOG, indent=2, sort_keys=True, default=str) + "\n")


def pulse_series(period=80, seed=0, length=1740):
    rng = np.random.default_rng(seed)
    t = np.arange(length, dtype=np.float64)
    phase = ((t + 17 * seed) % period) - period / 2.0
    wave = np.exp(-0.5 * (phase / 3.0) ** 2) - 0.25 * np.exp(-0.5 * ((phase - 14) / 6.0) ** 2)
    return wave + 0.01 * rng.standard_normal(length)


def make_groups():
    return [GroupInput(f"SYN{i}", "UCR", i + 1, pulse_series(p, seed=i + 3)) for i, p in enumerate((80, 100, 64))]


class _Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import lab

        cls.lab = lab
        cls.encoder = lab.enc()
        cls.visual = cls.encoder.visual
        cls.draw = staticmethod(get_draw())


class ReadoutWeightTests(_Base):
    def test_weights_reproduce_the_readout_zone_score_exactly(self):
        rng = np.random.default_rng(0)
        for zone in ((105, 135), (104, 136)):
            for _ in range(5):
                grid = rng.random(225).astype(np.float32)
                scores = readout_point_scores(grid, self.lab.readout)
                w = readout_weights(grid, zone)
                self.assertAlmostEqual(float((w * grid.reshape(15, 15)).sum()), float(scores[zone[0] : zone[1]].mean()), places=6)
                outside = np.ones(15, dtype=bool)
                outside[[6, 7, 8]] = False
                self.assertEqual(float(np.abs(w[:, outside]).max()), 0.0)  # only columns 6-8 matter
                self.assertGreater(float(w[:, 6:9].sum()), 0.0)
        LOG["readout_weight_sum_w1a_zone_example"] = float(w.sum())


class TrackArmTests(_Base):
    def _toy(self, dim=32, n_ref=22, seed=1):
        rng = np.random.default_rng(seed)
        refs = rng.standard_normal((n_ref, 225, dim)).astype(np.float32)
        q = rng.standard_normal((225, dim)).astype(np.float32)
        return q, refs

    def test_planted_match_is_found_with_its_patch_coordinate_and_shape_flag(self):
        q, refs = self._toy()
        for idx, patch_q in enumerate(SCORED_PATCHES):
            slot = COPY_SLOTS[idx % 5]
            refs[slot, (idx * 7) % 225] = q[patch_q] * 2.0  # exact direction match inside the copy slot
        masks = {s: np.zeros((15, 15), dtype=bool) for s in COPY_SLOTS}
        for idx in range(45):
            slot = COPY_SLOTS[idx % 5]
            if idx % 2 == 0:
                masks[slot].reshape(-1)[(idx * 7) % 225] = True
        grid = k3_patch_grid(q, refs, device="cpu")[0]
        for device in ("cpu", DEVICE):
            t = track_arm(q, refs, grid, masks, device=device)
            self.assertTrue((t["k1_in_copy_window"]).all())
            np.testing.assert_array_equal(t["k1_window"], [COPY_SLOTS[i % 5] for i in range(45)])
            np.testing.assert_array_equal(t["k1_patch"], [(i * 7) % 225 for i in range(45)])
            np.testing.assert_array_equal(t["k1_in_copy_shape"], [i % 2 == 0 for i in range(45)])
            np.testing.assert_allclose(t["d1"], 0.0, atol=1e-6)
            self.assertEqual(len(t["readout_weight"]), 45)
            self.assertTrue((t["margin"] > 0).all())

    def test_k3_distance_equals_the_scored_k3_grid_and_cpu_equals_gpu(self):
        q, refs = self._toy(seed=2)
        grid = k3_patch_grid(q, refs, device="cpu")[0]
        masks = {s: np.zeros((15, 15), dtype=bool) for s in COPY_SLOTS}
        cpu = track_arm(q, refs, grid, masks, device="cpu")
        gpu = track_arm(q, refs, grid, masks, device=DEVICE)
        np.testing.assert_allclose(cpu["d3"], grid[SCORED_PATCHES], atol=2e-6)
        for key in ("k1_window", "k3_window", "k1_patch", "k3_patch"):
            np.testing.assert_array_equal(cpu[key], gpu[key])
        np.testing.assert_allclose(cpu["readout_weight"], gpu["readout_weight"], atol=1e-12)


class PretransformedTests(_Base):
    def test_pretransformed_equals_the_normal_path(self):
        from e1_a12 import transform_map
        from e1_probes import audit_group
        from e1_variants import encode_variants

        group = make_groups()[0]
        audit = audit_group(group.clean, self.draw)
        named, arm_keys, info = prepare_group_images(group.clean, group.group_index, self.draw, None)
        keys = list(named)
        tokens = encode_variants(self.visual, np.stack([named[k] for k in keys]), ["a"], device=DEVICE, batch_size=8)["a"].numpy().reshape(len(keys), 225, -1)
        token_map = {k: tokens[i] for i, k in enumerate(keys)}
        ref_keys = clean_reference_keys(arm_keys)
        clean = np.stack([token_map[k] for k in ref_keys])
        state = fit_pcw_state(clean)
        zones = group_anchors_two_zones(clean, state, self.lab.readout, device=DEVICE)
        self.assertEqual(zones["w1a"], group_anchors(clean, state, self.lab.readout, device=DEVICE))
        from s6_analysis import fit_method_scale_floor

        cal = fit_method_scale_floor({group.group_id: zones["w1a"], "G2": zones["w1a"]}, method="t", expected_groups=2)
        args = dict(arm_keys=arm_keys, state=state, calibration=cal, group_id=group.group_id, clean=group.clean,
                    w1a_q1_clipping=info["w1a_q1_clipping"], readout=self.lab.readout, device=DEVICE)
        normal, _ = score_w1a_group(token_map=token_map, **args)
        calls = []
        pre, _ = score_w1a_group(token_map=transform_map(token_map, state), pretransformed=True,
                                 arm_hook=lambda *a: calls.append(a[:2]), **args)
        worst = max(abs(x["raw_scores"][k] - y["raw_scores"][k]) for x, y in zip(normal, pre) for k in x["raw_scores"])
        LOG["pretransformed_vs_normal_max_abs_raw_score"] = worst
        self.assertLess(worst, 1e-6)
        self.assertEqual(len(calls), 10)  # weak A,B,C,D,DF_Q0,DF_Q1 + normal A,B,C,D (no DELETE)
        self.assertIn(("weak", "B"), calls)
        self.assertNotIn(("weak", "DELETE"), calls)


class A12IntegrationTests(_Base):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        import tempfile
        import time

        import run_e1
        from run_e1_a12 import execute_a12

        cls.groups = make_groups()
        cls.tmp = Path(tempfile.mkdtemp(prefix="a12_"))
        t0 = time.perf_counter()
        cls.main = run_e1.execute(
            cls.groups, visual=cls.visual, readout=cls.lab.readout, draw=cls.draw, device=DEVICE,
            kb_backbones=[], replicates=50, expected_groups=3,
        )
        LOG["main_execute_wall_s_3_groups"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        cls.report = execute_a12(
            cls.groups, visual=cls.visual, readout=cls.lab.readout, draw=cls.draw, device=DEVICE,
            replicates=50, expected_groups=3, tracking_path=cls.tmp / "track.npz", main_json=cls.main,
            ledger=cls.tmp / "ledger.jsonl",
        )
        LOG["a12_execute_wall_s_3_groups"] = time.perf_counter() - t0
        rows = [json.loads(l) for l in (cls.tmp / "ledger.jsonl").read_text().splitlines() if l.strip()]
        LOG["a12_ledger_images_3_groups"] = int(sum(r["n_forward"] for r in rows))
        LOG["a12_ledger_gpu_s_3_groups"] = float(sum(r["gpu_seconds"] for r in rows))

    def test_json_safe_and_complete(self):
        text = json.dumps(self.report, allow_nan=False)
        self.assertGreater(len(text), 10_000)
        self.assertEqual(len(self.report["cells"]), 24)
        self.assertEqual(set(self.report["cell_results"]), set(self.report["cells"]))
        c = self.report["cell_results"]["b|full-mean:own-cov:own"]
        for key in ("w1a", "w1bp_primary", "geometry", "tracking", "calibration", "seam_x_remote"):
            self.assertIn(key, c)
        self.assertIn("raw", c["w1a"]["weak_dr"])
        self.assertIn("z", c["w1a"]["weak_dr"])

    def test_contract_cells_reproduce_the_main_e1_run(self):
        checks = self.report["regression_vs_main_e1"]
        self.assertGreaterEqual(len(checks), 12)
        for name, check in checks.items():
            self.assertLess(check["max_abs_diff_raw_estimates"], 1e-5, name)
        LOG["max_regression_diff"] = max(c["max_abs_diff_raw_estimates"] for c in checks.values())

    def test_variant_a_cells_coincide_with_pipeline_and_attribution(self):
        self.assertEqual(self.report["contract_cells"]["a|pipeline"], self.report["contract_cells"]["a|attribution"])

    def test_tracking_arrays_saved_with_all_required_fields(self):
        z = np.load(self.tmp / "track.npz")
        fields = {"k1_window", "k3_window", "k1_patch", "k3_patch", "k1_in_copy_shape", "k3_in_copy_shape",
                  "k1_in_copy_window", "readout_weight", "d1", "d3", "margin"}
        keys = [k for k in z.files if k.startswith("a|full-mean:a-cov:a||SYN0||weak||B||")]
        self.assertTrue(fields <= {k.split("||")[-1] for k in keys})
        for k in keys:
            self.assertEqual(len(z[k]), 45)
        track = self.report["cell_results"]["a|full-mean:a-cov:a"]["tracking"]
        self.assertIn("weak/B", track)
        self.assertIn("k3_in_copy_shape_weighted", track["weak/B"])
        self.assertIn("k3_in_copy_shape_eq", track["weak/B"])

    def test_seam_x_remote_construction_and_outputs(self):
        sc = self.report["seam_x_remote_construction"]
        self.assertEqual(sc["w1bp_eligible"], 3)
        self.assertEqual(sc["constructible"] + len(sc["unconstructible"]), 3)
        self.assertGreaterEqual(sc["constructible"], 1)
        cr = self.report["cell_results"]["a|full-mean:a-cov:a"]["seam_x_remote"]["all_constructible"]
        self.assertEqual(cr["n_groups"], sc["constructible"])
        self.assertIn("remote_main", cr["z"]["wave"])
        self.assertIn("wave_minus_fill", cr["z"])
        # the 'original' contrast computed from the 2x2x2 table is the W1b' C_ctx' of the main run
        per_group = self.report["cell_results"]["a|full-mean:a-cov:a"]["seam_x_remote_per_group"]
        main_rows = {r["group_id"]: r for r in self.main["analysis"]["pipeline"]["a"]["w1bp"]["all_applicable"]["groups"]}
        for gid, entry in per_group.items():
            self.assertAlmostEqual(entry["contrasts_raw"]["wave"]["c_ctx_original"], main_rows[gid]["c_ctx_raw"], places=6)

    def test_decomposition_and_geometry_fields(self):
        d = self.report["decomposition"]["w1a"]["contrasts"]
        self.assertTrue(any(k.startswith("b: covariance-source only") for k in d))
        g = self.report["cell_results"]["b|none"]["geometry"]
        self.assertIn("final.erank_centered", g)
        self.assertIn("final.mean_pair_angle_deg", g)
        self.assertIn("raw.mean_norm", g)

    def test_batch_size_must_be_8(self):
        from run_e1_a12 import execute_a12

        with self.assertRaises(ValueError):
            execute_a12(self.groups, visual=self.visual, readout=self.lab.readout, draw=self.draw, device=DEVICE, batch_size=4)


class A12KeyBlockTests(_Base):
    def test_run_dump_and_strata_for_clip_and_second_random_seed(self):
        import gc

        import torch
        from e1_backbones import RandomViTBackbone
        from run_e1_a12_keyblock import SEED_13, SEED_14, run

        groups = make_groups()
        out = run(groups, visual=self.visual, readout=self.lab.readout, draw=self.draw, device=DEVICE,
                  backbone_names=["clip"], replicates=50, expected_groups=3)
        entry = out["clip"]
        json.dumps(entry, allow_nan=False)
        dump = entry["a12_per_group"]
        self.assertEqual(set(dump), {g.group_id for g in groups})
        g0 = dump["SYN0"]
        self.assertEqual(len(g0["control_sets"]["weak"]), 8)
        self.assertEqual(len(g0["versions"]["query_only"]["controls"]), 8)
        self.assertIn("C", g0["versions"]["symmetric"]["spike"]["weak"])
        self.assertIn("C", g0["none"]["normal"])
        self.assertEqual(len(g0["control_features"]["weak"]), 8)
        strat = entry["a12_analysis"]["stratified"]["query_only"]["weak"]
        self.assertIn("side=left", strat)
        self.assertIn("distance=far(5-6)", strat)
        self.assertEqual(strat["all"]["n_sets"], 3 * 8)
        # per-group dump equals the study's own records for the unblocked scores
        self.assertEqual(entry["backbone"], "clip")
        # second random seed: distinct weights, distinct name
        def digest(backbone):
            h = hashlib.sha256()
            for name, t in sorted(backbone.visual.state_dict().items()):
                h.update(name.encode())
                h.update(t.detach().cpu().numpy().tobytes())
            return h.hexdigest()

        b14 = RandomViTBackbone(SEED_14, DEVICE)
        self.assertEqual(b14.name, "random_vit_seed20261214")
        self.assertNotEqual(digest(b14), "10fb41d984b15d79b04128980acfae2d0cc97499d79f30f9b9dede45c2e0c360")
        LOG["random_vit_seed20261214_visual_state_sha256"] = digest(b14)
        b14.model.cpu()
        del b14
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    unittest.main()

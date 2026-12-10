"""NumPy-only tests of the S6-A12 helpers (no torch)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from e1_env import get_draw  # noqa: E402
from e1_a12 import (  # noqa: E402
    CellSpec,
    attraction_rates,
    build_cells,
    build_seamx_windows,
    cell_for_contract,
    control_set_features,
    copy_shape_masks,
    geometry_stats,
    make_state,
    seamx_audit,
    seamx_contrasts,
    transform_map,
)
from e1_analysis import apply_ratio_gate, specific_reduction, summarize_rows  # noqa: E402
from e1_probes import audit_group  # noqa: E402
from e1_slots import slot_guard  # noqa: E402
from run_e1_a12 import decomposition, lincomb  # noqa: E402
from run_e1_a12_keyblock import stratified_report  # noqa: E402
from s6_scoring import apply_pcw_state, fit_pcw_state  # noqa: E402


def pulse_series(period=80, seed=0, length=1740):
    rng = np.random.default_rng(seed)
    t = np.arange(length, dtype=np.float64)
    phase = ((t + 17 * seed) % period) - period / 2.0
    wave = np.exp(-0.5 * (phase / 3.0) ** 2) - 0.25 * np.exp(-0.5 * ((phase - 14) / 6.0) ** 2)
    return wave + 0.01 * rng.standard_normal(length)


def toy_tokens(seed, windows=6, dim=24, scale=1.0, shift=0.0):
    rng = np.random.default_rng(seed)
    mix = rng.standard_normal((dim, dim)) * np.linspace(2.0, 0.05, dim)
    base = rng.standard_normal((windows, 225, dim)) @ mix + shift
    return (base * scale).astype(np.float32)


class CellGridTests(unittest.TestCase):
    def test_grid_has_the_s6_a12_cells_and_unique_names(self):
        cells = build_cells()
        names = [c.name for c in cells]
        self.assertEqual(len(names), len(set(names)))
        by_variant = {}
        for c in cells:
            by_variant.setdefault(c.variant, []).append(c)
        self.assertEqual(len(by_variant["a"]), 3)  # none, center, full (own == a)
        for v in ("b", "d"):
            modes = [(c.mode, c.mean_src, c.cov_src) for c in by_variant[v]]
            self.assertEqual(len(modes), 7)  # none + 2 center + 4 full (mean x cov crossed)
            self.assertEqual({(m, c) for md, m, c in modes if md == "full"}, {("own", "own"), ("own", "a"), ("a", "own"), ("a", "a")})
        for v in ("c", "e", "f"):
            self.assertEqual({c.contract for c in by_variant[v]}, {"pipeline", "attribution"})
        self.assertEqual({c.contract for c in by_variant["e_proj"]}, {"pipeline"})

    def test_contract_cells(self):
        self.assertEqual(cell_for_contract("a", "pipeline"), cell_for_contract("a", "attribution"))
        self.assertEqual(cell_for_contract("b", "pipeline").name, "b|full-mean:own-cov:own")
        self.assertEqual(cell_for_contract("b", "attribution").name, "b|full-mean:a-cov:a")

    def test_states_cross_mean_and_covariance_sources_independently(self):
        ta, tb = toy_tokens(1, shift=0.5), toy_tokens(2, shift=-1.0, scale=3.0)
        fits = {"a": fit_pcw_state(ta), "b": fit_pcw_state(tb)}
        dim = ta.shape[-1]
        s = make_state(CellSpec("b", "full", "a", "own"), fits, dim)
        np.testing.assert_array_equal(s[0], fits["a"][0])
        np.testing.assert_array_equal(s[1], fits["a"][1])
        np.testing.assert_array_equal(s[2], fits["b"][2])
        s = make_state(CellSpec("b", "full", "own", "a"), fits, dim)
        np.testing.assert_array_equal(s[0], fits["b"][0])
        np.testing.assert_array_equal(s[2], fits["a"][2])
        none = make_state(CellSpec("b", "none"), fits, dim)
        np.testing.assert_array_equal(apply_pcw_state(tb, none), tb)  # identity transform
        center = make_state(CellSpec("b", "center", "own"), fits, dim)
        out = apply_pcw_state(tb, center).astype(np.float64)
        np.testing.assert_allclose(out.reshape(-1, dim).mean(0), 0.0, atol=1e-4)
        # own/own full state is exactly the PCW the pipeline contract uses
        full = make_state(CellSpec("b", "full", "own", "own"), fits, dim)
        np.testing.assert_array_equal(apply_pcw_state(tb, full), apply_pcw_state(tb, fits["b"]))

    def test_transform_map_equals_per_array_transform(self):
        tb = toy_tokens(3, windows=5)
        state = fit_pcw_state(tb)
        tm = {f"k{i}": tb[i] for i in range(5)}
        out = transform_map(tm, state)
        for i in range(5):
            np.testing.assert_allclose(out[f"k{i}"], apply_pcw_state(tb[i][None], state)[0], atol=1e-5)


class GeometryTests(unittest.TestCase):
    def test_whitening_raises_effective_rank_and_scaling_is_cancelled_by_l2(self):
        tokens = toy_tokens(4, windows=8)
        fits = {"a": fit_pcw_state(tokens)}
        none = geometry_stats(tokens, make_state(CellSpec("a", "none"), fits, 24))
        full = geometry_stats(tokens, make_state(CellSpec("a", "full", "a", "a"), fits, 24))
        self.assertGreater(full["final"]["erank_centered"], none["final"]["erank_centered"])
        self.assertAlmostEqual(none["final"]["mean_norm"], none["raw"]["mean_norm"], places=6)
        # R11-2B: multiplying every vector by a positive number changes the norm but not the
        # angles or the effective rank of the L2-normalised vectors
        scaled = geometry_stats((tokens * 7.0).astype(np.float32), make_state(CellSpec("a", "none"), fits, 24))
        self.assertAlmostEqual(scaled["final"]["mean_norm"], 7.0 * none["final"]["mean_norm"], delta=1e-3 * none["final"]["mean_norm"] * 7)
        self.assertAlmostEqual(scaled["final"]["mean_pair_angle_deg"], none["final"]["mean_pair_angle_deg"], places=4)
        self.assertAlmostEqual(scaled["final"]["erank_centered"], none["final"]["erank_centered"], places=2)

    def test_stats_json_safe(self):
        import json

        tokens = toy_tokens(5, windows=4)
        fits = {"a": fit_pcw_state(tokens)}
        json.dumps(geometry_stats(tokens, make_state(CellSpec("a", "full", "a", "a"), fits, 24)), allow_nan=False)


class SeamRemoteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.draw = staticmethod(get_draw())
        cls.clean = pulse_series(80, seed=1)
        cls.audit = audit_group(cls.clean, cls.draw)
        assert cls.audit["pixel_check_pass"]
        cls.material = cls.audit["material"]
        cls.windows = build_seamx_windows(cls.material, cls.clean)

    def test_core_is_fixed_and_remote_comes_from_the_named_context(self):
        m = self.material
        ctx = [self.clean[s : s + 240] for s in m.context_starts]
        self.assertEqual(len(self.windows), 12)  # 4 waveform (n != r) + 8 fill
        for name, w in self.windows.items():
            kind, u, n, r = name.split("_")
            u, n, r = int(u[1:]), int(n[1:]), int(r[1:])
            core = m.windows[f"u{u}_c{n}"]
            np.testing.assert_array_equal(w[60:180], core[60:180])
            if kind == "wave":
                self.assertNotEqual(n, r)
                np.testing.assert_array_equal(w[0:56], ctx[r][0:56])
                np.testing.assert_array_equal(w[184:240], ctx[r][184:240])
            else:
                fill = np.concatenate([ctx[r][0:60], ctx[r][180:240]]).mean()
                np.testing.assert_allclose(w[0:56], fill)
                np.testing.assert_allclose(w[184:240], fill)

    def test_crossfade_hand_values(self):
        m = self.material
        ctx = [self.clean[s : s + 240] for s in m.context_starts]
        w = self.windows["wave_u0_n0_r1"]
        core = m.windows["u0_c0"]
        for i in range(4):
            a = (i + 1) / 5.0
            self.assertAlmostEqual(w[56 + i], (1 - a) * ctx[1][56 + i] + a * core[56 + i], places=14)
            self.assertAlmostEqual(w[180 + i], (1 - a) * core[180 + i] + a * ctx[1][180 + i], places=14)

    def test_identical_remote_is_a_no_op(self):
        """r == n would reproduce the original cell: the crossfade between equal values is the identity."""
        m = self.material
        ctx = [self.clean[s : s + 240] for s in m.context_starts]
        core = m.windows["u1_c1"]
        for i in range(4):
            a = (i + 1) / 5.0
            self.assertAlmostEqual((1 - a) * ctx[1][56 + i] + a * core[56 + i], core[56 + i], places=14)
            self.assertAlmostEqual((1 - a) * core[180 + i] + a * ctx[1][180 + i], core[180 + i], places=14)

    def test_audit_pixel_check_and_constructibility(self):
        sx = seamx_audit(self.material, self.clean, self.windows, self.audit["images"], self.draw)
        self.assertTrue(sx["constructible"], sx["reasons"])
        self.assertTrue(all(sx["pixel_check_columns_6_8"].values()))
        self.assertEqual(len(sx["images"]), 12)
        for name in sx["images"]:
            self.assertEqual(sx["images"][name].shape, (240, 240))
        # the audit really detects a changed core pixel
        tampered = dict(self.windows)
        w = tampered["wave_u0_n0_r1"].copy()
        w[110] += 5.0
        tampered["wave_u0_n0_r1"] = w
        bad = seamx_audit(self.material, self.clean, tampered, self.audit["images"], self.draw)
        self.assertFalse(bad["constructible"])
        self.assertTrue(any("wave_u0_n0" in r for r in bad["reasons"]))

    def test_contrast_algebra_on_an_additive_model(self):
        alpha, beta, gamma, base = 0.7, 1.9, -0.4, 3.0
        S = {}
        for u in (0, 1):
            for n in (0, 1):
                for r in (0, 1):
                    S[(u, n, r)] = base + alpha * (n != u) + beta * (r != u) + gamma * ((n != u) and (r != u)) + 0.1 * u
        c = seamx_contrasts(S)
        self.assertAlmostEqual(c["c_ctx_original"], alpha + beta + gamma)
        self.assertAlmostEqual(c["remote_effect_seam_matching"], beta)
        self.assertAlmostEqual(c["remote_effect_seam_mismatching"], beta + gamma)
        self.assertAlmostEqual(c["near_effect_remote_matching"], alpha)
        self.assertAlmostEqual(c["near_effect_remote_mismatching"], alpha + gamma)
        self.assertAlmostEqual(c["remote_main"] + c["near_main"], c["c_ctx_original"])
        self.assertAlmostEqual(c["interaction"], gamma)

    def test_original_w1bp_contrast_equals_c_ctx_formula(self):
        S = {(u, n, r): float(np.random.default_rng(u * 4 + n * 2 + r).random()) for u in (0, 1) for n in (0, 1) for r in (0, 1)}
        c = seamx_contrasts(S)
        expected = (S[(0, 1, 1)] - S[(0, 0, 0)] + S[(1, 0, 0)] - S[(1, 1, 1)]) / 2
        self.assertAlmostEqual(c["c_ctx_original"], expected)


class TrackingHelperTests(unittest.TestCase):
    def test_copy_shape_masks_from_pixel_difference(self):
        arm_keys = {"weak": {a: {"references": [f"{a}{i}" for i in range(22)]} for a in ("A", "B")}}
        named = {}
        for i in range(22):
            named[f"A{i}"] = np.zeros((240, 240), dtype=np.uint8)
            named[f"B{i}"] = np.zeros((240, 240), dtype=np.uint8)
        named["B9"][40:50, 100:120] = 7  # rows 2-3, columns 6-7 of the 15x15 patch grid
        masks = copy_shape_masks(named, arm_keys, "weak", "B")
        self.assertEqual(set(masks), {8, 9, 10, 11, 12})
        expected = np.zeros((15, 15), dtype=bool)
        expected[2:4, 6:8] = True
        np.testing.assert_array_equal(masks[9], expected)
        self.assertFalse(masks[8].any())

    def test_attraction_rates_equal_and_weighted(self):
        t = {
            "readout_weight": np.array([1.0, 3.0, 0.0, 0.0]),
            "k1_in_copy_window": np.array([True, False, True, True]),
            "k3_in_copy_window": np.array([True, True, False, False]),
            "k1_in_copy_shape": np.array([False, True, False, False]),
            "k3_in_copy_shape": np.array([False, False, False, False]),
            "margin": np.array([0.1, -0.2, 0.3, 0.0]),
        }
        r = attraction_rates(t)
        self.assertAlmostEqual(r["k1_in_copy_window_eq"], 0.75)
        self.assertAlmostEqual(r["k1_in_copy_window_weighted"], 0.25)  # (1*1 + 3*0)/4
        self.assertAlmostEqual(r["k3_in_copy_window_weighted"], 1.0)
        self.assertAlmostEqual(r["k1_in_copy_shape_weighted"], 0.75)
        self.assertAlmostEqual(r["margin_mean_weighted"], (0.1 - 0.6) / 4)
        self.assertAlmostEqual(r["margin_positive_eq"], 0.5)
        self.assertAlmostEqual(r["weight_mass"], 4.0)


class ControlStrataAndAnalysisTests(unittest.TestCase):
    def test_control_set_features(self):
        self.assertEqual(control_set_features([0, 3])["side"], "left")
        self.assertEqual(control_set_features([10, 14])["side"], "right")
        self.assertEqual(control_set_features([2, 11])["side"], "mixed")
        f = control_set_features([5, 12])
        self.assertEqual(f["min_distance"], 1)
        self.assertEqual(f["distance_bin"], "near(1-2)")
        self.assertEqual(control_set_features([0])["distance_bin"], "far(5-6)")
        self.assertEqual(control_set_features([3, 14])["min_distance"], 3)
        self.assertEqual(control_set_features([3, 14])["distance_bin"], "mid(3-4)")

    def test_stratified_report_hand_values(self):
        groups = [f"G{i}" for i in range(6)]
        none = {g: {"normal_dq": 1.0 + 0.1 * i, "weak_dq": 0.5} for i, g in enumerate(groups)}
        spike = {g: {"normal_dq": 0.2 * v["normal_dq"], "weak_dq": 0.1} for g, v in none.items()}
        # two sets per group: set 0 left/near (blocked dq = 0.5 x none), set 1 right/far (0.9 x none)
        control = [
            {g: {"normal_dq": 0.5 * v["normal_dq"], "weak_dq": 0.25} for g, v in none.items()},
            {g: {"normal_dq": 0.9 * v["normal_dq"], "weak_dq": 0.45} for g, v in none.items()},
        ]
        feats = {g: [control_set_features([4, 3]), control_set_features([13, 14])] for g in groups}
        calib = {"epsilon_m": 0.01, "groups": {g: {"iqr": 1.0} for g in groups}}
        summary = summarize_rows(none, ("normal_dq", "weak_dq"), calib, calib, replicates=100)
        rep = stratified_report(none, spike, control, feats, summary, estimands=("normal_dq", "weak_dq"), replicates=200, seed=1)
        left = rep["side=left"]["specific_reduction"]["normal_dq"]
        right = rep["side=right"]["specific_reduction"]["normal_dq"]
        self.assertAlmostEqual(left["reduction_control_mean"]["point"], 0.5, places=12)
        self.assertAlmostEqual(right["reduction_control_mean"]["point"], 0.1, places=12)
        self.assertAlmostEqual(left["specific_reduction"]["point"], 0.8 - 0.5, places=12)
        self.assertEqual(rep["side=left"]["n_groups"], 6)
        self.assertEqual(rep["side=mixed"]["n_groups"], 0)
        self.assertEqual(rep["all"]["n_sets"], 12)
        self.assertEqual(rep["distance=near(1-2)"]["n_sets"], 6)
        self.assertEqual(rep["distance=far(5-6)"]["n_sets"], 6)  # columns 13,14 -> distances 5,6
        self.assertEqual(rep["distance=mid(3-4)"]["n_sets"], 0)
        self.assertEqual(feats["G0"][1]["distance_bin"], "far(5-6)")
        self.assertEqual(feats["G0"][0]["distance_bin"], "near(1-2)")  # columns 3,4 -> distances 3,2: min 2

    def test_decomposition_recovers_planted_effects(self):
        groups = [f"G{i}" for i in range(8)]
        rng = np.random.default_rng(0)
        noise = {g: rng.normal(0, 0.01) for g in groups}
        rep_b, cov_only, mean_only, inter = -2.0, 5.0, 1.5, 0.5

        def make(value):
            return {g: {"weak_dr": value + noise[g]} for g in groups}

        rows = {"a|full-mean:a-cov:a": make(0.0)}
        v = "b"
        base = rep_b  # b(a,a)
        rows[f"{v}|full-mean:a-cov:a"] = make(base)
        rows[f"{v}|full-mean:a-cov:own"] = make(base + cov_only)
        rows[f"{v}|full-mean:own-cov:a"] = make(base + mean_only)
        rows[f"{v}|full-mean:own-cov:own"] = make(base + cov_only + mean_only + inter)
        rows["a|none"] = make(0.0)
        rows[f"{v}|none"] = make(-0.3)
        rows["a|center-mean:a"] = make(0.0)
        rows[f"{v}|center-mean:a"] = make(0.2)
        rows[f"{v}|center-mean:own"] = make(0.5)
        calib = {"epsilon_m": 0.01, "groups": {g: {"iqr": 1.0} for g in groups}}
        out = decomposition(rows, calib, ("weak_dr",), replicates=100, seed=3)

        def est(label_prefix):
            key = next(k for k in out if k.startswith(label_prefix))
            return out[key]["weak_dr"]["raw"]["estimate"]

        self.assertAlmostEqual(est("b: representation effect"), rep_b, places=12)
        self.assertAlmostEqual(est("b: covariance-source only"), cov_only, places=12)
        self.assertAlmostEqual(est("b: mean-source only"), mean_only, places=12)
        self.assertAlmostEqual(est("b: both sources own"), cov_only + mean_only + inter, places=12)
        self.assertAlmostEqual(est("b: mean x covariance interaction"), inter, places=12)
        self.assertAlmostEqual(est("b: pipeline total"), rep_b + cov_only + mean_only + inter, places=12)
        self.assertAlmostEqual(est("b: no PCW"), -0.3, places=12)
        self.assertAlmostEqual(est("b: centering only, a stats"), 0.2, places=12)
        self.assertAlmostEqual(est("b: centering only, own vs a"), 0.3, places=12)

    def test_lincomb(self):
        rows = {"x": {"g": {"e": 3.0}}, "y": {"g": {"e": 1.0}}}
        self.assertEqual(lincomb(rows, {"x": 2, "y": -1})["g"]["e"], 5.0)


class SlotGuardTests(unittest.TestCase):
    def test_acquires_writes_owner_and_removes_only_its_own_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            other = root / "gpu_slot0.lock"
            other.mkdir()  # somebody else's slot: must never be touched
            (other / "owner").write_text("{}")
            with slot_guard(agent="t", purpose="p", lock_root=root, available_fn=lambda: 50) as lock:
                self.assertEqual(lock.name, "gpu_slot6.lock")
                self.assertTrue((lock / "owner.json").exists())
            self.assertFalse((root / "gpu_slot6.lock").exists())
            self.assertTrue(other.exists() and (other / "owner").exists())

    def test_ram_floor_is_6_gib_not_20(self):
        with tempfile.TemporaryDirectory() as tmp:
            with slot_guard(agent="t", purpose="p", lock_root=Path(tmp), available_fn=lambda: 7):
                pass
            with self.assertRaises(RuntimeError):
                with slot_guard(agent="t", purpose="p", lock_root=Path(tmp), available_fn=lambda: 5):
                    pass
            self.assertEqual(list(Path(tmp).iterdir()), [])  # lock released even on failure

    def test_no_free_slot_raises_without_waiting_and_waits_when_asked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(6, 10):
                (root / f"gpu_slot{i}.lock").mkdir()
            with self.assertRaises(RuntimeError):
                with slot_guard(agent="t", purpose="p", lock_root=root, available_fn=lambda: 50):
                    pass
            calls = []

            def free_one_later(message):
                calls.append(message)
                if len(calls) == 2:
                    (root / "gpu_slot8.lock").rmdir()

            with slot_guard(agent="t", purpose="p", lock_root=root, wait_seconds=30, poll_seconds=0.01,
                            available_fn=lambda: 50, log=free_one_later) as lock:
                self.assertEqual(lock.name, "gpu_slot8.lock")


if __name__ == "__main__":
    unittest.main()

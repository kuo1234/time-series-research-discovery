"""C4 model/readout cases and C5 isolation/gate cases on hand-made arrays (CPU only).

python tests.py -v      (CUDA_VISIBLE_DEVICES='')
"""
import json
import math
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import infer
import models
import nf


def rng(seed=0):
    return np.random.default_rng(seed)


class Readout(unittest.TestCase):
    def test_constant_channel_zero_and_recorded(self):
        ch = {k: rng(i).normal(size=300) for i, k in enumerate(nf.CHANNELS)}
        ch["B"] = np.full(300, 0.25)
        x, const = nf.learned_input(ch)
        self.assertEqual(const, ["B"])
        self.assertTrue((x[:, 1] == 0).all())
        self.assertEqual(x.dtype, np.float32)
        self.assertLessEqual(np.abs(x).max(), 8)

    def test_clip(self):
        v = np.zeros(1000)
        v[3] = 1e6
        ch = {k: v.copy() for k in nf.CHANNELS}
        x, _ = nf.learned_input(ch)
        self.assertEqual(float(x[3, 0]), 8.0)

    def test_peak_tie_earliest_and_strict_threshold(self):
        x = np.array([0, 1, 3, 3, 1, 0, 3, 0], float)
        self.assertEqual(nf.peak(x, 0, 8), 2)
        thr = nf.q(x, 0.1)
        segs = nf.runs(x > thr)
        self.assertTrue(all(x[a:b].min() > thr for a, b in segs))
        # value exactly at the threshold is not positive
        y = np.array([0., 0., 1., 0.])
        self.assertEqual(nf.runs(y > 1.0), [])

    def test_half_open_boundaries(self):
        self.assertEqual(nf.count([(5, 8)], [(8, 9)]), (0, 1, 1, 0))
        self.assertEqual(nf.count([(5, 9)], [(8, 9)]), (1, 0, 0, 1))
        self.assertEqual(nf.runs(np.array([1, 1, 0, 1])), [(0, 2), (3, 4)])

    def test_single_point_and_two_nearby_events(self):
        # one alarm covering two events: author TP=2 (pairs), one-to-one 1
        self.assertEqual(nf.count([(10, 20)], [(11, 12), (14, 15)]), (2, 0, 0, 1))
        # two alarms on one long event: author TP=2, one-to-one 1
        self.assertEqual(nf.count([(10, 12), (14, 16)], [(10, 20)]), (2, 0, 0, 1))
        self.assertEqual(nf.count([], [(3, 4)]), (0, 0, 1, 0))
        self.assertAlmostEqual(nf.f1(0, 0, 0), 0.0)

    def test_tail_lengths(self):
        for T in (1433, 1440, 2887):
            d = rng(T).normal(size=T).astype(np.float32)
            for direction in nf.DIRECTIONS:
                for alpha, (thr, segs) in nf.learned_alarms(d, d, direction).items():
                    self.assertTrue(all(0 <= a < b <= T for a, b, _ in segs))

    def test_same_mask_peak_swap_keeps_f1(self):
        H = rng(1).normal(size=500)
        events = [(100, 101), (300, 330)]
        res1 = nf.alarms_from(H, H)
        res2 = nf.alarms_from(H, rng(2).normal(size=500))
        for alpha in nf.ALPHAS:
            s1 = [(a, b) for a, b, _ in res1[alpha][1]]
            s2 = [(a, b) for a, b, _ in res2[alpha][1]]
            self.assertEqual(s1, s2)
            self.assertEqual(nf.count(s1, events), nf.count(s2, events))

    def test_both_directions_from_one_d(self):
        d = rng(3).normal(size=777).astype(np.float32)
        f = nf.learned_alarms(d, d, "F")
        b = nf.learned_alarms(d, d, "Bi")
        self.assertEqual(set(f), set(b))
        np.testing.assert_array_equal(nf.Bi(d.astype(float)),
                                      (nf.F(d.astype(float)) + nf.F(d.astype(float)[::-1])[::-1]) / 2)

    def test_free_arms_formulas(self):
        ch = {k: rng(i + 10).normal(size=400) for i, k in enumerate(nf.CHANNELS)}
        s = nf.free_scores(ch, "Bi")
        np.testing.assert_array_equal(s["N0"][0], nf.Bi(ch["A"]))
        np.testing.assert_array_equal(s["N1"][0], nf.Z(nf.Bi(ch["A"])) + nf.Z(nf.Bi(ch["B"])))
        np.testing.assert_array_equal(s["A3P"][1], nf.U(ch))
        np.testing.assert_array_equal(s["N1_pre"][0], nf.Bi(nf.Z(ch["A"]) + nf.Z(ch["B"])))


class Losses(unittest.TestCase):
    def test_no_events_and_no_normals(self):
        d = torch.randn(50, requires_grad=True)
        l, parts = models.det_loss(d, [], torch.ones(50, dtype=torch.bool))
        self.assertEqual(float(parts["pos"]), 0.0)
        l2, parts2 = models.det_loss(d, [(0, 50)], torch.zeros(50, dtype=torch.bool))
        self.assertEqual(parts2["empty_normal"], 1)
        self.assertEqual(float(parts2["neg"]), 0.0)
        self.assertEqual(float(models.loc_loss(d, [], 50)), 0.0)

    def test_event_mean_of_means_and_hard_tie(self):
        d = torch.zeros(200)
        d[10] = 5.0
        ev = [(10, 11), (50, 150)]
        normal = torch.ones(200, dtype=torch.bool)
        for a, b in ev:
            normal[a:b] = False
        l, parts = models.det_loss(d, ev, normal)
        sp = torch.nn.functional.softplus
        want_pos = (sp(torch.tensor(-5.0)) + sp(torch.tensor(0.0))) / 2
        self.assertAlmostEqual(float(parts["pos"]), float(want_pos), places=6)
        n = int(normal.sum())
        self.assertEqual(math.ceil(0.01 * n), 1)
        self.assertAlmostEqual(float(parts["hard"]), float(sp(torch.tensor(0.0))), places=6)

    def test_loc_window_excludes_other_events(self):
        T = 100
        p = torch.zeros(T)
        p[42] = 10.0  # inside the second event: must not count for the first
        ev = [(40, 41), (42, 43)]
        r = models.loc_loss(p, ev, T)
        # first event's window has no p=10 point; second event is its own max
        self.assertGreater(float(r), 0)
        p2 = torch.zeros(T)
        p2[40] = 10.0
        p2[42] = 10.0
        self.assertLess(float(models.loc_loss(p2, ev, T)), float(r))

    def test_window_only_event_rank_zero(self):
        p = torch.randn(5)
        self.assertAlmostEqual(float(models.loc_loss(p, [(0, 5)], 5)), 0.0, places=6)


class Nets(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)

    def test_forward_backward_all(self):
        for name in ("N2", "N3", "N4", "N5", "N6", "N6_nohard", "N6_drop_A", "N7", "N7_copy", "N7_mean",
                     "N7_drop03"):
            torch.manual_seed(26011)
            m = models.build(name)
            x = torch.randn(2, 300, 4, 5) if name.startswith("N7") else torch.randn(2, 300, 5)
            d, p = m(x)
            self.assertEqual(tuple(d.shape), (2, 300))
            normal = torch.ones(300, dtype=torch.bool)
            normal[100:101] = False
            tot, ldet, parts, lloc = models.series_loss(name, d[0], p[0], [(100, 101)], normal, 300)
            tot.backward()
            g = sum(float(q.grad.abs().sum()) for q in m.parameters() if q.grad is not None)
            self.assertTrue(np.isfinite(float(tot)) and g > 0, name)
            if name in ("N2", "N3", "N4", "N5"):
                self.assertTrue(torch.equal(d, p))

    def test_n5_n6_share_init(self):
        torch.manual_seed(26011)
        a = models.build("N5")
        torch.manual_seed(26011)
        b = models.build("N6")
        for k, v in a.state_dict().items():
            self.assertTrue(torch.equal(v, b.state_dict()[k]), k)

    def test_n2_init_zero_and_n7_attention(self):
        m = models.build("N2")
        self.assertTrue((m.w == 0).all() and float(m.b) == 0 and float(m.g) == 0)
        x = torch.randn(1, 50, 4, 5)
        for name, check in (("N7_mean", lambda a: torch.allclose(a, torch.full_like(a, 0.25))),
                            ("N7_drop06", lambda a: bool((a[..., 1] == 0).all())),
                            ("N7", lambda a: torch.allclose(a.sum(-1), torch.ones(1, 50)))):
            torch.manual_seed(1)
            a, _ = models.build(name).attention(x)
            self.assertTrue(check(a), name)
            self.assertTrue(torch.allclose(a.sum(-1), torch.ones(1, 50)))

    def test_save_reload_replay_and_key_invariance(self):
        from safetensors.torch import save_file
        torch.manual_seed(26011)
        m = models.build("N6")
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "w.safetensors"
            save_file({k: v.contiguous() for k, v in m.state_dict().items()}, str(p))
            infer.setup()
            m2 = infer.load("N6", p)
            x = rng(5).normal(size=(333, 5)).astype(np.float32)
            d1, p1, _ = infer.run(m2, x)
            d2, p2, _ = infer.run(infer.load("N6", p), x.copy())
            self.assertTrue(np.array_equal(d1, d2) and np.array_equal(p1, p2))
            # N4_static path
            torch.manual_seed(3)
            n4 = models.build("N4")
            q = Path(t) / "n4.safetensors"
            save_file({k: v.contiguous() for k, v in n4.state_dict().items()}, str(q))
            ms = infer.load("N4_static", q, [0.2, 0.2, 0.2, 0.2, 0.2])
            d3, _, extra = infer.run(ms, x)
            self.assertNotIn("gates", extra)

    def test_training_determinism_two_steps(self):
        outs = []
        for _ in range(2):
            torch.manual_seed(26012)
            m = models.build("N6")
            opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
            x = torch.from_numpy(rng(9).normal(size=(2, 400, 5)).astype(np.float32))
            for _ in range(2):
                d, p = m(x)
                normal = torch.ones(400, dtype=torch.bool)
                normal[5:9] = False
                loss = torch.stack([models.series_loss("N6", d[i], p[i], [(5, 9)], normal, 400)[0]
                                    for i in range(2)]).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            outs.append(torch.cat([v.flatten() for v in m.state_dict().values()]))
        self.assertTrue(torch.equal(outs[0], outs[1]))

    def test_sampler(self):
        import train
        keys = {1440: [f"a{i}" for i in range(17)], 2880: [f"b{i}" for i in range(9)]}
        b1 = train.epoch_batches(keys, 26011, 1)
        self.assertEqual(b1, train.epoch_batches(keys, 26011, 1))
        self.assertNotEqual(b1, train.epoch_batches(keys, 26011, 2))
        self.assertEqual(sorted(len(b) for b in b1), [1, 1, 8, 8, 8])
        self.assertTrue(all(len({k[0] for k in b}) == 1 for b in b1))


class Gates(unittest.TestCase):
    """C5: the isolation and verify-before-reveal gates on simulated inputs."""

    def test_duplicate_across_roles_is_flagged(self):
        a = pd.DataFrame(dict(role=["TRAIN", "VAL"], key=["k1", "k1"], input_sha256=["x", "y"]))
        inter = set(a[a.role == "TRAIN"].key) & set(a[a.role == "VAL"].key)
        self.assertEqual(inter, {"k1"})

    def test_allpass_refuses_failed_or_missing_batch(self):
        import nf_seal
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            pub = dict(seals={"S10": "a" * 64, "S11": "b" * 64})
            (t / "pub.json").write_text(json.dumps(pub))
            (t / "S10.json").write_text(json.dumps(dict(status="PASS", published_seal_sha256="a" * 64,
                                                        seal_sha256="a" * 64, verified_utc="2026-01-01T00:00:00")))
            self.assertIsNone(nf_seal.allpass(t / "pub.json", t))  # S11 missing
            (t / "S11.json").write_text(json.dumps(dict(status="FAIL", published_seal_sha256="b" * 64,
                                                        seal_sha256="b" * 64, verified_utc="2026-01-01T00:00:01")))
            self.assertIsNone(nf_seal.allpass(t / "pub.json", t))  # last batch corrupted
            self.assertFalse((t / "all_pass.json").exists())
            (t / "S11.json").write_text(json.dumps(dict(status="PASS", published_seal_sha256="b" * 64,
                                                        seal_sha256="c" * 64, verified_utc="2026-01-01T00:00:01")))
            self.assertIsNone(nf_seal.allpass(t / "pub.json", t))  # digest differs from publication
            (t / "S11.json").write_text(json.dumps(dict(status="PASS", published_seal_sha256="b" * 64,
                                                        seal_sha256="b" * 64, verified_utc="2026-01-01T00:00:01")))
            self.assertIsNotNone(nf_seal.allpass(t / "pub.json", t))
            self.assertTrue((t / "all_pass.json").exists())

    def test_formal_batch_refused_before_registration(self):
        import subprocess
        import sys
        with tempfile.TemporaryDirectory() as t:
            env = dict(os.environ, NF_WORK=t, CUDA_VISIBLE_DEVICES="")
            for argv in (["nf_predict.py", "S10", "--root", t], ["nf_layers.py", "S10", t, "--mode", "formal"]):
                r = subprocess.run([sys.executable, *argv], cwd=Path(__file__).parent, env=env,
                                   capture_output=True, text=True)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn("before registration", r.stderr)
            self.assertFalse((Path(t) / "layers").exists())

    def test_real_eligibility_gate(self):
        import nf_stats
        self.assertEqual(nf_stats.r_status(None), "NOT_RUN")
        self.assertEqual(nf_stats.r_status(dict(event_groups=3, exposed=False)), "INSUFFICIENT")
        self.assertEqual(nf_stats.r_status(dict(event_groups=5, exposed=True)), "INSUFFICIENT")
        self.assertEqual(nf_stats.r_status(dict(event_groups=4, exposed=False)), "ELIGIBLE")

    def test_missing_arm_fails_contrast(self):
        import nf_stats
        t = pd.DataFrame(dict(method=["N6", "V2"], direction=["Bi", "F"]))
        self.assertEqual(nf_stats.arm_status(t, "V2", "Bi"), "MISSING")
        self.assertEqual(nf_stats.arm_status(t, "V2", "F"), "OK")
        self.assertFalse(nf_stats.s_pass({"S": dict(diff=1, group_lo=1, loo_min=1, pair_lo=1)}))  # per-seed rows absent

    def test_group_only_public_summary(self):
        import nf_stats
        cols = nf_stats.public_r_columns()
        self.assertTrue(not any(c in cols for c in ("key", "start", "end", "peak", "input_sha256")))


class FrozenV2(unittest.TestCase):
    """Wrapper around the read-only tri-v2 f2f88625 detect.py (needs $NF_WORK/v2)."""

    @classmethod
    def setUpClass(cls):
        import nf_v2
        cls.v2 = nf_v2
        try:
            nf_v2.detect()
        except (KeyError, FileNotFoundError) as e:  # pragma: no cover
            raise unittest.SkipTest(f"v2 tree unavailable: {e}")

    def points(self, T=1440, seed=8):
        r = rng(seed)
        v = {k: r.normal(size=T) for k in self.v2.detect().POINTS}
        for k, alias in (("A", "A11"), ("B", "B11"), ("D", "D111")):
            v[alias] = v[k]
        v["A"][700:704] += 9
        v["D000"][300:302] += 7
        return v

    def test_identity_and_calibration(self):
        f = self.v2.files()
        self.assertEqual(f["tri_v2/calibration/calibration.csv"], self.v2.V2_CAL_SHA)
        cal = self.v2.calibration()
        self.assertEqual(len(cal), 18)
        self.assertTrue(all(np.isfinite(list(cal.values()))))

    def test_run_sorted_disjoint_and_zH_matches_v2_strength(self):
        pts = self.points()
        res, out = self.v2.run(pts, 1440)
        self.assertEqual(self.v2.check_zH(pts, res), 0)
        for (m, d, a), segs in out.items():
            self.assertTrue(all(x[1] <= y[0] for x, y in zip(segs, segs[1:])))
            self.assertTrue(all(s[0] <= s[2] < s[1] for s in segs))
        self.assertTrue(any(m == "FULL" for m, _, _ in out))
        q = [s for (m, d, a), v in out.items() if m == "QUIET95_FULL" for s in v]
        full = {(d, s[0], s[1]) for (m, d, a), v in out.items() if m == "FULL" and a == 0.1 for s in v}
        self.assertTrue(all(any(x[1] == s[0] and x[2] == s[1] for x in full) for s in q))  # QUIET95 is a subset

    def test_nf_strength_and_empty(self):
        pts = self.points()
        zz = self.v2.zH(pts, "Bi")
        m = np.maximum(np.maximum(zz["A"], zz["X"]), zz["Y"])
        self.assertEqual(self.v2.nf_strength(pts, "Bi", [(700, 705, 701)]), float(m[700:705].max()))
        self.assertEqual(self.v2.nf_strength(pts, "Bi", []), float("-inf"))

    def test_constant_input_no_alarm_and_bad_inventory(self):
        pts = {k: np.zeros(300) for k in self.v2.detect().POINTS}
        res, out = self.v2.run(pts, 300)
        self.assertFalse(out)
        bad = dict(pts)
        bad.pop("rot3")
        with self.assertRaises(ValueError):
            self.v2.run(bad, 300)

    def test_predict_rows_same_as_wrapper(self):
        import nf_predict
        pts = self.points(T=2880, seed=3)
        rows, quiet, detail = nf_predict.v2_rows("B", "k", 2880, pts)
        _, out = self.v2.run(pts, 2880)
        full_bi = [(r[8], r[9], r[10]) for r in rows if r[2] == "V2" and r[5] == "Bi" and r[6] == 0.1]
        self.assertEqual(full_bi, [s[:3] for s in out.get(("FULL", "Bi", 0.1), [])])
        self.assertEqual({q[2] for q in quiet}, {"V2"})
        self.assertEqual(set(detail), set(self.v2.DETAIL))


if __name__ == "__main__":
    unittest.main()

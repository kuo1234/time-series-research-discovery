"""Fixture-only tests for the clip_context_v1 evaluation (agent C). Never reads real U labels.

Run: set -a; . $WORK/env.sh; set +a; CUDA_VISIBLE_DEVICES='' $PY -B test_eval.py [-v]
     CTX_DRYRUN=0 skips the fake 350-key U dry run (default runs it; ~minutes on 12 CPU processes).
"""
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import pandas as pd

import evaluate as ev
import aggregate as ag
import nf


def fake_pred(x, rng, path, scale=(1.0, 1.1, 0.9, 1.2)):
    """Prediction npz in the CONTRACT layout from x only (no labels)."""
    T = len(x)
    arr = dict(T=np.int64(T))
    base = np.abs(np.diff(np.r_[x[0], x]))
    for m, s in zip(ev.METHODS, scale):
        a = np.ascontiguousarray(base * s + 0.01 * rng.standard_normal(T), dtype="<f8")
        arr[f"a__{m}"] = a
        for d in ev.DIRS:
            H = nf.smooth(a, d)
            arr[f"H__{m}__{d}"] = H
            for al, (thr, segs) in nf.alarms_from(H, a, tuple(float(v) for v in ev.ALPHAS)).items():
                k = repr(al) if repr(al) in ev.ALPHAS else str(al)
                arr[f"thr__{m}__{d}__{k}"] = np.float64(thr)
                arr[f"seg__{m}__{d}__{k}"] = np.array([[a_, b_] for a_, b_, _ in segs], dtype=np.int64).reshape(-1, 2)
                arr[f"peak__{m}__{d}__{k}"] = np.array([p for _, _, p in segs], dtype=np.int64)
    with open(path, "wb") as f:
        np.savez(f, **arr)


class Measure(unittest.TestCase):
    def setUp(self):
        y = np.zeros(30, dtype=np.int64)
        for s, e in ((2, 3), (5, 9), (12, 14), (20, 25)):
            y[s:e] = 1
        self.y = y
        self.seg = np.array([[1, 4], [6, 7], [8, 13], [27, 29]])
        self.pk = np.array([3, 6, 12, 27])

    def test_one_to_many_many_to_one(self):
        r, e = ev.measure(self.y, self.seg, self.pk, pulses=[(15, 16), (27, 28)])
        exp = dict(events=4, alerts=4, TP=4, FP=1, FN=1, covered=3, exact=2, repeated=1, tp11=3, fp11=1, fn11=1,
                   inside=4, outside=7, normal_points=18, missed_all=0, empty=0, split_events=1, merged_alarms=1,
                   shared_events=2, pulses_N=2, pulses_hit=1, one_N=1, one_C=1, one_E=0, two60_N=3, two60_C=2,
                   two60_E=2, long_N=0, short_N=4, all_C=3)
        for k, v in exp.items():
            self.assertEqual(r[k], v, k)
        self.assertEqual(e["dist"].tolist(), [1, 0, 0, 3])
        self.assertEqual(e["n_alarms"].tolist(), [1, 2, 1, 0])
        self.assertEqual(nf.f1(r["TP"], r["FP"], r["FN"]), 8 / 10)

    def test_empty_alarms_and_single_class(self):
        r, e = ev.measure(self.y, np.zeros((0, 2), int), np.zeros(0, int))
        self.assertEqual((r["FN"], r["covered"], r["missed_all"], r["empty"], r["FP"]), (4, 0, 1, 1, 0))
        self.assertEqual(e["dist"].tolist(), [-1] * 4)
        z = np.zeros(30, dtype=np.int64)
        r, e = ev.measure(z, self.seg, self.pk)
        self.assertEqual((r["events"], r["FP"], r["pure_normal"], r["pure_normal_alerted"], r["pure_normal_FP"],
                          r["missed_all"], r["outside"]), (0, 4, 1, 1, 4, 0, 11))
        one = np.ones(30, dtype=np.int64)
        r, _ = ev.measure(one, self.seg, self.pk)
        self.assertEqual((r["events"], r["covered"], r["normal_points"], r["outside"]), (1, 1, 0, 0))
        self.assertEqual(r["long_N"] + r["two60_N"], 1)

    def test_edges_first_last_point(self):
        y = np.zeros(10, dtype=np.int64)
        y[0] = y[9] = 1
        r, e = ev.measure(y, np.array([[0, 1], [8, 10]]), np.array([0, 8]))
        self.assertEqual((r["covered"], r["exact"], r["one_E"]), (2, 1, 1))
        self.assertEqual(e["dist"].tolist(), [0, 1])

    def test_transitions(self):
        r0, e0 = ev.measure(self.y, self.seg, self.pk)
        # e0 [2,3) e1 [5,9) e2 [12,14) e3 [20,25); reference exact on e1, e2 only
        seg = np.array([[2, 3], [7, 10], [21, 22]])
        r1, e1 = ev.measure(self.y, seg, np.array([2, 9, 21]))
        cov, ex, reason, s = ev.transitions(e1, e0)
        self.assertEqual(cov.tolist(), ["both", "both", "lost", "new"])
        self.assertEqual(ex.tolist(), ["new", "lost", "lost", "new"])
        self.assertEqual(reason.tolist(), ["", "peak_moved", "no_alarm", ""])
        self.assertEqual(s["all_ex_new"] - s["all_ex_lost"], r1["exact"] - r0["exact"])
        self.assertEqual((s["all_ex_lost_no_alarm"], s["all_ex_lost_peak_moved"]), (1, 1))
        self.assertEqual((s["two60_cov_lost"], s["two60_cov_new"], s["one_ex_new"]), (1, 1, 1))

    def test_matched_k_and_ties(self):
        seg = np.array([[0, 2], [4, 6], [8, 10]])
        H = np.array([5, 1, 0, 0, 2, 2, 0, 0, 1, 5.0])
        self.assertEqual(ev.k_keep(seg, H, 2).tolist(), [0, 2])     # tie 5 vs 5 -> both kept (earlier first)
        self.assertEqual(ev.k_keep(seg, H, 1).tolist(), [0])        # tie broken by earlier start
        self.assertEqual(ev.k_keep(seg, H, 0).tolist(), [])
        r, _ = ev.measure(np.r_[np.zeros(9, int), 1], seg[[]], np.zeros(0, int))
        self.assertEqual((r["FN"], r["alerts"]), (1, 0))                # K=0 still counts FN

    def test_peak_rule(self):
        a = np.array([0, 3, 3, 1, 9, 9.0])
        self.assertEqual(ev.peaks_for(np.array([[0, 3], [3, 6]]), a).tolist(), [1, 4])


class Predictions(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        rng = np.random.default_rng(1)
        self.x = np.sin(np.arange(500) / 7) + 0.05 * rng.standard_normal(500)
        fake_pred(self.x, rng, self.tmp / "k1.npz")

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_replay_and_counts(self):
        pred, issues = ev.load_pred(self.tmp / "k1.npz", T=500)
        self.assertEqual(issues, [])
        self.assertEqual(ev.count_pred_keys(pred), (4, 8, 24))
        sel = ev.k_selection(pred)
        for k, v in sel.items():
            self.assertEqual(v["K"], min(v["n_method"], v["n_ref"]))
        sw = ev.swap_sets(pred)
        self.assertEqual(len(sw), 4)

    def test_replay_detects_tamper(self):
        with np.load(self.tmp / "k1.npz") as z:
            arr = dict(z)
        arr["thr__ctx_flank__Bi__0.1"] = arr["thr__ctx_flank__Bi__0.1"] + 1e-9
        self.assertGreater(len(arr["seg__N0__F__0.1"]), 1)
        arr["seg__N0__F__0.1"] = arr["seg__N0__F__0.1"][:-1]
        arr["peak__N0__F__0.1"] = arr["peak__N0__F__0.1"][:-1]
        s = arr["seg__ctx_swap__F__0.1"]
        long_ = np.flatnonzero(s[:, 1] - s[:, 0] > 1)[0]
        pk = arr["peak__ctx_swap__F__0.1"].copy()
        pk[long_] = s[long_, 0] if pk[long_] != s[long_, 0] else s[long_, 0] + 1
        arr["peak__ctx_swap__F__0.1"] = pk
        arr["a__ctx_center"] = arr["a__ctx_center"] * 1.0000001
        np.savez(self.tmp / "k2.npz", **arr)
        _, issues = ev.load_pred(self.tmp / "k2.npz")
        for want in ("thr_replay ctx_flank Bi 0.1", "seg_replay N0 F 0.1", "peak_replay ctx_swap F 0.1",
                     "H_replay ctx_center F"):
            self.assertIn(want, issues)

    def test_seal(self):
        d = self.tmp / "pred" / "dev"
        g = self.tmp / "diag" / "dev"
        d.mkdir(parents=True)
        g.mkdir(parents=True)
        shutil.copy(self.tmp / "k1.npz", d / "k1.npz")
        (g / "k1.npz").write_bytes(b"diag")
        ev.dump_json(dict(files={"pred/dev/k1.npz": ev.sha_file(d / "k1.npz"), "diag/dev/k1.npz": ev.sha_file(g / "k1.npz")},
                          utc="x"), d / "SEAL.json")
        ev.verify_seal(d, g)
        (g / "k9.npz").write_bytes(b"x")
        with self.assertRaises(ValueError):
            ev.verify_seal(d, g)
        (g / "k9.npz").unlink()
        ev.dump_json(dict(files={"k1.npz": ev.sha_file(d / "k1.npz")}, utc="x"), d / "SEAL.json")
        ev.verify_seal(d)
        (d / "stray.npz").write_bytes(b"0")
        with self.assertRaises(ValueError):
            ev.verify_seal(d)
        (d / "stray.npz").unlink()
        with open(d / "k1.npz", "ab") as f:
            f.write(b"\0")
        with self.assertRaises(ValueError):
            ev.verify_seal(d)
        (d / "k1.npz").unlink()
        with self.assertRaises(ValueError):
            ev.verify_seal(d)

    def test_label_shuffle_outside_seal(self):
        """Predictions are produced from x only: shuffling labels outside the seal changes no sealed digest."""
        d = self.tmp / "pred" / "dev"
        d.mkdir(parents=True)
        rng = np.random.default_rng(7)
        fake_pred(self.x, rng, d / "k1.npz")
        ev.dump_json(dict(files={"k1.npz": ev.sha_file(d / "k1.npz")}), d / "SEAL.json")
        before = ev.sha_file(d / "k1.npz")
        y = np.zeros(500, int)
        y[100:110] = 1
        tdir = self.tmp / "truth"
        tdir.mkdir()
        np.save(tdir / "k1.npy", y)
        pred, _ = ev.load_pred(d / "k1.npz")
        r1, _ = ev.measure(y, pred["N0"]["seg"]["Bi", "0.1"], pred["N0"]["peak"]["Bi", "0.1"])
        np.save(tdir / "k1.npy", np.random.default_rng(3).permutation(y))
        ev.verify_seal(d)
        self.assertEqual(before, ev.sha_file(d / "k1.npz"))
        fake_pred(self.x, np.random.default_rng(7), self.tmp / "again.npz")
        self.assertEqual(before, ev.sha_file(self.tmp / "again.npz"))


@unittest.skipUnless(os.environ.get("TSB_SRC") and os.environ.get("TSB_SPEC"), "needs pinned TSB")
class Scorer(unittest.TestCase):
    def test_two_scorers_identical_on_N0(self):
        spec = importlib.util.spec_from_file_location("tsb_score_orig", Path(os.environ["TSB_SPEC"]) / "tsb_score.py")
        orig = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(orig)
        import tsb_score_ctx as new
        rng = np.random.default_rng(0)
        y = np.zeros(400, int)
        y[[50, 51, 52, 200, 330]] = 1
        H = rng.random(400)
        H[[50, 200]] += 1
        masks = {0.1: (H > 0.9).astype(int), 0.01: (H > 1.1).astype(int), 0.001: np.zeros(400, int)}
        a = orig.score_series("N0", y, 9, H, masks)
        b = new.score_series("N0", y, 9, H, masks)
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))
        for m in ("ctx_center", "ctx_flank", "ctx_swap"):
            with self.assertRaises(ValueError):
                orig.score_series(m, y, 9, H, masks)
            self.assertEqual(len(new.score_series(m, y, 9, H, masks)), 33)
            with self.assertRaises(ValueError):
                new.score_series(m, y, 9, None, masks)
        self.assertEqual(new.SPEC["no_continuous_score"], ["V2"])
        self.assertEqual({k: v for k, v in new.SPEC.items() if k != "fixed_models"},
                         {k: v for k, v in orig.SPEC.items() if k != "fixed_models"})


class MScore(unittest.TestCase):
    def test_ties(self):
        d = np.array([2e-7, 1e-7, 0.0, -1e-7, -2e-7, np.nextafter(1e-7, 1)])
        self.assertEqual(ev.m_score(d).tolist(), [1, 0.5, 0.5, 0.5, 0, 1])

    def test_rows_and_flip(self):
        ans = pd.DataFrame(dict(mkey=["M1"] * 4, query_idx=[0, 1, 2, 3], anomalous_bank=["bank1", "bank0", "bank0", "bank1"],
                                direction=["extra", "missing", "extra", "missing"], background=list("XXYY"),
                                has_pulse=[1, 0, 1, 0], width=[1] * 4))
        rows = []
        for q in range(4):
            for b in ("bank0", "bank1"):
                for m in ev.METHODS:
                    an = ans.loc[q, "anomalous_bank"] == b
                    rows.append(dict(mkey="M1", query_idx=q, bank=b, method=m, z_new=0.5 + (0.1 if an else 0),
                                     z_mixed=0.3))
        out = ev.mech_rows(ans, pd.DataFrame(rows))
        self.assertTrue((out[out["layer"].isin(["new", "P"])]["score"] == 1).all())
        self.assertTrue((out[out["layer"] == "mixed"]["score"] == 0.5).all())
        self.assertEqual(len(out), 4 * (1 + 3 * 2))


def fake_mech(delta, znorm, n_fam=2, n_base=3):
    """Hand-made mech rows: delta[m] / znorm[m] are callables (direction, background, width, base) -> value."""
    rows = []
    for f in range(n_fam):
        for b in range(n_base):
            for direction in ("extra", "missing"):
                for bg in ("X", "Y"):
                    for w in (1, 7):
                        for m in ev.METHODS:
                            layers = ("P",) if m == "N0" else ("new", "mixed")
                            for layer in layers:
                                d = delta[m](direction, bg, w, b)
                                zn = znorm[m](direction, bg, w, b)
                                rows.append(dict(mkey=f"M{f}{b}{w}", query_idx=0, method=m, layer=layer,
                                                 z_anomalous=zn + d, z_normal=zn, delta=d, tie=int(abs(d) <= ev.TIE),
                                                 score=float(ev.m_score(d)), direction=direction, background=bg,
                                                 has_pulse=int(direction == "extra"), width=w, family_index=f,
                                                 base_index=b, unit=f"{f}:{b}", family=f"fam{f}"))
    return pd.DataFrame(rows)


class MGateV11(unittest.TestCase):
    const = staticmethod(lambda v: (lambda *a: v))

    def run_gate(self, dC, dG, dS, zC=1.0, zG=1.0, zS=1.0):
        c = self.const
        mech = fake_mech(dict(N0=c(0.01), ctx_flank=dC, ctx_center=dG, ctx_swap=dS),
                         dict(N0=c(0.5), ctx_flank=c(zC), ctx_center=c(zG), ctx_swap=c(zS)))
        return ag.m_gate(mech, ag.synth_design)

    def test_saturated_accuracy_but_margins_differ_pass(self):
        c = self.const
        # all deltas > 0 -> every accuracy 100% (v1 C>G fails by tie); C margin 0.2/0.5 > G 0.2/1.0 > S
        g, _ = self.run_gate(c(0.2), c(0.2), lambda d, bg, w, b: 0.05 + 0.01 * b, zC=0.5, zG=1.0, zS=1.0)
        self.assertEqual(g["scales"], {"ctx_center": 1.0, "ctx_flank": 0.5, "ctx_swap": 1.0})
        for d in ("extra", "missing"):
            r = g["directions"][d]
            self.assertEqual(r["stats"]["acc_C"]["delta"], 100.0)
            self.assertEqual(r["stats"]["C-G"]["delta"], 0.0)
            self.assertAlmostEqual(r["stats"]["std_C-G"]["delta"], 0.2)
            self.assertAlmostEqual(r["stats"]["std_C-S"]["delta"], 0.4 - 0.06)
            self.assertTrue(r["passed"])
            self.assertFalse(r["v1_reference_pass"])
        self.assertTrue(g["passed"])
        self.assertFalse(g["v1_reference_pass"])
        self.assertEqual(g["gate_version"], "v1.1")
        tab = ag.mechanism_table("t", fake_mech(*[dict(N0=c(0.01), ctx_flank=c(0.2), ctx_center=c(0.2), ctx_swap=c(0.1)),
                                                  dict(N0=c(0.5), ctx_flank=c(0.5), ctx_center=c(1.0), ctx_swap=c(1.0))]),
                                 g, [])
        self.assertTrue({"std_delta_C", "std_delta_G", "std_delta_S", "std_C-G", "std_C-S", "scale_C"} <= set(tab["quantity"]))
        self.assertTrue((tab["gate_version"] == "v1.1").all())

    def test_c_margin_smaller_than_g_fail(self):
        c = self.const
        g, _ = self.run_gate(c(0.1), c(0.3), c(0.05))
        for d in ("extra", "missing"):
            r = g["directions"][d]
            self.assertEqual(r["stats"]["acc_C"]["delta"], 100.0)
            self.assertLess(r["stats"]["std_C-G"]["delta"], 0)
            self.assertFalse(r["conditions"]["std_C-G>0"])
            self.assertTrue(r["conditions"]["std_C-S>0"])
            self.assertFalse(r["passed"])
        self.assertFalse(g["passed"])

    def test_accuracy_not_above_half_fail(self):
        c = self.const
        # C wrong on background Y in direction missing only: acc_C(missing) = 0.5 -> not > 0.5
        dC = lambda d, bg, w, b: (-0.01 if (d == "missing" and bg == "Y") else 0.5)
        g, _ = self.run_gate(dC, c(0.01), c(0.01))
        self.assertTrue(g["directions"]["extra"]["passed"])
        r = g["directions"]["missing"]
        self.assertEqual(r["stats"]["acc_C"]["delta"], 50.0)
        self.assertFalse(r["conditions"]["accuracy_C>0.5"])
        self.assertTrue(r["conditions"]["std_C-G>0"] and r["conditions"]["std_C-S>0"])
        self.assertFalse(g["passed"])

    def test_scale_is_split_median_of_normal_z(self):
        c = self.const
        mech = fake_mech(dict(N0=c(0.01), ctx_flank=c(0.1), ctx_center=c(0.1), ctx_swap=c(0.1)),
                         dict(N0=c(0.5), ctx_flank=lambda d, bg, w, b: 1.0 + b, ctx_center=c(2.0), ctx_swap=c(4.0)))
        out, s = ev.std_margins(mech)
        self.assertEqual(s["ctx_flank"], 2.0)     # bases 0,1,2 -> z 1,2,3 -> median 2
        self.assertTrue(np.allclose(out[(out.method == "ctx_swap") & (out.layer == "new")]["delta_std"], 0.025))
        self.assertTrue(out[out.layer != "new"]["delta_std"].isna().all())
        bad = mech.copy()
        bad.loc[bad.method == "ctx_center", "z_normal"] = 0.0
        with self.assertRaises(ValueError):
            ev.std_margins(bad)


class Bootstrap(unittest.TestCase):
    def test_u_weights_reproducible(self):
        W, idx = ag.weights_u(5)
        ref = np.random.Generator(np.random.PCG64(4218402)).integers(5, size=(10000, 5))
        self.assertTrue(np.array_equal(idx, ref))
        self.assertTrue((W.sum(1) == 5).all())

    def test_file_weighting_vs_brute_with_repeats(self):
        rng = np.random.default_rng(5)
        sizes = [1, 4, 9]
        files = [rng.normal(size=n) for n in sizes]
        S = np.array([f.sum() for f in files])
        n = np.array(sizes, float)
        W, idx = ag.weights_u(3)
        stat = ag.file_mean_stat(S, n)
        for r in (0, 1, 2, 77):
            brute = 100 * np.concatenate([files[g] for g in idx[r]]).mean()
            self.assertAlmostEqual(stat(W[r:r + 1])[0], brute, places=10)
        # equal-group weighting of the same data differs with unequal group sizes and matches its brute value
        eq = ag.level_mean_stat(S / n, np.ones(3))
        brute_eq = 100 * np.mean([files[g].mean() for g in idx[0]])
        self.assertAlmostEqual(eq(W[:1])[0], brute_eq, places=10)
        self.assertNotAlmostEqual(stat(np.ones((1, 3)))[0], eq(np.ones((1, 3)))[0], places=6)

    def test_author_equal_group_brute(self):
        rng = np.random.default_rng(9)
        cL = rng.integers(0, 20, size=(4, 3, 3)).astype(float)
        cR = rng.integers(0, 20, size=(4, 3, 3)).astype(float)
        W, idx = ag.weights_u(4)
        d = ag.Design(list("abcd"), list("abcd"), W)
        stat = ag.author_stat(cL, cR, d, "max")

        def f1max(c):
            tp, fp, fn = c[:, 0], c[:, 1], c[:, 2]
            den = 2 * tp + fp + fn
            return np.max(np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), 0))
        for r in (0, 5, 999):
            brute = 100 * np.mean([f1max(cL[g]) - f1max(cR[g]) for g in idx[r]])
            self.assertAlmostEqual(stat(W[r:r + 1])[0], brute, places=10)
        point = 100 * np.mean([f1max(cL[g]) - f1max(cR[g]) for g in range(4)])
        self.assertAlmostEqual(stat(np.ones((1, 4)))[0], point, places=10)
        fixed = ag.author_stat(cL, cR, d, "0.1")(np.ones((1, 4)))[0]
        f01 = lambda c: (2 * c[0, 0] / (2 * c[0, 0] + c[0, 1] + c[0, 2])) if (2 * c[0, 0] + c[0, 1] + c[0, 2]) else 0
        self.assertAlmostEqual(fixed, 100 * np.mean([f01(cL[g]) - f01(cR[g]) for g in range(4)]), places=10)

    def test_stratified_synthetic(self):
        sizes = [3, 2]
        W = ag.weights_strata(sizes)
        rng = np.random.Generator(np.random.PCG64(6122103))
        a = rng.integers(3, size=(10000, 3))
        b = rng.integers(2, size=(10000, 2))
        self.assertTrue(np.array_equal(W[5, :3], np.bincount(a[5], minlength=3)))
        self.assertTrue(np.array_equal(W[5, 3:], np.bincount(b[5], minlength=2)))
        # author F1 grouped by family with bases as units: families keep equal weight in every draw
        cnt = np.random.default_rng(1).integers(1, 9, size=(5, 3, 3)).astype(float)
        d = ag.Design(["0:0", "0:1", "0:2", "1:0", "1:1"], ["f0", "f0", "f0", "f1", "f1"], W)
        v = ag.author_value(W[:3], cnt, d.G, d.n_units_g, "max")
        r = 2
        fam = []
        for units, rows in ((a[r], [0, 1, 2]), (b[r], [3, 4])):
            c = sum(cnt[rows[u]] for u in units)
            f = 2 * c[:, 0] / (2 * c[:, 0] + c[:, 1] + c[:, 2])
            fam.append(f.max())
        self.assertAlmostEqual(v[r], np.mean(fam), places=12)

    def test_drop_one_and_counts(self):
        S = np.array([1.0, -2.0, 4.0])
        n = np.array([2.0, 1.0, 5.0])
        d = ag.Design(["a", "b", "c"], ["a", "b", "c"], ag.weights_u(3)[0])
        res, by, drop = d.evaluate(ag.file_mean_stat(S, n))
        self.assertAlmostEqual(res["delta"], 100 * 3 / 8)
        self.assertAlmostEqual(drop[1], 100 * 5 / 7)
        self.assertEqual((res["win"], res["loss"]), (2, 1))
        self.assertEqual(res["worst_group"], "b")
        self.assertAlmostEqual(res["drop_min"], min(100 * 2 / 6, 100 * 5 / 7, 100 * -1 / 3))
        c, _, dropc = d.evaluate(ag.count_stat(np.array([1.0, -3.0, 0.0])), unit="count")
        self.assertEqual(c["delta"], -2.0)
        self.assertEqual(dropc.tolist(), [-3.0, 1.0, -2.0])

    def test_subset_consistency(self):
        """Slicing per-file results for a subset equals building the subset from scratch."""
        rng = np.random.default_rng(2)
        keys = [f"k{i}" for i in range(30)]
        grp = rng.choice(list("ABCDE"), size=30)
        diff = rng.normal(size=30)
        sub = np.array([i % 4 != 0 for i in range(30)])
        names = sorted(set(grp[sub]))
        S = np.array([diff[sub & (grp == g)].sum() for g in names])
        n = np.array([(sub & (grp == g)).sum() for g in names], float)
        full = pd.DataFrame(dict(key=keys, g=grp, d=diff))
        part = full[sub]
        S2 = part.groupby("g")["d"].sum().reindex(names).to_numpy()
        n2 = part.groupby("g").size().reindex(names).to_numpy(float)
        W, _ = ag.weights_u(len(names))
        self.assertTrue(np.allclose(ag.file_mean_stat(S, n)(W), ag.file_mean_stat(S2, n2)(W)))


class Decision(unittest.TestCase):
    def test_states(self):
        good = dict(V=dict(positive=True), F1=dict(positive=True), R=dict(ok=True), L=dict(ok=True))
        U = {"U350": good, "U279": good}
        self.assertEqual(ag.final_state(False, False, True, True, U), "INCOMPLETE")
        self.assertEqual(ag.final_state(True, True, True, True, U), "INSUFFICIENT")
        self.assertEqual(ag.final_state(True, False, False, True, None), "STOP_SYNTH")
        self.assertEqual(ag.final_state(True, False, True, True, U), "ADOPT_C")
        risky = dict(good, R=dict(ok=False))
        self.assertEqual(ag.final_state(True, False, True, True, {"U350": good, "U279": risky}), "HOLD_RISK")
        one = dict(good, F1=dict(positive=False))
        self.assertEqual(ag.final_state(True, False, True, True, {"U350": one, "U279": good}), "NO_STABLE_DOUBLE_WIN")


class FrozenRoster(unittest.TestCase):
    """Real structure: freeze.json overlap holds counts (frozen_list = 71); keys come from roster.csv."""

    def make(self):
        import evaluate_u as eu
        keys = eu.KEYS
        ds = (["YAHOO"] * 40 + ["NAB"] * 30 + ["SMAP"] * 20 + ["MSL"] * 10 + [f"D{i}" for i in range(19) for _ in range(13)]
              + ["D0"] * 3)
        ds[43] = ds[46] = "MSL"
        ds[40] = ds[41] = "NAB"
        pub = pd.DataFrame(dict(order=range(1, 351), key=keys, dataset=ds, overlap=0, overlap_verified=0, T=500,
                                dropped=0, w=125, status="OK"))
        take = {"YAHOO": 30, "NAB": 18, "SMAP": 16, "MSL": 7}
        for d, n in take.items():
            idx = [i for i in range(350) if ds[i] == d and keys[i] not in ("u0044", "u0047")]
            idx = ([43, 46] + idx)[:n] if d == "MSL" else idx[:n]
            pub.loc[idx, "overlap"] = 1
            pub.loc[[i for i in idx if keys[i] not in ("u0044", "u0047")], "overlap_verified"] = 1
        fr = dict(frozen_list=71, frozen_by_dataset=dict(take), constant_run_only=["u0044", "u0047"],
                  verified_whole_or_subsegment=69, classes={"identical": 30, "partial": 2, "u_subsegment_of_p11": 39})
        return eu, fr, pub

    def test_ok_int_and_list(self):
        eu, fr, pub = self.make()
        frozen = eu.check_frozen(fr, pub)
        self.assertEqual(len(frozen), 71)
        eu.check_frozen(dict(fr, frozen_list=list(frozen)), pub,
                        pd.DataFrame(dict(key=frozen, dataset=[pub.set_index("key").dataset[k] for k in frozen])))

    def test_mismatches_fail(self):
        eu, fr, pub = self.make()
        bad = [dict(fr, frozen_list=70), dict(fr, frozen_list=True), dict(fr, frozen_list="71"),
               dict(fr, frozen_by_dataset={"YAHOO": 31, "NAB": 17, "SMAP": 16, "MSL": 7}),
               dict(fr, constant_run_only=["u0044"]), dict(fr, verified_whole_or_subsegment=71),
               dict(fr, frozen_list=sorted(pub.key[pub.overlap == 1])[:-1] + ["u0001"])]
        for f in bad:
            with self.assertRaises(ValueError, msg=str(f)[:80]):
                eu.check_frozen(f, pub)
        p2 = pub.copy()                                   # same total, different dataset breakdown
        i_nab = p2.index[(p2.dataset == "NAB") & (p2.overlap == 1)][0]
        i_d = p2.index[(p2.dataset == "D1") & (p2.overlap == 0)][0]
        p2.loc[i_nab, ["overlap", "overlap_verified"]] = 0
        p2.loc[i_d, ["overlap", "overlap_verified"]] = 1
        with self.assertRaises(ValueError):
            eu.check_frozen(fr, p2)
        p3 = pub.copy()
        p3.loc[p3.key == "u0044", "overlap_verified"] = 1
        with self.assertRaises(ValueError):
            eu.check_frozen(fr, p3)
        with self.assertRaises(ValueError):
            eu.check_frozen(fr, pub, pd.DataFrame(dict(key=sorted(pub.key[pub.overlap == 1])[:-1])))


# ----------------------------------------------------------------------------- fake U dry run
def build_fake_u(root):
    """Fake previous-round tree + sealed predictions for 350 keys with fake datasets and fake labels."""
    from tsb_score_ctx import window_for
    rng = np.random.default_rng(11)
    prev = root / "prev"
    work = root / "work"
    for p in (prev / "private" / "inputs", prev / "private" / "truth", prev / "public" / "tsb_u_detector_v1",
              work / "private" / "pred" / "U", work / "public"):
        p.mkdir(parents=True, exist_ok=True)
    keys = [f"u{i:04d}" for i in range(1, 351)]
    others = [f"D{i:02d}" for i in range(1, 20)]
    sizes = [14] * 17 + [9, 19]                      # unequal group sizes, 266 keys
    ds = ["YAHOO"] * 30 + ["SMAP"] * 16 + ["NAB"] * 28 + ["MSL"] * 10 + sum([[o] * s for o, s in zip(others, sizes)], [])
    ds = [str(v) for v in rng.permutation(ds)]
    for k in ("u0044", "u0047"):
        i = keys.index(k)
        if ds[i] != "MSL":
            j = next(j for j, v in enumerate(ds) if v == "MSL" and keys[j] not in ("u0044", "u0047"))
            ds[i], ds[j] = ds[j], ds[i]
    assert len(ds) == 350 and pd.Series(ds).value_counts()["MSL"] == 10
    assert ds[43] == ds[46] == "MSL"
    frozen = [k for k, d in zip(keys, ds) if d in ("YAHOO", "SMAP")]
    frozen += [k for k, d in zip(keys, ds) if d == "NAB"][:18]
    msl = [k for k, d in zip(keys, ds) if d == "MSL"]
    frozen += ["u0044", "u0047"] + [k for k in msl if k not in ("u0044", "u0047")][:5]
    rows, inputs, files = [], [], {}
    for i, (k, d) in enumerate(zip(keys, ds)):
        T = 300 + 7 * (i % 5)
        x = np.sin(np.arange(T) / (5 + i % 7)) + 0.1 * rng.standard_normal(T)
        y = np.zeros(T, np.int8)
        if i % 13:
            for s, w in ((40 + i % 50, 1), (150, 1 + i % 9), (220, 70 if i % 3 == 0 else 3)):
                y[s:s + w] = 1
                x[s:s + w] += 3
        np.save(prev / "private" / "inputs" / f"{k}.npy", x)
        np.save(prev / "private" / "truth" / f"{k}.npy", y)
        inputs.append(dict(key=k, T=T, windows=1, input_sha256=ev.array_sha(x)))
        rows.append(dict(order=i + 1, key=k, dataset=d, overlap=int(k in frozen),
                         overlap_verified=int(k in frozen and k not in ("u0044", "u0047")), T=T, dropped=0,
                         w=window_for(x), status="OK"))
        fake_pred(x, rng, work / "private" / "pred" / "U" / f"{k}.npz")
        files[f"pred/U/{k}.npz"] = ev.sha_file(work / "private" / "pred" / "U" / f"{k}.npz")
    pd.DataFrame(rows).to_csv(prev / "public" / "tsb_u_detector_v1" / "roster.csv", index=False)
    pd.DataFrame(inputs).to_csv(prev / "private" / "inputs.csv", index=False)
    # mirror the real layout: keys only in roster.csv / overlap.csv, counts only in freeze.json
    pd.DataFrame(dict(key=sorted(frozen), dataset=[ds[keys.index(k)] for k in sorted(frozen)],
                      **{"class": ["partial" if k in ("u0044", "u0047") else "identical" for k in sorted(frozen)]},
                      status="fake", max_overlap=1.0, rtol=0.0, atol=0.0)).to_csv(
        prev / "public" / "tsb_u_detector_v1" / "overlap.csv", index=False)
    ev.dump_json(dict(overlap=dict(frozen_list=71, constant_run_only=["u0044", "u0047"], verified_whole_or_subsegment=69,
                                   classes={"identical": 69, "partial": 2}, note="fixture",
                                   frozen_by_dataset={"MSL": 7, "NAB": 18, "SMAP": 16, "YAHOO": 30})),
                 prev / "private" / "freeze.json")
    # predictor's same-batch replay table (sealed, FORMATS.md columns) and timing log
    rep = work / "private" / "pred" / "U" / "n0_replay.csv"
    rep.write_text("key,T,windows,identical,max_abs\n" + "".join(f"{r['key']},{r['T']},1,1,0.0\n" for r in inputs))
    files["pred/U/n0_replay.csv"] = ev.sha_file(rep)
    (work / "logs").mkdir(parents=True, exist_ok=True)
    (work / "logs" / "predict_U.jsonl").write_text("".join(json.dumps(dict(event="series", status="ok", key=r["key"],
                                                                          seconds=1.5)) + "\n" for r in inputs))
    ev.dump_json(dict(files=files, utc="fixture", counts=dict(keys=350)), work / "private" / "pred" / "U" / "SEAL.json")
    return work, prev


def _score_task(args):
    import tsb_worker_ctx as tw
    bdir, out, key, idx = args
    return tw.run_one(Namespace(bundles=bdir, out=out, host="orig", push=None), key, idx)


@unittest.skipIf(os.environ.get("CTX_DRYRUN", "1") == "0", "dry run disabled")
class DryRunU(unittest.TestCase):
    def test_fake_u_end_to_end(self):
        import multiprocessing as mp
        import subprocess
        import evaluate_u as eu
        import check_bundle
        root = Path(tempfile.mkdtemp(prefix="ctx_dry_"))
        old = {k: os.environ.get(k) for k in ("WORK", "U_PREV")}
        try:
            work, prev = build_fake_u(root)
            os.environ["WORK"], os.environ["U_PREV"] = str(work), str(prev)
            ev._seal_cmd("U")
            ev._ksel_cmd("U")
            self.assertEqual(eu.seal_counts()[0], eu.REQUIRED)
            eu.bundles()
            p = eu.paths()
            tasks = [(str(p["B"]), str(p["S"]), k, i) for k in eu.KEYS for i in range(8)]
            with mp.get_context("fork").Pool(int(os.environ.get("CTX_PROCS", "12"))) as pool:
                res = pool.map(_score_task, tasks, chunksize=8)
            self.assertFalse(any(r["error"] for r in res))
            out = subprocess.run([sys.executable, "-B", str(HERE / "merge_u_ctx.py"), str(work)], capture_output=True, text=True)
            self.assertIn("DONE", out.stdout, out.stdout + out.stderr)
            eu.events(8)
            eu.aggregate_u()
            E = work / "private" / "eval"
            ev.dump_json(dict(stage="confirm", M=dict(passed=True), D=dict(status="PASS", passed=True,
                                                                          conditions={"x": {"ok": True}})),
                         E / "confirm" / "agg.json")
            off8 = pd.read_csv(work / "public" / "u" / "official" / "Uni_ctx_flank_Bi.csv")
            self.assertTrue((off8["Time"] == 1.5).all() and list(off8["file"]) == eu.KEYS)
            rp = pd.read_csv(work / "public" / "u" / "n0_replay.csv", keep_default_na=False)
            sb = rp[rp["check"] == "same_batch_replay"]
            self.assertEqual(sb[sb["quantity"] == "identical"]["match"].astype(int).tolist(), [1])
            hist = rp[rp["check"] == "history"]
            self.assertTrue(len(hist) > 0 and (hist["this_round"] != "").all())   # alpha strings joined
            dec = eu.decide()
            self.assertIn(dec["decision"], ("ADOPT_C", "HOLD_RISK", "NO_STABLE_DOUBLE_WIN", "INSUFFICIENT"))
            prs = pd.read_csv(work / "public" / "u" / "paired.csv", keep_default_na=False)
            self.assertEqual(set(prs["scope"]), {"U350", "U279", "U281"})
            ro = pd.read_csv(work / "public" / "u" / "roster.csv", dtype={"key": str})
            self.assertEqual(int(ro["U279"].sum()), 279)
            v = prs[(prs["metric"] == "VUS-PR") & (prs["method"] == "ctx_flank") & (prs["direction"] == "Bi") &
                    (prs["ref_method"] == "N0")]
            self.assertTrue((v["n_common"].astype(int) == v["n_two_class"].astype(int)).all())
            self.assertEqual(int(v[v["scope"] == "U350"]["n_total"].iloc[0]), 350)
            self.assertEqual(int(v[v["scope"] == "U279"]["n_total"].iloc[0]), 279)
            self.assertEqual(int(v[v["scope"] == "U281"]["draws"].iloc[0]), 0)
            # U279 per-file slicing equals recomputation from the U350 per-file table
            risk = pd.read_csv(work / "public" / "u" / "risk.csv", dtype={"key": str, "alpha": str}, keep_default_na=False)
            f = risk[risk["level"] == "file"].drop_duplicates(["key", "method", "direction", "alpha"])
            u279 = set(ro[ro["U279"] == 1]["key"])
            tot = f[f["key"].isin(u279) & (f["method"] == "ctx_flank") & (f["direction"] == "Bi") & (f["alpha"] == "0.1")]["FP"].astype(int).sum()
            agg = risk[(risk["level"] == "ALL") & (risk["scope"] == "U279") & (risk["method"] == "ctx_flank") &
                       (risk["direction"] == "Bi") & (risk["alpha"] == "0.1")]["FP"].astype(int).iloc[0]
            self.assertEqual(tot, agg)
            # minimal A-files so the bundle checker can run on the fake public tree
            pub = work / "public"
            for name in check_bundle.REQ_A:
                if not (pub / name).exists():
                    (pub / name).write_text("fixture\n")
            (pub / "code").mkdir(exist_ok=True)
            for name in ("references.csv", "release_gate.json"):
                (pub / "u" / name).write_text("fixture\n")
            self.assertEqual(check_bundle.main([str(pub), "--seal", str(work / "private" / "pred" / "U")]), 0)
            # a deleted key must fail
            t = pd.read_csv(pub / "u" / "roster.csv", dtype={"key": str})
            t[t["key"] != "u0100"].to_csv(pub / "u" / "roster.csv", index=False)
            self.assertEqual(check_bundle.main([str(pub)]), 1)
            t.to_csv(pub / "u" / "roster.csv", index=False)
            self.assertEqual(check_bundle.main([str(pub)]), 0)
            # a modified sealed digest must fail
            sp = work / "private" / "pred" / "U" / "SEAL.json"
            s = json.loads(sp.read_text())
            s["files"]["pred/U/u0007.npz"] = "0" * 64
            os.chmod(sp, 0o600)
            sp.write_text(json.dumps(s))
            self.assertEqual(check_bundle.main([str(pub), "--seal", str(sp.parent)]), 1)
            # a modified public file digest must fail
            from nf_export import sums
            sums(pub)
            self.assertEqual(check_bundle.main([str(pub)]), 0)
            with open(pub / "u" / "paired.csv", "a") as fh:
                fh.write("\n")
            self.assertEqual(check_bundle.main([str(pub)]), 1)
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            if os.environ.get("CTX_KEEP_DRY") != "1":
                shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run without -O")
    unittest.main()

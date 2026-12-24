#!/usr/bin/env python3
"""Tests for gen_synth.py (agent VG). Run: $PY -B -m pytest -q test_gen.py  (or -m unittest test_gen).
CONFIRM is only built in memory or into a temporary directory; no values are printed."""
import csv
import os
import re
import subprocess
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_synth as G  # noqa: E402

_CACHE = {}


def split(name):
    if name not in _CACHE:
        _CACHE[name] = G.build_split(name)
    return _CACHE[name]


def by_base(sd, f, b):
    return [bd for bd in sd["bases"] if bd["family"] == f and bd["base"] == b][0]


class TestDeterminism(unittest.TestCase):
    def test_rebuild_identical(self):
        a, b = split("dev"), G.build_split("dev")
        self.assertEqual([t["key"] for t in a["T"]], [t["key"] for t in b["T"]])
        self.assertEqual(a["orders"], b["orders"])
        for ta, tb in zip(a["T"], b["T"]):
            self.assertTrue(np.array_equal(ta["x"], tb["x"]) and np.array_equal(ta["label"], tb["label"]))
        for qa, qb in zip(a["FR"], b["FR"]):
            for k in ("q", "b1", "b2"):
                self.assertTrue(np.array_equal(qa[k], qb[k]))
        for pa, pb in zip(a["FP"], b["FP"]):
            self.assertTrue(np.array_equal(pa["x"], pb["x"], equal_nan=True))
            self.assertTrue(np.array_equal(pa["cands"], pb["cands"]))

    def test_seed_streams(self):
        r1 = G.rng(6211101, 0, 0, 1, 1).normal(size=5)
        r2 = G.rng(6211101, 0, 0, 1, 1).normal(size=5)
        r3 = G.rng(6211101, 0, 0, 0, 1).normal(size=5)
        self.assertTrue(np.array_equal(r1, r2))
        self.assertFalse(np.array_equal(r1, r3))


class TestSplitSeparation(unittest.TestCase):
    def test_disjoint(self):
        d, c = split("dev"), split("confirm")
        self.assertEqual(len(d["bases"]), 16)
        self.assertEqual(len(c["bases"]), 64)
        self.assertEqual(len(G.split_digests(d) & G.split_digests(c)), 0)
        kd = {t["key"] for t in d["T"] + d["FR"] + d["FP"]}
        kc = {t["key"] for t in c["T"] + c["FR"] + c["FP"]}
        self.assertFalse(kd & kc)
        self.assertTrue(all("-dev-" in k for k in kd) and all("-confirm-" in k for k in kc))
        self.assertTrue(G.cross_split_dedup(d)["ok"])

    def test_profiles_differ(self):
        u = np.linspace(-1, 1, 181)
        for f in range(4):
            self.assertFalse(np.allclose(G._profile("dev", f, u), G._profile("confirm", f, u)))

    def test_confirm_counts_no_controls(self):
        c = split("confirm")
        self.assertEqual(len(c["T"]), 512)
        self.assertEqual(len(c["FR"]), 256)
        self.assertEqual(len(c["FP"]), 128)
        self.assertTrue(all(q["kind"] == "main" for q in c["FR"] + c["FP"]))


class TestFullSequences(unittest.TestCase):
    def _all(self):
        for name in ("dev", "confirm"):
            for t in split(name)["T"]:
                yield name, t

    def test_lengths_and_params(self):
        for name in ("dev", "confirm"):
            for bd in split(name)["bases"]:
                p = bd["full"]["params"]
                b, f = bd["base"], bd["family"]
                self.assertEqual(p["T"], 3600 + (0, 17, 59)[b % 3])
                self.assertTrue(0.10 <= p["amplitude"] <= 0.18 and 0.003 <= p["noise_sd"] <= 0.012)
                self.assertTrue(0 <= p["phi"] < 2 * np.pi)
                self.assertTrue(all(-4 <= j <= 4 for j in p["jitter"]) and len(p["jitter"]) == 20)
                self.assertEqual(p["reg_width"], (1, 5, 11, 19)[(b + f) % 4])
                self.assertEqual(p["polarity"], 1 if b % 2 == 0 else -1)

    def test_variant_events(self):
        exp_bins = {"T1": ["one", "one"], "T3": ["two60", "two60"], "T4": ["two60"] * 4, "T5": ["two60"] * 2,
                    "T6": ["long", "one", "one"], "T7": ["one", "two60", "two60", "two60", "one"]}
        for name, t in self._all():
            v, ev = t["variant"], t["events"]
            self.assertEqual(len(ev), G.EXPECTED_EVENTS[v])
            self.assertEqual(int(t["label"].sum()), sum(e["width"] for e in ev))
            self.assertEqual([(e["start"], e["end"]) for e in ev], G.runs(t["label"]))
            if v in exp_bins:
                self.assertEqual([e["width_bin"] for e in ev], exp_bins[v], (name, v))

    def test_variant_positions(self):
        for name in ("dev", "confirm"):
            for bd in split(name)["bases"]:
                b, p = bd["base"], bd["full"]["params"]
                V = bd["full"]["variants"]
                w, c = p["reg_width"], p["reg_centers"]
                self.assertFalse(V["T0"]["label"].any())
                self.assertEqual([(e["start"], e["end"]) for e in V["T1"]["events"]], [(932, 933), (2372, 2373)])
                t2 = [(e["start"], e["end"], e["kind"], e["injection_ids"]) for e in V["T2"]["events"]]
                s6, s14 = c[6] - w // 2, c[14] - w // 2
                self.assertEqual(t2, [(s6, s6 + w, "missing_pulse", "0"), (s14, s14 + w, "move_old", "1"),
                                      (s14 + 32, s14 + 32 + w, "move_new", "1")])
                w1, w2 = (2, 4, 8, 15)[b % 4], (16, 17, 31, 60)[b % 4]
                self.assertEqual([(e["start"], e["end"]) for e in V["T3"]["events"]],
                                 [(960 - w1 // 2, 960 - w1 // 2 + w1), (2399 - w2 // 2, 2399 - w2 // 2 + w2)])
                g9, g15 = (1, 4) if b % 2 == 0 else (12, 32)
                exp4 = [(1640, 1645), (1645 + g9, 1650 + g9), (2720, 2725), (2725 + g15, 2730 + g15)]
                self.assertEqual([(e["start"], e["end"]) for e in V["T4"]["events"]], exp4)
                self.assertEqual([(e["start"], e["end"]) for e in V["T5"]["events"]],
                                 [(1640, 1650 + g9), (2720, 2730 + g15)])
                L = (61, 120, 240)[b % 3]
                self.assertEqual([(e["start"], e["end"]) for e in V["T6"]["events"]],
                                 [(1080, 1080 + L), (1084 + L, 1085 + L), (2880, 2881)])
                T = p["T"]
                self.assertEqual([(e["start"], e["end"]) for e in V["T7"]["events"]],
                                 [(0, 1), (753, 760), (933, 940), (1113, 1120), (T - 1, T)])

    def test_changes_only_on_labels(self):
        for name in ("dev", "confirm"):
            for bd in split(name)["bases"]:
                m = bd["full"]["mother"]
                for v, d in bd["full"]["variants"].items():
                    self.assertTrue(np.array_equal(d["x"] != m, d["label"] > 0), (name, v))

    def test_t4_t5_only_middle(self):
        for name in ("dev", "confirm"):
            for bd in split(name)["bases"]:
                V = bd["full"]["variants"]
                diff = np.flatnonzero(V["T4"]["x"] != V["T5"]["x"])
                g9, g15 = bd["full"]["params"]["t4_gaps"]
                exp = np.concatenate([np.arange(1645, 1645 + g9), np.arange(2725, 2725 + g15)])
                self.assertTrue(np.array_equal(diff, exp))
                pol = bd["full"]["params"]["polarity"]
                self.assertTrue(np.allclose((V["T5"]["x"] - V["T4"]["x"])[exp], pol * 0.12))

    def test_t2_removal_keeps_noise(self):
        bd = by_base(split("dev"), 1, 2)
        x = bd["full"]["variants"]["T2"]["x"]
        e = bd["full"]["variants"]["T2"]["events"][0]
        m = bd["full"]["mother"]
        # removed support equals mother minus the pulse (same noise)
        w = bd["full"]["params"]["reg_width"]
        pol = bd["full"]["params"]["polarity"]
        self.assertTrue(np.allclose(m[e["start"]:e["end"]] - x[e["start"]:e["end"]], pol * 0.2 * G.pulse(w)))


class TestFixedR(unittest.TestCase):
    def test_pairs(self):
        for name in ("dev", "confirm"):
            for bd in split(name)["bases"]:
                fr = [q for q in bd["fixed"]["fr"] if q["kind"] == "main"]
                self.assertEqual(len(fr), 4)
                w = bd["fixed"]["params"]["reg_width"]
                sup = np.arange(90 - w // 2, 90 - w // 2 + w)
                for hp in (True, False):
                    j = [q for q in fr if q["has_peak"] == hp and q["version"] == "甲"][0]
                    y = [q for q in fr if q["has_peak"] == hp and q["version"] == "乙"][0]
                    self.assertEqual(j["q"].tobytes(), y["q"].tobytes())
                    for k in ("b1", "b2"):
                        self.assertTrue(np.array_equal(np.flatnonzero(j[k] != y[k]), sup))
                    # expected anomalous side flips with has_peak
                    self.assertEqual((j["expected_anomalous"], y["expected_anomalous"]), (0, 1) if hp else (1, 0))
                    self.assertEqual(j["direction"], "extra" if hp else "missing")
                    self.assertEqual(j["pair_id"], y["pair_id"])
                # shared non-intervention part: B arrays shared across has_peak / no-peak Q
                a = [q for q in fr if q["version"] == "甲"]
                self.assertTrue(np.array_equal(a[0]["b1"], a[1]["b1"]) and np.array_equal(a[0]["b2"], a[1]["b2"]))
                for q in bd["fixed"]["fr"]:
                    for k in ("q", "b1", "b2"):
                        self.assertTrue(q[k].min() > -0.1 and q[k].max() < 1.1 and q[k].shape == (180,))

    def test_pollution_dev_only(self):
        d = split("dev")
        pol = [q for q in d["FR"] if q["kind"] == "pollution"]
        self.assertEqual(len(pol), 8)
        self.assertTrue(all(q["base"] == 0 for q in pol))
        self.assertLessEqual(len(pol), 32)


class TestFixedP(unittest.TestCase):
    def test_pairs(self):
        for name in ("dev", "confirm"):
            for bd in split(name)["bases"]:
                fp = bd["fixed"]["fp"]
                rec = [p for p in fp if p["kind"] == "main" and p["version"] == "recovery"][0]
                per = [p for p in fp if p["kind"] == "main" and p["version"] == "persistent"][0]
                g = (1, 4, 12, 32)[(bd["base"] + bd["family"]) % 4]
                self.assertEqual(rec["gap"], g)
                o = 60
                self.assertTrue(np.array_equal(np.flatnonzero(rec["x"] != per["x"]), np.arange(o + 75, o + 75 + g)))
                pol = bd["fixed"]["params"]["polarity"]
                self.assertTrue(np.allclose((per["x"] - rec["x"])[o + 75:o + 75 + g], pol * 0.12))
                for p in (rec, per):
                    self.assertEqual(p["seg"].tolist(), [o + 55, o + 136])
                    self.assertEqual(int(p["anchor"]), o + 72)
                    self.assertEqual(sorted(p["cands"].tolist()), [o + 77 + g, o + 126])
                    self.assertEqual(p["cands"].dtype, np.int64)
                self.assertEqual(rec["expected_choice"], str(o + 77 + g))
                self.assertEqual((rec["expected_recovery"], per["expected_choice"], per["expected_recovery"]),
                                 ("yes", "none", "no"))
                # the two peaks: polarity*(0.12+0.14 p(5,l)) over the base view
                base_view = bd["fixed"]["series"][120:420]
                dp = pol * (0.12 + 0.14 * G.pulse(5))
                self.assertTrue(np.allclose(rec["x"][o + 70:o + 75] - base_view[o + 70:o + 75], dp))
                self.assertTrue(np.allclose(rec["x"][o + 75 + g:o + 80 + g] - base_view[o + 75 + g:o + 80 + g], dp))
                # outside the two peaks the recovery version equals the background
                mask = np.ones(300, bool)
                mask[o + 70:o + 75] = False
                mask[o + 75 + g:o + 80 + g] = False
                self.assertTrue(np.array_equal(rec["x"][mask], base_view[mask]))

    def test_candidate_order_not_fixed(self):
        d, c = split("dev"), split("confirm")
        firsts = [int(p["cands"][0]) == int(p["correct_pos"]) for p in d["FP"] + c["FP"] if p["kind"] == "main"]
        self.assertTrue(0 < sum(firsts) < len(firsts))

    def test_dev_controls(self):
        d = split("dev")
        ctrl = [p for p in d["FP"] if p["kind"] != "main"]
        self.assertEqual(sorted({p["kind"] for p in ctrl}), ["all_wrong", "missing_edge", "normal_peak"])
        self.assertEqual(len(ctrl), 12)
        for p in ctrl:
            if p["kind"] == "missing_edge":
                self.assertTrue(np.isnan(p["x"][:95]).all() and np.isfinite(p["x"][95:]).all())
            else:
                self.assertTrue(np.isfinite(p["x"]).all())
            if p["kind"] in ("all_wrong", "normal_peak"):
                self.assertEqual(p["expected_choice"], "none")


PUBLIC_FIELDS = {"FR": {"q", "b1", "b2"}, "FP": {"x", "seg", "anchor", "cands"}}
LEAK_WORDS = re.compile(r"family|variant|base|T[0-7]\b|recovery|persistent|peak|甲|乙|answer|truth|label", re.I)


class TestWriteAndLeak(unittest.TestCase):
    def _gen(self, tmp, split_name):
        script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gen_synth.py")
        cmd = [sys.executable, "-B", script, "--split", split_name, "--out", tmp]
        if split_name == "confirm":
            cmd.append("--i-am-authorized-to-generate-confirm")
        return subprocess.run(cmd, capture_output=True, text=True)

    def _check_public(self, tmp, s):
        inp = os.path.join(tmp, "inputs", "synth", s)
        self.assertEqual(sorted(os.listdir(inp)), ["FP", "FR", "T", "keys_FP.txt", "keys_FR.txt", "keys_T.txt"])
        pat = {"T": rf"^T-{s}-[0-9a-f]{{8}}$", "FR": rf"^FR-{s}-[0-9a-f]{{8}}$", "FP": rf"^FP-{s}-[0-9a-f]{{8}}$"}
        for name in ("T", "FR", "FP"):
            keys = open(os.path.join(inp, f"keys_{name}.txt"), encoding="utf-8").read().split("\n")
            self.assertEqual(keys[-1], "")
            keys = keys[:-1]
            self.assertTrue(all(re.match(pat[name], k) for k in keys))
            self.assertEqual(len(set(keys)), len(keys))
            files = sorted(os.listdir(os.path.join(inp, name)))
            ext = ".npy" if name == "T" else ".npz"
            self.assertEqual(files, sorted(k + ext for k in keys))
            for fn in files:
                self.assertIsNone(LEAK_WORDS.search(fn[:-4]))
                p = os.path.join(inp, name, fn)
                if name == "T":
                    a = np.load(p, allow_pickle=False)
                    self.assertEqual(a.dtype, np.float64)
                    self.assertEqual(a.ndim, 1)
                else:
                    with np.load(p, allow_pickle=False) as z:
                        self.assertEqual(set(z.files), PUBLIC_FIELDS[name])
                        if name == "FR":
                            self.assertTrue(all(z[k].dtype == np.float64 and z[k].shape == (180,) for k in z.files))
                        else:
                            self.assertEqual(z["x"].dtype, np.float64)
                            for k in ("seg", "anchor", "cands"):
                                self.assertEqual(z[k].dtype, np.int64)
        return inp

    def test_dev_write_refuse_and_private(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = self._gen(tmp, "dev")
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            inp = self._check_public(tmp, "dev")
            prv = os.path.join(tmp, "private", "synth", "dev")
            for f in ("manifest.csv", "generator.json", "events_T.csv", "answers_FR.csv", "answers_FP.csv"):
                self.assertTrue(os.path.isfile(os.path.join(prv, f)))
            keys_t = open(os.path.join(inp, "keys_T.txt")).read().split()
            self.assertEqual(sorted(os.listdir(os.path.join(prv, "truth_T"))), sorted(k + ".npy" for k in keys_t))
            for k in keys_t[:20]:
                x = np.load(os.path.join(inp, "T", k + ".npy"))
                y = np.load(os.path.join(prv, "truth_T", k + ".npy"))
                self.assertEqual((y.dtype, y.shape), (np.dtype(np.int8), x.shape))
            with open(os.path.join(prv, "events_T.csv"), encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(list(rows[0].keys())[:7],
                             ["key", "event_id", "start", "end", "width_bin", "kind", "injection_ids"])
            # truth file equals events
            k = rows[0]["key"]
            y = np.load(os.path.join(prv, "truth_T", k + ".npy"))
            evs = [(int(r["start"]), int(r["end"])) for r in rows if r["key"] == k]
            self.assertEqual(evs, G.runs(y))
            # refuse overwrite
            r2 = self._gen(tmp, "dev")
            self.assertNotEqual(r2.returncode, 0)
            self.assertIn("refusing", r2.stderr)

    def test_confirm_requires_flag_and_writes_only_to_temp(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gen_synth.py")
            r = subprocess.run([sys.executable, "-B", script, "--split", "confirm", "--out", tmp],
                               capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)
            self.assertFalse(os.path.exists(os.path.join(tmp, "inputs")))
            r = self._gen(tmp, "confirm")
            self.assertEqual(r.returncode, 0, r.stderr[-500:])
            self._check_public(tmp, "confirm")
            self.assertEqual(len(os.listdir(os.path.join(tmp, "inputs", "synth", "confirm", "T"))), 512)
            self.assertEqual(len(os.listdir(os.path.join(tmp, "inputs", "synth", "confirm", "FR"))), 256)
            self.assertEqual(len(os.listdir(os.path.join(tmp, "inputs", "synth", "confirm", "FP"))), 128)


if __name__ == "__main__":
    unittest.main()

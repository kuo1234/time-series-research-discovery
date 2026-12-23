"""Offline preflight in the staged directory. Only fixture seeds are used."""

import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import alternatives as alt
import gpu11
import numpy as np
from design11 import digest, dump

import design12 as d
import reader12 as r
import summary12 as s
from contract12 import manifest, verify_draw


class Tests(unittest.TestCase):
    def setUp(self):
        self.rows = d.roster("a1" * 16)

    def test_draw(self):
        self.assertEqual(
            digest(dump(self.rows)),
            "2e02158d8ccb18f9d37234fc29603c5dd26b36a96e8aa56b0ce9da1d8848beb6",
        )
        self.assertEqual(len(self.rows), 3840)
        pin = Path("PIN").read_text().strip()
        raw = dump(manifest(pin, "a1" * 16))
        self.assertEqual(verify_draw(raw, pin, digest(raw))["rows"], self.rows)
        with self.assertRaises(ValueError):
            verify_draw(raw, pin, "0" * 64)
        modified = json.loads(raw)
        modified["rows"][1]["p"] = 55
        x = dump(modified)
        with self.assertRaises(ValueError):
            verify_draw(x, pin, digest(x))

    def test_schedule(self):
        for i in range(0, d.N, 60):
            block = self.rows[i : i + 60]
            self.assertEqual({r["block"] for r in block}, {i // 60})
            self.assertEqual(len({r["grid"] for r in block}), 2)
            for j in range(0, 25, 5):
                self.assertEqual(
                    len(
                        {
                            (r["p"], r["sigma"], r["phase"], r["noise"])
                            for r in block[j : j + 5]
                        }
                    ),
                    1,
                )
            for j in (44, 48):
                group = block[j : j + 4]
                self.assertEqual(tuple(r["alpha"] for r in group), d.ALPHAS)
                self.assertEqual(
                    len({(r["p"], r["phase"], r["second"], r["noise"]) for r in group}),
                    1,
                )
            self.assertEqual(len({r["noise"] for r in block}), 34)
        signals = [d.signal(r) for r in self.rows[:60]]
        self.assertTrue(np.isfinite(signals).all())
        self.assertEqual(len({v.tobytes() for v in signals}), 60)

    def test_reader(self):
        t = np.arange(28, 601, 4)
        x = np.zeros((3, 16, 3, 144), dtype="f")
        x[0] = np.cos(2 * np.pi * t / 65)
        x[1] = 0.9 * np.cos(2 * np.pi * t / 72) + 0.03 * np.cos(2 * np.pi * t / 144)
        y = r.predict(x)
        self.assertEqual(len(y), 51)
        self.assertTrue(all(col[2] == 0 for col in y.values()))
        np.testing.assert_array_equal(y["N6.new"], [65, 144, 0])
        for j in (13, 15):
            np.testing.assert_array_equal(y[r.REPS[j] + ".new"], alt.decode(x[:, j]))
        self.assertEqual(y["odd.N9"][1], 144)
        with self.assertRaises(ValueError):
            r.predict(x[:, :-1])
        x[0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            r.predict(x)

    def test_decision(self):
        truth = np.array(
            [
                v["p"] / (2 if v.get("alpha") == 0 else 1)
                if v["task"] in ("D", "ratio", "sharp")
                else 0
                for v in self.rows
            ]
        )
        y = {k: truth.copy() for k in r.predict(np.zeros((1, 16, 3, 144)))}
        for i in range(64):
            y["N9.new"][i * 60] = 0
            if i < 48:
                y["N12.new"][i * 60] = 0
        m = s.summarize(self.rows, y)
        self.assertTrue(m["primary"]["advance"])
        self.assertEqual(m["primary"]["net"], 48)
        self.assertFalse(m["secondary"]["supported"])
        self.assertEqual(len(m["coverage"]["new"]["pairs"]), 120)
        self.assertEqual(m["systems"]["N6.new"]["controls"]["true_half"]["hit"], 128)
        json.dumps(m, allow_nan=False)
        y["N12.new"][0] = truth[0]
        self.assertFalse(s.summarize(self.rows, y)["primary"]["pass"])
        y["N12.new"][0] = 0
        y["N6.new"][25] = 44
        self.assertFalse(s.summarize(self.rows, y)["primary"]["checks"]["total"])
        y["N6.new"][25] = 0
        for i in range(48):
            y["N6.new"][i * 60 + 1] = 0
            y["N12.new"][i * 60 + 1] = 0
        self.assertTrue(s.summarize(self.rows, y)["secondary"]["supported"])
        for i in range(4):
            y["odd.N9"][i * 60 + 44] *= 2
        self.assertFalse(s.summarize(self.rows, y)["secondary"]["supported"])

    @unittest.skipUnless(find_spec("torch"), "torch only on lab")
    def test_hooks(self):
        import torch

        blocks = torch.nn.ModuleList(torch.nn.Identity() for _ in range(12))
        vis = SimpleNamespace(
            transformer=SimpleNamespace(resblocks=blocks), ln_post=lambda y: 2 * y
        )

        def fake(x, *args, **kwargs):
            a = torch.zeros((len(x), 226, 896))
            for layer in blocks:
                a = layer(a + 1)
            return None, None, (2 * a[:, 1:]).unsqueeze(2)

        model = SimpleNamespace(model=SimpleNamespace(visual=vis), encode_image=fake)
        z = gpu11.columns(model, [(0, np.zeros(2))], "cpu")
        np.testing.assert_array_equal(z[:, 0, 0, 0], [*range(1, 13), 6, 12, 18, 24])
        vis.ln_post = lambda y: y
        with self.assertRaises(ValueError):
            gpu11.columns(model, [(0, np.zeros(2))], "cpu")
        self.assertFalse(any(layer._forward_hooks for layer in blocks))


if __name__ == "__main__":
    unittest.main(verbosity=2)

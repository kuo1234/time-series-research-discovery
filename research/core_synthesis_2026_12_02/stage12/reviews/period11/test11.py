"""Offline contract tests. No model download or clinical inputs."""

import importlib.util
import json
import unittest
from types import SimpleNamespace

import numpy as np

import design11 as d
import gpu11 as g
import reader11 as r
from summary11 import summarize


class Tests(unittest.TestCase):
    def test_design(self):
        rows = d.roster()
        self.assertEqual(d.digest(d.dump(rows)), g.ROSTER)
        self.assertEqual(len(rows), d.N)
        for seed in {x["grid"] for x in rows}:
            s = d.starts(seed)
            self.assertEqual((len(s), s[0], s[-1]), (77, 0, 4560))
            self.assertTrue((s % 4 == 0).all() and (np.diff(s) > 0).all())
        for i, x in enumerate(rows):
            if x["task"] == "A" and x["grid"]:
                np.testing.assert_array_equal(d.signal(x), d.signal(rows[i + 1]))
        cases = [
            x
            for x in rows
            if x["task"] == "C"
            and x["block"] == 0
            and x["p"] == 40
            and x["sigma"] == 0.06
        ]
        full, trend, low, both = map(d.signal, cases)
        np.testing.assert_allclose(trend - full, d.R**2, atol=1e-14)
        np.testing.assert_allclose(both - low, trend - full, atol=1e-14)
        np.testing.assert_allclose(
            full - low,
            0.92 * np.sin(2 * np.pi * (d.T / 40 + cases[0]["phase"])),
            atol=1e-14,
        )

    def test_reader(self):
        y = np.cos(2 * np.pi * r.LAGS / 33.5)
        x = np.broadcast_to(y, (1, 16, 3, 144))
        self.assertEqual(r.predict(x)["Nmix.QD"][0], 33.5)
        self.assertEqual(r.dip(x[0])[0], 32)
        self.assertFalse(
            any(vals.any() for vals in r.predict(np.zeros_like(x)).values())
        )
        with self.assertRaises(ValueError):
            r.predict(x[:, :, :, :-1])
        with self.assertRaises(ValueError):
            r.predict(x * np.nan)

    def test_combine(self):
        base = np.array([0, 0, 0, 0, 50, 50, 100, 100, 100])
        mids = np.array(
            [
                [0, 0, 0],
                [42, 40, 0],
                [0, 45, 40],
                [43, 41, 40],
                [100, 101, 99],
                [100, 101, 0],
                [50, 50, 51],
                [199, 205, 221],
                [102, 102, 100],
            ]
        )
        np.testing.assert_array_equal(
            r.combine(base, mids), [0, 41, 0, 40.5, 100, 50, 50, 100, 100]
        )

    def test_curve(self):
        s = d.starts(73)
        c = np.random.default_rng(33).normal(size=(77, 15, 896)).astype("f")
        a = g.curves(c, s)
        values = np.zeros((1200, 896))
        for off, v in zip(s // 4, c - c.mean(0)):
            values[off : off + 60] += v.repeat(4, axis=0)
        values /= np.linalg.norm(values, axis=1, keepdims=True)
        for block, z in zip(a, (values, values[:600], values[600:])):
            for j in (0, 1, 70, 143):
                lag = 7 + j
                self.assertAlmostEqual(
                    float(block[j]), float((z[:-lag] * z[lag:]).sum(1).mean()), places=6
                )

    def test_decision(self):
        rows = d.roster()
        y = np.array([r["p"] if r["task"] == "D" else 0 for r in rows])
        systems = {
            f"{k}.QD": y.copy()
            for k in ("N3", "N6", "N9", "N12", "Nmix", "X3", "X6", "X9", "X12")
        }
        for i, x in enumerate(rows):
            if x["task"] == "D" and x["wave"] == "weak":
                systems["N12.QD"][i] = 0
        result = summarize(rows, systems)
        self.assertEqual(result["primary"]["gain"], 160)
        self.assertTrue(result["primary"]["advance"])
        json.dumps(result, allow_nan=False)
        j = next(i for i, x in enumerate(rows) if x["task"] == "negative")
        systems["Nmix.QD"][j] = 44
        self.assertFalse(summarize(rows, systems)["primary"]["negative_guard"])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional CPU hook fixture")
    def test_hooks(self):
        import torch

        blocks = torch.nn.ModuleList(torch.nn.Identity() for _ in range(12))
        vis = SimpleNamespace(
            transformer=SimpleNamespace(resblocks=blocks), ln_post=lambda y: 2 * y
        )

        def fake(x, *args, **kwargs):
            y = torch.zeros((len(x), 226, 896))
            y[:, 0, :] = -100
            for i, block in enumerate(blocks):
                y = y + 1
                if i % 2:
                    y = block(y.transpose(0, 1)).transpose(0, 1)
                else:
                    y = block(y)
            return None, None, (2 * y[:, 1:]).unsqueeze(2)

        model = SimpleNamespace(model=SimpleNamespace(visual=vis), encode_image=fake)
        out = g.columns(model, [(0, np.zeros(3)), (3, np.zeros(2))], "cpu")
        self.assertEqual(out.shape, (16, 5, 15, 896))
        for m, v in zip(out, [*range(1, 13), 6, 12, 18, 24]):
            self.assertTrue((m == v).all())
        vis.ln_post = lambda y: y
        with self.assertRaises(ValueError):
            g.columns(model, [(0, np.zeros(1))], "cpu")
        self.assertFalse(any(m._forward_hooks for m in blocks))


if __name__ == "__main__":
    unittest.main(verbosity=2)

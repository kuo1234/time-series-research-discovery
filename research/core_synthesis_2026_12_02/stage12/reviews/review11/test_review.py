"""Offline checks with no lab data or network."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import alternatives as alt
import portable
from independent import L, vote


class ReviewTests(unittest.TestCase):
    def test_fused_and_unrecognized(self):
        portable.test_rounding()
        rows = portable.corrected(portable.design.roster())
        for i, j, v in portable.uniforms(fused=True):
            for r in rows[i:j]:
                r["p"] = v
        self.assertEqual(
            portable.design.digest(portable.design.dump(rows)), portable.FUSED
        )
        with (
            patch.object(portable.design, "roster", return_value=rows),
            tempfile.TemporaryDirectory() as folder,
        ):
            bad = Path(folder) / "bad.npz"
            bad.write_bytes(b"not a release")
            with self.assertRaisesRegex(ValueError, "published SHA"):
                portable.verify(bad)
        self.assertEqual(
            portable.design.digest(portable.design.dump(portable.corrected(rows))),
            portable.ROSTER,
        )

    def test_alternating(self):
        def curve(c):
            return np.cos(2 * np.pi * L / 72) + c * np.cos(2 * np.pi * L / 144)

        x = np.zeros((3, 3, len(L) + 1))
        x[0, :, 1:] = curve(0)
        x[1, :, 1:] = curve(0.03)
        x[2, :, 1:] = curve(0.03)
        x[2, 2, 1:] = curve(0)
        b = np.full(3, 72.0)
        np.testing.assert_array_equal(alt.switch(b, alt.odd(x, b), 6), [72, 144, 72])

    def test_one_record_at_a_time(self):
        x = np.random.default_rng(9).normal(0, 0.01, (4, 3, 144))
        x[0, :, 1:] += np.cos(2 * np.pi * L / 65)
        x[1, :, 1:] += np.cos(2 * np.pi * L / 101)
        x[2] = 0
        y = alt.decode(x)
        np.testing.assert_array_equal(y[:3], [65, 101, 0])
        np.testing.assert_array_equal(y, [alt.decode(v[None])[0] for v in x])

    def test_vote(self):
        self.assertEqual(vote(0, [0, 96, 100]), 98)
        self.assertEqual(vote(96, [190, 192, 194]), 192)
        self.assertEqual(vote(96, [190, 192, 0]), 96)
        self.assertEqual(vote(0, [0, 0, 50]), 0)


if __name__ == "__main__":
    unittest.main()

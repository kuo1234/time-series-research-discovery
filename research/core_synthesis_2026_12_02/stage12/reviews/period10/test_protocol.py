"""Offline only. Synthetic WFDB, repository curves, mock GPU output."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import wfdb

import protocol as w


def fixture():
    with (w.STAGE / "S12_R/PERIOD8/curves.csv").open() as f:
        r = next(r for r in csv.DictReader(f) if r["i"] == "36")
    return np.array(
        [list(map(float, r[k].split())) for k in ["full", "left", "right"]],
        dtype=np.float32,
    )


class Tests(unittest.TestCase):
    def test_frozen(self):
        with (w.STAGE / "S12_R/PERIOD8/index.json").open() as f:
            manifest = json.load(f)
        self.assertNotEqual(w.starts().tolist(), manifest["starts"])
        for name, h in w.FROZEN.items():
            self.assertEqual(manifest["code"][name], h)
        self.assertEqual(w.predict("example", fixture())["harmonic"], 40)
        with self.assertRaises(ValueError):
            w.predict("example", fixture()[:, :-1])
        x = fixture()
        x[2, 2] = np.nan
        with self.assertRaises(ValueError):
            w.predict("example", x)

    def test_wfdb(self):
        with tempfile.TemporaryDirectory() as folder:
            a = np.zeros((5000, 12))
            a[:, 1] = np.sin(np.arange(5000) / 10)
            wfdb.wrsamp(
                "1",
                500,
                ["mV"] * 12,
                [
                    "i",
                    "ii",
                    "iii",
                    "avr",
                    "avl",
                    "avf",
                    *[f"v{i}" for i in range(1, 7)],
                ],
                p_signal=a,
                fmt=["16"] * 12,
                comments=["fake private metadata"],
                write_dir=folder,
            )
            # Two outside the crop, a non-QRS inside and six valid QRS.
            wfdb.wrann(
                "1",
                "ii",
                sample=np.array([99, 100, 103, 500, 900, 1300, 1700, 2100, 4900]),
                symbol=["N", "N", "t", "N", "N", "N", "N", "N", "N"],
                write_dir=folder,
            )
            stem = Path(folder) / "1"
            full, crop = w.signal(stem)
            self.assertEqual(len(crop), 4800)
            np.testing.assert_array_equal(full[100:4900], crop)
            self.assertEqual(w.rr(stem), [400] * 5)

    def test_reference(self):
        self.assertEqual(w.reference([400] * 4)[0], "too_few")
        self.assertEqual(w.reference([600] * 5)[0], "stable")
        self.assertEqual(w.reference([601] * 5)[0], "outside")
        self.assertEqual(w.reference([400] * 4 + [460])[0], "stable")
        self.assertEqual(w.reference([400] * 4 + [461])[0], "variable")
        self.assertEqual(w.reference([361, 365, 400, 435, 437])[0], "variable")

    def test_metrics(self):
        pred = [dict.fromkeys(w.ARMS, 0) | {"key": str(i).zfill(3)} for i in range(w.N)]
        truth = {row["key"]: [400] * 5 for row in pred}
        for r in pred[:160]:
            r["harmonic"] = 440
        report = w.score(pred, truth)
        self.assertEqual(report["stable"]["harmonic"]["hit"], 160)
        self.assertEqual(report["stable"]["harmonic"]["abstain"], 40)
        self.assertEqual(report["stable"]["permutation_p"], 1.0)
        self.assertEqual(report["verdict"], "not_supported")
        for i, r in enumerate(pred):
            period = 100 + i * 2
            truth[r["key"]] = [period] * 5
            r["harmonic"] = period
        self.assertEqual(w.score(pred, truth)["verdict"], "domain_signal")
        for r in pred[99:]:
            truth[r["key"]] = []
        self.assertEqual(w.score(pred, truth)["verdict"], "insufficient")

    def test_archives(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            roster = [f"data/{i}" for i in range(w.N)]
            fake = {
                s + ext: w.digest(b"test")
                for s in roster
                for ext in [".dat", ".hea", ".ii"]
            }

            def get(root, name, h):
                (root / "data").mkdir(exist_ok=True)
                (root / name).write_bytes(b"test")

            def signal(stem):
                x = np.arange(5000, dtype=float) + int(stem.name) / 1000
                return x, x[100:4900]

            with (
                patch.object(w, "catalog", return_value=(roster, fake)),
                patch.object(w, "signal", side_effect=signal),
                patch.object(w, "fetch", side_effect=get) as fetch,
                patch.object(w, "rr", return_value=[400] * 5),
            ):
                w.prepare(work)
                with np.load(work / "inputs.npz") as data:
                    x = fixture()
                    np.savez_compressed(
                        work / "curves.npz", **{k: x for k in w.keys(data)}
                    )
                info = {
                    "sentinel": [36, 80, 40],
                    "starts": w.starts().tolist(),
                    "encoder": w.FROZEN,
                    "lag": list(range(28, 601, 4)),
                    "lab": w.sha(w.HERE / "lab.py"),
                    "parts": ["full", "left", "right"],
                    "views": 77 * w.N,
                    "curves": w.sha(work / "curves.npz"),
                    "inputs": w.sha(work / "inputs.npz"),
                }
                (work / "lab.json").write_bytes(w.dump(info))
                w.lock(work)
                expected = w.sha(work / w.BLIND)
                with self.assertRaises(ValueError):
                    w.reveal(work, "0" * 64)
                self.assertEqual(fetch.call_count, 2 * w.N)
                w.reveal(work, expected)
                self.assertEqual(fetch.call_count, 3 * w.N)
                w.check(work, expected)
                with self.assertRaises(FileExistsError):
                    w.lock(work)
                with (work / w.BLIND).open("ab") as f:
                    f.write(b"changed")
                with self.assertRaises(ValueError):
                    w.check(work, expected)


if __name__ == "__main__":
    unittest.main()

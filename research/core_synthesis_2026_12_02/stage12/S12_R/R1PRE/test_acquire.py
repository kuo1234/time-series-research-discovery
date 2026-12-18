"""Offline WFDB/MAT fixtures only. All network openers are patched."""
import hashlib
import io
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy.io import savemat

import acquire as a


def manifest(folder, count, hashes):
    ids = [f"tr03-{i:04d}" for i in range(count)]
    (folder/"RECORDS").write_text("".join(f"training/{s}/{s}\n" for s in ids)+"test/te00-0001\n")
    (folder/"SHA256SUMS.txt").write_text("".join(
        f"{digest}  training/{s}/{s}{suffix}\n" for s in ids
        for suffix, digest in zip(a.TARGETS, hashes)))


class Offline(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        opener = patch.object(a, "build_opener")
        self.addCleanup(opener.stop)
        self.net = opener.start()

    def test_roster(self):
        manifest(self.d, 994, ["a"*64, "b"*64, "c"*64])
        rows = a.roster(self.d)
        self.assertEqual(len(rows), 994)
        self.assertEqual(rows[-1]["arousal"], "c"*64)
        (self.d/"RECORDS").write_text("training/\ntest/\n")
        self.assertEqual(a.roster(self.d), rows)
        (self.d/"RECORDS").write_text("training/tr03-0000/tr03-0000\n")
        with self.assertRaisesRegex(ValueError, "roster"):
            a.roster(self.d)
        (self.d/"RECORDS").write_text("training/\ntest/\n")
        f = self.d/"SHA256SUMS.txt"
        f.write_text(f.read_text().rsplit("\n", 2)[0]+"\n")
        with self.assertRaisesRegex(ValueError, "incomplete"):
            a.roster(self.d)
        self.net.assert_not_called()

    def test_deny(self):
        for name in ("training/tr03-0000/tr03-0000-arousal.mat", "new-arousals.zip",
                     "training/tr03-0000/tr03-0000.AROUSAL", "test/te03-0000/te03-0000.mat",
                     "training/tr03-0000/tr03-0001.mat", "../RECORDS", "RECORDS?x",
                     "training/tr03-0000/tr03-0000%2Darousal.mat"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                a.download(name, self.d/"bad", "a"*64)
        with self.assertRaisesRegex(ValueError, "redirect"):
            a.NoRedirect().redirect_request(None, None, None, None, None, "x")
        self.net.assert_not_called()

    def test_file_deadline(self):
        import fetch_a1
        path = self.d/"partial"
        calls = []

        def fake(cmd, **kwargs):
            self.assertFalse(path.exists())
            self.assertEqual(kwargs["timeout"], 300)
            calls.append(cmd)
            if len(calls) == 1:
                path.write_bytes(b"incomplete")
                raise subprocess.TimeoutExpired(cmd, 300)
            path.write_bytes(b"complete")

        with patch.object(fetch_a1.subprocess, "run", fake), patch.object(fetch_a1.time, "sleep"):
            fetch_a1.download_file("training/tr03-0000/tr03-0000.mat", path, "a"*64)
        self.assertEqual(len(calls), 2)
        self.assertEqual(path.read_bytes(), b"complete")
        self.net.assert_not_called()

    def fixture(self, n=1200):
        header = (f"tr03-0000 2 200 {n}\ntr03-0000.mat 16+24 1/uV 16 0 0 0 0 C4-M1\n"
                  "tr03-0000.mat 16+24 2(1)/uV 16 5 0 0 0 C3-M2\n")
        y = np.zeros((2, n), np.int16)
        y[1] = np.arange(n) % 99
        return header, y

    @patch.object(a, "N", 1)
    def test_stream_resume_delete(self):
        header, y = self.fixture(900001)
        y[1, -1] = -32768
        buf = io.BytesIO()
        savemat(buf, {"val": y}, format="4")
        bodies = [header.encode(), buf.getvalue()]
        manifest(self.d, 1, [hashlib.sha256(b).hexdigest() for b in bodies]+["d"*64])
        a.index(self.d)
        expected = a.sha(self.d/"expected.csv")
        out = self.d/"out"
        def fake_open(url, timeout):
            body = bodies[int(url.endswith(".mat"))]
            stream = io.BytesIO(body)
            stream.status = 200
            stream.url = url
            return stream
        mock = self.net.return_value.open
        mock.side_effect = fake_open
        a.stream(self.d, expected, out)
        a.stream(self.d, expected, out)
        self.assertEqual(mock.call_count, 2)
        self.assertFalse(list(out.rglob("*.mat")) or list(out.rglob("*.hea")))
        path, = (out/"inputs").iterdir()
        with np.load(path) as z:
            self.assertEqual(sorted(z.files), ["train_end", "x"])
            self.assertEqual(int(z["train_end"]), 90000)
            np.testing.assert_array_equal(z["x"], (y[1, :-1]-1)/2)
        self.assertEqual(json.loads((out/"input_hashes.json").read_text())[path.stem], a.sha(path))
        path.write_bytes(b"change")
        with self.assertRaisesRegex(ValueError, "SHA changed"):
            a.stream(self.d, expected, out)
        self.assertEqual(mock.call_count, 2)
        with self.assertRaisesRegex(ValueError, "SHA mismatch"):
            a.download("training/tr03-0000/tr03-0000.mat", self.d/"wrong", "0"*64)

    def test_exclusions(self):
        header, y = self.fixture()
        h, m, p = (self.d/name for name in ("fake.hea", "fake.mat", "x.npz"))
        savemat(m, {"val": y})
        h.write_text(header.replace("C3-M2", "F3-M2"))
        self.assertEqual(a.extract(h, m, "tr03-0000", p)["status"], "missing_channel")
        h.write_text(header.replace(" 200 ", " 100 "))
        with self.assertRaisesRegex(ValueError, "rate"):
            a.extract(h, m, "tr03-0000", p)
        h.write_text(header)
        y[1, 201] = -32768
        savemat(m, {"val": y})
        self.assertEqual(a.extract(h, m, "tr03-0000", p)["status"], "missing_value")
        self.assertFalse(p.exists())

    def test_baseline_and_short(self):
        header, y = self.fixture()
        h, m, p = (self.d/name for name in ("fake.hea", "fake.mat", "x.npz"))
        savemat(m, {"val": y})
        h.write_text(header.replace("2(1)/uV", "2/uV"))
        row = a.extract(h, m, "tr03-0000", p)
        self.assertEqual(row["baseline"], 5)
        with np.load(p) as f:
            np.testing.assert_array_equal(f["x"], (y[1]-5)/2)
        p.unlink()
        header, y = self.fixture(599)
        savemat(m, {"val": y})
        h.write_text(header)
        self.assertEqual(a.extract(h, m, "tr03-0000", p)["status"], "too_short")
        self.assertFalse(p.exists())


if __name__ == "__main__":
    unittest.main()

import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from tools import acquire_swat_kaggle as acquire


def xlsx_bytes(marker):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("[Content_Types].xml", marker)
    return buffer.getvalue()


class Response(io.BytesIO):
    status = 200

    def __init__(self, body, headers=None):
        super().__init__(body)
        self.headers = headers or {}
        self.read_sizes = []

    def read(self, size=-1):
        self.read_sizes.append(size)
        return super().read(size)


class KaggleAcquireTests(unittest.TestCase):
    def test_direct_xlsx_and_wrapped_zip_preserve_bytes_and_hashes(self):
        normal = xlsx_bytes("normal")
        attack = xlsx_bytes("attack")
        wrapper = io.BytesIO()
        with zipfile.ZipFile(wrapper, "w") as archive:
            archive.writestr("folder/SWaT_Dataset_Attack_v0.xlsx", attack)
        names = ["SWaT_Dataset_Normal_v1.xlsx", "SWaT_Dataset_Attack_v0.xlsx"]
        payloads = [normal, wrapper.getvalue()]
        responses = [Response(payload) for payload in payloads]
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "new-output"
            with patch.object(acquire, "FILES", dict(zip(names, [len(normal), len(attack)]))), \
                 patch.object(acquire, "urlopen", side_effect=responses) as open_url:
                acquire.acquire(out)
            self.assertEqual(open_url.call_count, 2)
            ledger = json.loads((out / "acquisition-ledger.json").read_text(encoding="utf-8"))
            self.assertEqual(ledger["status"], "complete")
            for name, expected in zip(names, [normal, attack]):
                self.assertEqual((out / name).read_bytes(), expected)
                self.assertEqual(ledger["files"][name]["sha256"], hashlib.sha256(expected).hexdigest())

    def test_transfer_cap_is_bounded_and_fails_without_retry(self):
        response = Response(b"0123456789")
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "cap-output"
            with patch.object(acquire, "FILES", {"tiny.xlsx": 10}), \
                 patch.object(acquire, "TRANSFER_LIMIT", 5), \
                 patch.object(acquire, "urlopen", return_value=response) as open_url:
                with self.assertRaisesRegex(RuntimeError, "transfer limit"):
                    acquire.acquire(out)
            self.assertEqual(open_url.call_count, 1)
            self.assertTrue(all(0 < n <= 5 for n in response.read_sizes))
            ledger = json.loads((out / "acquisition-ledger.json").read_text(encoding="utf-8"))
            self.assertEqual(ledger["transferred_bytes"], 5)
            self.assertEqual(ledger["status"], "failed")

    def test_existing_destination_is_refused_before_network(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "already-exists"
            out.mkdir()
            with patch.object(acquire, "urlopen") as open_url:
                with self.assertRaises(FileExistsError):
                    acquire.acquire(out)
            open_url.assert_not_called()


if __name__ == "__main__":
    unittest.main()

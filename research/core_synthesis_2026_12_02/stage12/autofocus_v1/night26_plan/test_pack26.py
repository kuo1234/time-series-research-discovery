"""Temporary in-memory-format fixtures only. No local project data."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
import pack26 as pk


class Packaging(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.stage = self.base/"stage"
        self.stage.mkdir()
        for name in pk.NAMES:
            p = self.stage/name
            if name.endswith(".csv"):
                header = sorted(pk.COMMON | set(pk.TABLES[name[:-4]].split()))
                r = {k:"-" for k in header}
                r.update(version="26.1", status="NOT_RUN", units="0", missing="870")
                with p.open("w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=header)
                    writer.writeheader()
                    writer.writerow(r)
            elif name.endswith(".json"):
                p.write_text(json.dumps(dict(line="night26", deployment=False,
                                             privacy_reviewed=True, exposed=True)))
            else:
                p.write_text("# fixture")

    def test_sidecar(self):
        z = pk.build(self.stage, self.base/"out")
        z.with_suffix(".zip.sha256").write_text("wrong")
        with self.assertRaises(ValueError):
            pk.verify(z)

    def test_private_member(self):
        (self.stage/"unlisted.csv").write_text("no")
        with self.assertRaises(ValueError):
            pk.build(self.stage, self.base/"out")

    def test_bad_quota(self):
        files = {p.name:p.read_bytes() for p in self.stage.iterdir()}
        files["regions.csv"] = files["regions.csv"].replace(b"NOT_RUN",b"OK")
        with self.assertRaises(ValueError):
            pk.check(files)

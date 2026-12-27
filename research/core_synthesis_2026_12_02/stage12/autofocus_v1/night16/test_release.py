"""Negative tests on temporary copies. Do not rewrite the input package."""
from pathlib import Path
import csv
import shutil
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import verify_public as audit


class Damage(unittest.TestCase):
    def setUp(self):
        if not (SOURCE/"SHA256SUMS").is_file():
            self.skipTest("run with a package directory")

    def damage(self,name,change):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for path in SOURCE.glob("*.csv"):
                shutil.copyfile(path,root/path.name)
            data = audit.read(root,name)
            change(data)
            with (root/(name+".csv")).open("w",encoding="utf8",newline="") as f:
                writer = csv.DictWriter(f,fieldnames=list(data[0]))
                writer.writeheader()
                writer.writerows(data)
            with self.assertRaises(ValueError):
                audit.science(root)

    def test_metric(self):
        self.damage("rank_values",lambda r:r[0].update(value="0.28372912"))

    def test_source(self):
        self.damage("rank_sources",lambda r:r.pop())

    def test_repeat(self):
        self.damage("preflight",lambda r:r.append(r[0]))

    def test_illegal_pass(self):
        self.damage("status",lambda rows:next(r for r in rows if r["test"]=="CONF").update(status="PASS"))

    def test_pair(self):
        self.damage("paired",lambda r:r[0].update(holm="-1"))


SOURCE = Path(__file__).resolve().parent
if __name__=="__main__":
    SOURCE = Path(sys.argv.pop(1)).resolve()
    audit.inventory(SOURCE)
    audit.science(SOURCE)
    unittest.main()

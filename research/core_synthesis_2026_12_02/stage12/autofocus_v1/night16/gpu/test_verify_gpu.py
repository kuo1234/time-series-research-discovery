"""Run with python -IB test_verify_gpu.py [root]. Mutations stay in memory."""
import csv
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import verify_gpu as v

ROOT = Path(sys.argv[1]) if __name__=="__main__" and len(sys.argv)>1 else HERE

class Public(unittest.TestCase):
    def test_public(self):
        self.assertIn(v.verify(ROOT),("PASS","FAIL"))

    def reject(self,name,change):
        target = ROOT/("gpu_"+name+".csv")
        with target.open() as f:
            rows = list(csv.DictReader(f))
        change(rows)
        buf = io.StringIO()
        w = csv.DictWriter(buf,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
        original = Path.open
        def altered(path,*args,**kwargs):
            if path==target:
                return io.StringIO(buf.getvalue())
            return original(path,*args,**kwargs)
        with patch.object(Path,"open",altered),patch.object(v,"PINS",{}):
            with self.assertRaises((ValueError,KeyError)):
                v.verify(ROOT)

    def test_duplicate(self):
        self.reject("controls",lambda rows:rows.append(rows[0]))

    def test_missing_group(self):
        self.reject("controls",lambda rows:rows.pop(next(i for i,r in enumerate(rows) if r["group"]=="cell60_1")))

    def test_tamper(self):
        self.reject("controls",lambda rows:rows[0].update(exact="1000"))

    def test_cost(self):
        self.reject("cost",lambda rows:rows[0].update(images="0"))

    def test_false_pass(self):
        self.reject("paired",lambda rows:rows[0].update(status="PASS"))

    def test_family(self):
        self.reject("paired",lambda rows:rows[-1].update(holm="0"))

if __name__=="__main__":
    unittest.main(argv=[sys.argv[0]])

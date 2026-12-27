import importlib.util
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("night15_verifier", Path(__file__).with_name("verify_public.py"))
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)


class Public(unittest.TestCase):
    def test_holm(self):
        rows = [dict(p=.02,holm=.04),dict(p=.03,holm=.04)]
        v.holm(rows,2)
        rows[-1]["holm"] = .03
        with self.assertRaises(ValueError):
            v.holm(rows,2)

    def test_development_only(self):
        ci = dict(lo=.001,equal=.001,loo_min=.0001)
        self.assertTrue(v.stable(ci))
        for key in ci:
            self.assertFalse(v.stable(dict(ci,**{key:0})))

    def test_unsound_budget(self):
        with self.assertRaises(ValueError):
            v.eq(float("nan"),1)
        with self.assertRaises(ValueError):
            v.eq(1,2)

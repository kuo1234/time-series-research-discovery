import unittest
from native16 import validate, order, check_time


class Native(unittest.TestCase):
    def test_open(self):
        check_time(1,2,3)
        for t in (0,4,float("nan")):
            with self.assertRaises(ValueError):
                check_time(1,t,3)

    def test_queue(self):
        rows = {"a":dict(n=2,clean=False),"b":dict(n=5,clean=False),"c":dict(n=9,clean=True)}
        self.assertEqual(order(rows),["b","a"])

    def test_errors(self):
        row = {"AP":.6,"Standard-F1":.5,"VUS-PR":.7,"AUC-PR":.6,"check":0.}
        self.assertEqual(max(validate(row,.7,.5,set(row))),0.)
        for key,v in (("check",1e-6),("AUC-PR",.61),("AP",float("nan")),("VUS-PR",.699)):
            with self.assertRaises(ValueError):
                validate({**row,key:v},.7,.5,set(row))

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

    def test_exact_target_and_joint_decision(self):
        a = {"VUS-PR":.7,"Standard-F1":.66,"AP":.63}
        rank = {"R15":a, "J14":dict(a), "R_SAFE":{"VUS-PR":.68}}
        ci = {("R15","absolute","VUS-PR"):dict(lo=.7),
              ("R15","J14","VUS-PR"):dict(mean=.005,lo=-.001,equal=.004,loo_min=.003)}
        gates = v.rank_decisions(rank,ci)
        self.assertTrue(gates["R15"])
        self.assertFalse(gates["R15_absolute"])
        self.assertFalse(gates["R15_stability"])
        for k,lower in (("VUS-PR",.6999999999999),("AP",.62999999999),("Standard-F1",.6599)):
            self.assertFalse(v.rank_decisions(dict(rank,R15={**a,k:lower}),ci)["R15"])

    def test_protection_one_readout_regresses(self):
        row = dict(lost_long=0,lost_peak_long=0,sum_fraction_long=3.2,covered_long=195,fragments_long=1)
        table = {("U350",m,"0.1",a,"M2"):row.copy()
                 for a in ("R15","M2") for m in ("Bi","CAP240")}
        self.assertTrue(v.protected(table,"R15",["0.1"]))
        for k,x in dict(lost_long=1,lost_peak_long=1,sum_fraction_long=3.1,
                        covered_long=194,fragments_long=2).items():
            table["U350","CAP240","0.1","R15","M2"] = {**row,k:x}
            self.assertFalse(v.protected(table,"R15",["0.1"]))

    def test_raw_rollback_is_shared(self):
        # Two independent alarm summaries must recover the same raw curve choices.
        rolled = [dict(n=1,weight=1,same_m2=0,same_r15=1),
                  dict(n=349,weight=0,same_m2=349,same_r15=0)]
        weights = [dict(mode=m,weight=w,take=n) for m in ("Bi","CAP240")
                   for w,n in [(1,1),(.5,0),(.25,0),(.125,0),(.0625,0),(0,349)]]
        v.rollback(rolled,weights)
        weights[-1]["take"] = 348
        with self.assertRaises(ValueError):
            v.rollback(rolled,weights)

    def test_ranking_counts_do_not_hide_a_failed_check(self):
        row = dict(HIT=100,MISS=250,quick_HIT=99,quick_MISS=251,independent=350)
        v.native_counts(row)
        for change in (dict(HIT=-1,MISS=351),dict(quick_MISS=250),dict(independent=351)):
            with self.assertRaises(ValueError):
                v.native_counts({**row,**change})

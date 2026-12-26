"""Corrupt only fabricated in-memory inputs to the original controller checks."""
import unittest,copy,numpy as np
from test_selector import fixture,QUERY
import selector,seal
class Seals(unittest.TestCase):
    def test_substitutions(self):
        data=fixture(QUERY);obj=selector.select(data,0);obj['stats']={'denied':4};arms=set(obj['points'])
        def check(r):seal.valid(data['slots'],r,arms)
        check(obj)
        for name in ['remove','extra','mutate','access','switch','budget']:
            v=copy.deepcopy(obj)
            if name=='remove':del v['points']['T2']
            if name=='extra':v['points']['R-MOVE:99'].append(123)
            if name=='mutate':v['points']['P'][0]+=1
            if name=='access':v['stats']['denied']+=1
            if name=='switch':v['points']['P']=v['points']['ZB'].copy();v['points']['P'][0]=-1
            if name=='budget':v['random']['R-ALT:1']['moved']+=1
            with self.assertRaises((AssertionError,ValueError)):check(v)
if __name__=='__main__':unittest.main()

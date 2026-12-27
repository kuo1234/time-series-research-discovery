from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'night14_plan'))
from test14 import fixture
from curves14 import predict, by_window, greedy
from batch14 import allocate
from calibrate14 import measure, cutoff
from supplement14 import supplement, EXTRAS


class Blind(unittest.TestCase):
    def test_two_by_two(self):
        x=fixture()
        z,m=predict(x)
        ext,meta=supplement(x,z,m,.998)
        self.assertEqual(tuple(ext),EXTRAS)
        self.assertEqual(len({len(v) for v in meta['matched'].values()}),1)
        for i in ('1','3'):
            for row in meta['prefix'][i].values():
                self.assertEqual(len(row['arms']),19)
                for a in row['arms'].values():
                    self.assertEqual(len(a),len(row['starts'])*5)
        np.testing.assert_array_equal(ext['P1_FILE_S'],z['P1_CAP'])
        np.testing.assert_array_equal(ext['P1_BAND_CAP'],z['P1_CORE'])
        self.assertEqual(ext['P1_FILE_S'][510],z['W2'][510])
        np.testing.assert_allclose(ext['LOCAL_MIX']-z['LOCAL'],z['J14']-z['P1_CORE'])

    def test_flat(self):
        x=fixture()
        for a in ('w2','c','c2','deep','ink','local','fine'):
            x[a].fill(0.)
        z,m=predict(x)
        self.assertFalse(m['smooth']['core'] or m['short']['ranked']['mix'])
        np.testing.assert_array_equal(z['J14'],z['W2'])
        self.assertEqual(by_window(x['ink'],[],3,5),[])
        self.assertEqual(greedy([],2,25),[])
        self.assertEqual(allocate({'x':0},{'x':1},25),{'x':0})
        with self.assertRaises(ValueError):
            predict(dict(x,ink=x['ink'][:-1]))
        with self.assertRaises(ValueError):
            by_window(x['ink'],[0,0],2,0)
        with self.assertRaises(ValueError):
            allocate({'x':0},{'y':1},1)

    def test_no_qualification(self):
        self.assertEqual(measure(np.zeros(120)).size,0)
        self.assertEqual(cutoff(np.arange(100),.95),95)
        with self.assertRaises(ValueError):
            cutoff([], .95)


if __name__=='__main__':
    unittest.main()

import unittest
import numpy as np
from rankwork import category, exchange, check_band, queue


class RankWork(unittest.TestCase):
    def test_types(self):
        self.assertEqual(category([1,60]),'short')
        self.assertEqual(category([1,61]),'mixed')
        self.assertEqual(category([61]*5),'long1_5')
        self.assertEqual(category([61]*6),'long6')

    def test_exchange(self):
        y = np.array([1,0,0,1,0])
        before = np.array([5.,4,3,2,1])
        after = np.array([1.,2,3,4,5])
        rows = exchange(y,before,after,2)
        self.assertEqual(rows['B']['in_true'],1)
        self.assertEqual(rows['B']['out_true'],1)
        self.assertEqual(rows['B']['enter'],2)
        self.assertEqual(rows['B']['lost'],1)
        self.assertEqual(rows['B']['gain'],1)
        self.assertEqual(rows['1']['normal'],1)
        self.assertEqual(exchange(y,before,before,0)['B']['enter'],0)

    def test_histogram(self):
        x = np.arange(10.)
        y = x.copy()
        y[3:5] = y[3:5][::-1]
        check_band(x,y,[(1,5),(6,9)],np.zeros(10,bool))
        for i,j in [(0,9),(2,7)]:
            z = y.copy()
            z[i],z[j] = z[j],z[i]
            with self.assertRaises(ValueError):
                check_band(x,z,[(1,5),(6,9)],np.zeros(10,bool))
        with self.assertRaises(ValueError):
            check_band(x,y,[(1,5),(6,9)],x==4)

    def test_queue(self):
        rows = {'b':dict(n=5),'a':dict(n=10)}
        jobs = queue(rows,'full')
        self.assertEqual(jobs[0],('a','C_JOINT'))
        self.assertEqual(len(set(jobs)),10)
        self.assertEqual(len(queue(rows,'vus')),30)

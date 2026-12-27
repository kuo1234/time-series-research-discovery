import unittest
import numpy as np
from rank14 import tasks, normalized, check_metrics, ARMS


class Ranking(unittest.TestCase):
    def test_tasks(self):
        q = list(tasks({'a':dict(clean=False,n=100),'b':dict(clean=True,n=101),
                        'c':dict(clean=False,n=200)}))
        self.assertEqual(len(set(q)),44)
        self.assertEqual(q[0],('c','P1_CORE'))
        self.assertEqual({a for _,a in q},set(ARMS))
        self.assertNotIn('b',{k for k,_ in q})

    def test_metrics(self):
        self.assertTrue((normalized(np.ones(3))==0).all())
        self.assertTrue((normalized(np.array([5,7,9]))==[0,.5,1]).all())
        v = {'AP':.62,'VUS-PR':.69,'Standard-F1':.61}
        check_metrics(v,.69)
        for bad in [dict(AP=np.nan),dict(AP=1.1),{'VUS-PR':.691}]:
            with self.assertRaises(AssertionError):
                check_metrics(dict(v,**bad),.69)

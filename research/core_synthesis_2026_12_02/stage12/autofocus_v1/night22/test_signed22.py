import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common22 import bg,np
import signed22 as sg

class Signed(unittest.TestCase):
    def test_signed(self):
        t=np.random.default_rng(6).normal(size=(4,15,15,896)).astype('f')
        t/=np.linalg.norm(t,axis=-1,keepdims=True)
        z=sg.project(t,t[:1])
        self.assertTrue(np.array_equal(z[0],bg.signed30(t,t[:1])))
        self.assertFalse(np.array_equal(*z))
        self.assertTrue(np.array_equal(z[0][0],np.zeros((15,30))))
        with self.assertRaises(AssertionError):sg.project(t[...,:-1],t[:1])

if __name__=='__main__':unittest.main()

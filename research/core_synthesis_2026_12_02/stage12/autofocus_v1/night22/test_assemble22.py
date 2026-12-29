import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import assemble22 as a

class Assemble(unittest.TestCase):
    def test_time(self):
        self.assertEqual(a.duration(dict(start=5,utc=15)),10)
        with self.assertRaises(AssertionError):a.duration(dict(start=5,utc=4))

    def test_gpu(self):
        from collections import defaultdict
        t=defaultdict(list)
        controls=[dict(real=11,pad=21),dict(real=12,pad=20)]
        a.gpu(t,'probe','replica',dict(start=5,utc=8),[dict(cpu=2,vram=500)],controls,1)
        row,=t['cost']
        self.assertEqual((row['frames'],row['padding'],row['batches'],row['white_batches']),(23,41,2,2))
        controls[0]['pad']=22
        with self.assertRaises(AssertionError):
            a.gpu(t,'probe','replica',dict(start=5,utc=8),[dict(cpu=2,vram=500)],controls,1)

    def test_joint_solution(self):
        data=[dict(capacity={'fixed':{'strict':dict(witness=[[[i,0,1,2]],[]],value=2,cost=[1]*5)}}) for i in [0,1]]
        receipts=dict(files={'x':'a','y':'b'})
        merged=a.combine(['x','y'],data,receipts)
        self.assertEqual(merged['fixed']['x']['edits'],[[0,0,1,2]])
        with self.assertRaises(AssertionError):a.combine(['x','x'],data,receipts)

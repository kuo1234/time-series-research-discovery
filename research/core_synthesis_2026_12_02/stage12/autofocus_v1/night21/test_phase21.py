from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from counterfactual21 import pick,summary,stitch,np

class Interventions(unittest.TestCase):
    def test_stable(self):
        v=np.zeros(61)
        self.assertEqual(pick(v,False,3),[0,3])
        self.assertEqual(pick(v,True,3),[])
        v[[10,12]]=1
        self.assertEqual(pick(v,True,1),[10,12])
        self.assertEqual(pick(v,True,3),[10])
        self.assertEqual(summary(v,np.arange(61),[(10,11),(12,13)],True,3)["impossible"],1)
        self.assertEqual(summary(v,np.arange(61),[(10,11),(12,13)],True,1)["double"],1)

    def test_overlap(self):
        x,u=stitch([(540,np.ones(120)),(600,np.full(120,2)),(660,np.full(120,3))])
        self.assertEqual(len(x),181)
        self.assertEqual(list(u[[0,60,61,120,121,-1]]),[1,1,2,2,3,3])
        self.assertEqual((x[0],x[-1]),(570,750))

if __name__=="__main__":
    unittest.main()

import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import payment22 as p
from payment22 import l,np

class Payment(unittest.TestCase):
    def setUp(self):
        starts=tuple(range(0,500,100))
        self.f=l.File(600,starts,tuple(a+i for a in starts for i in (3,12,24,36,50)))

    def test_reuse(self):
        f=self.f
        e=l.Edit(0,19,12,24)
        self.assertIsNone(l.slate(f,[e,e],limit=2))
        self.assertIsNone(l.slate(f,[e,l.Edit(0,30,24,36)],limit=2))
        self.assertIsNotNone(l.slate(f,[e]))

    def test_constant(self):
        f=self.f
        v=[.5]*61
        pool=p.proposals(f,0,v,v,v,v,'test')
        self.assertFalse(any(pool['offer'].values()))
        self.assertEqual(len(pool['all']['geometry'])>0,True)
        self.assertEqual(pool['first']['score']+sum(pool['first'].get(x,0)
                         for x in ('old','gap','fixed','cover','r','eligible')),305)

    def test_transfer(self):
        f=self.f
        data={a:np.zeros((2,61)) for a in (*f.starts,500)}
        self.assertEqual(p.challenge(f,list(f.starts),data)['W22']['marks'],list(f.original))
        # Removing the old window would uncover previously supported intervals.
        data[500][:,::4]=1
        self.assertEqual(p.challenge(f,list(f.starts),data)['W22']['marks'],list(f.original))

if __name__=='__main__':unittest.main()

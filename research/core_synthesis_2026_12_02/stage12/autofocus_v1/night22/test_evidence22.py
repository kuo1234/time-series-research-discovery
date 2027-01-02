import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import evidence22 as e
from common22 import np,s,digest

class Evidence(unittest.TestCase):
    def test_replica(self):
        n=11873
        rng=np.random.default_rng(4)
        j=rng.random(n)
        bank={f't{w}':s.starts(n,w) for w in s.GLOBAL}
        for kind in ('energy','signed','second'):
            for w in s.GLOBAL:
                bank[kind+str(w)]=rng.random((len(bank[f't{w}']),15,30),dtype='f')
        fields,pins=e.replica(j,bank)
        self.assertEqual((len(fields),len(pins)),(18,6))
        self.assertNotEqual(pins['S22'],digest(j))
        e.compare(pins,fields,pins,fields)
        with self.assertRaises(AssertionError):
            e.compare(pins,fields,pins,dict(fields,support60=fields['support240']))
        with self.assertRaises(AssertionError):
            e.compare(pins,fields,dict(pins,S22=digest(j)),fields)

    def test_counts(self):
        z=dict(cases=1,points=61,normal=1,paid=2,submitted=1,rejected=0,
               exact=1,within1=1,within2=1,singles=1,positive=1,hits=1,far=0)
        e.validate_cell(z,'pay')
        for bad in [dict(paid=1),dict(within1=0),dict(hits=2),dict(far=2)]:
            with self.assertRaises(AssertionError):e.validate_cell(dict(z,**bad),'pay')

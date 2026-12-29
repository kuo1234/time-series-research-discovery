import sys,unittest,zipfile,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import return22 as r

class Return(unittest.TestCase):
    def test_lists(self):
        for mode in ('maps','controls','fixture'):
            names=r.members(mode)
            self.assertEqual(len(names),len(set(names)))
            self.assertFalse(any('truth' in f or '..' in f for f in names))
            self.assertEqual(sum(f.endswith('.npz') for f in names),852 if mode=='controls' else 0)
            self.assertEqual(sum(f.startswith('fixture_score/') for f in names),413 if mode=='fixture' else 0)
        with self.assertRaises(KeyError):
            r.members('../private')

    def test_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'a.zip'
            with zipfile.ZipFile(p,'x') as z:
                z.writestr('a.json',b'{}')
            r.inspect(p,['a.json'],r.sha(p))
            with self.assertRaises(AssertionError):r.inspect(p,['b.json'],r.sha(p))
            with self.assertRaises(AssertionError):r.inspect(p,['a.json'],'0'*64)
            with zipfile.ZipFile(p,'a') as z:
                z.writestr('../hidden',b'{}')
            with self.assertRaises(AssertionError):r.inspect(p,['a.json'],r.sha(p))

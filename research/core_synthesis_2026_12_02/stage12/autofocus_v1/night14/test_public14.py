import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from verify_public import check_rank, movement, safe, checksums, implementation, sha


class Public(unittest.TestCase):
    def test_geometry(self):
        movement(HERE.parents[1] if HERE.parent.name=='code' else HERE)

    def test_incomplete_or_quick(self):
        r=dict(n=350,policy='get_metrics',status='OK',vus=.7,delta70=0,AP=.6,standard=.5,
               max_error=0,max_f1_error=0,max_ap_error=0)
        check_rank(r)
        for change in [dict(n=349),dict(policy='fast250'),dict(vus=.69999),
                       dict(max_error=1e-6),dict(AP='nan')]:
            with self.assertRaises(AssertionError):
                check_rank(r | change)

    def test_cells(self):
        safe('-1_to_-.1')
        for v in ('x/y','a'*32,'=x','@t','-inf','[1,2]'):
            with self.assertRaises(ValueError):
                safe(v)

    def test_inventory(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            (root/'a').write_bytes(b'')
            (root/'SHA256SUMS').write_text(
                'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  a\n')
            checksums(root)
            (root/'b').touch()
            with self.assertRaises(AssertionError):
                checksums(root)

    def test_nested_implementation(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            (root/'alarm').mkdir()
            (root/'alarm'/'a.py').write_bytes(b'pass')
            files={'alarm/a.py':sha(root/'alarm'/'a.py')}
            implementation(root,files)
            for bad in ({},dict(files,extra=''),{'../a.py':''},{'alarm/a.py':'wrong'}):
                with self.assertRaises(AssertionError):
                    implementation(root,bad)

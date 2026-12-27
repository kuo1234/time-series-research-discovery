import unittest
from verify_public import safe, check_rows


class Public(unittest.TestCase):
    def test_sensitive_fields(self):
        for v in ['1.1','-0.03','not_available','ALPHA_0.1','M2','NO_CLASS']:
            safe(v)
        for v in ['a'*32,'abc\\folder','/data/path','[0,2,4]','nan','inf','=2+2']:
            with self.assertRaises(ValueError):
                safe(v)

    def test_no_partial_official(self):
        rows = [dict(arm='M2',policy='native250',n='349',status='OK',vus='0.69',max_error='0')]
        with self.assertRaises(ValueError):
            check_rows(rows)

import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import release22 as r

class Release(unittest.TestCase):
    def test_privacy(self):
        r.scan('summary',b'Full822,LC1,0.70')
        for text in ('/home/person/file','192.168.1.1','C:\\Users\\person','person@example.org','../keys.json'):
            with self.assertRaises(AssertionError):r.scan('summary',text.encode())

    def test_digest(self):
        files={'a':b'1','b':b'2'}
        self.assertEqual(r.binding(files),r.binding(dict(reversed(list(files.items())))))
        self.assertNotEqual(r.binding(files),r.binding(dict(files,a=b'3')))
        self.assertNotEqual(r.binding(files),r.binding({'a':b'12'}))

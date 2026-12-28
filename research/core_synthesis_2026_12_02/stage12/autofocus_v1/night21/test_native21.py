import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from native21 import allocation,check_jobs,NEW,REPEAT

class Allocation(unittest.TestCase):
    def test_scope(self):
        known={"J14":"j","M2":"m"}
        fields={a:a for a in NEW}
        fields.update(P21="j",T21="q",P21_ONE="q")
        actual,shared=allocation(known,fields,True)
        self.assertEqual(shared,{"P21":"J14","P21_ONE":"T21"})
        self.assertEqual([a for a,h in actual[-15:]],["repeat-"+a for a in reversed(REPEAT)])
        self.assertEqual(len(actual),27)
        self.assertEqual(len(allocation({"J14":"different"},fields,False)[0]),13)
        self.assertEqual(known,{"J14":"j","M2":"m"})
        with self.assertRaises(AssertionError):
            check_jobs([("a","P21","j",1)]*2,set())
        with self.assertRaises(AssertionError):
            check_jobs([("a","P21","j",1)],{"a"})
        with self.assertRaises((KeyError,AssertionError)):
            allocation(known,{"P21":"j"},False)

if __name__=="__main__":
    unittest.main()

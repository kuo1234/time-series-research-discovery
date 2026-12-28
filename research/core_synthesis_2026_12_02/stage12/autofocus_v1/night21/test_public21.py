from pathlib import Path
import sys,unittest,tempfile
sys.path.insert(0,str(Path(__file__).resolve().parent))
import verify_public as v

class Release(unittest.TestCase):
    def test_path(self):
        for k in ("/a","../x","code/../a","a\\b","C:/a","a//b","x\0y"):
            with self.assertRaises(AssertionError):
                v.safe(k)
        v.safe("code/night21/test_public21.py")

    def test_protection(self):
        row=dict(long="5",lost_long="2",edges="9",lost="3",original="15",kept="13",
                 shortened="3",shortened_long="3")
        v.edge(row)
        with self.assertRaises(AssertionError):
            v.edge(dict(row,lost_long="6"))
        with self.assertRaises(AssertionError):
            v.bound(dict(status="OK"))

    def test_manifest(self):
        with tempfile.TemporaryDirectory() as root:
            p=Path(root)
            (p/"a").write_bytes(b"a")
            line=v.sha(p/"a")+"  a\n"
            (p/"SHA256SUMS").write_text(line)
            v.inventory(p)
            for x in (line*2,line.replace("  a","  ../a"),line.replace("  a","  b")):
                (p/"SHA256SUMS").write_text(x)
                with self.assertRaises(AssertionError):
                    v.inventory(p)

if __name__=="__main__":
    unittest.main()

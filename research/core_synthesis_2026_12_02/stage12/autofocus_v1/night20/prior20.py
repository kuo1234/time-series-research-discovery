"""Optional regression against the independent, published NIGHT19 release."""
import csv,hashlib,io,sys,zipfile
from pathlib import Path


def verify(old,root):
    assert hashlib.sha256(old.read_bytes()).hexdigest()=="507c083476bef874fc16fe04cdfba7986b3d120b2cbe12739387157a0a884c76"
    with zipfile.ZipFile(old) as z:
        assert not z.testzip()
        for name,fields,columns,expected in (
            ("ranking","arm","VUS-PR AP Standard-F1",400),
            ("alarm","mode policy arm","points normal boxes empty edges tp_points tp11 missed single short2 long "
                "peak_single peak_short2 peak_long author_macro one_macro point_macro",200),
            ("oracle","arm policy","upper eligible",100)):
            def key(r):
                return (r["panel"],*(r[k] for k in fields.split()))
            with (root/(name+".csv")).open() as f:
                now={key(r):r for r in csv.DictReader(f)}
            previous=io.StringIO(z.read("night19_results_v1/"+name+".csv").decode())
            count=0
            for r in csv.DictReader(previous):
                if name=="oracle" and r["arm"] not in ("old20","add_six"):
                    continue
                if name=="alarm" and r["arm"] not in ("J14","M2"):
                    continue
                if r["arm"]=="R_SHIFT":
                    r["arm"]="R_SHIFT_legacy"
                current=now[key(r)]
                for col in columns.split():
                    assert abs(float(current[col])-float(r[col]))<=1e-12,(key(r),col)
                count+=1
            assert count==expected
            print("NIGHT19 MATCH",name,count)


if __name__=="__main__":
    assert __debug__
    verify(*map(Path,sys.argv[1:]))

"""Optional offline regression against the published NIGHT18 package."""
import csv,hashlib,io,sys,zipfile
from pathlib import Path

ALIASES=dict(New472_Stock="Stock10",New472_YAHOO="YAHOO224",New472_UCR="UCR152",New472_WSD="WSD86")


def verify(old,root):
    assert hashlib.sha256(old.read_bytes()).hexdigest()=="245591f797157f6124135188a1e5c2b6a35dac768c9a7be26767a46afa627db2"
    with zipfile.ZipFile(old) as z:
        assert not z.testzip()
        for name,fields,columns,expected in (
            ("ranking","arm","VUS-PR AP Standard-F1",300),
            ("alarm","mode policy arm","points normal boxes empty edges tp_points tp11 missed single short2 long "
                "peak_single peak_short2 peak_long author_macro one_macro point_macro",200),
            ("oracle","policy","upper eligible",50)):
            def key(r):
                return (ALIASES.get(r["panel"],r["panel"]),*(r[k] for k in fields.split()))
            with (root/(name+".csv")).open() as f:
                now={key(r):r for r in csv.DictReader(f) if name!="oracle" or r["arm"]=="old20"}
            previous=io.StringIO(z.read("night18_results_v1/"+name+".csv").decode())
            count=0
            for r in csv.DictReader(previous):
                if name=="oracle" and r["arm"]!="both20" or name=="alarm" and r["arm"] not in ("J14","M2"):
                    continue
                current=now[key(r)]
                for col in columns.split():
                    assert abs(float(current[col])-float(r[col]))<=1e-12,(key(r),col)
                count+=1
            assert count==expected
            print("NIGHT18 MATCH",name,count)


if __name__=="__main__":
    assert __debug__
    verify(*map(Path,sys.argv[1:]))

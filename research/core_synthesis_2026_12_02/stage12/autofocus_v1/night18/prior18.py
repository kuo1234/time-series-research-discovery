"""Compare anonymous panel totals to the independently released NIGHT17 ZIP."""
import csv
import hashlib
import io
import math
from pathlib import Path
import sys
import zipfile

PREVIOUS = "164cfc5b531641006d6ce9eaadd9ac8f479e5f9d233a38083c70a290e9fb3621"


def check(source, folder, names):
    assert hashlib.sha256(source.read_bytes()).hexdigest() == PREVIOUS
    with zipfile.ZipFile(source) as archive:
        for table in names:
            file = table+".csv"
            with (folder/file).open(newline="") as stream:
                actual = {(r["panel"],r["arm"],r["mode"],r["policy"]):r for r in csv.DictReader(stream)}
            content = archive.read("night17_results_v1/"+file).decode("utf8")
            checked = 0
            for r in csv.DictReader(io.StringIO(content)):
                p,a,b,c = [r[k] for k in ("panel","arm","mode","policy")]
                if table == "ranking":
                    fields = ["n","Standard-F1","VUS-PR","AP"]
                elif table == "oracle":
                    if a != "extended" or b != "fixed_points":
                        continue
                    a = "old18"
                    r["upper"] = r["score"]
                    fields = ["n","upper","eligible",*[k for k in r if k.startswith("wins_")]]
                elif table == "alarm":
                    if a not in ("M2","J14") or r["reference"] != "M2":
                        continue
                    fields = "n boxes empty missed edges normal tp11 fp11 fn11 covered_long less_long".split()
                elif table == "outside":
                    if a != "CTX" or c != "K5":
                        continue
                    a = "W0_M0"
                    fields = "n windows paid normal repeat_global new single short2 long visible_single targets".split()
                else:
                    raise ValueError(table)
                new = actual[p,a,b,c]
                for f in fields:
                    difference = abs(float(r[f])-float(new[f]))
                    assert math.isfinite(difference) and difference <= 1e-10, (table,p,a,b,c,f)
                checked += 1
            assert checked == dict(ranking=240,oracle=50,alarm=200,outside=10)[table]
            print("NIGHT17 match",file,checked)


if __name__ == "__main__":
    assert __debug__
    check(Path(sys.argv[1]), Path(sys.argv[2]), ("outside","alarm","ranking","oracle"))

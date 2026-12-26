"""Recover only the interrupted DEV2 summary from its byte-verified score table."""
import csv
from collections import Counter, defaultdict
from dev_views import DATA, U


def main():
    table = DATA/"dev_results.csv"
    out = DATA/"complete.json"
    assert U.digest(table)=="c5b5b8d6101cbb46be254eccd9d69c1532f7d56c0982d86c1704a0c12d2fc030"
    assert U.digest(DATA/"opened.json")=="f76ddd93df053059858fb7a1ccde4293d60855f4ad83022316dafb65295440e7"
    assert U.digest(out)=="b8dc4704bfae3e8552897a5206c0a569070c9249735e7e30d2bc6338880b1fbf"
    summary = defaultdict(Counter)
    seen = set()
    with table.open() as f:
        for r in csv.DictReader(f):
            ident = tuple(r.pop(k) for k in ("profile","key","smooth","alpha","arm"))
            assert ident not in seen
            seen.add(ident)
            if ident[2:4]==("Bi","0.1"):
                summary[ident[0]+"_"+ident[4]].update({k:int(v) for k,v in r.items()})
    assert len(seen)==32256 and len(summary)==16
    tmp = DATA/"rebuilt.json"
    U.save(tmp,scores=U.digest(table),summary=summary)
    assert tmp.read_bytes().startswith(out.read_bytes())
    with (DATA/"complete.partial").open("xb") as f:
        f.write(out.read_bytes())
    tmp.replace(out)


if __name__=="__main__":
    main()

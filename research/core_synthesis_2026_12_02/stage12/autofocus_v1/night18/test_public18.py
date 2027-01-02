"""Exercise scientific checks on disposable copies, independently of the ZIP hashes."""
import csv
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_public as v


def reject(table, field, check, **filters):
    source = v.ROOT
    with TemporaryDirectory() as temp:
        trial = Path(temp)
        for p in source.iterdir():
            if p.is_file() and (p.suffix in (".csv", ".json")) and p.name != table+".csv":
                (trial/p.name).symlink_to(p.resolve())
        rows = list(v.rows(table))
        row = next(r for r in rows if all(r[k] == x for k, x in filters.items()))
        row[field] = str(int(row[field])+1) if row[field].isdigit() else str(float(row[field])+.01)
        with (trial/(table+".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        v.ROOT = trial
        try:
            check()
        except AssertionError:
            print("REJECTED", table, field)
        else:
            raise AssertionError("mutation accepted: "+table+"/"+field)
        finally:
            v.ROOT = source


if __name__ == "__main__":
    assert __debug__
    v.ROOT = Path(sys.argv[1]).resolve()
    loc = v.outside()
    v.alarm()
    v.handoff()
    v.gpu()
    reject("flow", "exact_to_exact", v.outside, panel="Full822", arm="W2_M1")
    reject("outside", "paid", v.outside, panel="Full822", arm="W2_M1")
    reject("capacity", "verified", v.outside)
    reject("f1_source", "author", v.alarm)
    reject("components", "g11_before", v.alarm, mode="Bi_CAP", panel="Full822")
    reject("intersections", "events", v.handoff, d0="1", keep="0")
    reject("handoff", "repeat", v.handoff)
    reject("matched", "paid", v.gpu)
    if len(sys.argv) == 2:
        rank = v.native()
        def stats():
            v.statistics(rank, loc)
        stats()
        reject("ranking", "VUS-PR", v.native, panel="Full822", arm="R18")
        reject("regression", "failures", v.native)
        reject("oracle", "wins_J14", v.native)
        reject("cluster", "total", stats, comparison="B18")
        reject("paired", "holm3", stats, comparison="C18")

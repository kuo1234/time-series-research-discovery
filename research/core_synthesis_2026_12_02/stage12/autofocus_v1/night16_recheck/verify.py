"""Offline reproduction checks for the post-opening tie analysis."""
import csv
from pathlib import Path

root = Path(__file__).resolve().parent


def rows(path):
    table = {}
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            if r.get("group","all")!="all" or ("group" in r and r["arm"]!="G16"):
                continue
            key = r["panel"],r["kind"],r["policy"],r["arm"]
            assert key not in table
            table[key] = r
    return table


assert __debug__
old = rows(root.parent/"night16/gpu/public/gpu_controls.csv")
first = rows(root/"ties.csv")
second = rows(root/"shared.csv")
assert len(first)==288 and first.keys()==second.keys()
for (panel,kind,policy,arm),r in second.items():
    assert first[panel,kind,policy,arm].items()<=r.items()
    base = old[panel,kind,policy,"G16"]
    for f in ("n","sent","marks","visible","coverage"):
        assert r[f]==base[f]
    for f in ("both","long_peak","exact"):
        assert int(r[f])-int(base[f])==int(r["gain_"+f])-int(r["lost_"+f])
        if arm=="early":
            assert r[f]==base[f] and r["moved"]=="0"
    assert 0<=int(r["both"])<=int(r["both_visible"])<=int(r["visible"])
    assert r["both_visible"]==second[panel,kind,policy,"early"]["both_visible"]
print("PASS: 288 shared-window comparisons; original G16 and repeat agree")

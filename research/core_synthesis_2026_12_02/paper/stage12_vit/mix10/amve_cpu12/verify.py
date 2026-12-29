"""Read-only standard-library audit. Run without -O."""
from pathlib import Path
import csv
import json
import hashlib

HERE = Path(__file__).resolve().parent
OUT = HERE/"results"


def load(file):
    return json.loads((OUT/file).read_bytes())


def rows(file):
    with (OUT/file).open() as f:
        return list(csv.DictReader(f))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summary(records,policies,n,base='coarse.old'):
    index = {(x["scene"],x["rate"],x["policy"]):x for x in records}
    assert len(index)==len(records)==len(policies)*n
    assert len({(s,r) for s,r,k in index})==n
    for (s,r,k),x in index.items():
        assert k in policies
        old = index[s,r,base]
        assert int(x["sent"])==sum(int(x[j]) for j in ("long","short","repeat","spill","normal"))
        assert int(x["empty"])<=int(x["normal"])<=int(x["normal5"])<=5*int(x["sent"])
        assert int(x["silent"])<=int(x["clean_active"])<=int(x["normal"])
        if r=="0":
            assert x["normal"]==x["sent"]==x["clean_active"]
        for q in ("long","single","short"):
            assert int(x[q])-int(old[q])==int(x["gain_"+q])-int(x["loss_"+q])
    return index


def audit():
    assert __debug__
    files = set()
    for line in (HERE/"SHA256SUMS").read_text().splitlines():
        sha,path = line.split("  ")
        assert path not in files and digest(HERE/path)==sha,path
        files.add(path)
    assert files=={str(p.relative_to(HERE)) for p in HERE.rglob("*") if p.is_file()
                   and p.name!="SHA256SUMS" and "__pycache__" not in p.parts}
    a = load("blind.json")
    b = load("additional.json")
    p = load("panels.json")
    for k,v in {**p["sources"]["code"],**a["code"]}.items():
        assert digest(HERE/k)==v
    for k,v in p["sources"]["inherited"].items():
        assert digest(HERE.parent/"amve_cpu11"/k)==v
    assert len(a["tokens"])==77 and len(a["policies"])==105
    assert len(a["regrouped"])==44 and len(b["policies"])==51
    assert digest(HERE/"answer.py")==b["code"][1] and digest(OUT/"blind.json")==b["code"][2]
    for key,n in (("legacy_replay.json",69632),("more_replay.json",34816)):
        lock = load(key)
        assert sum(x["rows"] for x in lock.values())==n
        for name,x in lock.items():
            assert x["original"]==x["prefix"]
            if "parts" in x:
                ref = b["claims"][name]
                assert x["parts"]==(ref if name=="double_null" else ref["parts"])
    legacy = {(x["scene"],x["rate"]):x for x in rows("legacy.csv")}
    allrows = summary(rows("totals.csv"),a["policies"],77)
    for (s,r,k),x in allrows.items():
        org = legacy[s,r]
        assert f"{s}.{r}" in a["tokens"]
        assert int(x["long"])<=int(org["miss_l"]) and int(x["short"])<=int(org["miss_s"])
        assert int(x["free"])+int(x["sent"])==int(org["cap"])
        if k.endswith(".matched"):
            assert x["sent"]==allrows[s,r,a["primary"]]["sent"]
        if k.endswith(".full"):
            assert x["free"]=="0"
        if k=="off":
            assert x["sent"]=="0"
    assert len(rows("peers.csv"))==77*len(a["regrouped"])
    grouped = {}
    for x in rows("batches.csv"):
        key = x["scene"],x["rate"],x["policy"]
        assert int(x["sent"])<=int(x["cap"])
        grouped.setdefault(key,[]).append(x)
    for key,batch in grouped.items():
        assert sum(int(x["cap"]) for x in batch)==int(legacy[key[:2]]["cap"])
        for k in ("sent","normal","long","short","repeat","silent","clean_active"):
            assert sum(int(x[k]) for x in batch)==int(allrows[key][k])
    for x in rows("gaps.csv"):
        series = [int(x[k]) for k in ("eligible","legal","pool","dedup","first","gate","paid")]
        assert series==sorted(series,reverse=True)
        if not x["policy"].endswith(".full"):
            assert x["paid"]==x["actual"]
    for x in rows("normal_sensitivity.csv"):
        assert x["observed"]==allrows[x["scene"],x["rate"],a["primary"]][x["metric"]]
    more = summary(rows("more.csv"),b["policies"],63)
    for (s,r,k),x in more.items():
        assert r in b["claims"][s]["tokens"]
        assert int(x["sent"])<=int(x["cap"])
        if "matched" in k:
            assert x["sent"]==more[s,r,a["base"]]["sent"]
    for x in rows("more_gaps.csv"):
        assert x["paid"]==x["as_single_repeat"]
    final = load("final_blind.json")
    assert len(final["policies"])==55
    assert sum(x["rows"] for x in final["panels"].values())==32768
    assert all(x["original"]==x["prefix"] for x in final["panels"].values())
    last = summary(rows("reserve.csv"),final["policies"],56,"old.off")
    for (s,r,k),x in last.items():
        assert r in final["panels"][s]["tokens"]
        assert int(x["sent"])<=int(x["cap"])
        if k.startswith("old."):
            assert x["loss_long"]==x["loss_short"]==x["loss_single"]=="0"
            assert x["added_long"]==x["gain_long"]
            assert int(x["normal"])==int(last[s,r,"old.off"]["normal"])+int(x["added_normal"])
    for name,ref in (("more_gaps.csv","coarse.old"),("reserve_gaps.csv","old.off")):
        groups = {(x["scene"],x["rate"],x["gap"],x["policy"]):x for x in rows(name)}
        for (s,r,g,k),x in groups.items():
            assert int(x["paid"])==int(groups[s,r,g,ref]["paid"])+int(x["gain"])-int(x["loss"])
    mixed = rows("mix.csv")
    assert len(mixed)==1650 and len(load("mix.json"))==30
    for x in mixed:
        assert int(x["sent"])<=int(x["cap"])
        assert int(x["sent"])==sum(int(x[q]) for q in ("long","short","normal","repeat","spill"))
        if x["policy"].startswith("old."):
            assert x["loss_long"]==x["loss_short"]=="0"
    print("OK | 137216 maps | 77 x 105 + 63 x 51 + 56 x 55 + 30 x 55 | locks, links, IDs, quotas, controls")


if __name__=="__main__":
    audit()

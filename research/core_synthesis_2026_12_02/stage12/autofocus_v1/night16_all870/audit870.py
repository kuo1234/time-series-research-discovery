"""Independent post-opening receipt audit and U350 regression, on scoring host."""
import csv
import math
from pathlib import Path
import sys
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
from verify_public import verify
from score870 import HERE,ROOT,io,inputs,registry,ARMS,UOPEN


def read(p):
    with p.open(newline="") as stream:
        return list(csv.DictReader(stream))


def audit(folder,digest):
    assert __debug__
    root = HERE/folder
    ledger = io.read(HERE/f"{folder}_ledger.json",digest)
    for name,h in ledger["tables"].items():
        io.check(root/name,h)
        if name in ("alarm.csv","outside.csv","f1_source.csv") and (HERE/"alarm_first").exists():
            io.check(HERE/"alarm_first"/name,h)
    verify(root)
    rec,cfg = inputs(ledger["pin"])
    old = io.read(ROOT/"night16/rank_pub_ledger.json",ledger["u350"])
    assert old["pin"]==UOPEN
    reg = registry()
    assert reg.keys()==ledger["alarm"].keys()==rec["files"].keys()
    assert ledger["native"].keys()=={k for k,r in reg.items() if not r["prior"]}
    counts = Counter()
    for k,r in rec["files"].items():
        a = io.read(HERE/f"alarm/{k}.json",ledger["alarm"][k])
        assert a["pred"]==r["pred"] and a["pin"]==ledger["pin"]
        if r["u350"]:
            j = r["u350"]
            data = io.read(ROOT/f"night16/native/{j}.json",old["files"][j])["data"]
        else:
            n = io.read(HERE/f"native/{k}.json",ledger["native"][k])
            assert n["pred"]==r["pred"] and n["truth"]==a["truth"] and n["pin"]==a["pin"]
            data = n["data"]
        seen = {}
        for arm in ARMS:
            item = data[arm]
            h = item["curve"]
            pair = item["metrics"],item["opt"]
            if h in seen:
                assert item["independent"]=="shared" and pair==seen[h]
            else:
                assert item["independent"] in (("historical","new") if r["u350"] else ("new",))
                seen[h] = pair
            assert max(item["errors"])<=1e-9 and abs(pair[0]["VUS-PR"]-pair[1])<=1e-9
            if not r["u350"]:
                counts.update([item["independent"],item["state"]])
        for mode in ("Bi","CAP240"):
            rows = a["data"]["alarm"]
            base = rows[f"{mode}/0.1/M2/M2"]
            for arm in ARMS:
                for policy in ("points","boxes_points"):
                    v = rows[f"{mode}/{policy}/{arm}/M2"]
                    assert v["points"]==base["points"]
                    if policy=="boxes_points":
                        assert v["boxes"]==base["boxes"]
        for key,v in a["data"]["outside"].items():
            assert v["paid"]==a["data"]["outside"]["CTX/"+key.split("/")[1]]["paid"]
            assert v["paid"]==v["normal"]+v["repeat_global"]+v["new"]
            assert v["shared_exact"]<=v["shared_windows"]<=v["windows"]
    assert counts["HIT"]+counts["MISS"]==counts["new"]+counts["shared"]==8840
    for name,source,fields,metrics in (
        ("ranking","rank_pub","arm","VUS-PR AP Standard-F1"),
        ("outside","review/run/public","arm policy","single visible_single normal paid new repeat_global"),
        ("alarm","alarm/public","arm mode policy reference","points boxes normal empty long short peak_long peak_short")):
        def key(row):
            return tuple(row[f] for f in fields.split())
        prior = {key(r):r for r in read(ROOT/f"night16/{source}/{name}.csv") if r["panel"]=="U350"}
        other = {"outside":"marks","alarm":"protection"}.get(name)
        if other:
            for r in read(ROOT/f"night16/{source}/{other}.csv"):
                if r["panel"]=="U350":
                    prior[key(r)].update(r)
        n = 0
        for row in read(root/f"{name}.csv"):
            if row["panel"]=="U350":
                for f in metrics.split():
                    assert math.isclose(float(prior[key(row)][f]),float(row[f]),abs_tol=1e-12,rel_tol=0),f
                n+=1
        print("REGRESSION",name,n)
    print("ALL870 AUDIT",dict(counts))


if __name__=="__main__":
    audit(*sys.argv[1:])

"""Read-only standard-library checks of the published synthetic aggregates."""
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"results"


def read(name):
    return json.loads((OUT/(name+".json")).read_bytes())


def table(name):
    with (OUT/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def verify():
    manifest = (ROOT/"SHA256SUMS").read_text().splitlines()
    names = set()
    for line in manifest:
        h, name = line.split("  ")
        assert name not in names and (ROOT/name).is_file()
        names.add(name)
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == h, name
    assert {str(x.relative_to(ROOT)) for x in OUT.iterdir()} <= names
    lock = json.loads((ROOT/"LOCK.json").read_bytes())
    seal = read("seal")
    assert seal["code"] == hashlib.sha256((ROOT/"LOCK.json").read_bytes()).hexdigest()
    assert len(seal["shards"]) == len(set(seal["shards"].values())) == 40
    assert len(seal["allocations"]) == 5 and seal["versions"] == 40960
    assert len(read("replica_seal")["pins"]) == 33
    for label, n in [("dev", 128), ("held", 512)]:
        raw = table(label)
        arms = {r["arm"]: {k: int(v) for k, v in r.items() if k != "arm"} for r in raw}
        assert list(arms) == lock["arms"] and len(raw) == seal["methods"]
        for a, z in arms.items():
            assert z["files"] == 64*n == z["active"]+z["silent"]
            assert z["clean"] == 16*n and z["zero_final"] == 0
            assert z["normal"]+z["repeat"]+z["s_vs_D"]+z["l_vs_D"] == z["sent"]
            assert z["spill_new"] == z["s_vs_D"]+z["l_vs_D"]-z["s_hit"]-z["l_hit"]
            assert z["empty"] <= z["normal"] <= z["normal5"] <= 5*z["sent"]
            assert z["s_hit"] <= z["touch_s"] <= z["s_den"]
            assert z["lost_any"] <= z["ref_long"] and z["root_loss"] <= n
            for c in "isl":
                assert 0 <= z[c+"_D"] <= z[c+"_all"]-z[c+"_den"]
                assert z[c+"_hit"] <= z[c+"_den"]
                for k, x in [("", arms["G_HARD"][c+"_hit"]), ("eq_", z[c+"_eq"]),
                             ("e2_", arms["E2"][c+"_hit"])]:
                    assert z[c+"_hit"]+z[c+"_"+k+"lost"] == x+z[c+"_"+k+"gain"]
            if a in ("E2", "ALT_FIX", "RAW_POOL", "POOL"):
                assert z["sent"] == 128*n
            if "ADD" in a:
                pct = int(a.split("ADD")[1])
                assert z["sent"] == 128*n+(256*pct//100)*(n//2)
                assert not z["s_e2_lost"] and not z["l_e2_lost"]
    alt = arms["ALT"]
    rows = {(x["arm"], x["metric"]): x for x in table("intervals")}
    for m in ("i", "s", "l"):
        r = rows["ALT", m+"_recall"]
        assert math.isclose(float(r["estimate"]), (alt[m+"_gain"]-alt[m+"_lost"])/alt[m+"_den"])
    assert rows["ALT", "no_D_loss"]["zero"] == "10000"
    grouped = table("buckets")
    for factor in ("length", "family", "pair"):
        for metric in ("normal", "sent", "clean_active", "s_hit", "l_hit", "i_hit", "lost_any"):
            assert sum(int(x[metric]) for x in grouped if
                       x["factor"] == factor and x["arm"] == "ALT") == alt[metric]
    for row in table("routes"):
        if row["bucket"] == "all":
            assert int(row["via_anchor"])+int(row["via_short_only"]) == arms[row["arm"]]["l_hit"]
    for c, kind in (("l", "long"), ("s", "short")):
        cause = read("causes")
        assert cause[kind+"_vanish"]+cause[kind+"_veto"] == alt[c+"_lost"]
    for mode in ("outside", "equal", "full"):
        group = [x for x in table("replica") if x["mode"] == mode]
        assert len(group) == 3
        for x in group:
            for k in "isl":
                assert int(x[k])-int(group[0][k]) == int(x[k+"_gain"])-int(x[k+"_lost"])
            if mode == "equal":
                assert group[0]["sent"] == x["sent"]
    assert sum(int(x["files"]) for x in table("replica_length")) == 16384
    assert read("checks")["metamorphic"]["per_file_methods_changed"] == 0
    assert not any(n for k, n in read("fullbatch").items() if k.startswith("reverse"))
    assert float(rows["ALT", "l_recall"]["low"]) > 0 and alt["l_lost"] > 0
    print("OK: 40 + 33 shards, 22 arms, pooled and paired costs, route and event checks. ALT failed.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    verify()

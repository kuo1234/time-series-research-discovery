"""Read-only aggregate and commitment verifier. Python standard library only."""
from pathlib import Path
import csv
import hashlib
import json
import math

HERE = Path(__file__).resolve().parent
OUT = HERE/"results"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def check():
    manifest = (HERE/"SHA256SUMS").read_text().splitlines()
    names = set()
    for line in manifest:
        h, name = line.split("  ")
        assert name not in names and h == sha(HERE/name), name
        names.add(name)
    assert all(str(f.relative_to(HERE)) in names for f in OUT.iterdir())
    lock = read(HERE/"LOCK.json")
    for k, v in lock["code"].items():
        assert sha(HERE/k) == v
    parent = HERE.parent/"amve_cpu09"
    for k, v in lock["old"].items():
        assert sha(parent/k) == v
    choice = read(OUT/"choice.json")
    for k, v in choice["seals"].items():
        assert v == sha(OUT/(k+".json"))
    z = choice["dev"]
    def rule(k):
        a, b = z[k], z[choice["ref"]]
        return (any(a[j] > b[j] for j in ("normal", "normal5", "clean")),
                a["long"]*-1, a["normal"], a["normal5"], k)
    assert len(z) == 100 and min(set(z)-{choice["ref"]}, key=rule) == choice["chosen"]
    for group, key, risk, n, ceiling, cuts in read(OUT/"thresholds.json"):
        rank = min(n, math.ceil((1-risk/1000)*(n+1)))
        assert abs((n+1-rank)/(n+1)-ceiling) < 1e-10
        assert len(cuts) == 8 and all(len(x) == 12 for x in cuts)
    checks = read(OUT/"checks.json")
    assert len(read(OUT/"null.json")) == 8 and len(read(OUT/"prior.json")) == 32
    old = {r["arm"]: r for r in table(parent/"results/held.csv")}
    replica = {r["arm"]: r for r in table(parent/"results/replica.csv") if r["mode"] == "outside"}
    for panel, (_, _, n) in lock["panels"].items():
        seal = read(OUT/(panel+".json"))
        assert seal["code"] == sha(HERE/"LOCK.json")
        assert len(set(seal["shards"].values())) == len(seal["shards"]) == n//(256 if panel == "cal" else 16)
        if panel == "cal":
            continue
        if panel != "dev":
            assert seal["choice"] == sha(OUT/"choice.json")
        assert checks[panel]["ordered_base_lists"] == n*64*4
        assert not checks[panel]["legacy_deleted"] and not checks[panel]["companion_changes"]
        locked = {x["lock"]: x for x in table(OUT/(panel+"_locked.csv"))}
        for k, x in locked.items():
            assert int(x["eligible_l"]) == int(x["old_l"])+int(x["miss"])
            assert int(x["strict"]) <= int(x["loose"]) <= int(x["miss"])
            assert int(x["file"]) == n*64 and int(x["clean"]) == n*16
            if panel == "old":
                prior = replica["A4"] if k == "A4" else old["G_HARD" if k == "HARD" else k]
                for a, b in (("sent","sent"), ("fp","normal"), ("fp5","normal5"), ("empty","empty"),
                             ("old_l","l"), ("old_s","s"), ("old_i","i")):
                    assert x[a] == prior[b+("_hit" if len(b) == 1 and k != "A4" else "")], (k,a)
        scan = table(OUT/(panel+"_scan.csv"))
        assert len(scan) == len({r["tag"] for r in scan}) == 264
        for row in scan:
            assert sum(int(row[k]) for k in ("short","long","repeat","spill","normal")) == int(row["sent"])
            assert int(row["empty"]) <= int(row["normal"]) <= int(row["normal5"]) <= int(row["sent"])*5
            assert int(row["long"]) <= int(locked["HARD"]["pool"]) <= int(locked["HARD"]["strict"])
            if panel == "dev" and row["tag"] in z:
                for k, v in z[row["tag"]].items():
                    assert int(row["clean_active" if k=="clean" else k]) == v
        pairs = table(OUT/(panel+"_paired.csv"))
        assert len(pairs) == 40
        for row in pairs+table(OUT/(panel+"_budget.csv")):
            for k in ("long","short","single"):
                assert int(row[k])+int(row["lost_"+k]) == int(row["ref_"+k])+int(row["gain_"+k])
            if row.get("test","dynamic") != "dynamic" or row.get("mode") == "forced":
                assert row["sent"] == row["ref_sent"]
        ref, own = [r for r in pairs if r["support"] == "61" and r["lock"] == "HARD"][:2]
        for k in ("long", "sent", "normal", "normal5", "short", "clean_active"):
            assert ref[k] == own[k] == next(x[k] for x in scan if x["tag"] == choice["chosen"])
            assert ref["ref_"+k] == next(x[k] for x in scan if x["tag"] == choice["ref"])
        for f in ("family", "length", "kind", "noise"):
            buckets = [x for x in table(OUT/(panel+"_strata.csv")) if x["factor"] == f]
            for k in ("sent","normal","normal5","long","lost_long","gain_long"):
                assert sum(int(x[k]) for x in buckets) == int(ref[k])
        intervals = {x["metric"]: x for x in table(OUT/(panel+"_intervals.csv"))}
        target = intervals["d_recall"]
        assert math.isclose(float(target["value"]),
                            (int(ref["long"])-int(ref["ref_long"]))/int(locked["HARD"]["miss"]))
        assert float(intervals["loss_legacy"]["value"]) == 0
        if panel == "new":
            passed = dict(
                lower_bound=float(target["low"]) > 0,
                leave_one=all(float(v) > 0 for k, v in target.items() if k.startswith("drop_")),
                normal=int(ref["normal"]) < int(ref["ref_normal"]),
                five=int(ref["normal5"]) <= int(ref["ref_normal5"]),
                clean=int(ref["clean_active"]) <= int(ref["ref_clean_active"]),
                matched_long=int(own["long"]) > int(own["ref_long"]),
                matched_cost=all(int(own[k]) <= int(own["ref_"+k]) for k in ("normal","normal5")))
            print("preregistered criteria:", passed, "pass:", all(passed.values()))
    print("OK: frozen old centers, calibration, development choice, all 4 panels and 264 settings")



def supplementary():
    def rows(stem):
        return table(OUT/(stem+".csv"))
    retention = rows("retention")
    assert len(retention) == 16
    for x in retention:
        panel, old = x["panel"], x["lock"]
        prior = next(a for a in rows(panel+"_locked") if a["lock"]==old)
        fresh = next(a for a in rows(panel+"_paired") if a["lock"]==old and
                     a["test"]=="dynamic" and a["support"]=="61")
        assert x["old_sha256"] == x["kept_sha256"] and int(x["shifted"])==0
        assert int(x["added_at_partial_box"]) == 0
        for key in ("long","short","single"):
            assert int(x["lost_"+key])==0
            assert x["before_"+key]==prior["actual_"+key] and x["gained_"+key]==fresh[key]
            assert int(x["after_"+key])==int(x["before_"+key])+int(x["gained_"+key])
        assert sum(int(x[k]) for k in ("old_long_anchor_only","old_short_route_only","old_both")) == int(x["before_long"])
        assert x["old_short_route_only"]==prior["old_lone"] and x["old_windows"]==prior["sent"]
    for panel in ("dev","new","old","shift"):
        dyn = rows(panel+"_paired")[5]
        for r in (x for x in rows("routes") if x["panel"]==panel):
            prefix = "ref_" if r["method"]=="FILE" else ""
            assert sum(int(r[k]) for k in r if k.startswith("repeat_"))==int(dyn[prefix+"repeat"])
        for k in ("sent","long","normal","normal5","clean_active"):
            chosen = next(x for x in rows("transfer") if x["panel"]==panel and x["method"]=="BANK.NOISE.5" and x["threshold"]=="initial")
            assert chosen[k]==dyn[k]
    for x in rows("joint"):
        assert sum(int(x[k]) for k in ("lower","tied","higher")) == int(x["draws"]) == 2000
    for name, n in [("transfer",80),("guards",300),("bridge",448),("matched",352),
                    ("oracle",16),("transport_rows",186),("last_rows",18)]:
        data = rows(name)
        assert len(data)==n
        for r in data:
            assert int(r["sent"])==sum(int(r[k]) for k in ("normal","long","short","spill","repeat"))
            for key in ("single","short","long"):
                assert int(r["gain_"+key])-int(r["lost_"+key])==int(r[key])-int(r["ref_"+key])
            if name in ("guards","oracle") or (name=="transport_rows" and r["tag"]!="FILE"):
                assert int(r["sent"])<=int(r["ref_sent"])
                assert int(r["gain_long"])+int(r["gain_short"])==0
            if (name=="bridge" and r["keep_if"]=="keep") or (name=="last_rows" and r["method"] in ("F","keep","conservative")):
                assert int(r["lost_long"])+int(r["lost_short"])==0
                assert int(r["normal"])>=int(r["ref_normal"])
            if name=="last_rows":
                assert int(r["normal"])-int(r["ref_normal"])==int(r["up"])-int(r["down"])
    for key, count in [("transport",62),("last",6)]:
        seal = read(OUT/(key+".json"))
        assert len(seal["shards"])==32 and len(seal["predictions" if key=="transport" else "actions"])==count
        for r in rows(key+"_locked"):
            assert int(r["file"])==(32768 if key=="last" and r["panel"]=="base" else 8192)
            assert int(r["miss"])+int(r["actual_long"])==int(r["eligible_l"])
    print("OK: direct event audit, retention hashes, calibration, stricter gates and new transport panels")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    check()
    supplementary()

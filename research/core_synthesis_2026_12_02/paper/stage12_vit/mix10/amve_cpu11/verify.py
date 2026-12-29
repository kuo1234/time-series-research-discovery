"""Standard-library read-only audit. Run with assertions enabled."""
import csv
import json
import hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
R=D/"results"
MAIN=("prior","fresh","gain","wide","echo","reverse","twins","twinsgain")
EXTRA=("nominal","scale","broad","decoy","inverted","unknown","twins2","twins2gain")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def get(name):
    return json.loads((R/(name+".json")).read_bytes())


def rows(name):
    with (R/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def check_pair(x,b):
    assert int(x["sent"])==sum(int(x[k]) for k in ("long","short","normal","repeat","spill"))
    assert int(x["empty"])<=int(x["normal"])<=int(x["normal5"])<=5*int(x["sent"])
    assert int(x["silent"])<=int(x["clean_active"])<=int(x["normal"])
    for k in ("single","short","long"):
        assert int(x["gain_"+k])-int(x["loss_"+k])==int(x[k])-int(b[k])


def audit():
    assert __debug__
    names=set()
    for line in (D/"SHA256SUMS").read_text().splitlines():
        h,p=line.split("  ")
        assert p not in names and sha(D/p)==h,p
        names.add(p)
    assert names=={str(p.relative_to(D)) for p in D.rglob("*") if p.is_file() and
                   "__pycache__" not in p.parts and p.name!="SHA256SUMS"}
    assert get("legacy")["source"]==sha(D.parent/"amve_cpu10/results/new.json")
    choice=get("choice")
    for p,h in choice["seals"].items():
        assert h==sha(R/(p+"_blind.json"))
    assert choice["chosen"]=="region.both.0.20"
    base={}
    for p in MAIN:
        old=rows(p+"_locks")[0]
        assert old["before"]==old["after"] and old["legacy_hits_lost"]==old["old_points_lost"]=="0"
        assert int(old["versions"])==(32768 if p in ("fresh","prior") else 8192)
        assert int(old["versions"])==len(get(p)["pins"])*1024
        blind=get(p+"_blind")
        assert blind["choice"]==sha(R/"choice.json") and blind["input"]==sha(R/(p+".json"))
        extra=get(p+"_challenge")
        assert extra["main"]==sha(R/(p+"_blind.json"))
        assert len(blind["actions"])==244 and len(extra["actions"])==67
        assert blind["actions"]["chosen"]==blind["actions"][choice["chosen"]]
        table={r["method"]:r for r in rows(p+"_results")}
        assert set(table)==set(blind["actions"])
        orig=table["BANK"]
        chosen=table["chosen"]
        base[p]=orig,chosen
        for k,c in (("long","l"),("short","s"),("single","i")):
            assert int(old["after_"+c])==int(old["old_"+c])+int(chosen[k])
        for k,r in table.items():
            check_pair(r,orig)
            if k!="standalone":
                assert int(r["sent"])<=int(orig["sent"])
        alt={r["method"]:r for r in rows(p+"_exchange")}
        assert set(alt)==set(extra["actions"])
        for key,r in alt.items():
            if key.startswith("budget."):
                ref=alt[key.rsplit(".",1)[0]+".BANK"]
                if key.split(".")[2]=="1":
                    assert r["sent"]==ref["sent"]
            else:
                ref=orig
                if not key.startswith("save."):
                    assert r["sent"]==ref["sent"]
            check_pair(r,ref)
        flow=rows(p+"_flow")
        assert sum(int(r["files"]) for r in flow)==int(old["versions"])
        for k in ("long","short","sent","repeat","normal","normal5","silent"):
            assert sum(int(r[k]) for r in flow)==int(chosen[k])
            assert sum(int(r["before_"+k]) for r in flow)==int(orig[k])
        for r in rows(p+"_intervals"):
            k=r["metric"]
            assert int(r["delta"])==int(chosen[k])-int(orig[k])==sum(map(int,r["block_deltas"].split()))
    prior=base["prior"][0]
    with (D.parent/"amve_cpu10/results/new_paired.csv").open() as f:
        baseline=next(x for x in csv.DictReader(f) if x["support"]=="61" and x["test"]=="dynamic" and x["lock"]=="HARD")
    for k in ("sent","normal","empty","normal5","long","short","single","repeat","clean_active"):
        assert prior[k]==baseline[k]
    for r in rows("bounds"):
        assert int(r["min_nonhit"])+int(r["cross_ceiling"])==int(r["budget"])
        assert int(r["required"])<=int(r["local_ceiling"])<=int(r["cross_ceiling"])
        assert int(r["min_repeat_at_bank_fp"])<=int(base[r["panel"]][0]["repeat"])
    for r in rows("joint"):
        assert sum(int(r[k]) for k in ("down","flat","up"))==2000
    check=rows("reserve_locks")
    assert len(check)==8
    for r in check:
        assert r["before"]==r["after"] and r["legacy_hits_lost"]=="0"
    for p in EXTRA:
        table={r["method"]:r for r in rows("reserve") if r["panel"]==p}
        assert set(table)==set(get(p+"_locked")["actions"]) and len(table)==117
        for k,r in table.items():
            check_pair(r,table["BANK"])
            if k.startswith("paid."):
                assert r["sent"]==table["BANK"]["sent"]
    fixed=rows("fixed")
    assert len(fixed)==320
    ref={(r["panel"],r["pct"]):r for r in fixed if r["method"]=="BANK"}
    for r in fixed:
        b=ref[r["panel"],r["pct"]]
        assert r["sent"]==b["sent"]
        check_pair(r,b)
        if r["panel"] in MAIN and r["method"] in ("BANK","primary"):
            tag="budget."+r["pct"]+".1."+("BANK" if r["method"]=="BANK" else "chosen")
            x=next(x for x in rows(r["panel"]+"_exchange") if x["method"]==tag)
            for k in ("sent","long","short","normal","repeat"):
                assert x[k]==r[k]
    for r in rows("exchange_recheck"):
        if r["panel"] in MAIN:
            assert r in rows(r["panel"]+"_exchange")
    low=rows("sparse")
    assert len(low)==4*6*7
    assert len({(r["panel"],r["per128"],r["method"]) for r in low})==len(low)
    for r in low:
        assert int(r["clean"])==4096-32*int(r["per128"])
        assert int(r["sent"])<=int(r["K"])
        assert r["old_hash"]==r["kept_hash"]
        assert int(r["sent"])==sum(int(r[k]) for k in ("normal","repeat","spill","long","short"))
        if r["method"].endswith("paid"):
            assert r["sent"]==r["K"]
        if int(r["per128"])==0:
            assert int(r["sent"])==int(r["normal"]) and int(r["normal5"])==5*int(r["normal"])
    b,a=base["fresh"]
    target=next(r for r in rows("fresh_intervals") if r["metric"]=="long")
    criteria=dict(repeat=int(a["repeat"])<int(b["repeat"]) and
                  int(a["repeat"])*int(b["sent"])<int(b["repeat"])*int(a["sent"]),
                  more_long=float(target["low"])>0 and int(a["long"])>int(b["long"]),
                  short_single=all(int(a[k])>=int(b[k]) for k in ("short","single")),
                  cost=all(int(a[k])<=int(b[k]) for k in ("normal","normal5","silent")),
                  shift_normal=all(int(base[p][1]["normal"])<int(base[p][0]["normal"]) for p in ("gain","wide")))
    print("Primary checks",criteria)
    print("Stricter net long non-decrease on both shifts",
          all(int(base[p][1]["long"])>=int(base[p][0]["long"]) for p in ("gain","wide")))
    print("All BANK extra hits retained",int(a["loss_long"])+int(a["loss_short"])==0)
    print("OK: hashes, legacy and CPU10 replay, allocation, bounds, budgets, and secondary results")


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Assertions must be enabled")
    audit()

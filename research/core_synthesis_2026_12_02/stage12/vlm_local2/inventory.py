"""Check historical receipts and hashes in place. No requests, writes only in new directory."""
import json
import os
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
import pandas as pd
import score_u as U
import localize as L
import test_local

F = U.F
OUT = Path("public")
PLAN = Path("local2")
STAGES = dict(p1dev=224, p1check=896, p1shift=448, u=350)


def load(p):
    return json.loads(p.read_text())


def inventory():
    assert os.nice(0) == 19 and __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert Path.cwd() != U.W
    spec = load(PLAN/"freeze.template.json")
    for row in (PLAN/"SHA256SUMS").read_text().splitlines():
        h, p = row.split()
        assert U.digest(PLAN/Path(p).name) == h
    archive = Path("vlm_parallel1_results.zip")
    assert U.digest(archive) == spec["legacy_zip_sha256"]
    assert U.digest(U.BASE.parent/"m2_n0_cpu_v1.zip") == spec["baseline_zip_sha256"]
    with ZipFile(archive) as z:
        lines = z.read("SHA256SUMS").decode().splitlines()
        assert len(lines) == 201 and z.testzip() is None
        for line in lines:
            h, name = line.split("  ")
            assert U.sha(z.read(name)) == h
        for name in ["input_seal.json","pred_seal.json","score_seal.json"]:
            assert (U.OUT/name).read_bytes() == z.read(name)
        receipts = json.loads(z.read("synthetic/receipts.json"))
        assert z.read("code/p1/U_SUMS") == (U.W/"p1/U_SUMS").read_bytes()
    for row in (U.W/"p1/U_SUMS").read_text().splitlines():
        h, path = row.split()
        assert U.digest(U.W/"p1"/path) == h
    for name, h in load(U.W/"p1/freeze.json")["files"].items():
        if name.startswith(("p1/","code/")):
            assert U.digest(U.W/name) == h
    pred = load(U.OUT/"pred_seal.json")
    baseline = load(U.BASE/"pred_seal.json")["files"]
    assert baseline == load(U.OUT/"input_seal.json")["files"]
    for name, h in load(U.OUT/"score_seal.json")["files"].items():
        assert U.digest(U.OUT/name) == h
    tables, views = [], []
    for st, n in STAGES.items():
        route = F.route(st)
        totals = Counter()
        for s in U.STAGES:
            folder = F.ROOT/st/s
            for f in ("queue","answers"):
                p = folder/(f+".jsonl")
                want = (pred["receipts"][s][f] if st == "u" else
                        receipts[f"p1/{st}/{s}/{p.name}"]["original_sha256"])
                assert U.digest(p) == want
            queue, answers = F.load(st,s)
            seen, used = set(), set()
            data = [json.loads(line) for line in (folder/"answers.jsonl").open()]
            assert len(data) == len(answers)
            assert all(r["http"] == 200 and r["finish"] == "stop" for r in data)
            logical = 0
            for row in queue:
                key = row["key"],row["W"],row["j"]
                assert key not in seen and key in route
                seen.add(key)
                v = row["views"]
                if not v:
                    continue
                assert len(v) == len({x["png"] for x in v}) == 2
                totals[key[0]] += 2
                logical += 2
                if s in ("first","micro"):
                    assert row["refs"] == route[key]["ref"]
                if s == "micro":
                    slots = [x["slots"] for x in v]
                    assert slots == [[0,1,2,3,4],[2,3,4,0,1]]
                    assert row["seed"] == 60*key[2]+5*F.R3.SEC.index(route[key]["first"])+2
                    m = L.decode(row["seed"],slots,[answers[x["body"]] for x in v])
                    assert m == "KEEP" or route[key]["micro"] == m
                else:
                    tag = "|".join(map(str,key))+("" if s == "q1" else "|"+s)
                    assert [x["order"] for x in v] == list(F.ORDER(tag))
                for x in v:
                    body = x["body"]
                    if body in used:
                        continue
                    png = (folder/"png"/(x["png"]+".png")).read_bytes()
                    assert U.sha(png)[:32] == x["png"]
                    assert U.sha(F.K.B4.payload(x["prompt"],png)) == body
                    assert answers[body] in F.K.B4.CFG["prompts"][x["prompt"]]["answers"]
                    used.add(body)
            assert set(answers) == used
            views.append(dict(split=st,stage=s,logical=logical,requests=len(used),reused=logical-len(used),
                              queue=U.digest(folder/"queue.jsonl"),answers=U.digest(folder/"answers.jsonl")))
            print(st,s,logical,len(used),flush=True)
        if st == "u":
            assert sum(totals.values()) == 40466 and max(totals.values()) == 160
            assert sum(r["requests"] for r in views if r["split"] == "u") == 39415
        else:
            sealed = load(U.W/f"private/n0/{st}/SEAL.json")["files"]
        src = F.series(st)
        assert len(src) == n and set(totals) <= {x[0] for x in src}
        for k,_,p,_,_ in src:
            h = U.digest(p)
            assert h == (baseline[k] if st == "u" else sealed[f"n0/{st}/{k}.npz"])
            if st == "u":
                assert U.digest(U.PRIVATE/(k+".npz")) == pred["files"][k]
            tables.append(dict(split=st,key=k,views=totals[k],score_file=h,status="AVAILABLE"))
    pd.DataFrame(tables).to_csv(OUT/"inventory.csv",index=False)
    pd.DataFrame(views).to_csv(OUT/"views.csv.gz",index=False)
    U.save(OUT/"tests.json",passed=test_local.run(PLAN/"fixtures.json"))
    U.save(OUT/"checks.json",historical_files=len(tables),logical_U=40466,requests_U=39415,
           new_requests=0,archive_checks=201,receipt_checks="PASS",audit_tables=len(list(Path("audit").glob("*.csv"))))


if __name__ == "__main__":
    inventory()

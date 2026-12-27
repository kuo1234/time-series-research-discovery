"""Private-side ADD1 auditor. Run outside the sealed trees; only publish the allowlisted output."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import NormalDist
import json
import os
import re
import sys
import zipfile
import numpy as np
import pandas as pd

root, legacy, early, archive, out, *side = map(Path, sys.argv[1:])
assert __debug__ and os.nice(0) == 19 and os.environ["CUDA_VISIBLE_DEVICES"] == ""
os.umask(0o077)


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def save(name, obj):
    (out/name).write_text(json.dumps(obj, sort_keys=True, indent=2)+"\n")


f = read(root/"freeze.json")
dec = read(root/"results/decision.json")
opened = read(root/"opened.json")
before = read(early/"early.json")
assert sha(root/"freeze.json") == dec["freeze"] == "601e463bdde62f47553be200834a84976c36ac45b16b47f21e47b0dbbda8ac0f"
assert sha(root/"server_args.txt") == "0a51fcedbcc6216eb2f915fa93ef81e4713932161a8fc49f036e1e5860a0b6f2"
assert sha(early/"totals.json") == "92eba4151248ff82f569e8431c782060ab6b295908a24031168619ddae11011d"
assert before["seal"] == opened["seals"]["CHECK2"] and not before["shift_opened"]
assert opened["seals"] == dec["seals"]
dirs = dict(local2=root/"code",legacy_p1=legacy/"p1",legacy_code=legacy/"code")
for name, pin in f["files_sha256"].items():
    group, path = name.split("/",1)
    assert sha(dirs[group]/path) == pin
for name, pin in dec["files"].items():
    assert sha(root/"results"/name) == pin
assert sha(archive) == "22721c4453aa170de9fdb07aba87ea58970eb0c018f95cb20762aabc218589e7"
with zipfile.ZipFile(archive) as z:
    assert len(z.namelist()) == 14 and z.testzip() is None
    assert all(z.read(n) == (root/n).read_bytes() for n in z.namelist())
log = (root/"run2.log").read_text()
assert "CONFIRM_EXIT 0" in log
elapsed = iter(re.findall(r"ASKED M2 (\w+) (\d+) (\d+) s",log))
cost, seen, other, audit, seals = [], set(), set(), [], {}
for panel, path, count in zip(["QUICK8","OVERVIEW1","OVERVIEW1-D"],side,[32,27,9],strict=True):
    pred = read(path/"pred.json")
    rows = pred["rows"]
    req = {sha(p) for p in (path/"requests").iterdir()}
    rec = {sha(p):read(p) for p in (path/"receipts").iterdir()}
    assert len(rows) == len(req) == len(rec) == count and not other & req
    assert req == {r["body"] for r in rows} and rec.keys() == {r["receipt"] for r in rows}
    assert all(r["result"]["choices"][0]["finish_reason"]=="stop" for r in rec.values())
    if count == 9:
        assert sha(path/"initial8.json") == pred["recovery"] and "TimeoutError" in (path/"send.log").read_text()
    other.update(req)
    seconds = max(r["end"] for r in rec.values())-min(r["start"] for r in rec.values())
    cost.append([panel,"separate",count,count+int(count==9),sum(r["result"]["usage"]["total_tokens"] for r in rec.values()),round(seconds,2),sha(path/"pred.json")])
assert len(other) == 68
checks = dict(code=len(f["files_sha256"]),readouts=0,archive_files=14,LOCK=True,LONG_COVER=True,EXTRA=True)
for panel in f["panels"]:
    base = root/panel
    v = base/"v0/M2"
    inputs, m2, seal = [read(p) for p in (base/"inputs.json",base/"M2/seal.json",v/"seal.json")]
    assert sha(v/"seal.json") == opened["seals"][panel]
    assert f["utc"] < m2["utc"] < seal["utc"] < opened["utc"] <= dec["utc"]
    assert m2["inputs"] == sha(base/"inputs.json")
    assert all(sha(v/k)==h for k,h in seal["files"].items())
    assert all(sha(base/k)==h for k,h in inputs["hashes"].items())
    assert len(m2["files"]) == seal["n"] == inputs["files"] and seal["caps"] == f["caps"]
    used = Counter()
    for stage in ("q1","retry","center","first","micro"):
        path = v/stage
        requests = {}
        for q in map(json.loads,(path/"queue.jsonl").open()):
            for view in q["views"]:
                b = view["body"]
                assert b not in requests and b not in seen and b not in other
                requests[b] = q["key"]
                used[q["key"]] += 1
        tokens = 0
        for r in map(json.loads,(path/"answers.jsonl").open()):
            assert (r["attempts"],r["http"],r["finish"]) == (1,200,"stop")
            assert not r.get("reused_from") and r["answer"] and not r["answer"].startswith("!")
            requests.pop(r["body"])
            seen.add(r["body"])
            tokens += r["prompt_tokens"]+r["completion_tokens"]
        assert not requests
        label, n, seconds = next(elapsed)
        assert stage == label and int(n) == sum(1 for _ in (path/"answers.jsonl").open())
        cost.append([panel,stage,int(n),int(n),tokens,int(seconds),seal["files"][stage+"/answers.jsonl"]])
    assert used == Counter(seal["views"]) and max(used.values()) <= 104
    seals[panel] = dict(input=m2["inputs"], m2=sha(base/"M2/seal.json"), m2_utc=m2["utc"],
                        predictions=sha(v/"seal.json"),utc=seal["utc"],files=seal["n"],
                        max_views=max(used.values()),requests=sum(used.values()),hashes=seal["files"])
    files = pd.read_csv(root/"results"/(panel+"_files.csv.gz"),dtype={"alpha":str})
    events = pd.read_csv(root/"results"/(panel+"_events.csv.gz"))
    mapping = {k:"F%04d"%i for i,k in enumerate(sorted(m2["files"]))}
    assert set(files.key)==set(mapping)
    keys = set()
    for row in map(json.loads,(v/"predictions.jsonl").open()):
        k = row["key"]
        assert k not in keys
        keys.add(k)
        path = base/"M2"/(k+".npz")
        assert sha(path) == m2["files"][k]
        with np.load(path) as z:
            d,p0 = z["d"],z["P0"].tolist()
        for sm in ["NONE","Bi","CAP240"]:
            span = max(1,len(d)//100)
            if sm=="CAP240":
                span=min(span,240)
            def avg(x):
                return pd.Series(x).ewm(span=span,adjust=True).mean().to_numpy()
            h = d if sm=="NONE" else (avg(d)+avg(d[::-1])[::-1])/2
            for alpha in ["0.1","0.01","0.001"]:
                mask = h > h.mean()+NormalDist().inv_cdf(1-float(alpha))*h.std()
                edges = np.flatnonzero(np.diff(np.r_[0,mask,0])).reshape(-1,2)
                boxes = [[int(l),int(r),int(l+np.argmax(d[l:r]))] for l,r in edges]
                record = row["readouts"][sm+"_"+alpha]
                assert boxes == [g[0] for g in record]
                if sm=="Bi" and alpha=="0.1":
                    assert boxes == p0
                assert all(len(a)==len(b)<=1 and all(l<=x<r and x!=p for x in a+b) for (l,r,p),_,a,b in record)
                audit.append([panel,mapping[k],sm,alpha,len(boxes),int(mask.sum()),sum(len(g[2]) for g in record)])
                checks["readouts"] += 1
    assert keys == set(mapping)
    for table, name in [(files,"files"),(events,"events")]:
        table["key"]=table.key.map(mapping)
        assert not table.key.isna().any()
        if name=="events":
            table["band"]=np.select([table.length==1,table.length<=60],["single","two60"],default="long")
            table.drop(columns=["length","kind"],inplace=True)
        table.to_csv(out/(panel+"_"+name+".csv.gz"),index=False,compression={"method":"gzip","mtime":0})
assert len(seen)==106290 and not other & seen
checks.update(requests=len(seen),shared=len(other),shared_attempts=69,overlap=0,duplicates=0,official_errors=0)
save("checks.json",checks)
save("freeze.json",f)
save("early_totals.json",read(early/"totals.json"))
save("truth_opened.json",dict(check_seal=seals["CHECK2"]["utc"],early_check=before["utc"],
                            shift_seal=seals["SHIFT2"]["utc"],formal=opened["utc"],deviation=before["reason"]))
save("pred_seal.json",seals)
save("input_seal.json",{k:v["input"] for k,v in seals.items()})
save("score_seal.json",dict(original=sha(root/"results/decision.json"),private_archive=sha(archive),files=dec.pop("files")))
save("decision.json",dec)
pd.DataFrame(cost,columns="panel stage success attempts successful_tokens elapsed_s digest".split()).to_csv(out/"cost.csv",index=False)
pd.DataFrame(audit,columns="panel key smooth alpha boxes alarm_points matched_slots".split()).to_csv(out/"baseline.csv.gz",index=False)
pd.read_csv(root/"results/totals.csv").to_csv(out/"summary.csv",index=False)
print(checks)

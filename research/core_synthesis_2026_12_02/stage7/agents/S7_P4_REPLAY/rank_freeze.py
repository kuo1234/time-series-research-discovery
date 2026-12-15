"""Save label-free decisions, then validate against A.2 and the 91 controls."""
from contextlib import ExitStack
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
from evaluate import arms,plan


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


files = {c:f"rank_{c}.jsonl.gz" for c in "ABCD"}


def freeze():
    src = b"\n".join(Path(f).read_bytes() for f in ("remote.py","rank_remote.py"))
    cmd = ["ssh","kuo","OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -B - rank"]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc, ExitStack() as stack:
        proc.stdin.write(src)
        proc.stdin.close()
        roster = proc.stdout.readline()
        assert len(json.loads(roster))==586
        Path("rank_roster.json").write_bytes(roster)
        streams = {c:stack.enter_context(gzip.GzipFile(f,"wb",mtime=0)) for c,f in files.items()}
        for line in proc.stdout:
            for cell,r in json.loads(line).items():
                streams[cell].write(json.dumps(r,separators=(",",":"),sort_keys=True).encode()+b"\n")
        assert proc.wait()==0
    hashes = {f:sha(f) for f in ["rank_roster.json",*files.values()]}
    Path("rank_sha.json").write_text(json.dumps(hashes,indent=2)+"\n")


def verify():
    hashes = json.loads(Path("rank_sha.json").read_text())
    for f in ["rank_roster.json",*files.values()]:
        assert sha(f)==hashes[f]
    fixed = json.loads(Path("rank_roster.json").read_text())
    ids = sorted(fixed)
    old = {(r["series"],r["model"]):r for r in map(json.loads,open("decisions.jsonl"))}
    data = {c:list(map(json.loads,gzip.open(f))) for c,f in files.items()}
    assert all(len(v)==len(ids)==586 for v in data.values())
    assert sum(v["expert"]=="B0" for v in fixed.values())==91
    for i,s in enumerate(ids):
        for pol in ("tail","grid"):
            rec = {c:dict(v[i][pol]) for c,v in data.items()}
            for c,r in rec.items():
                assert r.pop("model")==c and r["series"]==s and r["T"]==fixed[s]["T"]
                assert set(r["swaps"])==set(arms[1:])
                for m in arms:
                    plan(r,m)
            assert len({len(r["h"]) for r in rec.values()})==1
            if fixed[s]["expert"]=="B0":
                assert rec["A"]==rec["C"] and rec["B"]==rec["D"],(s,pol)
            if pol=="tail":
                for cell,model in [("A","B0"),("D","MSAD-Vote")]:
                    assert dict(rec[cell],model=model)==old[s,model],(s,cell)
    print("586 × 2 verified; A=C, B=D on all 91; A/D tail match A.2")
    return fixed,data,hashes


if __name__=="__main__":
    freeze()
    verify()

"""Build the CPU release from the isolated public tables, no recursive private copy."""
import csv
import gzip
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
import pandas as pd
import numpy as np

root = Path("public")
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def prepare():
    for name in ["report.py","supplement.py","pack.py"]:
        shutil.copyfile(Path("code")/name,root/"code"/name)
    for name in ["README.md","reproduce.sh"]:
        shutil.copyfile(Path("code")/name,root/name)
    spec = json.loads((root/"freeze.json").read_text())
    jobs = pd.read_csv(root/"plan/jobs.csv")
    jobs["status"] = ["DONE" if j in spec["enabled_jobs"] else "NOT_RUN" for j in jobs.job]
    jobs["scope"] = ["CPU_DIAGNOSTIC" if j in spec["enabled_jobs"] else "new synthetic phase" for j in jobs.job]
    jobs["limits"] = jobs.job.map(dict(C0="historical rank inherited",C1="coverage only; no new rank",
        C2="exact points only",C3="no random control for ADD_FREE",C4="geometry only",
        C5="no visual boundary responses",C6="grouped refusals",R0="primary diagnostic intervals only"))
    jobs.to_csv(root/"jobs.csv",index=False)
    decision = dict(scope="EXPOSED_ONLY",promote=False,keep="M2-P0",new_real_requests=0,
                    ADD1="EXPLORATORY_ONLY",M4="STOP_LONG_HIT",SPLIT="STOP_LONG_COVER",
                    EDGE="STOP_LONG_COVER",blocked_by="no new CHECK2/SHIFT2",
                    required={x:"NOT_EVALUATED_NEW_PANELS" for x in spec["required_primary_checks"]})
    (root/"decision.json").write_text(json.dumps(decision,indent=2))
    (root/"env.txt").write_text(f"Python {platform.python_version()}\nnumpy {np.__version__}\npandas {pd.__version__}\nTSB-AD 2d7471eb05d94061bdb5ffbbc38741201124e9e9\n")
    (root/"errors.csv").write_text("stage,issue,resolution\naudit,archive transfer incomplete,verified SHA and repeated after transfer\nscore,legacy missing single_C when no singleton,added zero default and retained original truth timestamp\nroster,complement applied to integer overlap field,verified raw -1 vs overlap zero and published normalized roster\n")
    with (root/"cost.csv").open("w") as out:
        out.write("stage,wall_s,user_s,system_s,max_rss_KiB,new_requests,gpu_s\n")
        for stage in ["pred","failed/score","score","supplement"]:
            out.write(stage+","+Path(stage+".cost").read_text().splitlines()[-1]+",0,0\n")
    subprocess.run([sys.executable,"-B","code/report.py","public","--write"],check=True)
    schema = {}
    for p in root.glob("*.csv*"):
        with (gzip.open(p,"rt") if p.suffix==".gz" else p.open()) as f:
            schema[p.name] = next(csv.reader(f))
    (root/"schema.json").write_text(json.dumps(schema,indent=1,sort_keys=True))


def build():
    files = sorted(p for p in root.rglob("*") if p.is_file() and p!=root/"SHA256SUMS")
    bad = re.compile(rb"(?i)/hom[e]/|/User[s]/|(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])|gh[pousr]_[A-Za-z0-9]{20,}|BEGIN [A-Z ]+PRIVATE KEY")
    forbidden = os.environ["PRIVATE_TERMS"].split(",")
    for p in files:
        assert not p.is_symlink() and p.suffix in {".json",".csv",".gz",".py",".sh",".md",".txt",""}
        assert p.parent in {root,root/"code",root/"plan"} and not p.name.startswith(".")
        data = p.name.encode()+b"\n"+(gzip.open(p).read() if p.suffix==".gz" else p.read_bytes())
        assert not bad.search(data),p
        assert not any(re.search(rb"(?i)\b"+re.escape(w.encode())+rb"\b",data) for w in forbidden),p
    sums = root/"SHA256SUMS"
    sums.write_text("".join(f"{sha(p)}  {p.relative_to(root)}\n" for p in files))
    dest = Path("vlm_local2_cpu.zip")
    with zipfile.ZipFile(dest,"x",zipfile.ZIP_DEFLATED) as z:
        for p in files+[sums]:
            z.write(p,p.relative_to(root))
    dest.with_suffix(".zip.sha256").write_text(f"{sha(dest)}  {dest.name}\n")
    print(dest.stat().st_size,sha(dest),len(files))


if __name__=="__main__":
    assert __debug__ and os.nice(0)==19
    prepare()
    build()

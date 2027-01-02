"""NIGHT27 public transport checker. Does not import or execute the result package."""
import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
import math
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = "night27_results_v1"
JOBS = set("P27_BASE P27_C P27_P P27_Z V27 A27 B27 R27 D27_R D27_Z E27 Z27".split())
BASE = "version job panel arm scope cell protocol expected units missing status reason".split()
TABLES = {
    "jobs":"phase",
    "cache":"historical shared new_calls fresh42 error",
    "cause_by_axis":"band factor opportunity solo phi gain lost",
    "rank_bins":"band rank_bin events recovered",
    "projection":"base changed fallback conflict",
    "zoom_funnel":"target locked no_donor exhausted trimmed paid",
    "segment_support":"possible complete paired scorable eligible picked",
    "route":"choice files delta_sum",
    "swap":"k paid entered removed lock_changes distinct duplicate normal normal_runs decline dense_lost",
    "ranking":"vus ap std_f1 lo hi",
    "paired":"base delta lo hi equal_lo equal_hi p holm3 drop1 drop2",
    "clusters":"group members vus_sum ap_sum f1_sum",
    "density":"thresholds vus first_jump top_count",
    "events":"band total old kept gain lost hit",
    "alarm":"base author point one normal empty points boxes harm",
    "guard":"windows points singles lock_points mismatch",
    "cost":"seconds peak_bytes",
    "checks":"test",
}
TEXT = {"README.md","decision.md","commands.md","environment.txt","tests.txt",
        "dictionary.md","manifest.json","locks.json","verify_public.py"}
NAMES = TEXT | {k+".csv" for k in TABLES}
FORBID = set(("id file_id series_id source_name index name filename path coordinate coordinates "
             "labels label scores raw token_ids image prompt answer secret").split())
STATES = {"OK","STOP","INCOMPLETE","NOT_RUN","WITHHELD","INVALID","NA"}
PROTOCOLS = {"NATIVE","FAST_ONLY","LABEL_DIAGNOSTIC","SHADOW","META","SYNTHETIC","BLIND"}


def need(value,message):
    if not value:
        raise ValueError(message)


def counts(r,keys):
    v = [int(r[k]) for k in keys.split()]
    need(min(v)>=0,keys)
    return v


def check(data):
    need(set(data)==NAMES,"staging allowlist")
    jobs,main = set(),set()
    for name in sorted(data):
        text = data[name].decode("utf-8")
        need(text.strip() and "\0" not in text,name)
        if name.endswith(".json"):
            obj = json.loads(text)
            need(isinstance(obj,dict) and obj,name)
            if name=="manifest.json":
                need(obj.get("line")=="night27" and obj.get("exposed") is True and
                     obj.get("deployment") is False and obj.get("privacy_reviewed") is True,name)
        if not name.endswith(".csv"):
            continue
        kind = name[:-4]
        rows = csv.DictReader(StringIO(text))
        h = rows.fieldnames or []
        need(len(h)==len(set(h)) and set(BASE+TABLES[kind].split())<=set(h),name)
        need(not {x.strip().lower() for x in h}&FORBID,"private field")
        seen = set()
        for r in rows:
            need(None not in r and None not in r.values(),name)
            key = tuple(r[k] for k in BASE[1:7])
            need(all(s.strip() for s in key) and key not in seen,(name,key))
            seen.add(key)
            need(r["version"]=="27.1" and r["job"] in JOBS and r["protocol"] in PROTOCOLS,name)
            a,b,c = counts(r,"expected units missing")
            need(a==b+c and r["status"] in STATES,name)
            for value in r.values():
                try:
                    num = float(value)
                except ValueError:
                    continue
                need(math.isfinite(num),name)
            if kind=="jobs":
                jobs.add(r["job"])
            if kind=="ranking" and r["panel"]=="All870" and r["scope"]=="primary":
                need(r["arm"] in ("A27","B27","R27") and r["arm"] not in main
                     and r["protocol"]=="NATIVE" and a==870,"primary")
                main.add(r["arm"])
            if r["status"]!="OK":
                need(r["reason"].strip(),name)
                continue
            need(c==0,name)
            if kind=="ranking":
                need(r["protocol"] in ("NATIVE","FAST_ONLY"),"diagnostic ranking")
                need(all(0<=float(r[k])<=1 for k in ["vus","ap","std_f1"]),name)
                if r["panel"]=="All870":
                    need(b==870,"All870")
            elif kind in ("cause_by_axis","rank_bins","zoom_funnel"):
                need(r["protocol"]=="LABEL_DIAGNOSTIC",name)
                if kind=="zoom_funnel":
                    total,*stages = counts(r,TABLES[kind])
                    need(total==sum(stages),name)
                    if key[1:4]==("All870","W30","within"):
                        need(total==194 and stages[-1]==28,"historical funnel")
            elif kind=="events":
                total,old,keep,gain,lost,hit = counts(r,"total old kept gain lost hit")
                need(old==keep+lost and hit==keep+gain and keep+gain+lost<=total,name)
            elif kind=="swap":
                k,p,i,d,lock,ev,dup,norm,*_ = counts(r,TABLES[kind])
                need(k==p==ev+dup+norm and d==i<=k and lock==0 and r["protocol"]=="SHADOW",name)
            elif kind=="segment_support":
                v = counts(r,TABLES[kind])
                need(v==sorted(v,reverse=True),name)
            elif kind=="guard" and r["arm"]=="O" and r["panel"]=="All870":
                need(counts(r,TABLES[kind])==[4350,21750,735,637448,0],name)
        need(seen,name)
    need(jobs==JOBS and main=={"A27","B27","R27"},"required job and main status rows")


def digest(blob):
    return sha256(blob).hexdigest()


def hashes(data):
    return "".join(f"{digest(data[k])}  {k}\n" for k in sorted(data)).encode()


def verify(path):
    side = path.with_suffix(".zip.sha256")
    need(path.name==ROOT+".zip" and side.read_text().split()==[digest(path.read_bytes()),path.name],
         "external checksum")
    with ZipFile(path) as z:
        members = {ROOT+"/"+k for k in NAMES|{"SHA256SUMS"}}
        need(len(z.namelist())==len(members) and set(z.namelist())==members,"members")
        need(z.testzip() is None,"CRC")
        data = {k:z.read(ROOT+"/"+k) for k in NAMES}
        need(z.read(ROOT+"/SHA256SUMS")==hashes(data),"internal checksum")
    check(data)


def build(stage,out):
    need(stage.is_dir() and not stage.is_symlink(),"stage")
    files = list(stage.iterdir())
    need({p.name for p in files}==NAMES and all(p.is_file() and not p.is_symlink()
                                                for p in files),"fresh flat staging")
    data = {p.name:p.read_bytes() for p in files}
    check(data)
    data["SHA256SUMS"] = hashes(data)
    out.mkdir(exist_ok=True,parents=True)
    path = out/(ROOT+".zip")
    side = path.with_suffix(".zip.sha256")
    need(not side.exists() and not path.exists(),"choose a fresh output folder")
    with ZipFile(path,"x",ZIP_DEFLATED) as z:
        for k in sorted(data):
            z.writestr(ROOT+"/"+k,data[k])
    with side.open("x") as f:
        f.write(f"{digest(path.read_bytes())}  {path.name}\n")
    verify(path)
    return path


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("src",type=Path)
    cli.add_argument("--out",type=Path)
    args = cli.parse_args()
    if args.out:
        print(build(args.src,args.out))
    else:
        verify(args.src)
    print("Transport and selected invariants passed. Scientific validation still required.")

"""C0: isolated legacy imports, pinned ZIPs, checks and CPU replay."""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
V1 = HERE.parents[1]/"tri_validation/driver"
AD = HERE.parents[1]/"ad_validation/driver"
ARCHIVE = Path(os.getenv("TRI_ARCHIVE", "~/explore_2612")).expanduser()
BASE = ARCHIVE/"S12_TRI_V1"
DEV = ("S4","S5","S6","CLOSE","Q2","R_P11","R_EXT6")
POINT = dict(zip(DEV, (
    "4b255139a21fbcc2b0028e30833ee07b5a583102cf36028b194f9737ec9d1782",
    "e77101516a86769d27da7b17ebd84e66741c8e6e7c1c98401fff0575581d0655",
    "5cbe6f2525122e74518e5c965fb9acf0f480b96d08790cbbaf1ae6b0a220a409",
    "5b1c8ee13b6454d6b0a73eaf51bdf75be0d7c6238774fd4490c6582394a4bef0",
    "f16ccfc0eefd167114afdf8f1a22f54604f5dac1cd2c8ebd9648d400bc5b9044",
    "9489f874fade214fe1dd09f1670308cca7c4f699b7821a495f0c0d6fd92c20da",
    "6f1590ed7886514492f3f620c78c9a8af8ada7113cdcc4b5ef0a319484a06e71")))
CPU = "18669cbb42c0356fba92d734b947fe93ee65507ed5451e12c3f8646995383790"
TRI_RESULT = "2ff5ea10090fa4087ac018b3b4b066ea3fab734d1281ff2f23d6105f0225d3cd"
AD_RESULT = "9ee33177838ee0177c1160aede7730b60989e369bff770631ba70bb478a172db"
COVERAGE = {}
for tree in (V1,AD):
    with (tree.parent/"review/evidence/coverage.csv").open() as f:
        COVERAGE.update({r["batch"]:r for r in csv.DictReader(f) if r["batch"] in DEV})


def root(batch):
    return (ARCHIVE/"S12_AD_V12/work" if batch.startswith("R_") else BASE/"work/formal")/batch


def legacy(name, tree=V1):
    spec = importlib.util.spec_from_file_location(tree.parent.name+"_"+name,tree/(name+".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def verify_zip(path, expected):
    with path.open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()==expected
    with ZipFile(path) as z:
        listing = {line[66:]:line[:64] for line in z.read("SHA256SUMS").decode().splitlines()}
        files = [n for n in z.namelist() if not n.endswith("/") and n!="SHA256SUMS"]
        assert len(listing)==len(files) and set(listing)==set(files)
        for name,sha in listing.items():
            with z.open(name) as f:
                assert hashlib.file_digest(f,"sha256").hexdigest()==sha
    return listing


def run(dest, workers):
    if not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES")!="":
        raise RuntimeError("CPU only, assertions required")
    cpu = verify_zip(BASE/"delivery_cpu/ad_cpu_audit.zip",CPU)
    public = BASE/"work/audit/public"
    for p in public.iterdir():
        assert hashlib.sha256(p.read_bytes()).hexdigest()==cpu[p.name]
    assert json.loads((public/"checks.json").read_bytes())["status"]=="PASS"
    out = {}
    for real in (False,True):
        tree = AD if real else V1
        for name in ("cohorts","detect","scores"):
            sys.modules[name] = legacy(name,tree)
        if real:
            path, = root("R_P11").parent.glob("upload.*/ad_v1_results.zip")
            result = AD_RESULT
            sys.modules["scores"].ROOT = ARCHIVE/"S12_AD_V12/code"
        else:
            path = BASE/"delivery/tri_v1_results.zip"
            result = TRI_RESULT
            sys.modules["scores"].ROOT = BASE/"code"
            sys.modules["calibrate"] = legacy("calibrate")
        ev = sys.modules["evaluate"] = legacy("evaluate",tree)
        listing = verify_zip(path,result)
        for b in DEV:
            if b.startswith("R_")!=real:
                continue
            work = root(b)
            checks = json.loads((work/"checks.json").read_bytes())
            assert ev.digest(work/"checks.json")==listing[b+"/checks.json"] and checks["status"]=="PASS"
            assert set(checks["tables"])=={p.name for p in (work/"tables").glob("*.csv.gz")}
            for k,r in checks["tables"].items():
                assert ev.digest(work/"tables"/k)==r["sha256"]
            replay = {}
            seal = ev.verify(work,b,COVERAGE[b]["seal_sha256"],replay,workers)
            if not real:
                seal = seal[0]
            pts = verify_zip(path.parent/(("ad" if real else "tri")+f"_v1_{b}_points.zip"),POINT[b])
            assert pts=={"local/"+r["key"]+".npz":r["npz_sha256"] for r in seal["receipts"]}
            assert replay["arrays"]==29*len(pts) and len(pts)==int(float(COVERAGE[b]["actual"]))
            assert ev.digest(tree/"detect.py")==next(v for k,v in seal["code"].items()
                if k.endswith(f"/{tree.parent.name}/driver/detect.py"))
            out[b] = dict(batch=b,series=len(pts),arrays=replay["arrays"],seal_sha256=replay["actual_sha256"],
                manifest_sha256=seal["manifest_sha256"],implementation=seal["impl_sha"],result_sha256=result,
                cpu_sha256=CPU,points_sha256=POINT[b],tables=len(checks["tables"]),aliases=replay["aliases"],
                prediction_replay=replay["replay"],status="PASS")
            print("C0",b,len(pts),"PASS",flush=True)
    with dest.open("x") as f:
        json.dump(out,f,indent=2)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest",type=Path)
    p.add_argument("--workers",type=int,default=1)
    run(**vars(p.parse_args()))

"""C1. Run in a fresh CPU interpreter to isolate the archived imports."""
import argparse
import csv
import importlib.util
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1]/"ad_validation/driver"
EVIDENCE = OLD.parent/"review/evidence"
ARCHIVE = Path(os.getenv("TRI_ARCHIVE", "~/explore_2612")).expanduser()
PACKAGES = {"V1":"f556e9ebd8efc96b0ba8b89f0b7cbc02aad777e652046e2174625aedd506771f",
            "V12":"9ee33177838ee0177c1160aede7730b60989e369bff770631ba70bb478a172db"}
with (EVIDENCE/"coverage.csv").open() as f:
    COVERAGE = {r["batch"]:r for r in csv.DictReader(f)}


def root(batch):
    return ARCHIVE/("S12_AD_V12" if batch.startswith("R_") else "S12_AD_V1")/"work"


def legacy(name):
    spec = importlib.util.spec_from_file_location("ad_v12_"+name, OLD/(name+".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def run(dest, workers):
    if not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU only, assertions required")
    sys.modules["detect"] = legacy("detect")
    storage = sys.modules["scores"] = legacy("scores")
    ev = legacy("evaluate")
    cohorts = sys.modules["cohorts"] = legacy("cohorts")
    paper = legacy("paper")
    import pandas as pd
    result = {}
    for version, digest in PACKAGES.items():
        work = ARCHIVE/("S12_AD_"+version)/"work"
        archive, = work.glob("upload.*/ad_v1_results.zip")
        assert ev.digest(archive)==digest
        # The v1 and v1.2 detection programs have the same SHA, but
        # their complete frozen dependency trees are different.
        storage.ROOT = work.parent/"code"
        with ZipFile(archive) as z:
            for batch, ref in COVERAGE.items():
                if work != root(batch):
                    continue
                p = work/batch
                checks = json.loads((p/"checks.json").read_bytes())
                assert (p/"checks.json").read_bytes()==z.read(batch+"/checks.json")
                assert checks["actual_sha256"]==ref["seal_sha256"] and checks["status"]=="PASS"
                assert {a.name for a in (p/"tables").glob("*.csv.gz")}==set(checks["tables"])
                for name, table in checks["tables"].items():
                    assert ev.digest(p/"tables"/name)==table["sha256"]
                replay = {}
                seal = ev.verify(p,batch,ref["seal_sha256"],replay,workers)
                rel, = [k for k in seal["code"] if k.endswith("/driver/detect.py")]
                assert ev.digest(OLD/"detect.py")==seal["code"][rel]
                assert replay["series"]==int(ref["actual"]) and replay["arrays"]==int(ref["arrays"])
                row = {k:replay[k] for k in ("series","arrays","alarm_rows","marker_rows",
                                             "seal","aliases","replay","actual_sha256")}
                row.update(package=digest,implementation=seal["impl_sha"],tables=len(checks["tables"]))
                if batch in cohorts.REAL:
                    series = pd.read_csv(p/"tables/per_series.csv.gz",dtype={"key":str})
                    orig = paper.compare(batch,seal["manifest"],cohorts.truth(batch),series)
                    assert orig["status"]=="MATCH" and orig["matched"]==row["series"]
                    row["orig"] = orig
                result[batch] = row
                print(batch, row["series"], "PASS",flush=True)
    assert set(result)==set(COVERAGE)
    with dest.open("x") as f:
        json.dump(result,f,indent=2)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dest",type=Path)
    parser.add_argument("--workers",type=int,default=1)
    args = parser.parse_args()
    run(args.dest,args.workers)

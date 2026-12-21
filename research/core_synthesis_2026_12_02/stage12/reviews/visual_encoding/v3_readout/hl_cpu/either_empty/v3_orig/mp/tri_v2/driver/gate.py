"""CPU-only, label-free replay. No input generator or evaluation imports."""
import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import gzip
import json
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
import re

import seal
import scores

PROTOCOL = scores.HERE.parent/"protocol.json"
PLAN = json.loads(PROTOCOL.read_bytes())


def utc():
    return datetime.now(timezone.utc).isoformat()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    def unique(items):
        obj = dict(items)
        require(len(obj) == len(items), "Duplicate JSON key")
        return obj
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def digest(path):
    require(path.is_file() and not path.is_symlink(), "Missing file or symlink")
    return scores.digest(path)


def registration(root):
    reg = load(root/"registration.json")
    pub = load(root/"published_seals.json")
    batches = set(reg["batches"])
    expected = {"SMOKE2"} if reg["smoke"] else set(PLAN["seeds"])-{"SMOKE2"}
    require(batches == expected == set(pub["seals"]) and pub["url"], "Batch sets differ")
    require(reg["plan_sha"] == scores.PLAN_SHA and reg["protocol_sha256"] == digest(PROTOCOL)
            and reg["code"] == scores.code_hashes()
            and reg["code_sha256"] == scores.sha(scores.dump(reg["code"])), "Plan or code changed")
    require(reg["isolation_sha256"] == digest(root/"isolation.json") and
            not load(root/"isolation.json")["collisions"], "Isolation mismatch")
    require(reg["R_NEW"] == load(root/"R_NEW/status.json") and
            reg["R_NEW"]["status"] == "NOT_RUN", "Unexpected R registration")
    files = ["registration.json","published_seals.json","isolation.json","R_NEW/status.json"]
    if reg["calibration_sha256"]:
        require(digest(root/"calibration.csv") == reg["calibration_sha256"], "Calibration mismatch")
        files.append("calibration.csv")
    else:
        require(reg["smoke"], "Missing formal calibration")
    return reg, pub["seals"], {name:digest(root/name) for name in files}


def inventory(work, keys):
    local = {"local/"+key+ext for key in keys for ext in (".npz",".json")}
    pred = {"predictions/"+name+".csv.gz" for name in seal.FILES}
    for folder, expected in (("local",local), ("predictions",pred)):
        d = work/folder
        require(not d.is_symlink() and {p.relative_to(work).as_posix() for p in d.iterdir()} == expected,
                "Unexpected file inventory")
    return sorted(local | pred | {"manifest.csv","seal.json","seal.json.sha256",
                                  "predict_config.json","predict.log"})


def verify(root, batch, reg, advertised):
    import calibrate
    import detect
    work = root/batch
    require(digest(work/"seal.json") == advertised and
            (work/"seal.json.sha256").read_bytes() == f"{advertised}  seal.json\n".encode(),
            "Published seal mismatch")
    data = load(work/"seal.json")
    cfg = load(work/"predict_config.json")
    entry = reg["batches"][batch]
    require(cfg == data["config"] and cfg["registration_sha256"] == digest(root/"registration.json")
            and cfg["batch"] == data["batch"] == batch and
            cfg["seed"] == entry["seed"] == PLAN["seeds"][batch] and
            cfg["weights"] == PLAN["signals"]["model_sha256"] and
            cfg["evaluator"] == PLAN["signals"]["evaluator_sha256"], "Configuration mismatch")
    for k in ("code","plan_sha","impl_sha","protocol_sha256","calibration_sha256"):
        require(cfg[k] == reg[k] == data[k], "Registration mismatch: "+k)
    d = scores.read_manifest(work/"manifest.csv")
    keys = d.key.tolist()
    require(len(keys) == len(set(keys)) == entry["n"] == PLAN["expected_series"][batch]
            and all(re.fullmatch("[0-9a-f]{24}",key) for key in keys)
            and d.cohort.eq(batch).all() and d.seed.eq(entry["seed"]).all()
            and scores.manifest_hash(d) == cfg["manifest_sha256"] == entry["manifest_sha256"]
            and d.to_dict("records") == data["manifest"] and d.status.isin(["ok","resumed"]).all()
            and keys == data["success"] and not data["failed"]
            and d.loc[d.status == "resumed","key"].tolist() == data["resumed"], "Roster mismatch")
    files = {name:digest(work/name) for name in inventory(work,keys)}
    require(files["seal.json"] == advertised and files["predict_config.json"] == data["predict_config_sha256"]
            and files["manifest.csv"] == data["manifest_sha256"]
            and files["predict.log"] == data["predict_log_sha256"], "File changed")
    require(data["predictions"] == {k+".csv.gz":files[f"predictions/{k}.csv.gz"] for k in seal.FILES},
            "Prediction SHA mismatch")
    settings = seal.settings()
    require(settings == data["settings"] and scores.sha(scores.dump(settings)) == data["settings_sha256"]
            and set(keys) == set(data["segment_counts"]) == set(data["constant_scores"]),
            "Setting index mismatch")
    cal = calibrate.load(root/"calibration.csv") if batch in PLAN["synthetic"]["primary_batches"] else None
    stats, hashes = seal.resources(work,d)
    require(all(data["resources"][k] == v for k,v in stats.items()), "Run log mismatch")
    with ExitStack() as stack:
        readers = {k:stack.enter_context(gzip.open(work/"predictions"/(k+".csv.gz"),"rb"))
                   for k in seal.FILES}
        for k,f in readers.items():
            line = seal.header(detect.COLUMNS[k])
            require(f.read(len(line)) == line,"Prediction header mismatch")
        for m,receipt in zip(data["manifest"],data["receipts"],strict=True):
            key = m["key"]
            r, streams, counts, constants, _, _ = seal._predict((work,m,cal,hashes.get(key)))
            require(r == receipt and r["npz_sha256"] == files["local/"+key+".npz"] and
                    counts == data["segment_counts"][key] and constants == data["constant_scores"][key],
                    "Receipt or segment counts changed")
            for k,chunk in streams.items():
                require(readers[k].read(len(chunk)) == chunk, "Prediction replay mismatch: "+k)
        require(all(not f.read(1) for f in readers.values()),"Trailing prediction data")
    return dict(batch=batch,status="PASS",seal_sha256=advertised,files=files,
                series=len(keys),arrays=len(keys)*len(scores.NAMES),verified_utc=utc())


def worker(root,batch,reg,advertised):
    target = root/"verified"/(batch+".json")
    try:
        record = verify(root,batch,reg,advertised)
    except Exception as exc:
        record = dict(batch=batch,status="FAIL",seal_sha256=advertised,
                      error=type(exc).__name__,verified_utc=utc())
    scores.atomic(target,scores.dump(record))
    if record["status"] != "PASS":
        raise SystemExit(1)


def validate(root, proof):
    reg, seals, files = registration(root)
    folder = root/"verified"
    require(proof["files"] == files and proof["seals"] == seals and proof["status"] == "PASS"
            and proof["return_codes"] == dict.fromkeys(seals,0)
            and set(proof["verified_sha256"]) == set(seals)
            and {p.stem for p in folder.glob("*.json") if p.name != "all_pass.json"} == set(seals),
            "Incomplete or changed gate")
    for batch,h in seals.items():
        path = folder/(batch+".json")
        require(digest(path) == proof["verified_sha256"][batch], "Verified receipt changed")
        r = load(path)
        require(r["batch"] == batch and r["status"] == "PASS" and r["seal_sha256"] == h
                and r["files"]["seal.json"] == h and r["verified_utc"] <= proof["all_pass_utc"],
                "Invalid verification")
        work = root/batch
        keys = scores.read_manifest(work/"manifest.csv").key
        require(inventory(work,keys) == sorted(r["files"]) and
                all(digest(work/name) == expected for name,expected in r["files"].items()),
                "Sealed inputs changed")


def check(root, all_pass_sha):
    root = Path(root)
    path = root/"verified/all_pass.json"
    require(digest(path) == all_pass_sha, "Unexpected all_pass SHA")
    proof = load(path)
    validate(root,proof)
    require(digest(path) == all_pass_sha,"Pass file changed")
    return proof


def run(root,published,workers=1):
    require(workers >= 1 and published.resolve() == (root/"published_seals.json").resolve(),
            "Invalid gate arguments")
    folder = root/"verified"
    folder.mkdir(exist_ok=True)
    final = folder/"all_pass.json"
    if final.exists() or any((root/"reveal").glob("*.json")):
        raise FileExistsError("Already passed or opened")
    reg, seals, files = registration(root)
    pending = list(seals)
    active, codes = {}, {}
    while pending or active:
        while pending and len(active) < workers:
            batch = pending.pop(0)
            proc = mp.Process(target=worker,args=(root,batch,reg,seals[batch]))
            proc.start()
            active[proc.sentinel] = (batch,proc)
        for key in wait(active):
            batch,proc = active.pop(key)
            proc.join()
            codes[batch] = proc.exitcode
            proc.close()
    require(codes == dict.fromkeys(seals,0), "Verification failed: "+str(codes))
    proof = dict(status="PASS",files=files,seals=seals,return_codes=codes,
                 verified_sha256={b:digest(folder/(b+".json")) for b in seals}, all_pass_utc=utc())
    validate(root,proof)
    proof["all_pass_utc"] = utc()
    tmp = folder/f".pass-{os.getpid()}"
    with tmp.open("xb") as f:
        f.write(scores.dump(proof))
    try:
        os.link(tmp,final)
    finally:
        tmp.unlink()
    return digest(final)


if __name__ == "__main__":
    if not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU only; set CUDA_VISIBLE_DEVICES='' and run without -O")
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--published",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=5)
    print("PASS",run(**vars(parser.parse_args())))

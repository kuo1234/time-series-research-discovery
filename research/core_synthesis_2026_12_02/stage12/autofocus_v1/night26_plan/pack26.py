"""Check a public staging directory or the resulting archive. Does NOT run any files.
Checks transport, schema and a few invariants. A local scientific verifier is also required.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = "night26_results_v1"
TABLES = {
    "jobs": "reason",
    "cache": "reuse new_calls fresh42 max_abs",
    "long": "length_group mix rate_group mean ap std_f1 gap71",
    "strata": "length_group band events missed partial true_points selected_true",
    "cf": "band coalition mode changed vus ap std_f1",
    "effects": "band factor delta all_delta lo hi",
    "ranking": "protocol mean ap std_f1 lo hi",
    "paired": "base delta lo hi p holm3",
    "clusters": "group members vus_sum ap_sum f1_sum",
    "density": "thresholds mean top_count band0 band1",
    "events": "size total old kept gain lost hit",
    "alarm": "base author one point edges empty missed normal boxes points",
    "regions": "pool k distinct first second fill paid duplicate",
    "capacity": "protection missed quota_gap supply_gap max_new",
    "zoom": "width proposals distinct new_exact",
    "guard": "windows points singles lock_points mismatch",
    "checks": "reason",
    "cost": "seconds peak_bytes",
}
NAMES = {"README.md","decision.md","manifest.json","locks.json","environment.txt",
         "commands.md","tests.txt","verify_public.py"} | {k+".csv" for k in TABLES}
COMMON = set("version job panel arm scope units missing status".split())
STATUS = set("OK STOP NOT_RUN INCOMPLETE INVALID WITHHELD".split())
FORBID = set("file_id path key record_id filename series raw image labels label scores coordinates "
             "prompt answer text token_ids trace source_name index".split())


def require(ok, msg):
    if not ok:
        raise ValueError(str(msg))


def check(files):
    require(set(files) == NAMES, sorted(set(files) ^ NAMES))
    for name, raw in files.items():
        t = raw.decode("utf-8")
        require(t.strip() and "\x00" not in t, name)
        if name.endswith(".json"):
            d = json.loads(t)
            require(isinstance(d, dict) and d, name)
            if name == "manifest.json":
                require(d.get("line") == "night26" and d.get("deployment") is False
                        and d.get("privacy_reviewed") is True and d.get("exposed") is True, name)
        if not name.endswith(".csv"):
            continue
        reader = csv.DictReader(io.StringIO(t))
        fields = reader.fieldnames or []
        required = COMMON | set(TABLES[name[:-4]].split())
        require(required <= set(fields) and len(fields) == len(set(fields)), name)
        require(not {s.lower().strip() for s in fields} & FORBID, name)
        count = 0
        for r in reader:
            count += 1
            require(None not in r and None not in r.values() and r["status"] in STATUS, name)
            require(all(r[k].strip() for k in COMMON), name)
            require(int(r["units"]) >= 0 and int(r["missing"]) >= 0, name)
            if r["status"] != "OK":
                continue
            if name == "events.csv":
                require(int(r["kept"]) + int(r["lost"]) == int(r["old"])
                        and int(r["kept"]) + int(r["gain"]) == int(r["hit"]), name)
            if name == "capacity.csv":
                require(sum(int(r[k]) for k in ("quota_gap","supply_gap","max_new")) == int(r["missed"]), name)
            if name == "regions.csv":
                require(sum(int(r[k]) for k in ("first","second","fill")) == int(r["paid"])
                        and int(r["paid"]) <= int(r["k"]), name)
            if name == "ranking.csv":
                require(all(0 <= float(r[k]) <= 1 for k in ("mean","ap","std_f1")), name)
                if r["panel"] == "All870":
                    require(int(r["units"]) == 870 and int(r["missing"]) == 0, name)
            if name == "guard.csv" and r["panel"] == "All870" and r["arm"] == "O":
                require([int(r[k]) for k in ("windows","points","singles","lock_points","mismatch")]
                        == [4350,21750,735,637448,0], name)
        require(count, name)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def sums(files):
    return "".join(f"{sha(files[k])}  {k}\n" for k in sorted(files)).encode()


def verify(path):
    side = path.with_suffix(".zip.sha256")
    require(side.read_text().split() == [sha(path.read_bytes()), path.name], "external SHA-256")
    with ZipFile(path) as z:
        keys = NAMES | {"SHA256SUMS"}
        require(len(z.namelist()) == len(keys) and set(z.namelist()) == {ROOT+"/"+k for k in keys},
                "unexpected member")
        require(z.testzip() is None, "CRC")
        files = {k:z.read(ROOT+"/"+k) for k in NAMES}
        require(z.read(ROOT+"/SHA256SUMS") == sums(files), "internal SHA-256")
        check(files)


def build(staging, out):
    require(not staging.is_symlink() and staging.is_dir(), "fresh staging directory")
    contents = list(staging.iterdir())
    require({p.name for p in contents} == NAMES and all(p.is_file() and not p.is_symlink()
            for p in contents), "staging must be flat, no links, exact allow-list")
    files = {p.name:p.read_bytes() for p in contents}
    check(files)
    files["SHA256SUMS"] = sums(files)
    out.mkdir(exist_ok=True, parents=True)
    path = out/(ROOT+".zip")
    side = path.with_suffix(".zip.sha256")
    require(not side.exists(), "use a new version directory")
    with ZipFile(path, "x", ZIP_DEFLATED) as z:
        for k in sorted(files):
            z.writestr(ROOT+"/"+k, files[k])
    with side.open("x", encoding="utf-8") as f:
        f.write(f"{sha(path.read_bytes())}  {path.name}\n")
    verify(path)
    return path


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input", type=Path)
    cli.add_argument("--out", type=Path, help="Build from staging into this directory, otherwise check ZIP")
    args = cli.parse_args()
    if args.out is None:
        verify(args.input)
    else:
        print(build(args.input, args.out))
    print("Transport and basic schema passed. Run the trusted scientific checks independently.")

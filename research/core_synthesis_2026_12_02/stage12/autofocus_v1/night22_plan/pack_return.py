"""Build a fresh, flat, allow-listed public ZIP. Manual privacy review remains mandatory."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

COMMON = "join flow reasons capacity paid guard source controls jobs cost".split()
EXTRA = {
    "night22": "cache strata reference ranking clusters paired top alarm f1 phase dense transfer".split(),
    "rel6": "history transitions format rows symbols controls_xy synthetic opportunity joint movement".split(),
}
NAMES = {"night22":"night22_results_v1", "rel6":"vlm_rel6_review_v1"}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def content(line, folder):
    names = ["README.md", "manifest.json", "locks.json", "environment.txt", "tests.txt",
             "commands.md", "decision.md", "verify_public.py"]
    names += [x+".csv" for x in COMMON+EXTRA[line]]
    check(folder.is_dir() and {p.name for p in folder.iterdir()} == set(names), "allow-list mismatch")
    files = {}
    for name in names:
        path = folder/name
        check(path.is_file() and not path.is_symlink(), name)
        value = path.read_bytes()
        text = value.decode("utf-8")
        check(text.strip() and "\0" not in text, name)
        if name.endswith(".json"):
            obj = json.loads(text)
            check(type(obj) is dict and obj, name)
            if name == "manifest.json":
                check(obj.get("line") == line and obj.get("deployment") is False
                      and obj.get("privacy_reviewed") is True, "manifest")
        elif name.endswith(".csv"):
            reader = csv.reader(io.StringIO(text))
            fields = next(reader)
            check(len(set(fields)) == len(fields) and
                  {"version","panel","arm","scope","units","missing","status"} <= set(fields), name)
            check(not {v.strip().lower() for v in fields} &
                  {"path","key","raw","answer","text","prompt","token_ids","image","filename",
                   "record_id","file_id","position","series","coordinates"}, "private fields")
            count = 0
            for row in reader:
                check(len(row)==len(fields) and row[fields.index("status")].strip(), name)
                count += 1
            check(count, "empty table "+name)
        files[name] = value
    files["SHA256SUMS"] = "".join(hashlib.sha256(files[n]).hexdigest()+"  "+n+"\n"
                                   for n in sorted(files)).encode()
    return files


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("line", choices=NAMES)
    cli.add_argument("staging", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    root = NAMES[args.line]
    files = content(args.line, args.staging)
    args.out.mkdir(exist_ok=True, parents=True)
    path = args.out/(root+".zip")
    sha = path.with_suffix(".zip.sha256")
    check(not sha.exists() and not path.exists() and args.staging.resolve() != args.out.resolve(),
          "fresh output required")
    with ZipFile(path, "x", compression=ZIP_DEFLATED) as z:
        for n in sorted(files):
            z.writestr(root+"/"+n, files[n])
    with ZipFile(path) as z:
        check(len(z.namelist()) == len(files) and z.testzip() is None, "CRC")
        for n, data in files.items():
            check(z.read(root+"/"+n) == data, "readback "+n)
    with sha.open("x", encoding="ascii") as out:
        out.write(hashlib.sha256(path.read_bytes()).hexdigest()+"  "+path.name+"\n")


if __name__ == "__main__":
    main()

"""Offline package integrity and minimum schema checks; not an independent metric rerun."""
from pathlib import Path
from hashlib import sha256
import csv
import json


def verify(root):
    files = {}
    for line in (root/"SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        if (name in files or not name or Path(name).is_absolute() or ".." in Path(name).parts
                or "\\" in name or ":" in name):
            raise ValueError("unsafe member")
        path = root/name
        if path.is_symlink() or sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(name)
        files[name] = expected
    observed = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    meta = json.loads((root/"manifest.json").read_bytes())
    if observed != set(files) | {"SHA256SUMS"} or meta["public_files"] != sorted(set(files)-{"manifest.json"}):
        raise ValueError("inventory")
    with (root/"status.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if len({r["test"] for r in rows}) != len(rows) or not {"R16","B16","C16","G16","REL1","CONF"} <= {r["test"] for r in rows}:
        raise ValueError("status roster")
    allowed = {"PASS","FAIL","INVALID","INSUFFICIENT","NOT_RUN","EXPLORE"}
    for r in rows:
        if r["status"] not in allowed or not r["reason"].strip():
            raise ValueError("status detail")
    if meta["exposed"] and any(r["test"] == "CONF" and r["status"] == "PASS" for r in rows):
        raise ValueError("exposed panel")
    for name, fields in {"paired.csv":{"arm","reference","metric","n","delta","lo","hi"},
                         "protection.csv":{"arm","panel","mode","lost_long","lost_peak_long"}}.items():
        with (root/name).open(encoding="utf-8", newline="") as f:
            if not fields <= set(csv.DictReader(f).fieldnames or ()):
                raise ValueError(name)
    print("INVENTORY_AND_SCHEMA_OK", len(files))


if __name__ == "__main__":
    verify(Path(__file__).resolve().parent)

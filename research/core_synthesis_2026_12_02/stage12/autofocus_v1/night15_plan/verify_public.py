"""Minimal release validator, standard library. Extend on lab host for result identities."""
import csv
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent


def require(ok, message):
    if not ok:
        raise ValueError(message)


def main():
    pins = {}
    for row in (ROOT/"SHA256SUMS").read_text(encoding="utf8").splitlines():
        digest, filename = row.split("  ", 1)
        require(re.fullmatch("[a-f0-9]{64}", digest) and filename not in pins, "duplicate or malformed digest")
        pins[filename] = digest
    files = {}
    for p in ROOT.rglob("*"):
        require(not p.is_symlink(), "symlink")
        if p.is_file() and p != ROOT/"SHA256SUMS":
            files[p.relative_to(ROOT).as_posix()] = p
    require(set(files) == set(pins), "file inventory")
    for name,p in files.items():
        with p.open("rb") as f:
            require(hashlib.file_digest(f, "sha256").hexdigest() == pins[name], name)
    m = json.loads(files["manifest.json"].read_bytes())
    require(m["public_files"] == sorted(set(files)-{"manifest.json"}), "manifest")
    with files["status.csv"].open(encoding="utf-8-sig", newline="") as stream:
        records = list(csv.DictReader(stream))
    require({r["test"] for r in records} >= {"R15","R_SAFE","B1","B2","B3","G1","G2"}, "decision inventory")
    for row in records:
        require(row["status"] in ("PASS","FAIL","PARTIAL","NOT_RUN"), "status")
        require(row["status"] == "PASS" or row["reason"].strip(), "missing reason")
    # A public file can be checked without possessing the private measurements.
    # Add cross-table arithmetic checks BEFORE declaring scientific validation.
    print("PASS inventory and decision format only", len(pins), "files", len(records), "decisions")


if __name__ == "__main__":
    main()

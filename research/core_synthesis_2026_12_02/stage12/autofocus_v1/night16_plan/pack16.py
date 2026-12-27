"""Package a manually reviewed public directory only. Never point this at WORK."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import zipfile

NAME = "night16_results_v1"
REQUIRED = {"README.md", "decision.md", "status.csv", "manifest.json", "environment.txt",
            "tests.log", "verify_public.py", "cost.csv", "preflight.csv", "paired.csv", "protection.csv", "deviations.md"}
ALLOWED = {".md", ".txt", ".log", ".csv", ".json", ".py", ".sh"}
EXCLUDED = {"private", "pred", "blind", "labels", "weights", "links", "roster",
            "seal", "sealed", "book", "bank", "targets", "raw", "maps", "score_private"}


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("public", type=Path)
    ap.add_argument("--reviewed", action="store_true")
    a = ap.parse_args()
    root = a.public.resolve()
    if not a.reviewed or root.name != NAME or root.parent == root:
        ap.error("use only a reviewed public tree named "+NAME)
    items = {}
    for path in root.rglob("*"):
        rel = path.relative_to(root)
        if (path.is_symlink() or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", s)
                                     or Path(s).stem.lower() in EXCLUDED for s in rel.parts)):
            raise ValueError("unsafe path: "+str(rel))
        if path.is_dir():
            continue
        if path.suffix not in ALLOWED or not path.is_file():
            raise ValueError("file type: "+str(rel))
        items[rel.as_posix()] = digest(path)
    if REQUIRED-set(items) or not any(p.startswith("code/") for p in items):
        raise ValueError("missing release material")
    manifest = json.loads((root/"manifest.json").read_bytes())
    if manifest.get("public_files") != sorted(set(items)-{"manifest.json"}):
        raise ValueError("expected complete reviewed file list in public_files")
    out = root.with_suffix(".zip")
    side = out.with_suffix(".zip.sha256")
    if out.exists() or side.exists():
        raise FileExistsError("use a new clean release directory")
    checksums = root/"SHA256SUMS"
    with checksums.open("x", encoding="utf8", newline="\n") as f:
        for key in sorted(items):
            f.write(f"{items[key]}  {key}\n")
    subprocess.run([sys.executable, "-IB", "verify_public.py"], cwd=root, check=True)
    items["SHA256SUMS"] = digest(checksums)
    with zipfile.ZipFile(out, "x", zipfile.ZIP_DEFLATED) as archive:
        for key in sorted(items):
            if digest(root/key) != items[key]:
                raise ValueError("changed after verification")
            archive.write(root/key, NAME+"/"+key)
    with zipfile.ZipFile(out) as archive:
        if archive.testzip() is not None:
            raise ValueError("ZIP CRC")
    with side.open("x", encoding="utf8", newline="\n") as f:
        f.write(f"{digest(out)}  {out.name}\n")
    print(side.read_text())


if __name__ == "__main__":
    main()

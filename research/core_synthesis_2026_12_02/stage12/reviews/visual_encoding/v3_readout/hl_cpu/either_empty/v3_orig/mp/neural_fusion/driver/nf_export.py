"""Staging, privacy scan, deterministic ZIP, inner/outer SHA-256 and re-verification
(RETURN.md section 3).

python nf_export.py pack NAME STAGE_DIR OUT_DIR    # STAGE_DIR already holds approved files
python nf_export.py verify ZIP [ORIGINAL_ZIP]      # unzip -t, outer .sha256, inner SHA256SUMS
"""
import argparse
import hashlib
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import nf

DATE = (2026, 12, 21, 0, 0, 0)
TEXT = {".md", ".json", ".csv", ".txt", ".log", ".py", ".sha256", ""}
# Private strings: host paths, IPv4, e-mail, tokens, plus run-time words (account, host,
# work directory names) passed as NF_PRIVATE_WORDS=a,b,c so they never appear in code.
_SLASH = "/"
PATTERNS = [re.compile(p) for p in (
    _SLASH + "home" + _SLASH, _SLASH + "Users" + _SLASH, _SLASH + "private" + _SLASH,
    r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])",
    r"[\w.+-]+@[\w-]+\.[\w.]+", "gh" + r"o_[A-Za-z0-9]+")] + [
    re.compile(re.escape(w)) for w in os.environ.get("NF_PRIVATE_WORDS", "").split(",") if w]


def scan(stage):
    hits = []
    for p in sorted(Path(stage).rglob("*")):
        if not p.is_file():
            continue
        data = p.read_bytes()
        if p.suffix == ".gz":
            import gzip
            data = gzip.decompress(data)
        elif p.suffix not in TEXT and not p.name == "SHA256SUMS":
            continue
        text = data.decode("utf-8", "replace")
        for pat in PATTERNS:
            for m in pat.finditer(text):
                s = m.group(0)
                hits.append((str(p.relative_to(stage)), pat.pattern, s[:40]))
    return hits


def sums(stage):
    stage = Path(stage)
    files = sorted(p for p in stage.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    lines = [f"{nf.digest(p)}  {p.relative_to(stage).as_posix()}" for p in files]
    (stage / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    return len(lines)


def pack(name, stage, out):
    stage, out = Path(stage), Path(out)
    hits = scan(stage)
    if hits:
        for h in hits[:30]:
            print("PRIVATE", *h)
        raise SystemExit(f"privacy scan failed: {len(hits)} hits")
    n = sums(stage)
    out.mkdir(parents=True, exist_ok=True)
    z = out / f"{name}.zip"
    tmp = z.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
        for p in sorted(x for x in stage.rglob("*") if x.is_file()):
            info = zipfile.ZipInfo(p.relative_to(stage).as_posix(), DATE)
            info.compress_type = zipfile.ZIP_STORED if p.suffix in (".npz", ".zip", ".gz") else zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            with p.open("rb") as f, zf.open(info, "w", force_zip64=True) as w:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    w.write(chunk)
    tmp.replace(z)
    h = nf.digest(z)
    (out / f"{name}.zip.sha256").write_text(f"{h}  {name}.zip\n")
    print(f"PACKED {name}.zip {z.stat().st_size} {h} files={n + 1}", flush=True)
    verify(z, stage=stage)
    return h


def verify(z, original=None, stage=None):
    z = Path(z)
    side = z.with_name(z.name + ".sha256")
    h = nf.digest(z)
    assert side.read_text().split()[0] == h, "outer sha256"
    if original is not None:
        assert nf.digest(original) == h, "differs from original upload"
    r = subprocess.run(["unzip", "-tq", str(z)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    with zipfile.ZipFile(z) as zf:
        names = set(zf.namelist())
        lines = zf.read("SHA256SUMS").decode().splitlines()
        listed = set()
        for line in lines:
            hh, rel = line.split("  ", 1)
            listed.add(rel)
            d = hashlib.sha256()
            with zf.open(rel) as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    d.update(chunk)
            assert d.hexdigest() == hh, rel
        assert listed | {"SHA256SUMS"} == names, "member set differs from SHA256SUMS"
        if stage is not None:
            on_disk = {p.relative_to(stage).as_posix() for p in Path(stage).rglob("*") if p.is_file()}
            assert on_disk == names, "member set differs from staging"
    print(f"VERIFIED {z.name} {h} members={len(names)}", flush=True)
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("pack", "verify", "scan"))
    ap.add_argument("args", nargs="+")
    a = ap.parse_args()
    if a.what == "pack":
        pack(*a.args)
    elif a.what == "scan":
        hits = scan(a.args[0])
        for h in hits:
            print(*h)
        sys.exit(1 if hits else 0)
    else:
        verify(a.args[0], a.args[1] if len(a.args) > 1 else None)


if __name__ == "__main__":
    main()

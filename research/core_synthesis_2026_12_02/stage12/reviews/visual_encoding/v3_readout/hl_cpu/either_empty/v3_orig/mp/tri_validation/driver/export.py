"""Build only the public RETURN §1 products from a new, private staging tree."""
import argparse
import csv
from datetime import datetime, timezone
from functools import lru_cache
import getpass
import gzip
import io
import ipaddress
import json
import os
from pathlib import Path
import platform
import re
import shutil
import stat
import subprocess
import tempfile
import tokenize
import zipfile

import numpy as np
import pandas as pd
import scipy

import cohorts
import real
import scores

CPU = ("width_check claim_status risk_by_arm controls location_by_mask overlap capacity "
       "sensitivity index contrasts calibration").split()
SUMMARY = ("coverage decisions contrasts thresholds risk_by_arm controls location_by_mask "
           "capacity overlap index sensitivity errors resources").split()
PACKAGES = {"ad_cpu_audit", "tri_v1_results", *(f"tri_v1_{b}_points" for b in cohorts.FORMAL)}
PRIVATE = re.compile(
    r"(?<![\w.-])/(?:home|Users|private/var|root|mnt|tmp)/|(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----|(?:gh[pousr]_|github_pat_|sk-|AKIA)[\w-]{16,}"
    r"|(?:password|passwd|api[_-]?key|secret|access[_-]?token)[\"']?\s*[:=]\s*[\"']?[^\s,;]{6,}"
    r"|bearer\s+[\w.-]{8,}|https?://[^/\s]+:[^/\s]+@", re.I)
IP6 = re.compile(r"(?<![\w:])(?:[\da-fA-F]{0,4}:){2,7}[\da-fA-F]{0,4}(?![\w:])")
CASE_FIELD = re.compile(
    r"(^|_)(key|keys|name|filename|file|path|(?:input|value|raw)_(?:sha\d*|digest|hash)|series_id|series_name|"
    r"event_id|parent_id|pair_id|block_id|start|end|coordinate|waveform|tokens|label_array|x|y)($|_)"
    r"|^(pair|block)$", re.I)
CASE_VALUE = re.compile(r"(?<![a-f0-9])[a-f0-9]{24}(?![a-f0-9])|\.(?:csv|out|npz|npy)\b", re.I)


@lru_cache
def forbidden_words(extra):
    words = [getpass.getuser(), *extra.split(",")]
    return re.compile(r"(?<!\w)(?:" + "|".join(re.escape(s.strip()) for s in words if s.strip())
                      + r")(?!\w)", re.I)


@lru_cache
def real_identifiers():
    # No labels. Catch case IDs hidden in otherwise permitted columns or source constants.
    names, hashes = set(), set()
    base = Path(os.environ.get("TRI_ARCHIVE", "~/explore_2612")).expanduser()
    for batch in cohorts.REAL:
        path = base/"S12_AD_V12/work"/batch/"real_manifest.csv"
        if path.is_file():
            with path.open(encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    names.add(r["name"])
                    hashes.update(r[k] for k in ("key", "raw_file_sha256", "input_sha256"))
    return names, hashes


def contains_case(text):
    names, hashes = real_identifiers()
    return (any(s in text for s in names) or
            any(s in hashes for s in re.findall(r"\b[0-9a-f]{24,64}\b", text)))


def _private(text, python=False):
    if PRIVATE.search(text) or forbidden_words(os.environ.get("AD_PRIVATE_WORDS", "")).search(text):
        raise ValueError("Private text detected")
    if python:
        text = "\n".join(t.string for t in tokenize.generate_tokens(io.StringIO(text).readline)
                         if t.type in (tokenize.STRING, tokenize.COMMENT))
    if text.count(":") >= 2:
        for match in IP6.finditer(text):
            try:
                ipaddress.IPv6Address(match.group())
            except ValueError:
                continue
            raise ValueError("IPv6 address detected")


def scan(path, public_groups=False):
    _private(path.name)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            points = {k: archive[k] for k in scores.NAMES}
        scores.validate(points, len(points["A"]))
        buf = io.BytesIO()
        np.savez_compressed(buf, **points)
        if buf.getvalue() != path.read_bytes():
            raise ValueError("Noncanonical score container")
        return
    if path.suffix == ".gz":
        with path.open("rb") as raw:
            flags = raw.read(10)[3]
            if flags & ~8:
                raise ValueError("Unexpected gzip metadata")
            if flags & 8:
                name = raw.read(1024).split(b"\0", 1)[0].decode("latin1")
                _private(name)
                if contains_case(name) or "/" in name:
                    raise ValueError("Private gzip metadata")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        tail = ""
        while chunk := f.read(1 << 20):
            text = tail + chunk
            _private(text, path.suffix == ".py")
            if public_groups and contains_case(text):
                raise ValueError("Real case identifier in public output")
            tail = chunk[-1024:]


def verify(archive):
    archive = archive.resolve()
    if archive.stem not in PACKAGES or archive.suffix != ".zip":
        raise ValueError("Unexpected public ZIP name")
    if archive.with_suffix(".zip.sha256").read_text() != f"{scores.digest(archive)}  {archive.name}\n":
        raise ValueError("External ZIP checksum mismatch")
    with zipfile.ZipFile(archive) as z:
        sums = z.read("SHA256SUMS")
        entries = [line.split("  ", 1) for line in sums.decode().splitlines()]
        names = [name for _, name in entries]
        if (not names or len(set(names)) != len(names) or "SHA256SUMS" in names or
                sorted(z.namelist()) != sorted([*names, "SHA256SUMS"])):
            raise ValueError("ZIP membership mismatch")
        if archive.stem.endswith("_points"):
            if not all(re.fullmatch(r"local/[0-9a-f]{24}\.npz", n) for n in names):
                raise ValueError("Unexpected points file")
        elif archive.stem == "ad_cpu_audit":
            allowed = {"config.json", "README.md", "checks.json"}
            for stem in CPU:
                match = set(names) & {stem+".csv", stem+".csv.gz"}
                if len(match) != 1:
                    raise ValueError("Incomplete CPU file inventory")
                allowed.update(match)
            if {n for n in names if not n.startswith("code/")} != allowed:
                raise ValueError("Unexpected CPU file")
        for member in z.infolist():
            name = member.filename
            if (Path(name).is_absolute() or ".." in Path(name).parts or Path(name).as_posix() != name
                    or "\\" in name or stat.S_ISLNK(member.external_attr >> 16)):
                raise ValueError("Invalid ZIP path")
    subprocess.run(["unzip", "-tqq", archive], check=True)
    with tempfile.TemporaryDirectory(dir=archive.parent) as tmp:
        subprocess.run(["unzip", "-qq", archive, "-d", tmp], check=True)
        assert (Path(tmp)/"SHA256SUMS").read_bytes() == sums
        for h, name in entries:
            if scores.digest(Path(tmp)/name) != h:
                raise ValueError("Internal ZIP checksum mismatch")


def pack(src, out):
    if src.name not in PACKAGES or src.is_symlink():
        raise ValueError("Unexpected package")
    entries = {}
    for path in sorted(src.rglob("*")):
        if path.is_symlink():
            raise ValueError("Symlinks are not deliverable")
        if path.is_file():
            rel = path.relative_to(src).as_posix()
            if "\n" in rel or "\\" in rel or rel == "SHA256SUMS":
                raise ValueError("Invalid staging path")
            _private(rel)
            scan(path, src.name == "ad_cpu_audit" or rel.split("/")[0] not in cohorts.FORMAL + ("local",))
            entries[rel] = scores.digest(path)
    if not entries:
        raise ValueError("Empty export")
    sums = src/"SHA256SUMS"
    sums.write_text("".join(f"{entries[n]}  {n}\n" for n in sorted(entries)))
    archive = out/(src.name + ".zip")
    if archive.exists() or archive.with_suffix(".zip.sha256").exists():
        raise FileExistsError("Existing package")
    subprocess.run(["zip", "-q", "-X", archive, "-@"], cwd=src, check=True,
                   input=("\n".join([*sorted(entries), sums.name])+"\n").encode())
    h = scores.digest(archive)
    with archive.with_suffix(".zip.sha256").open("x") as f:
        f.write(f"{h}  {archive.name}\n")
    verify(archive)
    print("VERIFIED", archive.name, archive.stat().st_size, h, flush=True)


def copy(src, dest, expected=None):
    if not src.is_file() or src.is_symlink() or src.parent.is_symlink():
        raise ValueError("Missing file or symlink: " + src.name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)
    if expected is not None and scores.digest(dest) != expected:
        raise ValueError("File differs from seal: " + src.name)


def table(src, dest, stem, *, cpu=False, expected=None):
    found = [src/(stem+ext) for ext in (".csv", ".csv.gz") if (src/(stem+ext)).exists()]
    if not found and cpu:
        (dest/(stem+".csv")).write_text("batch,source,status,reason\n")
        return False
    if len(found) != 1:
        raise ValueError("Missing or ambiguous table: " + stem)
    path = found[0]
    target = dest/path.name
    copy(path, target, expected)
    opener = gzip.open if target.suffix == ".gz" else open
    with opener(target, "rt", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        fields = next(reader, [])
        if not fields or not all(fields) or len(set(fields)) != len(fields):
            raise ValueError("Bad table header")
        if cpu:
            if any(CASE_FIELD.search(re.sub(r"\W+", "_", col.strip())) for col in fields):
                raise ValueError("Per-case column")
            for row in reader:
                if len(row) != len(fields) or CASE_VALUE.search(",".join(row)):
                    raise ValueError("Per-case row or malformed CSV")
                for field, val in zip(fields, row):
                    if (len(val) >= 64 and re.search(r"[a-fA-F0-9]{64}", val) and
                            field not in ("input_manifest_sha256", "seal_sha256")):
                        raise ValueError("Unapproved digest column")
    return True


def stage_batch(work, dest, points, batch, config):
    seal = work/"seal.json"
    h = scores.digest(seal)
    if (work/"seal.json.sha256").read_text() != f"{h}  seal.json\n":
        raise ValueError("Seal checksum mismatch")
    data = json.loads(seal.read_bytes())
    spec = data["config"]
    assert batch == spec["batch"] == data["batch"] and not data["failed"]
    assert data["success"] == cohorts.manifest(batch).key.tolist()
    assert data["plan_sha"] == scores.PLAN_SHA
    assert data["protocol_sha256"] == config["protocol_sha256"]
    assert data["calibration_sha256"] == config["calibration_sha256"]
    scores.verify_code(spec)
    scores.verify_code(data)
    copy(seal, dest/seal.name, h)
    copy(work/"seal.json.sha256", dest/"seal.json.sha256")
    copy(work/"manifest.csv", dest/"manifest.csv", data["manifest_sha256"])
    assert scores.read_manifest(dest/"manifest.csv").to_dict("records") == data["manifest"]
    copy(work/"checks.json", dest/"checks.json")
    checks = json.loads((dest/"checks.json").read_bytes())
    assert checks["status"] == "PASS" and checks["actual_sha256"] == h and checks["batch"] == batch
    for name in ("alarms.csv.gz", "markers.csv.gz", "decisions.csv.gz"):
        copy(work/"predictions"/name, dest/"predictions"/name, data["predictions"][name])
    required = ["per_series", "events", "by_source", "by_length", "widths"]
    if batch != "CLOSE":
        required.append("pairs")
    if batch in ("CLOSE", "Q2"):
        required.append("blocks")
    for stem in required:
        ref = checks["tables"][stem+".csv.gz"]
        table(work/"tables", dest/"tables", stem, expected=ref["sha256"] if isinstance(ref, dict) else ref)
    copy(work/"predict.log", dest/"run.log")
    if (work/"run.log").is_file():
        if (work/"run.log").is_symlink():
            raise ValueError("Unexpected log symlink")
        with (dest/"run.log").open("ab") as f:
            f.write((work/"run.log").read_bytes())
    for key, receipt, m in zip(data["success"], data["receipts"], data["manifest"], strict=True):
        assert receipt["key"] == key == m["key"]
        arrays, info = scores.read(work, m, with_receipt=True)
        assert info == {k: v for k, v in receipt.items() if k != "arrays"}
        assert receipt["arrays"] == {k: dict(dtype=a.dtype.str, shape=list(a.shape)) for k,a in arrays.items()}
        name = key+".npz"
        copy(work/"local"/name, points/"local"/name, receipt["npz_sha256"])
    config["seals"][batch] = h
    config["batches"][batch] = spec
    config["code"].update(spec["code"])
    config["code"].update(data["code"])


def documentation(root, dest, config, commands):
    for rel, h in config["code"].items():
        if Path(rel).suffix != ".py" or not rel.startswith("research/") or ".." in Path(rel).parts:
            raise ValueError("Unexpected code path")
        path = scores.ROOT/rel
        if contains_case(path.read_text()):
            config.setdefault("withheld_code", []).append(rel)
            continue
        copy(path, dest/"code"/rel, h)
    copy(cohorts.PROTOCOL, dest/"code"/cohorts.PROTOCOL.relative_to(scores.ROOT))
    (dest/"code/requirements.txt").write_text(
        "".join(f"{k}=={v}\n" for k, v in sorted(config["packages"].items())))
    if not commands and (root/"code/commands.txt").is_file():
        commands = root/"code/commands.txt"
    if commands:
        copy(commands, dest/"code/commands.txt")
    if (root/"README.md").is_file():
        copy(root/"README.md", dest/"README.md")
    with (dest/"README.md").open("a") as f:
        f.write(f"\n# {dest.name}\n\nPlan `{scores.PLAN_SHA}`; implementation `{config['impl_sha']}`. "
                f"Export UTC {config['export_utc']}. Deviations: {config['deviation']}.\n\n"
                "All legacy batches are development data. No independent R_NEW. "
                "See config.json for dependency hashes, excluded code containing case identifiers, "
                "and any missing tables. Restore excluded dependencies from the pinned repository. "
                "Verify each archive with export.py ZIP --verify.\n\n")
        if dest.name == "ad_cpu_audit":
            f.write("CPU only: replay archived batches, run audit and freeze calibration. "
                    "Legacy package and seal hashes: checks.json. Only group tables included. "
                    f"INCOMPLETE tables: {config['missing']}.\n")
        else:
            f.write("Order: preflight, SMOKE, isolation registration, predict and seal every batch, "
                    "publish seal digests, verify and evaluate, aggregate, export. "
                    "Unpack each points ZIP into the corresponding batch. Recreate local JSON "
                    "from seal receipts without arrays, and predict_config.json from config in "
                    "that seal using scores.dump. Restore calibration.csv at calibrate.PATH. "
                    "Batch logs and checks contain timestamps.\n")
    (dest/"config.json").write_bytes(scores.dump(config))


def run(root, *, cpu=False, out=None, calibration=None, commands=None, impl_sha=None,
        deviation="none reported", batches=cohorts.FORMAL):
    root = root.resolve()
    out = (out or root/"delivery").resolve()
    if out.exists():
        raise FileExistsError("Use a fresh delivery directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage, upload = Path(tmp)/"stage", Path(tmp)/"upload"
        dest = stage/("ad_cpu_audit" if cpu else "tri_v1_results")
        dest.mkdir(parents=True)
        upload.mkdir()
        code = scores.code_hashes()
        cfg = dict(plan_sha=scores.PLAN_SHA, impl_sha=impl_sha or scores.sha(scores.dump(code)),
                   code=code, protocol_sha256=scores.digest(cohorts.PROTOCOL), method=cohorts.PLAN,
                   packages={m.__name__: m.__version__ for m in (np, pd, scipy)},
                   python=platform.python_version(), export_utc=datetime.now(timezone.utc).isoformat(),
                   deviation=deviation, missing=[], batches={}, seals={})
        if (root/"config.json").is_file():
            cfg["upstream"] = json.loads((root/"config.json").read_bytes())
        if cpu:
            for name in ("cohorts", "detect", "evaluate", "paper", "real", "scores"):
                path = cohorts.OLD/(name+".py")
                code[path.relative_to(scores.ROOT).as_posix()] = scores.digest(path)
            if not impl_sha:
                cfg["impl_sha"] = scores.sha(scores.dump(code))
            cfg["dependencies"] = {
                p.relative_to(scores.ROOT).as_posix(): scores.digest(p)
                for p in (cohorts.HERE.parent/"RUN.md", cohorts.OLD.parent/"review/evidence/coverage.csv",
                          cohorts.OLD.parent/"review/evidence/width_issue.csv")}
            copy(root/"checks.json", dest/"checks.json")
            for stem in CPU:
                if stem == "calibration" and calibration:
                    if calibration.name != "calibration.csv" or not calibration.is_file():
                        raise ValueError("Expected calibration.csv")
                    table(calibration.parent, dest, stem, cpu=True)
                elif not table(root, dest, stem, cpu=True):
                    cfg["missing"].append(stem+".csv")
            cfg["status"] = "INCOMPLETE" if cfg["missing"] else "DEV"
            if (dest/"calibration.csv").exists() and "calibration.csv" not in cfg["missing"]:
                cfg["calibration_sha256"] = scores.digest(dest/"calibration.csv")
        else:
            import calibrate
            if not batches or len(set(batches)) != len(batches) or set(batches)-set(cohorts.FORMAL):
                raise ValueError("Invalid batch selection")
            cfg["missing"] = sorted(set(cohorts.FORMAL)-set(batches))
            copy(cohorts.PROTOCOL, dest/"protocol.json", cfg["protocol_sha256"])
            if calibration or calibrate.PATH.is_file():
                copy(calibration or calibrate.PATH, dest/"calibration.csv")
                cfg["calibration_sha256"] = scores.digest(dest/"calibration.csv")
            else:
                (dest/"calibration.csv").write_text("T,arm,direction,n,k,c,status,seal_sha256,input_manifest_sha256\n")
                cfg["calibration_sha256"] = None
                cfg["missing"].append("calibration.csv")
            for stem in SUMMARY:
                table(root/"summary", dest/"summary", stem)
            status = dest/"R_NEW/status.json"
            status.parent.mkdir()
            status.write_bytes(scores.dump(real.status()))
            if (root/"R_NEW/status.json").exists():
                assert json.loads((root/"R_NEW/status.json").read_bytes()) == real.status()
            for b in batches:
                stage_batch(root/b, dest/b, stage/f"tri_v1_{b}_points", b, cfg)
            implementations = {s["impl_sha"] for s in cfg["batches"].values()}
            assert len(implementations) == 1 and (not impl_sha or impl_sha in implementations)
            cfg["impl_sha"] = implementations.pop()
            cfg["packages"].update(cfg["batches"][batches[0]]["packages"])
        documentation(root, dest, cfg, commands)
        for folder in sorted(stage.iterdir()):
            pack(folder, upload)
        upload.rename(out)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--out", type=Path)
    p.add_argument("--calibration", type=Path)
    p.add_argument("--commands", type=Path)
    p.add_argument("--impl-sha")
    p.add_argument("--deviation", default="none reported")
    p.add_argument("--batches", nargs="+", choices=cohorts.FORMAL, default=cohorts.FORMAL)
    args = p.parse_args()
    if args.verify:
        verify(args.path)
        print("VERIFIED", args.path.name)
    else:
        run(args.path, cpu=args.cpu, out=args.out, calibration=args.calibration, commands=args.commands,
            impl_sha=args.impl_sha, deviation=args.deviation, batches=args.batches)

"""Stage only the public AD-v1 products and verify both layers of checksums."""

import argparse
import csv
from datetime import datetime, timezone
import getpass
import gzip
import hashlib
import io
import ipaddress
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import tokenize
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cohorts
import paper
import scores

PRIVATE = re.compile(
    r"/(?:home|Users|private/var)/|(?<!\w)(?:" + "|".join(map(re.escape, filter(None, [
        getpass.getuser(), *os.environ.get("AD_PRIVATE_WORDS", "").split(",")]))) + r")(?!\w)"
    r"|(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----|(?:gh[pousr]_|github_pat_|sk-|AKIA)[\w-]{16,}"
    r"|(?:password|passwd|api[_-]?key|secret|access[_-]?token)[\"']?\s*[:=]\s*[\"']?[^\s,;]{6,}"
    r"|bearer\s+[\w.-]{8,}|https?://[^/\s]+:[^/\s]+@", re.I)
IP6 = re.compile(r"(?<![\w:])(?:[\da-fA-F]{0,4}:){2,7}[\da-fA-F]{0,4}(?![\w:])")
METHOD = dict(
    alpha=[0.1, 0.01, 0.001], fixed=0.1, primary="A+D vs A (F)", seeds=cohorts.SEEDS,
    arms="A B D D000 overview_P A+{B,D,overview_P,D000..D111} D000..D111 "
         "A00..A11 B00..B11 A00+{D,D000} A+D000 shifted +/-16",
    smoothing="EWMA span=max(1,T//100), adjust=True; Bi=(forward+reverse)/2; fuse after smoothing",
    threshold="strict > mean + ndtri(1-alpha)*std(ddof=0), float64, half-open",
    index="H,R,S: inner,row-end,seam; X,Z: shift pooled grids, blank last cell",
    markers="earliest maximum; LGM_0=Z(local_P)+Z(overview_P)+Z(D000); alternatives README §6",
    gates="support A,D at .1; rescue local_P .001 with overview_P or D000 .01 within 4; "
          "matched count; trim to .01 and original peak",
    bootstrap="PCG64, paired 10000 draws seed 4217301, R datasets 10000 draws seed 4217302 "
              "above 6 groups, 2-6 groups exhaustive, linear 95%",
)


def _private(text, python=False):
    if PRIVATE.search(text):
        raise ValueError("Private text detected")
    if python:
        # Python slice strides can resemble IPv6 addresses.
        text = "\n".join(t.string for t in tokenize.generate_tokens(io.StringIO(text).readline)
                         if t.type in (tokenize.STRING, tokenize.COMMENT))
    if text.count(":") >= 2:
        for match in IP6.finditer(text):
            try:
                ipaddress.IPv6Address(match.group())
            except ValueError:
                continue
            raise ValueError("IPv6 address detected")


def scan(path):
    _private(path.name)
    if path.suffix == ".py":
        _private(path.read_text(encoding="utf-8"), python=True)
        return
    if path.suffix == ".npz":
        # Rebuild the exact container: no opaque metadata, appended bytes or hidden members.
        with np.load(path, allow_pickle=False) as archive:
            points = {k: archive[k] for k in scores.NAMES}
        scores.validate(points, len(points["A"]))
        buf = io.BytesIO()
        np.savez_compressed(buf, **points)
        if buf.getvalue() != path.read_bytes():
            raise ValueError("Noncanonical score container")
        return
    opener = gzip.open if path.suffix == ".gz" else open
    if path.suffix == ".gz":
        with path.open("rb") as raw:
            header = raw.read(10)
            if header[3] & ~8:
                raise ValueError("Unexpected gzip metadata")
            if header[3] & 8:
                _private(raw.read(1024).split(b"\0", 1)[0].decode("latin1"))
    with opener(path, "rt", encoding="utf-8") as f:
        tail = ""
        while chunk := f.read(1 << 20):
            _private(tail + chunk)
            tail = chunk[-1024:]


def verify(archive):
    expected = archive.with_suffix(".zip.sha256").read_text()
    if expected != f"{scores.digest(archive)}  {archive.name}\n":
        raise ValueError("External ZIP checksum mismatch")
    with zipfile.ZipFile(archive) as z:
        lines = z.read("SHA256SUMS").decode().splitlines()
        entries = [line.split("  ", 1) for line in lines]
        names = [name for _, name in entries]
        if (not names or len(set(names)) != len(names) or
                sorted(z.namelist()) != sorted([*names, "SHA256SUMS"])):
            raise ValueError("ZIP membership mismatch")
        for h, name in entries:
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError("Invalid ZIP path")
            with z.open(name) as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != h:
                    raise ValueError("Internal ZIP checksum mismatch")


def pack(src, out):
    files = sorted(src.rglob("*"))
    if src.is_symlink() or any(p.is_symlink() for p in files):
        raise ValueError("Symlinks are not deliverable")
    entries = {}
    for path in files:
        if path.is_file():
            rel = path.relative_to(src).as_posix()
            if "\n" in rel or "\\" in rel or rel == "SHA256SUMS":
                raise ValueError("Invalid delivery path or already packed")
            _private(rel)
            scan(path)
            entries[rel] = scores.digest(path)
    if not entries:
        raise ValueError("Empty export")
    sums = src / "SHA256SUMS"
    sums.write_text("".join(f"{h}  {n}\n" for n, h in entries.items()))
    archive = out / f"ad_v1_{src.name}.zip"
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as z:
        for name in [*entries, "SHA256SUMS"]:
            mode = zipfile.ZIP_STORED if name.endswith((".npz", ".gz")) else zipfile.ZIP_DEFLATED
            z.write(src / name, name, compress_type=mode)
    h = scores.digest(archive)
    with archive.with_suffix(".zip.sha256").open("x") as f:
        f.write(f"{h}  {archive.name}\n")
    verify(archive)
    print("VERIFIED", archive.name, archive.stat().st_size, h, flush=True)
    return archive


def copy(src, dest, expected=None):
    if src.is_symlink() or not src.is_file() or src.parent.is_symlink():
        raise ValueError("Missing file or symlink: " + src.name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)
    if expected is not None and scores.digest(dest) != expected:
        raise ValueError("File differs from seal: " + src.name)


def tables(src, dest, required, real=False):
    found = set()
    for path in sorted(src.iterdir()):
        if not path.name.endswith((".csv", ".csv.gz")):
            continue
        stem = path.name.split(".csv")[0]
        if re.search(r"(^|_)(tokens?|waveforms?|labels?|weights?|raw|inputs?)(_|$)", stem, re.I):
            raise ValueError("Unexpected raw table")
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as f:
            header = f.readline().strip().split(",")
            if not header[0] or set(header) & {"x", "y", "waveform", "tokens", "label_array"}:
                raise ValueError("Unexpected raw columns or empty table")
            if real and (stem in ("pairs","square","square_summary") or
                         set(header) & {"start","end","event_start","event_end","projected_cover",
                                        "projected_peak","labels","truth"}):
                raise ValueError("Unexpected real annotation columns")
        copy(path, dest / path.name)
        found.add(stem)
    if missing := set(required) - found:
        raise ValueError("Missing tables: " + ", ".join(sorted(missing)))


def stage_batch(work, dest, points, batch):
    seal = work / "seal.json"
    h = scores.digest(seal)
    if (work / "seal.json.sha256").read_text() != f"{h}  seal.json\n":
        raise ValueError("Seal checksum mismatch")
    data = json.loads(seal.read_bytes())
    spec = data["config"]
    assert batch == spec["batch"] == data["batch"] and not data["failed"]
    assert data["success"] == cohorts.manifest(batch).key.tolist()
    assert data["plan_sha"] == scores.PLAN_SHA
    scores.verify_code(spec)
    scores.verify_code(data)
    copy(seal, dest / seal.name, h)
    copy(work / "manifest.csv", dest / "manifest.csv", data["manifest_sha256"])
    copy(work / "checks.json", dest / "checks.json")
    for name in ("alarms.csv.gz", "markers.csv.gz"):
        copy(work / "predictions" / name, dest / "predictions" / name, data["predictions"][name])
    required = "per_series thresholds by_source events markers overlap index lag fp_controls".split()
    real = batch in cohorts.REAL
    if real:
        registered = work/"real_manifest.csv"
        if not registered.is_file():
            raise ValueError("Missing real_manifest.csv")
        with registered.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if set(reader.fieldnames or ()) & {"start","end","y","event_start","event_end","labels","truth"}:
                raise ValueError("Unexpected real annotation columns")
            for row, meta in zip(reader, data["manifest"], strict=True):
                assert row["batch"] == batch and row["exposure"] and row["share_scope"]
                assert all(row[k] == str(meta[k]) for k in ("source","group","key","T","windows","input_sha256"))
        copy(registered, dest/registered.name, scores.digest(registered))
        checks = json.loads((dest/"checks.json").read_bytes())
        assert checks["status"]=="PASS" and checks["batch"]==batch and checks["actual_sha256"]==h
        assert checks["exposure"] == paper.EXPOSURE[batch]
        assert {p.name for p in (work/"tables").glob("*.csv*")} == set(checks["tables"])
        for name, info in checks["tables"].items():
            assert scores.digest(work/"tables"/name)==info["sha256"]
    else:
        required.append("pairs")
    if batch == "Q":
        required.append("square")
    tables(work / "tables", dest / "tables", required, real)
    logs = (work / "predict.log").read_bytes()
    if (work / "run.log").is_file():
        logs += b"\n" + (work / "run.log").read_bytes()
    (dest / "run.log").write_bytes(logs)
    for key, receipt, m in zip(data["success"], data["receipts"], data["manifest"], strict=True):
        assert receipt["key"] == key == m["key"]
        arrays = scores.read(work, m)
        assert receipt["scores"] == {k: scores.sha(v.tobytes()) for k, v in arrays.items()}
        name = key + ".npz"
        copy(work / "local" / name, points / "local" / name, receipt["npz_sha256"])
    return data, h


def run(root, deviation, evaluation_utc, batches=None):
    if batches is None:
        batches = (*cohorts.FORMAL, *(b for b in cohorts.REAL if (root/b).is_dir()))
    if not batches or len(set(batches))!=len(batches) or set(batches)-set(cohorts.FORMAL+cohorts.REAL):
        raise ValueError("Invalid batch selection")
    real = [b for b in batches if b in cohorts.REAL]
    export = root / "export"
    if export.exists():
        raise FileExistsError("Use a fresh export directory")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / "export"
        out = Path(tmp) / "upload"
        out.mkdir()
        results = stage / "results"
        required = ["decisions", "contrasts", "coverage"]
        if "R_P11" in real:
            required.append("paper_table")
        tables(root / "summary", results / "summary", required, bool(real))
        config = dict(plan_sha=scores.PLAN_SHA, method=METHOD, batches={}, seals={}, code={},
                      R="; ".join(f"{b}: {paper.EXPOSURE[b]}" for b in real) or "NOT_RUN in this package",
                      real_manifests={},
                      deviation=deviation, evaluation_utc=evaluation_utc,
                      export_utc=datetime.now(timezone.utc).isoformat())
        for batch in batches:
            data, h = stage_batch(root / batch, results / batch, stage / (batch + "_points"), batch)
            if batch in real:
                rel = f"{batch}/real_manifest.csv"
                config["real_manifests"][batch] = dict(file=rel, sha256=scores.digest(results/rel))
            spec = data["config"]
            config["batches"][batch] = spec
            config["seals"][batch] = h
            config["code"].update(spec["code"])
            config["code"].update(data["code"])
        assert len({s["impl_sha"] for s in config["batches"].values()}) == 1
        cfg = config["batches"][batches[0]]
        config["impl_sha"] = cfg["impl_sha"]
        for rel, h in config["code"].items():
            if Path(rel).suffix != ".py" or not rel.startswith("research/") or ".." in Path(rel).parts:
                raise ValueError("Unexpected code path")
            copy(scores.ROOT / rel, results / "code" / rel, h)
        (results / "code" / "requirements.txt").write_text(
            "".join(f"{k}=={v}\n" for k, v in sorted(cfg["packages"].items())))
        (results / "config.json").write_bytes(scores.dump(config))
        (results / "README.md").write_text(
            f"# AD v1 — results after unblinding\n\nPlan `{scores.PLAN_SHA}`; implementation `{cfg['impl_sha']}`.\n\n"
            f"Device {cfg['device_name']}, CUDA {cfg['cuda']}, Python {cfg['python']}. "
            f"Prediction UTC: `<batch>/run.log`; seal UTC: `<batch>/seal.json`; "
            f"evaluation UTC: {evaluation_utc}; export UTC: {config['export_utc']}.\n\n"
            f"Included batches: {', '.join(batches)}. The full summary may also refer to other batches. "
            "See summary/coverage.csv, checks.json "
            "and summary/decisions.csv for completeness and outcomes. "
            f"R {config['R']}. R data are exposed; numeric passes including cross-domain results "
            f"do not establish independent confirmation. Deviations: {deviation}.\n\n"
            "Order: check.py, test_w1.py and SMOKE preflight; predict.py BATCH WORK --model M --eu EU "
            "--device cuda --batch 16 --impl-sha SHA; seal.py WORK; publish all seal hashes; "
            "evaluate.py and stats.py in fresh processes; export.py ROOT. "
            "Scripts under code/ preserve repository paths. Use the recorded evaluator and model hashes. "
            "Unpack ad_v1_<batch>_points.zip under the corresponding batch, matching local/<key>.npz "
            "to manifest.csv and receipts in seal.json. Recreate each local/<key>.json from its receipt "
            "without the arrays field; predict_config.json is the seal config. "
            "Verify each archive with export.py --verify ARCHIVE.\n")
        for src in (results, *(stage / (b + "_points") for b in batches)):
            pack(src, out)
        target = Path(tempfile.mkdtemp(prefix="upload.", dir=root))
        out.replace(target)
        stage.rename(export)
    print("UPLOAD", target.name)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--verify", action="store_true", help="PATH is a ZIP with adjacent .sha256")
    p.add_argument("--deviation", default="none reported")
    p.add_argument("--evaluation-utc", default="see batch run logs")
    p.add_argument("--batches", nargs="+", choices=cohorts.FORMAL+cohorts.REAL)
    args = p.parse_args()
    if args.verify:
        verify(args.path)
        print("VERIFIED", args.path.name)
    else:
        run(args.path, args.deviation, args.evaluation_utc, args.batches)

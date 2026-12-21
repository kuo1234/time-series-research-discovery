"""Build only the public RETURN §1 products from a new, private staging tree."""
import argparse
import csv
from datetime import datetime, timezone
from functools import lru_cache
import getpass
import gzip
from importlib.metadata import version
import io
import ipaddress
import json
from multiprocessing import Pool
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

import cohorts
import gate
import scores
import seal

CPU = "legacy_manifest legacy_regression width_check claim_tests".split()
SUMMARY = ("coverage errors resources thresholds contrasts decisions event_cells event_exchange "
           "original_retention normal_overlap risk_by_arm stage_cost proposals capacity split_quality "
           "paired_controls sensitivity quiet95").split()
DEV = tuple(b for b in cohorts.DEV if b not in cohorts.REAL)
PACKAGES = {"tri_v2_cpu", "tri_v2_results", "tri_v2_smoke", "tri_v2_SMOKE2_points",
            *(f"tri_v2_{b}_points" for b in cohorts.FORMAL)}
COMMON = {"config.json","README.md","code/commands.txt","code/requirements.txt",
          "protocol.json","checks.json","isolation.json","calibration.csv"}
FORMAL = {"registration.json","published_seals.json","R_NEW/status.json"}
HEADERS = {
    "calibration":"T,method,direction,alpha,n,k,c,no_alarm,status,seal_sha256,input_manifest_sha256",
    "decisions":"test,scope,method,ref_method,direction,alpha,denominator,numeric_status,eligible_independent,claim_status,gap",
    "coverage":"batch,expected,actual,missing,failed,status",
    "errors":"batch,status,reason",
    "resources":"batch,workers,cpu_seconds,elapsed_seconds,peak_bytes",
    "legacy_manifest":"batch,series,manifest_sha256,seal_sha256,status",
    "legacy_regression":"batch,stage,status,reason",
    "width_check":"batch,source,width,status",
    "claim_tests":"test,expected,actual,status",
}


def tables(batch):
    names = ["per_series","events","widths","by_source","by_length","cut_truth"]
    if batch not in ("CLOSE","CLOSE2"):
        names.append("pairs")
    if batch in ("CLOSE","CLOSE2","Q2","Q3"):
        names.append("blocks")
    return names


PRIVATE = re.compile(
    r"(?<![\w.-])/(?:home|Users|private/var|root|mnt|tmp)/|(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----|(?:gh[pousr]_|github_pat_|sk-|AKIA)[\w-]{16,}"
    r"|(?:password|passwd|api[_-]?key|secret|access[_-]?token)[\"']?\s*[:=]\s*[\"']?[^\s,;]{6,}"
    r"|bearer\s+[\w.-]{8,}|https?://[^/\s]+:[^/\s]+@", re.I)
IP6 = re.compile(r"(?<![\w:])(?:[\da-fA-F]{0,4}:){2,7}[\da-fA-F]{0,4}(?![\w:])")
CASE_FIELD = re.compile(
    r"(^|_)(key|keys|name|filename|file|path|(?:input|value|raw)_(?:sha\d*|digest|hash)|series_id|series_name|"
    r"event_id|parent_id|pair_id|block_id|start|end|coordinate|coordinates|waveform|tokens|label_array)($|_)"
    r"|^(pair|block|x|y|t|v|a|b|onset|offset|position|peak_index|index|child_id|pool_id|proposal_id|component_id)$", re.I)
CASE_VALUE = re.compile(r"(?<![a-f0-9])[a-f0-9]{24}(?![a-f0-9])|\.(?:out|npz|npy)\b", re.I)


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
    return bool(any(s in text for s in names) or
                any(s.lower() in hashes for s in re.findall(r"[0-9a-fA-F]{24,64}", text)))


def _private(text, python=False):
    if PRIVATE.search(text) or forbidden_words(os.environ.get("AD_PRIVATE_WORDS", "")).search(text):
        raise ValueError("Private text detected")
    if python:
        text = "\n".join(t.string for t in tokenize.generate_tokens(io.StringIO(text).readline)
                         if t.type in (tokenize.STRING, tokenize.COMMENT))
    if ":"*2 in text or re.search(r"(?:[\da-fA-F]{1,4}:){7}",text):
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


def group_metadata(obj):
    """Nested checks must not smuggle a private per-series manifest into the CPU ZIP."""
    if isinstance(obj,dict):
        for k,v in obj.items():
            if k == "unique" and isinstance(v,dict) and set(v) == {"key","input_sha256","seed"} and all(
                    type(n) is int and n >= 0 for n in v.values()):
                continue
            if k in ("key","keys","name","filename","value_sha256","input_sha256","raw_file_sha256",
                     "start","end","coordinates","event_id","pair","block","receipts","manifest"):
                raise ValueError("Per-case metadata")
            if re.fullmatch("[a-fA-F0-9]{24}",k):
                raise ValueError("Case ID in metadata")
            group_metadata(v)
    elif isinstance(obj,list):
        for value in obj:
            group_metadata(value)
    elif isinstance(obj,str) and CASE_VALUE.search(obj):
        raise ValueError("Case reference in metadata")


def inventory(root, name, names):
    if name.endswith("_points"):
        batch = name[len("tri_v2_"):-len("_points")]
        if (len(names) != cohorts.PLAN["expected_series"][batch] or
                not all(re.fullmatch(r"local/[0-9a-f]{24}\.npz", n) for n in names)):
            raise ValueError("Unexpected points inventory")
        return
    cfg = gate.load(root/"config.json")
    expected = set(COMMON)
    expected.update("code/"+p for p in cfg["code"] if p not in cfg.get("withheld_code",[]))
    for rel,h in cfg["code"].items():
        if (not rel.startswith("research/") or not rel.endswith(".py") or ".." in Path(rel).parts
                or ("code/"+rel in expected and scores.digest(root/"code"/rel)!=h)):
            raise ValueError("Unexpected source inventory")
    if scores.digest(root/"protocol.json") != cfg["protocol_sha256"]:
        raise ValueError("Protocol changed")
    if cfg.get("calibration_sha256") and scores.digest(root/"calibration.csv") != cfg["calibration_sha256"]:
        raise ValueError("Calibration changed")
    def csv_file(stem):
        found = set(names) & {stem+".csv",stem+".csv.gz"}
        if len(found)!=1:
            raise ValueError("Ambiguous table: "+stem)
        expected.update(found)
    for stem in SUMMARY:
        csv_file("summary/"+stem)
    if name == "tri_v2_cpu":
        expected.add("tests.log")
        for stem in CPU:
            csv_file(stem)
        for b in DEV:
            for stem in seal.FILES:
                csv_file(f"dev/{b}/predictions/{stem}")
            for stem in tables(b):
                csv_file(f"dev/{b}/tables/{stem}")
    else:
        expected.update(FORMAL)
        reg = gate.load(root/"registration.json")
        pub = gate.load(root/"published_seals.json")
        required = {"SMOKE2"} if name == "tri_v2_smoke" else set(cohorts.FORMAL)
        if set(reg["batches"]) != required:
            raise ValueError("Unexpected batch")
        for b in reg["batches"]:
            receipt = f"verified/{b}.json"
            if receipt in names:
                expected.add(receipt)
        if "verified/all_pass.json" in names:
            expected.add("verified/all_pass.json")
            proof = gate.load(root/"verified/all_pass.json")
            if set(reg["batches"]) != set(pub["seals"]) or proof["seals"] != pub["seals"]:
                raise ValueError("Published set mismatch")
            for b in reg["batches"]:
                if scores.digest(root/"verified"/(b+".json")) != proof["verified_sha256"][b]:
                    raise ValueError("Verified receipt mismatch")
        elif cfg["status"] != "INCOMPLETE":
            raise ValueError("Missing gate")
        expected.add("reveal.json")
        for b,h in cfg["seals"].items():
            if b not in reg["batches"] or pub["seals"][b]!=h or scores.digest(root/b/"seal.json")!=h:
                raise ValueError("Seal differs from publication")
            data = gate.load(root/b/"seal.json")
            expected.update(f"{b}/{f}" for f in ("seal.json","seal.json.sha256","manifest.csv","checks.json","run.log"))
            for k in seal.FILES:
                path = f"{b}/predictions/{k}.csv.gz"
                if scores.digest(root/path)!=data["predictions"][k+".csv.gz"]:
                    raise ValueError("Prediction mismatch")
                expected.add(path)
            for stem in tables(b):
                csv_file(f"{b}/tables/{stem}")
    if expected != set(names):
        raise ValueError("Unexpected public file inventory")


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
        inventory(Path(tmp),archive.stem,names)


def scanned(path):
    try:
        scan(path,True)
    except ValueError as exc:
        raise ValueError(f"Privacy scan failed: {path.name}: {exc}") from exc
    return scores.digest(path)


def pack(src, out, workers=1):
    if src.name not in PACKAGES or src.is_symlink():
        raise ValueError("Unexpected package")
    members = {}
    for path in sorted(src.rglob("*")):
        if path.is_symlink():
            raise ValueError("Symlinks are not deliverable")
        if path.is_file():
            rel = path.relative_to(src).as_posix()
            if "\n" in rel or "\\" in rel or rel == "SHA256SUMS":
                raise ValueError("Invalid staging path")
            _private(rel)
            members[rel] = path
    if not members:
        raise ValueError("Empty export")
    inventory(src,src.name,list(members))
    if workers > 1:
        with Pool(workers) as pool:
            entries = dict(zip(members,pool.imap(scanned,members.values()),strict=True))
    else:
        entries = {name:scanned(p) for name,p in members.items()}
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


def table(src, dest, stem, cfg, *, group=False, batch=None, expected=None, rows=None):
    dest.mkdir(parents=True,exist_ok=True)
    found = [src/(stem+ext) for ext in (".csv", ".csv.gz") if (src/(stem+ext)).exists()]
    if not found:
        header = HEADERS.get(stem, "batch,method,direction,alpha,source,lineage_group,T,scope,status,reason")
        if batch:
            import detect
            header = ",".join(["batch","key",*detect.COLUMNS.get(stem,["method","direction","alpha","status"])])
        target = dest/(stem+".csv")
        target.write_text(header+"\n")
        package = next(p for p in target.parents if p.name in PACKAGES)
        cfg["missing"].append(target.relative_to(package).as_posix())
        return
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
        if group:
            if any(CASE_FIELD.search(re.sub(r"\W+", "_", col.strip())) for col in fields
                   if col not in ("T","X","Y","input_manifest_sha256","start_utc","end_utc","file_count")):
                raise ValueError("Per-case column")
            for row in reader:
                if len(row) != len(fields) or CASE_VALUE.search(",".join(row)):
                    raise ValueError("Per-case row or malformed CSV")
                for field, val in zip(fields, row):
                    if (len(val) >= 64 and re.search(r"[a-fA-F0-9]{64}", val) and
                            field not in ("input_manifest_sha256","seal_sha256","manifest_sha256",
                                          "result_sha256","cpu_sha256","points_sha256","implementation",
                                          "protocol_sha256","calibration_sha256","code_sha256")):
                        raise ValueError("Unapproved digest column")
        elif batch:
            if "batch" not in fields:
                raise ValueError("Missing synthetic batch field")
            i = fields.index("batch")
            count = 0
            for row in reader:
                if len(row)!=len(fields) or row[i]!=batch:
                    raise ValueError("Unexpected batch in synthetic table")
                count += 1
            if rows is not None and count != rows:
                raise ValueError("Row count mismatch")


def stage_batch(work, dest, points, batch, config, published):
    path = work/"seal.json"
    h = scores.digest(path)
    if (work/"seal.json.sha256").read_text() != f"{h}  seal.json\n":
        raise ValueError("Seal checksum mismatch")
    data = gate.load(path)
    spec = data["config"]
    assert batch == spec["batch"] == data["batch"] and not data["failed"]
    assert h == published
    assert data["plan_sha"] == scores.PLAN_SHA
    assert data["protocol_sha256"] == config["protocol_sha256"]
    assert data["calibration_sha256"] == config["calibration_sha256"]
    scores.verify_code(spec)
    scores.verify_code(data)
    copy(path, dest/path.name, h)
    copy(work/"seal.json.sha256", dest/"seal.json.sha256")
    copy(work/"manifest.csv", dest/"manifest.csv", data["manifest_sha256"])
    assert scores.read_manifest(dest/"manifest.csv").to_dict("records") == data["manifest"]
    if (work/"checks.json").exists():
        copy(work/"checks.json", dest/"checks.json")
        checks = gate.load(dest/"checks.json")
        assert checks["actual_sha256"] == h and checks["batch"] == batch
        if checks["status"]!="PASS":
            config["missing"].append(batch+"/checks:PASS")
    else:
        checks = dict(status="INCOMPLETE",tables={})
        (dest/"checks.json").write_bytes(scores.dump(checks))
        config["missing"].append(batch+"/checks.json")
    for k in seal.FILES:
        name = k+".csv.gz"
        copy(work/"predictions"/name, dest/"predictions"/name, data["predictions"][name])
    for stem in tables(batch):
        ref = checks.get("tables",{}).get(stem+".csv.gz",{})
        if not ref and any((work/"tables").glob(stem+".csv*")):
            raise ValueError("Unverified score table")
        table(work/"tables", dest/"tables", stem, config, batch=batch,
              expected=ref.get("sha256"),rows=ref.get("rows"))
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
        if contains_case(path.read_text()) or rel.endswith(("/ad_validation/driver/real.py","/either_empty/cohort.py")):
            config.setdefault("withheld_code", []).append(rel)
            continue
        copy(path, dest/"code"/rel, h)
    (dest/"code/requirements.txt").write_text(
        "".join(f"{k}=={v}\n" for k, v in sorted(config["packages"].items())))
    if not commands and (root/"code/commands.txt").is_file():
        commands = root/"code/commands.txt"
    if not commands or not commands.stat().st_size:
        raise ValueError("Provide sanitized commands.txt")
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
        if dest.name == "tri_v2_cpu":
            f.write("CPU only: replay archived batches, run audit and freeze calibration. "
                    "Synthetic detail in dev/. Real cohorts: group tables only. "
                    f"INCOMPLETE tables: {config['missing']}.\n")
        else:
            f.write("Order: preflight, SMOKE2, isolation registration, predict and seal every batch, "
                    "publish seal digests, verify all, evaluate, aggregate, export. "
                    "Unpack each points ZIP into the corresponding batch. Recreate local JSON "
                    "from seal receipts without arrays, and predict_config.json from config in "
                    "that seal using scores.dump. Restore calibration.csv at calibrate.PATH. "
                    "Batch logs and checks contain timestamps. Segment count vectors follow settings order. "
                    "QUIET95 counts are zero where calibration is inapplicable. "
                    f"Missing or incomplete: {config['missing']}.\n")
    (dest/"config.json").write_bytes(scores.dump(config))


def stage_gate(root,dest,cfg):
    for name in FORMAL:
        copy(root/name,dest/name)
    reg = gate.load(dest/"registration.json")
    seals = gate.load(dest/"published_seals.json")["seals"]
    required = {"SMOKE2"} if cfg["smoke"] else set(cohorts.FORMAL)
    if reg["smoke"] != cfg["smoke"] or set(reg["batches"]) != required:
        raise ValueError("Not a formal registration")
    verified = dest/"verified"
    final = root/"verified/all_pass.json"
    reveals = {}
    for b in reg["batches"]:
        name = b+".json"
        if (root/"verified"/name).is_file():
            copy(root/"verified"/name,verified/name)
        else:
            cfg["missing"].append("verified/"+name)
    if final.is_file():
        h = scores.digest(final)
        proof = gate.check(root,h)
        copy(final,verified/final.name,h)
        for b in reg["batches"]:
            path = root/"reveal"/(b+".json")
            if not path.exists():
                cfg["missing"].append("reveal/"+b)
                continue
            r = gate.load(path)
            if r["all_pass_sha256"] != h or r.get("batch",b) != b:
                raise ValueError("Reveal not bound to verified batch")
            start = datetime.fromisoformat(r["reveal_start_utc"])
            if (start < datetime.fromisoformat(proof["all_pass_utc"]) or
                    start > datetime.fromisoformat(r.get("reveal_end_utc",r["reveal_start_utc"]))):
                raise ValueError("Invalid reveal order")
            if "reveal_end_utc" not in r or r.get("status","PASS") != "PASS":
                cfg["missing"].append("reveal/"+b+":INCOMPLETE")
            reveals[b] = r
    else:
        if (root/"reveal").exists():
            raise ValueError("Reveal without a gate")
        cfg["missing"].append("verified/all_pass.json")
    (dest/"reveal.json").write_bytes(scores.dump(reveals))
    return seals


def run(root, *, cpu=False, out=None, calibration=None, commands=None, impl_sha=None,
        deviation="none reported", batches=cohorts.FORMAL, tests_log=None, workers=1, isolation=None,
        smoke=False):
    if smoke and cpu:
        raise ValueError("Conflicting package modes")
    if smoke:
        batches = ("SMOKE2",)
    root = root.resolve()
    out = (out or root/"delivery").resolve()
    if out.exists():
        raise FileExistsError("Use a fresh delivery directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage, upload = Path(tmp)/"stage", Path(tmp)/"upload"
        dest = stage/("tri_v2_cpu" if cpu else "tri_v2_smoke" if smoke else "tri_v2_results")
        dest.mkdir(parents=True)
        upload.mkdir()
        code = scores.code_hashes()
        cfg = dict(plan_sha=scores.PLAN_SHA, impl_sha=impl_sha or scores.sha(scores.dump(code)),
                   code=code, protocol_sha256=scores.digest(cohorts.PROTOCOL), method=cohorts.PLAN,
                   packages={n:version(n) for n in ("torch","numpy","scipy","pandas","matplotlib")},
                   python=platform.python_version(), export_utc=datetime.now(timezone.utc).isoformat(),
                   deviation=deviation, missing=[], batches={}, seals={},smoke=smoke)
        if (root/"config.json").is_file():
            cfg["upstream"] = json.loads((root/"config.json").read_bytes())
        import calibrate
        copy(cohorts.PROTOCOL, dest/"protocol.json", cfg["protocol_sha256"])
        if (root/"checks.json").is_file():
            copy(root/"checks.json",dest/"checks.json")
        elif not cpu:
            individual = {b:gate.load(root/b/"checks.json") for b in batches if (root/b/"checks.json").is_file()}
            complete = len(individual)==len(batches) and all(v["status"]=="PASS" for v in individual.values())
            (dest/"checks.json").write_bytes(scores.dump(dict(
                status="PASS" if complete else "INCOMPLETE",batches=individual,
                verification="verified/",tests_and_legacy_regression="tri_v2_cpu.zip")))
        else:
            (dest/"checks.json").write_bytes(scores.dump(dict(status="INCOMPLETE")))
            cfg["missing"].append("checks.json")
        checks = gate.load(dest/"checks.json")
        if cpu:
            group_metadata(checks)
            group_metadata(cfg.get("upstream",{}))
        if checks.get("status") in ("INCOMPLETE","FAIL"):
            cfg["missing"].append("checks:PASS")
        if cpu and not isolation and not (root/"isolation.json").exists():
            c0 = checks.get("C0",{})
            prior = {b:dict(seed=cohorts.SEEDS[b],series=r["series"],status=r["status"])
                     for b,r in c0.items() if b in cohorts.DEV}
            if set(prior) != set(cohorts.DEV):
                cfg["missing"].append("legacy isolation")
            report = dict(versions=cohorts.PLAN["prior"],checked=prior,
                          pending="New vs legacy seeds, keys and input hashes at registration")
            (dest/"isolation.json").write_bytes(scores.dump(report))
        else:
            copy(isolation if cpu and isolation else root/"isolation.json",dest/"isolation.json")
        group_metadata(gate.load(dest/"isolation.json"))
        cal = calibration or (root/"calibration.csv" if (root/"calibration.csv").is_file() else calibrate.PATH)
        if cal.is_file():
            copy(cal,dest/"calibration.csv")
            cfg["calibration_sha256"] = scores.digest(dest/"calibration.csv")
        elif calibration:
            raise ValueError("Missing requested calibration")
        else:
            (dest/"calibration.csv").write_text(HEADERS["calibration"]+"\n")
            cfg["calibration_sha256"] = None
            cfg["missing"].append("calibration.csv")
        for stem in SUMMARY:
            table(root/"summary",dest/"summary",stem,cfg,group=True)
        cfg["dependencies"] = {
            p.relative_to(scores.ROOT).as_posix(): scores.digest(p)
            for p in (cohorts.HERE.parent/"RUN.md",cohorts.OLD.parent/"review/evidence/coverage.csv",
                      cohorts.V1DRV.parent/"review/evidence/coverage.csv",cohorts.V1DRV.parent/"protocol.json",
                      cohorts.V1DRV.parent/"calibration/calibration.csv")}
        if cpu:
            copy(tests_log or root/"tests.log",dest/"tests.log")
            for stem in CPU:
                table(root,dest,stem,cfg,group=True)
            for b in DEV:
                detail = checks.get("batches",{}).get(b,{})
                if not detail:
                    cfg["missing"].append("checks.json:"+b)
                for folder,stems in (("predictions",seal.FILES),("tables",tables(b))):
                    rel = Path("dev")/b/folder
                    for stem in stems:
                        ref = detail.get(folder,{}).get(stem+".csv.gz",{})
                        if detail and not ref:
                            cfg["missing"].append(str(rel/stem)+":checksum")
                        if isinstance(ref,str):
                            ref = {"sha256":ref}
                        table(root/rel,dest/rel,stem,cfg,batch=b,expected=ref.get("sha256"),rows=ref.get("rows"))
        else:
            required = ("SMOKE2",) if smoke else cohorts.FORMAL
            if not batches or len(set(batches)) != len(batches) or set(batches)-set(required):
                raise ValueError("Invalid batch selection")
            cfg["missing"].extend(sorted(set(required)-set(batches)))
            published = stage_gate(root,dest,cfg)
            for b in batches:
                stage_batch(root/b, dest/b, stage/f"tri_v2_{b}_points", b, cfg,published[b])
            implementations = {s["impl_sha"] for s in cfg["batches"].values()}
            assert len(implementations) == 1 and (not impl_sha or impl_sha in implementations)
            cfg["impl_sha"] = implementations.pop()
            cfg["packages"].update(cfg["batches"][batches[0]]["packages"])
        cfg["status"] = "INCOMPLETE" if cfg["missing"] else ("DEV" if cpu or smoke else "COMPLETE")
        documentation(root, dest, cfg, commands)
        for folder in sorted(stage.iterdir()):
            pack(folder, upload, workers)
        upload.rename(out)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--smoke", action="store_true",help="local SMOKE2 rehearsal only")
    p.add_argument("--out", type=Path)
    p.add_argument("--calibration", type=Path)
    p.add_argument("--commands", type=Path)
    p.add_argument("--tests-log",type=Path)
    p.add_argument("--isolation",type=Path,help="optional CPU-only isolation record")
    p.add_argument("--workers",type=int,choices=range(1,18),default=6)
    p.add_argument("--impl-sha")
    p.add_argument("--deviation", default="none reported")
    p.add_argument("--batches", nargs="+", choices=cohorts.FORMAL, default=cohorts.FORMAL)
    args = p.parse_args()
    if args.verify:
        verify(args.path)
        print("VERIFIED", args.path.name)
    else:
        run(args.path, cpu=args.cpu, out=args.out, calibration=args.calibration, commands=args.commands,
            impl_sha=args.impl_sha, deviation=args.deviation, batches=args.batches,tests_log=args.tests_log,
            workers=args.workers,isolation=args.isolation,smoke=args.smoke)

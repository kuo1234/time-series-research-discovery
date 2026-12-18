"""MGH v1 §2.3 steps 1–2. Network access requires explicit CLI approval."""
import argparse
import csv
import hashlib
import json
import re
import tempfile
from pathlib import Path
from urllib.request import HTTPRedirectHandler, build_opener

BASE = "https://physionet.org/files/challenge-2018/1.0.0/"
ROOT_FILES = ("SHA256SUMS.txt", "RECORDS")
ID = r"tr[0-9]{2}-[0-9]{4}"
SIGNAL = re.compile(rf"training/({ID})/\1\.(hea|mat)")
TARGETS = (".hea", ".mat", "-arousal.mat")
N = 994


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("no redirects allowed")


def download(name, path, expected=None):
    require("arousal" not in name.casefold(), "annotation requests forbidden")
    if name in ROOT_FILES:
        require(expected is None, "unexpected root checksum")
    else:
        require(SIGNAL.fullmatch(name) and expected, "outside signal allowlist")
    h = hashlib.sha256()
    url = BASE + name
    with build_opener(NoRedirect).open(url, timeout=60) as response, path.open("xb") as f:
        require(response.status == 200 and response.url == url, "unexpected response")
        for block in iter(lambda: response.read(1 << 20), b""):
            h.update(block)
            f.write(block)
    require(expected is None or h.hexdigest() == expected, f"SHA mismatch: {name}")


def roster(folder):
    sums = {}
    for line in (folder/"SHA256SUMS.txt").read_text().splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        name = name.removeprefix("*").removeprefix("./")
        require(re.fullmatch("[0-9a-fA-F]{64}", digest) and name not in sums, "bad SHA list")
        sums[name] = digest.lower()
    if "RECORDS" in sums:
        require(sha(folder/"RECORDS") == sums["RECORDS"], "RECORDS SHA mismatch")
    records = set()
    training_dir = False
    for line in (folder/"RECORDS").read_text().splitlines():
        name = line.strip().removeprefix("./").rstrip("/")
        if name == "training":
            training_dir = True
        elif name.startswith("training/"):
            match = re.fullmatch(rf"training/({ID})(?:/\1)?", name)
            require(match and match[1] not in records, "invalid or duplicate training record")
            records.add(match[1])
    found = {m[1] for name in sums if (m := SIGNAL.fullmatch(name))}
    listed = {name for name in sums if name.startswith("training/") and
              name.endswith((".mat", ".hea"))}
    expected_names = {f"training/{sid}/{sid}{suffix}" for sid in found for suffix in TARGETS}
    require(listed <= expected_names, "unexpected training header or MAT file")
    require(len(found) == N and (records == found or (training_dir and not records)),
            "training roster mismatch")
    rows = []
    for sid in sorted(found):
        names = [f"training/{sid}/{sid}{suffix}" for suffix in TARGETS]
        require(all(name in sums for name in names), f"incomplete SHA: {sid}")
        opaque = hashlib.sha256(("challenge-2018/1.0.0/"+sid).encode()).hexdigest()[:24]
        rows.append(dict(record=sid, id=opaque, hea=sums[names[0]], mat=sums[names[1]],
                         arousal=sums[names[2]]))
    require(len({r["id"] for r in rows}) == N, "ID collision")
    return rows


def index(folder):
    rows = roster(folder)
    with (folder/"expected.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for name in (*ROOT_FILES, "expected.csv"):
        print(name, sha(folder/name))


def extract(header, mat, sid, path):
    import numpy as np
    from scipy.io import loadmat

    lines = [line.strip().split(maxsplit=8) for line in header.read_text().splitlines()
             if line.strip() and not line.lstrip().startswith("#")]
    record, channels, rate, length = lines[0][:4]
    n, T = int(channels), int(length)
    require(record == sid and n == len(lines)-1 and T > 0 and float(rate) == 200,
            "header identity, channel count, length or rate")
    signals = lines[1:]
    require(all(len(s) >= 8 and s[0] == sid+".mat" for s in signals), "signal header")
    hits = [i for i, s in enumerate(signals) if len(s) == 9 and s[8] == "C3-M2"]
    require(len(hits) <= 1, "duplicate C3-M2")
    val = loadmat(mat, variable_names=["val"])["val"]
    require(val.shape == (n, T) and val.dtype.kind in "iuf", "MAT dimensions or type")
    end = min(T, 900000)
    cut = 60*(end//600)
    meta = dict(T=T, end=end, train_end=cut)
    if not hits:
        return dict(meta, status="missing_channel")
    if not cut:
        return dict(meta, status="too_short")
    i = hits[0]
    s = signals[i]
    require(re.fullmatch(r"16(?:\+[0-9]+)?", s[1]), "unsupported WFDB encoding")
    gain = re.fullmatch(r"([^()/]+)(?:\(([+-]?\d+)\))?/([^/]+)", s[2])
    require(gain, "bad gain or units")
    scale = float(gain[1])
    require(np.isfinite(scale) and scale > 0, "invalid gain")
    baseline = int(gain[2] if gain[2] is not None else s[4])
    digital = val[i, :end].astype("<f8")
    meta.update(channel=i, gain=scale, baseline=baseline, units=gain[3])
    if not np.isfinite(digital).all() or (digital == -32768).any():
        return dict(meta, status="missing_value")
    require(np.all((digital >= -32767) & (digital <= 32767)) and
            np.array_equal(digital, np.rint(digital)), "not signed 16-bit ADC values")
    x = ((digital-baseline)/scale).astype("<f8")
    require(np.isfinite(x).all(), "nonfinite physical values")
    with path.open("xb") as f:
        np.savez(f, x=x, train_end=cut)
    return dict(meta, status="ok", x_sha=hashlib.sha256(x.tobytes()).hexdigest(),
                input_sha=sha(path))


def stream(folder, expected_sha, out):
    table = folder/"expected.csv"
    require(sha(table) == expected_sha, "unlocked manifest")
    with table.open(newline="") as f:
        rows = list(csv.DictReader(f))
    require(rows == roster(folder), "manifest differs from metadata")
    out.mkdir(exist_ok=True)
    inputs = out/"inputs"
    inputs.mkdir(exist_ok=True)
    audit = out/"audit"
    audit.mkdir(exist_ok=True)
    accepted = {}
    for r in rows:
        sid, key = r["record"], r["id"]
        path = inputs/(key+".npz")
        log = audit/(key+".json")
        if log.exists():
            saved = json.loads(log.read_text())
            require(saved["manifest"] == expected_sha and saved["record"] == sid, "resume mismatch")
            meta = saved["extraction"]
        else:
            require(not path.exists(), "orphan output needs review")
            with tempfile.TemporaryDirectory(dir=out) as tmp:
                base = Path(tmp)/sid
                for ext in ("hea", "mat"):
                    download(f"training/{sid}/{sid}.{ext}", base.with_suffix("."+ext), r[ext])
                meta = extract(base.with_suffix(".hea"), base.with_suffix(".mat"), sid, path)
                with log.open("x") as f:
                    json.dump(dict(record=sid, manifest=expected_sha, hea=r["hea"],
                                   mat=r["mat"], extraction=meta), f, sort_keys=True)
                    f.write("\n")
        if meta["status"] == "ok":
            require(sha(path) == meta["input_sha"], "input SHA changed")
            accepted[key] = meta["input_sha"]
        else:
            require(meta["status"] in ("missing_channel", "too_short", "missing_value")
                    and not path.exists(), "bad exclusion")
    require({p.name for p in inputs.iterdir()} == {key+".npz" for key in accepted},
            "unexpected input")
    (out/"input_hashes.json").write_text(json.dumps(accepted, sort_keys=True, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["index", "fetch-index", "signals"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--owner-approved", action="store_true")
    parser.add_argument("--expected-sha")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.step != "index" and not args.owner_approved:
        parser.error("network disabled before Owner approval")
    if args.step == "signals":
        if not args.expected_sha or not args.out:
            parser.error("need pushed --expected-sha and --out")
        stream(args.folder, args.expected_sha, args.out)
    else:
        if args.step == "fetch-index":
            args.folder.mkdir()
            for filename in ROOT_FILES:
                download(filename, args.folder/filename)
        index(args.folder)

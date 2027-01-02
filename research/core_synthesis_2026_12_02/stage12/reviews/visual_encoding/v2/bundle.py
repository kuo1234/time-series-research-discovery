"""Sealed score format, stage receipts and portable CPU verification."""

import csv
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import s7_p1 as b0

from design import (
    canonical,
    cases,
    digest,
    file_sha,
    inventory,
    require,
    roster,
    signal,
    views,
)
from operators import stitch

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
SCORES = OUT / "scores"
LOCK = OUT / "manifest.json"
STAGES = ("g0", "g1", "g2")
ROSTER = "7e1cd77c57cc890f9c923a9046415bbcf63234a81d4509728c86d38e35449833"


def atomic(path, data):
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)


def fixed(path, data):
    if path.exists():
        require(path.read_bytes() == data, f"sealed file mismatch {path.name}")
    else:
        atomic(path, data)


def read_lock(key):
    require(file_sha(LOCK) == key, "wrong manifest SHA256")
    manifest = json.loads(LOCK.read_bytes())
    require(file_sha(ROOT / "SOURCES.sha256") == manifest["sources"], "source drift")
    rows = roster(ROOT / "index.csv")
    require(
        digest(canonical(rows)) == ROSTER and rows == manifest["rows"],
        "roster mismatch",
    )
    require(manifest["inventory"] == inventory(rows), "inventory")
    return manifest


def geometry(n):
    refs = b0.reference_ids(n)
    m = len(refs)
    # Disallow |i-j| <= 3, equivalent to |s_i-s_j| < 240.
    ix = np.arange(n)
    legal = m - (np.searchsorted(refs, ix + 4) - np.searchsorted(refs, ix - 3))
    k = np.ceil(legal.astype("f") * np.float32(0.30)).astype("i8")
    return refs, legal, k, math.ceil(0.30 * m)


def check_arrays(data, row, arm):
    t = row["T"]
    starts = views(t)
    n = len(starts)
    refs, legal, k, _ = geometry(n)
    expected = {"starts": starts, "refs": refs, "legal": legal, "k": k}
    for name, a in expected.items():
        require(data[name].dtype == a.dtype and np.array_equal(data[name], a), name)
    require(np.all(legal > 0), "empty reference")
    shapes = {"grid": (n, 225), "vectors": (n, 240), "points": (t,)}
    if row["set"] != "D":
        shapes["l12_rms"] = (n, 225)
        p = data["pixel_changed"]
        require(
            p.shape == (n, 225) and p.dtype == np.uint16 and p.max() <= 256, "pixels"
        )
        require(data["l12_rms"].min() >= 0, "feature difference")
        if row["variant"] == "clean":
            require(not p.any() and not data["l12_rms"].any(), "clean comparison")
        if arm == "V4mask":
            require(not p[:, :45].any(), "masked panorama")
        expected["pixel_changed"] = p
    require(set(data) == set(expected) | set(shapes), "unexpected arrays")
    for name, shape in shapes.items():
        a = data[name]
        require(
            a.shape == shape and a.dtype == np.float32 and np.isfinite(a).all(), name
        )
    replay = stitch(data["vectors"], t).astype("f")
    require(np.array_equal(replay, data["points"]), "point replay")


def paths(tag):
    return SCORES / (tag + ".npz"), SCORES / (tag + ".json")


def commit_score(tag, row, arm, key, xsha, data, record):
    p, m = paths(tag)
    require(not m.exists(), "refuse to overwrite a seal")
    check_arrays(data, row, arm)
    tmp = p.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **data)
    tmp.replace(p)
    metadata = dict(
        tag=tag,
        arm=arm,
        lock=key,
        input_sha=xsha,
        sha256=file_sha(p),
        capacity=geometry(len(data["starts"]))[-1],
        **record,
    )
    atomic(m, canonical(metadata))


def check_score(tag, row, arm, key, full=False):
    p, m = paths(tag)
    info = json.loads(m.read_bytes())
    expected = row["input_sha"] if row["set"] == "D" else digest(signal(row).tobytes())
    require(
        (info["tag"], info["arm"], info["lock"], info["input_sha"])
        == (tag, arm, key, expected),
        f"{tag} identity",
    )
    require(file_sha(p) == info["sha256"], f"{tag} SHA256")
    require(info["capacity"] == geometry(len(views(row["T"])))[-1], "capacity")
    if full:
        with np.load(p, allow_pickle=False) as z:
            check_arrays(dict(z), row, arm)
    return info


def receipt(rows, key, stage, create=False, full=False):
    hashes = {}
    for tag, row, arm in cases(rows, stage):
        check_score(tag, row, arm, key, full)
        hashes[tag] = file_sha(paths(tag)[1])
    r = OUT / (stage + ".json")
    payload = canonical({"stage": stage, "lock": key, "hashes": hashes})
    if create:
        fixed(r, payload)
    require(r.read_bytes() == payload, stage + " changed")
    return r


def compare_prior(rows):
    """Optional local R01 score cache, only after every stage has sealed."""
    root = Path.home() / "explore_2612/S12_R01"
    with (ROOT / "index.csv").open(encoding="utf-8", newline="") as f:
        prior = {r["id"]: r for r in csv.DictReader(f)}
    report = {}
    for tag, row, arm in cases(rows, "g2"):
        if arm != "B0":
            continue
        entry = prior[row["id"]]
        name = digest(row["id"].encode())[:24] + ".npz"
        path = root / entry["point_dir"] / name
        if not path.is_file() or file_sha(path) != entry["point_sha"]:
            report[tag] = "unavailable" if not path.is_file() else "prior_hash_mismatch"
            continue
        with (
            np.load(path, allow_pickle=False) as old,
            np.load(paths(tag)[0], allow_pickle=False) as new,
        ):
            require(str(old["id"].item()) == row["id"], "prior ID")
            left, right = old["L12_B0"], new["points"]
            require(
                left.shape == right.shape and np.isfinite(left).all(), "prior points"
            )
            report[tag] = float(np.max(np.abs(left.astype(float) - right)))
    return report


def verify(key):
    manifest = read_lock(key)
    rows = manifest["rows"]
    files = [ROOT / "PIN", ROOT / "SOURCES.sha256", LOCK]
    tags = set()
    for stage in STAGES:
        files.append(receipt(rows, key, stage, full=stage != "g0"))
        for tag, _, _ in cases(rows, stage):
            tags.add(tag)
    require(len(tags) == 11996, "incomplete job list")
    for tag in sorted(tags):
        files.extend(paths(tag))
    require(
        set(SCORES.glob("*.npz")) | set(SCORES.glob("*.json")) == set(files[6:]),
        "extra score",
    )
    summary = canonical(
        {
            "lock": key,
            "jobs": len(tags),
            "inventory": inventory(rows),
            "stages": {s: file_sha(OUT / (s + ".json")) for s in STAGES},
        }
    )
    fixed(OUT / "VERIFIED.json", summary)
    print(summary.decode().strip())
    comparison = OUT / "PRIOR.json"
    if not comparison.exists():
        fixed(comparison, canonical(compare_prior(rows)))
    return files + [OUT / "VERIFIED.json", comparison]


def pack(files):
    final = ROOT / "return_v2"
    require(not final.exists(), "return_v2 already exists")
    with tempfile.TemporaryDirectory(dir=ROOT) as scratch:
        dest = Path(scratch) / "bundle"
        dest.mkdir()
        paths_file = Path(scratch) / "files"
        paths_file.write_text("".join(str(p.relative_to(ROOT)) + "\n" for p in files))
        # Explicit filenames only. No logs, tokens, raw inputs, or symlinks.
        require(
            all(p.is_file() and not p.is_symlink() and p.resolve() == p for p in files),
            "unsafe path",
        )
        with subprocess.Popen(
            ["tar", "-cf", "-", "-T", str(paths_file)], cwd=ROOT, stdout=subprocess.PIPE
        ) as pipe:
            subprocess.run(
                ["split", "-b", "1500M", "-d", "-a", "3", "-", "v4-v2.tar.part-"],
                stdin=pipe.stdout,
                cwd=dest,
                check=True,
            )
            require(pipe.wait() == 0, "tar")
        shutil.copyfile(OUT / "VERIFIED.json", dest / "VERIFIED.json")
        (dest / "SHA256SUMS").write_text(
            "".join(f"{file_sha(p)}  {p.name}\n" for p in sorted(dest.iterdir()))
        )
        subprocess.run(
            ["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=dest, check=True
        )
        dest.rename(final)
    print("Return return_v2/ including every part and SHA256SUMS")


if __name__ == "__main__":
    require(
        len(sys.argv) == 3 and sys.argv[1] in ("verify", "pack"), "verify|pack LOCK"
    )
    files = verify(sys.argv[2])
    if sys.argv[1] == "pack":
        pack(files)

"""Export only the exposed MIX10 CPU views. Run locally, never in a public release."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import secrets
import sys
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np


NAME = "mix10_real_cpu_v1.zip"
FORMAT = "mix10-real-cpu/v1"
MIX_INDEX = "3ce0b6ae1fb4088c0709316b2b4fc96954ea7cccdffc86cdd1dd2083a0f733a5"
MIX_ROSTER = "ee664ac5bfb10cf15b41b844b32cebe91eb323f5419ad4a4ff2febeca4e72f48"
NIGHT_FREEZE = "ef70f42aa7e7ca7ac78421426c1ef779aa36d7f080dacb982a72e82e4ad285c4"
OPENED = "a85fa51a8ecf68db08580ee58bcee8fdc5d1b0c9a5c7bd73b47d0033b28ffc11"
SOURCES = "438ecd9882273a2f7ea1946d029cd2f546dbe59bd05b26958f588384e8084cbe"
VIEWS = ("d", "fine", "local", "boxes", "p0", "pts")
COLUMNS = "files sources T K short single long hit_s hit_i hit_l normal dup".split()
# MIX10 summary.json, the host's capacity receipt, NIGHT01 corrected/summary2.json.
BASE = {
    "MIX10":    (10, 8, 378222, 184, 138, 0, 41, 37, 0, 28, 63, 56),
    "SINGLE10": (10, 6,  62364, 149, 4089, 3628, 1, 51, 27, 1, 97, 0),
    "MIX10-B":  (10, 5, 338924, 222, 317, 195, 17, 40, 2, 13, 137, 32),
}
HEADER = "case,panel,group\n"
LIMIT = 64 * 1024 * 1024


class Invalid(ValueError):
    pass


def check(ok, message):
    if not ok:
        raise Invalid(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path, pin, kind):
    try:
        raw = path.read_bytes()
    except OSError:
        raise Invalid(kind + " missing or unreadable") from None
    check(digest(raw) == pin, kind + " SHA-256 mismatch")
    return raw


def load_json(path, pin):
    return json.loads(read(path, pin, path.name))


def panel_inputs(root, night):
    work = root / ("night01" if night else "mix10")
    if night:
        freeze = load_json(work / "freeze.json", NIGHT_FREEZE)
        groups = load_json(work / "groups.json", freeze["groups"])["panels"]
        check(set(groups) == {"SINGLE10", "MIX10-B"}, "NIGHT01 panels")
        index = load_json(work / "inputs.json", freeze["inputs"])
    else:
        index = load_json(work / "inputs.json", MIX_INDEX)
        check(index["roster"] == MIX_ROSTER, "MIX10 roster pin")
        groups = {"MIX10": list(index["files"])}
    roster = load_json(work / "private.json", index["roster"])
    names = [key for group in groups.values() for key in group]
    check(all(len(g) == 10 for g in groups.values()) and len(names) == len(set(names))
          and set(names) == roster.keys() == index["files"].keys(), "panel membership")
    for panel, keys in groups.items():
        for key in keys:
            _, label, _, v = roster[key]
            yield panel, v, label, work / "in" / (key + ".npz"), index["files"][key]


def original_cases(root, night):
    lab = root / "vit_parallel4"
    truth = load_json(lab / "out/REAL_opened.json", OPENED)["truth"]
    meta = read(root / "vec870/private/list.csv", SOURCES, "source table")
    rows = csv.DictReader(io.StringIO(meta.decode("utf-8-sig")))
    source = {r["key"]: r["source"] for r in rows if r["scope"] == "old"}
    cases = list(panel_inputs(root, False))
    if night:
        cases.extend(panel_inputs(root, True))
    check(len({c[1] for c in cases}) == len({c[2] for c in cases}) == len(cases),
          "overlapping cases")
    rng = secrets.SystemRandom()
    rng.shuffle(cases)
    aliases = {}
    for i, (panel, v, label, path, pin) in enumerate(cases, 1):
        check(v in source and source[v] and label in truth, "source/label join")
        group = aliases.setdefault(source[v], f"G{len(aliases)+1:02d}")
        raw = read(path, pin, panel + " cached input")
        with np.load(io.BytesIO(raw), allow_pickle=False) as f:
            x = {k: f[k] for k in VIEWS}
        path = lab / "private/REAL/labels" / (label + ".npz")
        with np.load(io.BytesIO(read(path, truth[label], "label")), allow_pickle=False) as f:
            y = f["y"]
        # np.savez on an empty Python list may produce float64.
        for k in ("p0", "pts"):
            if x[k].shape == (0,):
                x[k] = np.empty(0, dtype=np.int64)
        check(y.dtype.kind in "biuf" and np.isin(y, [0, 1]).all(), "non-binary y")
        yield f"C{i:03d}", panel, group, x, y.astype(np.uint8)


def statistics(x, y):
    check(set(x) == set(VIEWS), "input fields")
    n = y.size
    check(n >= 240 and y.shape == (n,) and y.dtype == np.uint8 and (y <= 1).all(),
          "label shape, dtype or values")
    for k in VIEWS[:3]:
        a = x[k]
        check(a.shape == (n,) and a.dtype.kind in "fiu" and np.isfinite(a).all(),
              k + " length or values")
    boxes, locks, pts = (x[k] for k in VIEWS[3:])
    check(all(a.dtype.kind in "iu" for a in (boxes, locks, pts)) and pts.ndim == 1
          and locks.ndim == 1 and boxes.shape == (len(locks), 2), "coordinate schema")
    check(len(np.unique(pts)) == len(pts) and np.isin(locks, pts).all(), "D or P0")
    prev = cursor = 0
    # The first slot of each box is P0. Later slots are in seed order.
    for (lo, hi), lock in zip(boxes.tolist(), locks.tolist()):
        check(prev <= lo <= lock < hi <= n, "box order, bounds or P0")
        count = int(np.count_nonzero((pts >= lo) & (pts < hi)))
        check(1 <= count <= 4 and pts[cursor] == lock and
              ((lo <= pts[cursor:cursor+count]) & (pts[cursor:cursor+count] < hi)).all(),
              "D slot order or box assignment")
        cursor += count
        prev = hi
    check(cursor == len(pts), "D outside boxes")
    starts, ends = np.flatnonzero(np.diff(np.r_[0, y, 0])).reshape(-1, 2).T
    widths = ends - starts
    p = np.sort(pts)
    hit = np.searchsorted(p, ends) > np.searchsorted(p, starts)
    normal = int((y[p] == 0).sum())
    return Counter(files=1, T=n, K=len(p), p0=len(locks), short=int((widths <= 60).sum()),
                   single=int((widths == 1).sum()), long=int((widths > 60).sum()),
                   hit_s=int((hit & (widths <= 60)).sum()), hit_i=int((hit & (widths == 1)).sum()),
                   hit_l=int((hit & (widths > 60)).sum()), normal=normal,
                   dup=len(p)-normal-int(hit.sum()))


def encode(**a):
    buf = io.BytesIO()
    np.savez(buf, **a)
    return buf.getvalue()


def case_ids(count):
    return [f"C{i:03d}" for i in range(1, count+1)]


def fingerprint(raw):
    return {"bytes": len(raw), "sha256": digest(raw)}


def write_zip(path, cases):
    records = {}
    groups = [HEADER]
    with ZipFile(path, "x", compression=ZIP_DEFLATED) as z:
        def add(name, raw):
            z.writestr(name, raw)
            records[name] = fingerprint(raw)

        for cid, panel, group, x, y in cases:
            statistics(x, y)
            add(f"inputs/{cid}.npz", encode(**x))
            add(f"scoring/{cid}.npz", encode(y=y))
            groups.append(f"{cid},{panel},{group}\n")
        add("scoring/cohorts.csv", "".join(groups).encode("ascii"))
        manifest = dict(format=FORMAT, files=records)
        z.writestr("manifest.json", json.dumps(manifest, sort_keys=True).encode("ascii"))

def members(z):
    rows = z.infolist()
    names = set(z.namelist())
    check(len(rows) == len(names) and sum(r.file_size for r in rows) <= LIMIT,
          "duplicate entry or size limit")
    check(not z.comment and all(not r.comment and not r.extra and r.filename == r.orig_filename
                               and (r.external_attr >> 28) in (0, 8) for r in rows),
          "unexpected ZIP metadata")
    return names


def decode(raw, fields):
    with ZipFile(io.BytesIO(raw)) as z:
        check(members(z) == {k + ".npy" for k in fields}, "NPZ fields")
        result = {}
        for k in fields:
            buf = io.BytesIO(z.read(k + ".npy"))
            a = np.load(buf, allow_pickle=False)
            check(isinstance(a, np.ndarray) and not buf.read(1), "NPY payload")
            result[k] = a
        return result


def verify_zip(path):
    with ZipFile(path) as z:
        names = members(z)
        check(len(names) in (22, 62), "expected 10 or 30 cases")
        ids = case_ids((len(names)-2)//2)
        panels = ["MIX10"] if len(ids) == 10 else list(BASE)
        expected = {f"{side}/{cid}.npz" for side in ("inputs", "scoring") for cid in ids}
        expected.add("scoring/cohorts.csv")
        check(names == expected | {"manifest.json"}, "ZIP allow-list")
        raw = z.read("manifest.json")
        records = json.loads(raw)["files"]
        check(set(records) == expected and
              raw == json.dumps(dict(format=FORMAT, files=records), sort_keys=True).encode("ascii"),
              "manifest format")

        def fetch(name):
            payload = z.read(name)
            check(records[name] == fingerprint(payload), "member SHA-256 or byte count")
            return payload

        cohorts = fetch("scoring/cohorts.csv").decode("ascii")
        lines = cohorts.splitlines(keepends=True)
        check(len(lines) == 1+len(ids) and lines[0] == HEADER, "cohort header or length")
        totals = {p: Counter() for p in panels}
        groups = {p: set() for p in panels}
        seen_groups = set()
        for cid, line in zip(ids, lines[1:]):
            m = re.fullmatch(cid + r",(MIX10|SINGLE10|MIX10-B),(G[0-9]{2})\n", line)
            check(m and m[1] in panels, "cohort assignment")
            panel, group = m.groups()
            if group not in seen_groups:
                check(group == f"G{len(seen_groups)+1:02d}", "source alias sequence")
                seen_groups.add(group)
            groups[panel].add(group)
            x = decode(fetch(f"inputs/{cid}.npz"), VIEWS)
            y = decode(fetch(f"scoring/{cid}.npz"), ("y",))["y"]
            totals[panel].update(statistics(x, y))
        for panel, total in totals.items():
            total["sources"] = len(groups[panel])
            for field, want in zip(COLUMNS, BASE[panel]):
                check(total[field] == want, panel + " baseline " + field)
        check(totals["MIX10"]["p0"] == 64, "MIX10 P0 count")
        return totals


def checksum(path):
    check(path.stat().st_size <= LIMIT, "ZIP size limit")
    return f"{digest(path.read_bytes())}  {NAME}\n".encode("ascii")


def verify(folder):
    path = folder / NAME
    check((folder / (NAME + ".sha256")).read_bytes() == checksum(path), "ZIP SHA-256")
    return verify_zip(path)


def create(root, out, night):
    root, out = root.resolve(strict=True), out.resolve()
    check(not out.is_relative_to(root) and not any((p / ".git").exists()
          for p in (out, *out.parents)), "use a private destination outside the lab and Git")
    check(not out.exists(), "destination must be new")
    out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        folder = Path(tmp)
        write_zip(folder / NAME, original_cases(root, night))
        (folder / (NAME + ".sha256")).write_bytes(checksum(folder / NAME))
        totals = verify(folder)
        folder.rename(out)
    return totals


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    actions = ap.add_subparsers(dest="action", required=True)
    pack = actions.add_parser("create")
    pack.add_argument("--root", type=Path, required=True, help="private autofocus_v1 work directory")
    pack.add_argument("--out", type=Path, required=True, help="fresh private directory outside Git")
    pack.add_argument("--include-night", action="store_true", help="also include SINGLE10 and MIX10-B")
    actions.add_parser("verify").add_argument("folder", type=Path)
    args = ap.parse_args()
    os.umask(0o077)
    try:
        if args.action == "create":
            totals = create(args.root, args.out, args.include_night)
        else:
            totals = verify(args.folder)
    except Invalid as e:
        sys.exit("STOP: " + str(e))
    except Exception as e:
        # A Python traceback can reveal identifiers and private filenames.
        sys.exit("STOP: " + type(e).__name__ + " (check local layout, format and permissions)")
    print("PASS", FORMAT, json.dumps(totals, sort_keys=True))


if __name__ == "__main__":
    main()

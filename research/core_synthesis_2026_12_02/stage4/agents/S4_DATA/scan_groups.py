#!/usr/bin/env python3
"""Label-free UCR/TSB-AD-U source matching for Stage 4.

Only reads numeric sample columns. UCR filename stems are normalized to group
named source variants, but boundary values are not used; TSB label columns are
never parsed. The archive payload is only read in-memory.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import zipfile
from collections import defaultdict
from pathlib import PurePosixPath

import numpy as np

UCR_OUTER = "/home/p76141495/core2612/S3_DATA/ucr_raw/UCR_TimeSeriesAnomalyDatasets2021.zip"
TSB_ZIP = "/home/p76141495/vlm4ts_phase_r/e_expand/dl/TSB-AD-U.zip"
OUT = "/home/p76141495/core2612/S4_DATA/groups_raw_v1.json"
WIN = 256
STRIDE = 16


def ucr_members(zf: zipfile.ZipFile):
    """Unwrap the nested archive and yield (basename, numeric array)."""
    names = zf.namelist()
    inner_name = next(
        name for name in names
        if PurePosixPath(name).name == "UCR_TimeSeriesAnomalyDatasets2021.zip"
    )
    inner_bytes = zf.read(inner_name)
    with zipfile.ZipFile(io.BytesIO(inner_bytes)) as inner:
        for name in sorted(inner.namelist()):
            base = PurePosixPath(name).name
            if not re.match(r"^\d{3}_UCR_Anomaly_.*\.txt$", base):
                continue
            raw = inner.read(name)
            vals = np.fromstring(raw.decode("ascii", errors="ignore"), sep="\n")
            if vals.size == 0:
                vals = np.fromstring(raw.decode("ascii", errors="ignore"), sep=" ")
            yield base, name, vals.astype(np.float64, copy=False)


def tsb_members(zf: zipfile.ZipFile):
    """Yield only the TSB-AD-U Data column; timestamps and labels are ignored."""
    for name in sorted(zf.namelist()):
        base = PurePosixPath(name).name
        if not re.match(r"^\d{3}_.*\.csv$", base):
            continue
        with zf.open(name) as raw:
            text = io.TextIOWrapper(raw, encoding="utf-8", errors="replace", newline="")
            vals = []
            reader = csv.reader(text)
            try:
                header = next(reader)
            except StopIteration:
                raise ValueError(f"TSB member missing Data column: {base}")
            if "Data" not in header:
                raise ValueError(f"TSB member missing Data column: {base}")
            data_col = header.index("Data")
            for row in reader:
                if len(row) <= data_col:
                    continue
                token = row[data_col].strip()
                try:
                    vals.append(float(token))
                except ValueError:
                    continue
            yield base, np.asarray(vals, dtype=np.float64)


def dataset_family(name: str, dataset: str):
    if dataset == "UCR":
        return "UCR"
    m = re.match(r"\d{3}_([^_]+)", name)
    return m.group(1) if m else dataset


def ucr_semantic_key(name: str):
    """Conservative lexical candidate family; numerical evidence is reported separately."""
    stem = re.sub(r"^\d{3}_UCR_Anomaly_", "", name).removesuffix(".txt")
    stem = re.sub(r"^(DISTORTED|NOISE)", "", stem, flags=re.IGNORECASE)
    # UCR basename suffix is train length / event start / event end. Preserve
    # digits embedded in source names (e.g. ECG1 vs ECG2); the known CIMIS
    # station's numbered versions are grouped as one source family.
    stem = re.sub(r"_\d+_\d+_\d+$", "", stem)
    stem = re.sub(r"(?<=AirTemperature)\d+$", "", stem, flags=re.IGNORECASE)
    return stem.lower()


def arr_hash(a: np.ndarray):
    return hashlib.sha256(np.asarray(a, dtype="<f8").tobytes()).hexdigest()


def prefix_overlap(a: np.ndarray, b: np.ndarray, min_points=256):
    n = min(a.size, b.size)
    if n < min_points:
        return 0
    # Exact common prefix, with NaN equality treated as a mismatch.
    eq = (a[:n] == b[:n]) & np.isfinite(a[:n]) & np.isfinite(b[:n])
    bad = np.flatnonzero(~eq)
    return int(bad[0]) if bad.size else int(n)


def normalized_window_key(x: np.ndarray):
    if not np.isfinite(x).all():
        return None
    sd = float(x.std())
    if sd <= 1e-12:
        return None
    z = (x - float(x.mean())) / sd
    # Full 256-point z-normalized window, 0.01 precision.
    q = np.rint(z * 100).clip(-32767, 32767).astype("<i2")
    return hashlib.blake2b(q.tobytes(), digest_size=16).digest(), z


def numeric_matches(records):
    """Find verified shared normalized runs, not isolated coincident motifs.

    A pair is linked only when at least four distinct 256-point windows agree
    at one consistent relative offset (>=304 aligned points). This reduces
    accidental links from periodic/common motifs in a large archive.
    """
    buckets = defaultdict(list)
    seen = defaultdict(set)
    for i, rec in enumerate(records):
        x = rec.pop("_values")
        rec["_values"] = x
        if x.size < WIN:
            continue
        for start in range(0, x.size - WIN + 1, STRIDE):
            got = normalized_window_key(x[start:start + WIN])
            if got is None:
                continue
            key, _ = got
            # One representative per series/key avoids quadratic work on
            # repeated periodic motifs while retaining a verified positive.
            if i not in seen[key]:
                buckets[key].append((i, start))
                seen[key].add(i)

    edges = {}
    pair_offsets = defaultdict(list)
    for key, locs in buckets.items():
        series = sorted({i for i, _ in locs})
        if len(series) < 2:
            continue
        if len(series) > 50:
            # A very common hash is not sufficiently source-specific.
            continue
        # Verify full normalized vectors, guarding against 128-bit hash collision.
        locations = dict(locs)
        for p, i in enumerate(series):
            xi = records[i]["_values"]
            si = locations[i]
            ai = xi[si:si + WIN]
            ai_std = float(ai.std())
            if ai_std <= 1e-12:
                continue
            zai = (ai - float(ai.mean())) / ai_std
            for j in series[p + 1:]:
                xj = records[j]["_values"]
                sj = locations[j]
                bj = xj[sj:sj + WIN]
                bj_std = float(bj.std())
                if bj_std <= 1e-12:
                    continue
                zbj = (bj - float(bj.mean())) / bj_std
                rmse = float(np.sqrt(np.mean((zai - zbj) ** 2)))
                if rmse <= 0.015:
                    pair_offsets[(i, j)].append((si - sj, si, sj, rmse))
    for (i, j), matches in pair_offsets.items():
        by_offset = defaultdict(list)
        for delta, si, sj, rmse in matches:
            by_offset[delta].append((si, sj, rmse))
        qualified = []
        for delta, aligned in by_offset.items():
            # Distinct window locations, with four or more repeated matches.
            distinct = {(si, sj): rmse for si, sj, rmse in aligned}
            if len(distinct) < 4:
                continue
            starts_i = [si for si, _ in distinct]
            starts_j = [sj for _, sj in distinct]
            span = min(max(starts_i) - min(starts_i),
                       max(starts_j) - min(starts_j))
            if span < 48:
                continue
            rmse = min(distinct.values())
            qualified.append((rmse, delta, len(distinct), span))
        if qualified:
            edges[(i, j)] = min(qualified)
    return edges


def main():
    records = []
    ucr_seen = {}
    with zipfile.ZipFile(UCR_OUTER) as outer:
        for name, member_path, vals in ucr_members(outer):
            if name in ucr_seen:
                # The distributed archive contains one duplicate member path.
                # Keep one canonical row; its duplicate raw bytes are retained
                # as provenance evidence below.
                previous = records[ucr_seen[name]]
                if not np.array_equal(previous["_values"], vals):
                    raise ValueError(f"duplicate basename with different values: {name}")
                previous["duplicate_member_paths"].append(member_path)
                continue
            num = int(name.split("_", 1)[0])
            ucr_seen[name] = len(records)
            records.append({
                "series_id": name,
                "dataset": "UCR2021",
                "family": "UCR",
                "source_file": name,
                "duplicate_member_paths": [member_path],
                "archive_id": num,
                "length": int(vals.size),
                "raw_sha256": arr_hash(vals),
                "semantic_key": ucr_semantic_key(name),
                "_values": vals,
            })
    with zipfile.ZipFile(TSB_ZIP) as zf:
        for name, vals in tsb_members(zf):
            family = dataset_family(name, "TSBADU")
            records.append({
                "series_id": name,
                "dataset": "TSB-AD-U",
                "family": family,
                "source_file": name,
                "duplicate_member_paths": [name],
                "archive_id": int(name[:3]),
                "length": int(vals.size),
                "raw_sha256": arr_hash(vals),
                "semantic_key": "",
                "_values": vals,
            })

    # Exact common prefixes: require a non-constant signal and 512 aligned
    # values, reducing accidental joins on flat startup padding.
    prefix_buckets = defaultdict(list)
    for i, rec in enumerate(records):
        x = rec["_values"]
        if x.size >= 512 and np.isfinite(x[:512]).all() and float(x[:512].std()) > 1e-12:
            prefix_buckets[np.asarray(x[:512], dtype="<f8").tobytes()].append(i)
    prefix_edges = {}
    for inds in prefix_buckets.values():
        if len(inds) < 2:
            continue
        for pos, i in enumerate(inds):
            for j in inds[pos + 1:]:
                n = prefix_overlap(records[i]["_values"], records[j]["_values"])
                if n >= 512:
                    prefix_edges[(min(i, j), max(i, j))] = n

    # Numeric matches are only accepted from identical normalized windows.
    znorm_edges = numeric_matches(records)

    # Union exact prefixes and z-normalized matches.
    parent = list(range(len(records)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        a, b = find(i), find(j)
        if a != b:
            parent[max(a, b)] = min(a, b)

    for i, j in prefix_edges:
        union(i, j)
    for i, j in znorm_edges:
        union(i, j)

    # Group same-named UCR source variants conservatively; this never combines
    # different datasets based only on a broad medical/industrial family label.
    semgroups = defaultdict(list)
    for i, rec in enumerate(records):
        if rec["dataset"] == "UCR2021":
            semgroups[rec["semantic_key"]].append(i)
    lexical_edges = []
    for inds in semgroups.values():
        if len(inds) > 1:
            # Semantic grouping is limited to an explicit normalized base source.
            for i in inds[1:]:
                union(inds[0], i)
                lexical_edges.append((inds[0], i))

    roots = {}
    for i, rec in enumerate(records):
        root = find(i)
        roots.setdefault(root, []).append(i)
    root_names = {
        root: "G" + hashlib.sha256(
            "|".join(sorted(records[i]["dataset"] + ":" + records[i]["series_id"]
                            for i in inds)).encode()
        ).hexdigest()[:12]
        for root, inds in roots.items()
    }

    out_records = []
    for i, rec in enumerate(records):
        evidence = []
        for (a, b), n in prefix_edges.items():
            if i in (a, b):
                evidence.append({
                    "type": "exact_common_prefix",
                    "other": records[b if i == a else a]["series_id"],
                    "points": n,
                })
        for (a, b), (rmse, delta, n_windows, span) in znorm_edges.items():
            if i in (a, b):
                evidence.append({
                    "type": "znorm_aligned_run",
                    "other": records[b if i == a else a]["series_id"],
                    "rmse": round(rmse, 8),
                    "relative_offset": delta if i == a else -delta,
                    "matching_windows": n_windows,
                    "aligned_span_points": span + WIN,
                })
        for a, b in lexical_edges:
            if i in (a, b):
                evidence.append({
                    "type": "ucr_name_semantic_variant",
                    "other": records[b if i == a else a]["series_id"],
                    "semantic_key": rec["semantic_key"],
                })
        out_records.append({
            "series_id": rec["series_id"],
            "dataset": rec["dataset"],
            "family": rec["family"],
            "source_file": rec["source_file"],
            "archive_id": rec["archive_id"],
            "length": rec["length"],
            "raw_sha256": rec["raw_sha256"],
            "group_id": root_names[find(i)],
            "archive_member_paths": rec["duplicate_member_paths"],
            "evidence": evidence,
        })

    output = {
        "method": {
            "label_free": True,
            "UCR_values_only": True,
            "TSB_values_only_Data_column": True,
            "window_points": WIN,
            "window_stride": STRIDE,
            "znorm_hash": "BLAKE2b-128 of local z-normalized 256-point values rounded to 0.01",
            "verification": "at least four distinct matching windows at one relative offset; each normalized RMSE <= 0.015; aligned span >= 304 points",
            "prefix_threshold_points": 512,
            "common_hash_bucket_cap_series": 50,
            "seed": None,
        },
        "input_sha256": {},
        "counts": {},
        "records": out_records,
    }
    for path in (UCR_OUTER, TSB_ZIP):
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        output["input_sha256"][path] = h.hexdigest()
    for dataset in ("UCR2021", "TSB-AD-U"):
        subset = [r for r in out_records if r["dataset"] == dataset]
        output["counts"][dataset] = {
            "series": len(subset),
            "groups": len({r["group_id"] for r in subset}),
            "families": dict(sorted(
                (fam, sum(1 for r in subset if r["family"] == fam))
                for fam in {r["family"] for r in subset}
            )),
        }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(json.dumps({
        "output": OUT,
        "counts": output["counts"],
        "prefix_edges": len(prefix_edges),
        "znorm_edges": len(znorm_edges),
        "cross_dataset_edges": sum(
            1 for a, b in set(prefix_edges) | set(znorm_edges)
            if records[a]["dataset"] != records[b]["dataset"]
        ),
        "output_sha256": hashlib.sha256(
            open(OUT, "rb").read()
        ).hexdigest(),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

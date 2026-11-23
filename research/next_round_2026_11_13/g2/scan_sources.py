#!/usr/bin/env python3
"""Inventory previously exposed long, annotated CSVs for the G2 real extension.

The default roots reproduce the remote `kuo` scan recorded in
REAL_ELIGIBILITY_REPORT.md. The scan reads only raw CSV timestamps and
annotations. It never reads test annotation overlap to select a source.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any


DEFAULT_ROOTS = [
    "/home/p76141495/vlm4ts_phase_r/g1_nab/VLM4TS_Adet/data/raw",
    "/home/p76141495/vlm4ts_phase_r/e_confirm/data/raw",
    "/home/p76141495/vlm4ts_phase_r/e_enc/VLM4TS/data/raw",
    "/home/p76141495/vlm4ts_phase_r/e_expand/VLM4TS/data/raw",
    "/home/p76141495/vlm4ts_phase_r/e_align_a4/data/raw",
    "/home/p76141495/vlm4ts_phase_r/telco_20261106/E/VLM4TS/data/raw",
]
MIN_SCAN_LENGTH = 9600       # preserves the original 275-record scan universe
MIN_SPLIT_LENGTH = 9840      # 7200 + 240 + 720 + 240 + 1440
REF = (0, 7200)
CAL = (7440, 8160)
TEST = (8400, 9840)           # never used to select or exclude a source


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


def load_annotations(root: Path) -> tuple[dict[str, Any], Path | None, str | None]:
    ann = next((p for p in (root / "anomalies.csv", root / "labels.csv") if p.is_file()), None)
    if ann is None:
        return {}, None, None
    _, rows = read_csv(ann)
    out: dict[str, Any] = {}
    parse_errors = []
    for row in rows:
        name = row.get("signal") or row.get("series") or row.get("filename") or row.get("file") or ""
        event_text = row.get("events") or row.get("anomalies") or row.get("intervals") or ""
        key = Path(name).stem
        try:
            out[key] = json.loads(event_text) if event_text.strip() else []
        except json.JSONDecodeError:
            out[key] = None
            parse_errors.append(key)
    return out, ann, ";".join(sorted(parse_errors)) or None


def interval_count(times: list[float], events: list[list[float]], bounds: tuple[int, int]) -> int:
    lo, hi = bounds
    return sum(1 for t in times[lo:hi] for a, b in events if a <= t <= b)


def scan(roots: list[Path]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for root in roots:
        if not root.is_dir():
            rows.append({"source_path": str(root), "status": "ROOT_MISSING",
                         "exclusion_reasons": ["ROOT_MISSING"]})
            continue
        annotations, annotation_path, annotation_parse_errors = load_annotations(root)
        annotation_hash = sha256(annotation_path) if annotation_path else None
        for path in sorted(root.glob("*.csv"), key=lambda p: p.name):
            if path.name.lower() in {"anomalies.csv", "labels.csv"}:
                continue
            series = path.stem
            try:
                fields, data = read_csv(path)
            except Exception as e:
                rows.append({"dataset_root": str(root), "series": series,
                             "source_path": str(path), "source_sha256": sha256(path),
                             "status": "CSV_READ_ERROR", "exclusion_reasons": [f"CSV_READ_ERROR:{type(e).__name__}"]})
                continue
            n = len(data)
            if n < MIN_SCAN_LENGTH:
                continue
            tcol = next((x for x in fields if x.lower() in {"timestamp", "time", "datetime", "date"}), None)
            reasons: list[str] = []
            ann = annotations.get(series, "__MISSING__")
            if ann == "__MISSING__":
                reasons.append("ANNOTATION_ROW_MISSING")
                events = None
            elif ann is None:
                reasons.append("ANNOTATION_PARSE_ERROR")
                events = None
            else:
                events = ann
            if not tcol:
                reasons.append("TIMESTAMP_COLUMN_MISSING")
                times = None
            else:
                try:
                    times = [float(row[tcol]) for row in data]
                except (TypeError, ValueError):
                    times = None
                    reasons.append("TIMESTAMP_NOT_NUMERIC")
            if n < MIN_SPLIT_LENGTH:
                reasons.append("TOO_SHORT_FOR_FULL_EXPANDED_SPLIT")
            ref_hits = cal_hits = None
            if events is not None and times is not None:
                try:
                    norm_events = [[float(x[0]), float(x[1])] for x in events]
                    ref_hits = interval_count(times, norm_events, REF)
                    cal_hits = interval_count(times, norm_events, CAL)
                    # Test overlap is intentionally not calculated or recorded.
                    if ref_hits:
                        reasons.append("KNOWN_ANNOTATION_OVERLAPS_REFERENCE")
                    if cal_hits:
                        reasons.append("KNOWN_ANNOTATION_OVERLAPS_CALIBRATION")
                except (TypeError, ValueError, IndexError):
                    norm_events = None
                    reasons.append("ANNOTATION_INTERVAL_FORMAT_INVALID")
            else:
                norm_events = None
            if annotation_parse_errors and series in annotation_parse_errors.split(";"):
                reasons.append("ANNOTATION_PARSE_ERROR")
            prelim = [r for r in reasons if r not in {"TOO_SHORT_FOR_FULL_EXPANDED_SPLIT"}]
            clean_ref_cal = events is not None and times is not None and ref_hits == 0 and cal_hits == 0 and not prelim
            if clean_ref_cal and n >= MIN_SPLIT_LENGTH:
                status = "ELIGIBLE_EXPLORATORY"
            elif clean_ref_cal:
                status = "REFERENCE_CALIBRATION_CLEAN_BUT_SPLIT_TOO_SHORT"
            else:
                status = "INELIGIBLE"
            if clean_ref_cal and n < MIN_SPLIT_LENGTH and "TOO_SHORT_FOR_FULL_EXPANDED_SPLIT" not in reasons:
                reasons.append("TOO_SHORT_FOR_FULL_EXPANDED_SPLIT")
            rows.append({
                "dataset_root": str(root), "series": series,
                "source_path": str(path), "source_sha256": sha256(path),
                "source_length": n, "timestamp_column": tcol,
                "annotation_path": str(annotation_path) if annotation_path else None,
                "annotation_sha256": annotation_hash,
                "annotation_event_count": len(norm_events) if norm_events is not None else None,
                "annotation_status": "MAPPED" if norm_events is not None and times is not None else "UNMAPPABLE",
                "known_annotation_samples_ref": ref_hits,
                "known_annotation_samples_cal": cal_hits,
                "ref_start": REF[0], "ref_end_exclusive": REF[1],
                "cal_start": CAL[0], "cal_end_exclusive": CAL[1],
                "test_start": TEST[0], "test_end_exclusive": TEST[1],
                "test_annotation_overlap_consulted": False,
                "status": status,
                "exclusion_reasons": reasons,
            })
    candidates = [r for r in rows if r.get("source_length", 0) >= MIN_SCAN_LENGTH
                  and r.get("annotation_path")]
    ordered = sorted(candidates, key=lambda r: (r["series"], r["source_path"]))
    eligible = [r for r in ordered if r.get("status") == "ELIGIBLE_EXPLORATORY"]
    naive_clean = [r for r in ordered if r.get("known_annotation_samples_ref") == 0
                   and r.get("known_annotation_samples_cal") == 0
                   and r.get("annotation_status") == "MAPPED"]
    return {
        "scan": {
            "roots": [str(p) for p in roots],
            "minimum_scan_length": MIN_SCAN_LENGTH,
            "minimum_full_split_length": MIN_SPLIT_LENGTH,
            "reference": list(REF), "calibration": list(CAL),
            "test_coverage_frozen_without_test_label_read": list(TEST),
            "test_annotation_overlap_consulted": False,
            "candidate_definition": "annotated CSV with >=9600 rows in the six listed roots; numeric timestamp axis",
            "lexicographic_key": ["series", "source_path"],
            "candidate_count_annotated_length_9600_plus": len(ordered),
            "reference_calibration_clean_count_before_full_length_check": len(naive_clean),
            "eligible_full_split_count": len(eligible),
            "ineligible_or_too_short_count": len(ordered) - len(eligible),
            "first_eligible": eligible[0] if eligible else None,
            "status_counts": {
                status: sum(r.get("status") == status for r in ordered)
                for status in sorted({r.get("status") for r in ordered})
            },
        },
        "sources": ordered,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", action="append", default=None,
                    help="source directory (repeat); defaults to six frozen remote roots")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-csv", required=True)
    args = ap.parse_args()
    roots = [Path(x) for x in (args.root or DEFAULT_ROOTS)]
    result = scan(roots)
    json_path, csv_path = Path(args.out_json), Path(args.out_csv)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    fields = list(result["sources"][0]) if result["sources"] else []
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for row in result["sources"]:
            w.writerow({k: json.dumps(v, sort_keys=True) if isinstance(v, (list, dict)) else v
                        for k, v in row.items()})
    print(json.dumps(result["scan"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

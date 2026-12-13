"""Build CONF3_UCR using seeded, label-free filename sampling.

The archive anomaly interval is read only after the candidate filenames have
been sampled.  It is used solely to crop an annotated interval into a 1440
point test window; no anomaly-quality or detector statistic is computed.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import zipfile
from pathlib import Path

import numpy as np

from fixture_v3 import (
    SEED_NAMESPACE,
    T,
    UCR_SAMPLE_SEED,
    acf_summary,
    decimate_integer,
    downsample_factor,
    raw_sha,
    robust_range,
    rng_for,
    sha256_file,
    write_dataset,
)

UCR_URL = (
    "https://www.cs.ucr.edu/~eamonn/time_series_data_2018/"
    "UCR_TimeSeriesAnomalyDatasets2021.zip"
)
UCR_FIGSHARE = (
    "https://figshare.com/articles/dataset/"
    "UCR_Time_Series_Anomaly_Detection_datasets_2021_/26410744"
)


def _open_inner(zip_path: str | Path):
    outer_sha = sha256_file(zip_path)
    with zipfile.ZipFile(zip_path) as outer:
        inner_name = next(
            (
                name
                for name in outer.namelist()
                if name.endswith("UCR_TimeSeriesAnomalyDatasets2021.zip")
            ),
            None,
        )
        if inner_name is None:
            raise FileNotFoundError("nested UCR archive not found")
        payload = outer.read(inner_name)
    inner_sha = hashlib.sha256(payload).hexdigest()
    return zipfile.ZipFile(io.BytesIO(payload)), outer_sha, inner_sha, len(payload)


def _members(archive: zipfile.ZipFile) -> list[str]:
    return sorted(
        name
        for name in archive.namelist()
        if "/UCR_Anomaly_FullData/" in name and name.lower().endswith(".txt")
    )


def _train_len_only(member: str) -> int:
    match = re.search(r"_(\d+)_(\d+)_(\d+)\.txt$", member)
    if not match:
        raise ValueError(f"unrecognized UCR filename {member}")
    return int(match.group(1))


def _annotations_after_sampling(member: str) -> tuple[int, int, int]:
    match = re.search(r"_(\d+)_(\d+)_(\d+)\.txt$", member)
    if not match:
        raise ValueError(f"unrecognized UCR filename {member}")
    return tuple(map(int, match.groups()))


def _read_series(archive: zipfile.ZipFile, member: str) -> np.ndarray:
    payload = archive.read(member)
    values = np.fromstring(payload.decode("ascii"), sep=" ", dtype=np.float64)
    if len(values) == 0:
        raise ValueError(f"invalid series {member}")
    return values


def _choose_n0_start(length: int, filename: str) -> int:
    count = int(length) - T + 1
    if count <= 0:
        raise ValueError("UCR train region too short for N0")
    rng = rng_for(UCR_SAMPLE_SEED, filename, "normal_train_slice")
    return int(rng.integers(0, count))


def _case(base: dict, name: str, x: np.ndarray, events: list[dict], **extra) -> dict:
    return {
        "name": name,
        "base": base["name"],
        "x": np.asarray(x, dtype=np.float64),
        "labels": {"T": T, "kind": "anomalous", "events": events},
        "meta": {
            **base["meta"],
            "base": base["name"],
            "seed": UCR_SAMPLE_SEED,
            "seed_namespace": SEED_NAMESPACE,
            "R_b": float(base["rb"]),
            **extra,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ucr-zip",
        default="~/core2612/S3_DATA/ucr_raw/UCR_TimeSeriesAnomalyDatasets2021.zip",
    )
    parser.add_argument(
        "--semi-manifest",
        default="~/core2612/S3_DATA/conf3_semi/manifest.json",
    )
    parser.add_argument(
        "--renderer",
        default="~/i96_r1/code_v5/vendor_i94/i94_pipeline.py",
    )
    parser.add_argument("--out-dir", default="~/core2612/S3_DATA/conf3_ucr")
    args = parser.parse_args()

    zip_path = Path(args.ucr_zip).expanduser()
    semi_manifest_path = Path(args.semi_manifest).expanduser()
    renderer_path = Path(args.renderer).expanduser()
    semi_manifest = json.loads(semi_manifest_path.read_text(encoding="utf-8"))
    semi_files = set(semi_manifest.get("semi_ucr_excluded_filenames", []))

    archive, outer_sha, inner_sha, inner_nbytes = _open_inner(zip_path)
    try:
        members = _members(archive)
        if len(members) != 250:
            raise ValueError(f"expected 250 archive series, found {len(members)}")
        eligible = [
            member
            for member in members
            if Path(member).name not in semi_files and _train_len_only(member) >= T
        ]
        rng = rng_for(UCR_SAMPLE_SEED, "UCR_ARCHIVE", "label_free_file_sample")
        permutation = rng.permutation(len(eligible))

        # This list is fixed before any anomaly start/end value is parsed.
        selected: list[dict] = []
        for index in permutation:
            member = eligible[int(index)]
            train_raw_len = _train_len_only(member)
            try:
                values = _read_series(archive, member)
            except (ValueError, UnicodeDecodeError):
                continue
            if train_raw_len > len(values):
                continue
            train_raw = values[:train_raw_len]
            if not np.isfinite(train_raw).all():
                continue
            acf = acf_summary(train_raw)
            factor = downsample_factor(acf)
            train_ds = decimate_integer(train_raw, factor)
            if len(train_ds) < T:
                continue
            selected.append(
                {
                    "member": member,
                    "filename": Path(member).name,
                    "values": values,
                    "train_len_raw": train_raw_len,
                    "factor": factor,
                    "acf": acf,
                }
            )
            if len(selected) == 32:
                break

        bases: list[dict] = []
        cases: list[dict] = []
        annotation_skips = []
        for item in selected:
            member = item["member"]
            filename = item["filename"]
            values = item["values"]
            train_raw_len = int(item["train_len_raw"])
            factor = int(item["factor"])
            train_start, anomaly_start_raw, anomaly_end_raw = (
                _annotations_after_sampling(member)
            )
            if train_start != train_raw_len:
                raise AssertionError("filename train length changed after sample")

            # Parse/crop annotation only after the fixed label-free sample.
            # The interval is interpreted as [start,end); a zero-width marker
            # is skipped rather than silently expanded.
            if not (0 <= train_raw_len <= anomaly_start_raw < anomaly_end_raw <= len(values)):
                annotation_skips.append(
                    {"filename": filename, "reason": "invalid/empty annotation bounds"}
                )
                continue
            ds = decimate_integer(values, factor)
            train_ds_end = int(math.ceil(train_raw_len / factor))
            event_start_ds = int(math.ceil(anomaly_start_raw / factor))
            event_end_ds = int((anomaly_end_raw - 1) // factor + 1)
            event_len_ds = event_end_ds - event_start_ds
            if event_len_ds < 1:
                annotation_skips.append(
                    {"filename": filename, "reason": "anomaly vanished under decimation"}
                )
                continue
            if train_ds_end < T:
                annotation_skips.append(
                    {"filename": filename, "reason": "downsampled train region <1440"}
                )
                continue
            # Keep the complete UCR event in a test-only crop and at least 120
            # points of context on both sides.
            min_crop = max(train_ds_end, event_end_ds + 120 - T)
            max_crop = min(event_start_ds - 120, len(ds) - T)
            if max_crop < min_crop:
                annotation_skips.append(
                    {"filename": filename, "reason": "no 1440-point crop with 120-point margins"}
                )
                continue
            crop_rng = rng_for(UCR_SAMPLE_SEED, filename, "ucr_crop_position")
            crop_start = int(crop_rng.integers(min_crop, max_crop + 1))
            n0_start = _choose_n0_start(train_ds_end, filename)
            n0 = ds[n0_start : n0_start + T].copy()
            ucr_x = ds[crop_start : crop_start + T].copy()
            if not np.isfinite(n0).all() or not np.isfinite(ucr_x).all():
                annotation_skips.append(
                    {"filename": filename, "reason": "selected N0/UCR crop contains non-finite samples"}
                )
                continue
            event_start = event_start_ds - crop_start
            event_end = event_end_ds - crop_start
            if not (
                120 <= event_start
                and event_end <= T - 120
                and event_end > event_start
            ):
                raise AssertionError("UCR crop margin invariant failed")
            try:
                rb = robust_range(n0)
            except ValueError:
                annotation_skips.append(
                    {"filename": filename, "reason": "N0 robust range is degenerate"}
                )
                continue

            stem = Path(filename).stem
            name = f"UCR_{stem}"
            original_anomaly_length = anomaly_end_raw - anomaly_start_raw
            base_meta = {
                "source": "UCR Time Series Anomaly Archive 2021",
                "source_file": filename,
                "downsample_factor": factor,
                "acf": item["acf"],
                "train_cut_raw": train_raw_len,
                "N0_source_range": [
                    int(n0_start * factor),
                    int(min(train_raw_len, (n0_start + T - 1) * factor + 1)),
                ],
                "UCR_source_crop_range": [
                    int(crop_start * factor),
                    int(min(len(values), (crop_start + T - 1) * factor + 1)),
                ],
                "original_anomaly_range": [
                    anomaly_start_raw,
                    anomaly_end_raw,
                ],
                "original_anomaly_length": original_anomaly_length,
                "downsampled_anomaly_length": event_len_ds,
                "selection": (
                    "Sort archive filenames, exclude CONF3_SEMI UCR filenames, "
                    "then seeded permutation (202712060101); label-free eligibility "
                    "uses filename train cut >=1440, finite train prefix, ACF factor, "
                    "and downsampled train length >=1440. Annotation is parsed "
                    "only after the sample is fixed, solely for test-window crop."
                ),
                "annotation_interval_convention": "[start,end), as encoded by UCR filename endpoints",
            }
            base = {
                "name": name,
                "seed": UCR_SAMPLE_SEED,
                "x0": n0,
                "x1": n0.copy(),
                "rb": rb,
                "meta": base_meta,
            }
            event_cls = "weak" if event_len_ds <= 40 else "strong"
            event_type = (
                f"UCR:{filename}:raw_length={original_anomaly_length}:"
                f"downsampled_length={event_len_ds}:factor={factor}"
            )
            n0_case = _case(base, "N0", n0, [], normal_train_start=n0_start)
            ucr_case = _case(
                base,
                "UCR",
                ucr_x,
                [
                    {
                        "id": "ucr0",
                        "cls": event_cls,
                        "start": int(event_start),
                        "end": int(event_end),
                        "type": event_type,
                    }
                ],
                test_crop_start_downsampled=crop_start,
                event_start_downsampled=event_start_ds,
                event_end_downsampled=event_end_ds,
            )
            bases.append(base)
            cases.extend((n0_case, ucr_case))

        if len(cases) > 64 or len(cases) != 2 * len(bases):
            raise AssertionError("CONF3_UCR case count invariant failed")
        manifest = write_dataset(
            cases,
            bases,
            args.out_dir,
            renderer_path,
            {
                "dataset": "CONF3_UCR",
                "source_urls": {
                    "ucr_official": UCR_URL,
                    "ucr_figshare_record": UCR_FIGSHARE,
                },
                "source_license": (
                    "CC BY 4.0 on the associated Figshare record; archive contains "
                    "no embedded LICENSE/README."
                ),
                "source_archive": {
                    "filename": zip_path.name,
                    "sha256": outer_sha,
                    "inner_archive_filename": "UCR_TimeSeriesAnomalyDatasets2021.zip",
                    "inner_archive_sha256": inner_sha,
                    "inner_archive_bytes": inner_nbytes,
                },
                "semi_excluded_filenames": sorted(semi_files),
                "sample_seed": UCR_SAMPLE_SEED,
                "sampled_label_free_candidate_count": len(selected),
                "included_base_count": len(bases),
                "annotation_crop_skips": annotation_skips,
                "selection_rules": [
                    "Before reading anomaly start/end fields, sort the 250 archive filenames, exclude all UCR filenames used for CONF3_SEMI, and seed-permute with S3:CONF3:v1 / seed 202712060101.",
                    "Label-free eligibility: parse only train cut-point; require train cut >=1440, finite train prefix, and ACF-derived integer decimation leaving at least 1440 train points.",
                    "ACF uses only the training prefix: first local ACF maximum >=0.15 at lag>=24, otherwise the maximum ACF in lags 24..240; if period>240, factor=round(period/120), else factor=1.",
                    "After the candidate sample is fixed, parse filename anomaly bounds only to crop the annotated event; do not replace infeasible sampled candidates.",
                    "N0 is one fixed-seed random T=1440 slice from downsampled train. UCR crop is fixed-seed random, entirely within the test portion, includes the full downsampled anomaly and has >=120 points on each side.",
                    "Skip only malformed/empty annotations, vanished events after decimation, insufficient test margins, non-finite selected windows, or degenerate N0; these are geometric/data-integrity rules, not detector-based selection.",
                ],
                "views_encode_budget": len(cases) * 21,
            },
        )
        print(
            json.dumps(
                {
                    "dataset": "CONF3_UCR",
                    "included_bases": [
                        {
                            "name": base["name"],
                            "source_file": base["meta"]["source_file"],
                            "downsample_factor": base["meta"]["downsample_factor"],
                            "N0_range": base["meta"]["N0_source_range"],
                            "UCR_source_crop_range": base["meta"]["UCR_source_crop_range"],
                            "original_anomaly_range": base["meta"]["original_anomaly_range"],
                            "original_anomaly_length": base["meta"]["original_anomaly_length"],
                            "downsampled_anomaly_length": base["meta"]["downsampled_anomaly_length"],
                            "acf": base["meta"]["acf"],
                        }
                        for base in bases
                    ],
                    "sampled_label_free_candidate_count": len(selected),
                    "n_bases": len(bases),
                    "n_cases": manifest["n_cases"],
                    "n_views": manifest["n_views"],
                    "visibility": manifest["visibility"],
                    "cases_npz_sha256": manifest["cases_npz_sha256"],
                    "annotation_crop_skips": annotation_skips,
                    "manifest_path": str(Path(args.out_dir).expanduser() / "manifest.json"),
                },
                ensure_ascii=False,
            )
        )
    finally:
        archive.close()


if __name__ == "__main__":
    main()

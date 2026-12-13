"""Build CONF3_SEMI from Seagate channels and UCR archive train regions."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from fixture_v3 import (
    SEMI_UCR_SELECT_SEED,
    T,
    acf_summary,
    conditions_for_base,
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
UCR_LICENSE = "CC BY 4.0 (Figshare record); archive itself contains no LICENSE/README"


def _inner_archive(zip_path: str | Path):
    outer_sha = sha256_file(zip_path)
    with zipfile.ZipFile(zip_path) as outer:
        names = [
            name
            for name in outer.namelist()
            if name.endswith("UCR_TimeSeriesAnomalyDatasets2021.zip")
        ]
        if not names:
            raise FileNotFoundError("nested UCR_TimeSeriesAnomalyDatasets2021.zip absent")
        inner_bytes = outer.read(names[0])
    inner_sha = hashlib.sha256(inner_bytes).hexdigest()
    return (
        zipfile.ZipFile(io.BytesIO(inner_bytes)),
        outer_sha,
        inner_sha,
        len(inner_bytes),
    )


def _members(archive: zipfile.ZipFile) -> list[str]:
    suffix = "/UCR_Anomaly_FullData/"
    return sorted(
        name
        for name in archive.namelist()
        if suffix in name and name.lower().endswith(".txt")
    )


def _train_length_from_name(name: str) -> int:
    match = re.search(r"_(\d+)_(\d+)_(\d+)\.txt$", name)
    if not match:
        raise ValueError(f"unrecognized UCR filename: {name}")
    return int(match.group(1))


def _read_series(archive: zipfile.ZipFile, member: str) -> np.ndarray:
    payload = archive.read(member)
    values = np.fromstring(payload.decode("ascii"), sep=" ", dtype=np.float64)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError(f"invalid UCR series: {member}")
    return values


def _choose_nonoverlapping_starts(
    length: int, seed: int, family: str, stream: str
) -> tuple[int, int]:
    n_starts = int(length) - T + 1
    if n_starts < 2:
        raise ValueError(f"normal segment too short for two T={T} slices: {length}")
    rng = rng_for(seed, family, stream)
    possible_first = [
        start
        for start in range(n_starts)
        if start - T + 1 > 0 or start + T < n_starts
    ]
    if not possible_first:
        raise ValueError("no first slice leaves room for a non-overlapping second")
    first = int(rng.choice(possible_first))
    # The second start is uniform across all starts whose T-point window does
    # not overlap the first.  This does not inspect labels or detector output.
    left = max(0, first - T + 1)
    right = min(n_starts, first + T)
    left_count = left
    right_count = n_starts - right
    remaining = left_count + right_count
    if remaining <= 0:
        raise AssertionError("non-overlapping N1 start unexpectedly unavailable")
    draw = int(rng.integers(0, remaining))
    second = draw if draw < left_count else right + (draw - left_count)
    return first, second


def _seagate_bases(csv_path: str | Path, source_sha: str) -> list[dict]:
    channels = [f"s_{i}" for i in range(1, 330)]
    # Deliberately exclude measurement, labels, categoricals, and all other
    # non-sensor columns from parsing/selection.
    first = pd.read_csv(csv_path, usecols=channels, nrows=T)
    if len(first) < T:
        raise ValueError("Seagate source does not contain a full N0 window")
    candidates = []
    for channel in channels:
        n0 = first[channel].to_numpy(dtype=np.float64)
        if not np.isfinite(n0).all():
            continue
        try:
            rb = robust_range(n0)
        except ValueError:
            continue
        detrended = n0 - np.polyval(np.polyfit(np.arange(T), n0, 1), np.arange(T))
        full_range = float(np.max(detrended) - np.min(detrended))
        robust_fraction = rb / max(full_range, 1e-12)
        if robust_fraction < 0.10:
            continue
        acf = acf_summary(n0)
        slope = float(np.polyfit(np.arange(T), n0, 1)[0])
        drift_ratio = abs(slope) * (T - 1) / (float(np.std(n0)) + 1e-12)
        candidates.append(
            {
                "channel": channel,
                "x0": n0.copy(),
                "rb": rb,
                "acf": acf,
                "drift_ratio": float(drift_ratio),
                "robust_fraction": float(robust_fraction),
            }
        )
    if len(candidates) < 2:
        raise ValueError("fewer than two Seagate channels pass label-free checks")
    periodic = [
        row
        for row in candidates
        if float(row["acf"]["acf_peak_24_240"]) >= 0.20
    ]
    if not periodic:
        raise ValueError("no Seagate channel passes the preset ACF periodicity rule")
    periodic.sort(
        key=lambda row: (
            -float(row["acf"]["acf_peak_24_240"]),
            int(row["channel"].split("_")[1]),
        )
    )
    selected_periodic = periodic[0]
    drift = [
        row
        for row in candidates
        if row["channel"] != selected_periodic["channel"]
        and row["drift_ratio"] >= 0.35
        and float(row["acf"]["acf_peak_24_240"]) < 0.20
    ]
    if not drift:
        raise ValueError("no second Seagate channel passes preset drift rule")
    drift.sort(
        key=lambda row: (
            -float(row["drift_ratio"]),
            int(row["channel"].split("_")[1]),
        )
    )
    selected_drift = drift[0]

    # N0 is the first complete 1440-row window.  N1 is the earliest later
    # fixed-grid window which is finite, nonconstant, and has positive robust
    # detrended range.  This scans only the two selected numeric sensor
    # columns; it never parses the label or measurement fields.
    selected_channels = [
        selected_periodic["channel"],
        selected_drift["channel"],
    ]
    rest = pd.read_csv(csv_path, usecols=selected_channels)

    result = []
    seed_map = (202712060001, 202712060002)
    for row, seed, label in zip(
        (selected_periodic, selected_drift), seed_map, ("periodic", "drift")
    ):
        values = rest[row["channel"]].to_numpy(dtype=np.float64)
        if len(values) < 2 * T:
            raise ValueError(f"Seagate channel {row['channel']} is too short")
        x0 = values[:T].copy()
        n1_start = None
        for start in range(T, len(values) - T + 1, T):
            candidate = values[start : start + T]
            if not np.isfinite(candidate).all():
                continue
            try:
                robust_range(candidate)
            except ValueError:
                continue
            n1_start = start
            break
        if n1_start is None:
            raise ValueError(f"no valid non-overlapping N1 for {row['channel']}")
        x1 = values[n1_start : n1_start + T].copy()
        rb = robust_range(x0)
        name = f"SEAGATE_{row['channel']}_{seed}"
        meta = {
            "source": "Seagate Soft Sensing sensor_data",
            "source_file": str(Path(csv_path).expanduser()),
            "source_sha256": source_sha,
            "channel": row["channel"],
            "downsample_factor": 1,
            "N0_source_range": [0, T],
            "N1_source_range": [n1_start, n1_start + T],
            "row_index_semantics": "CSV observation order; no timestamp column used",
            "selection": (
                "N0 is rows [0,1440); require robust range / full detrended "
                "range >=0.10. On N0 choose max ACF peak >=0.20 "
                "in lags 24..240 for periodic channel; then max "
                "linear-trend/std ratio >=0.35 with ACF peak <0.20 for "
                "drift channel. N1 is the earliest later fixed-grid "
                "1440-row window in the same channel passing finite and "
                "robust-range checks. No label/measurement column read."
            ),
            "dynamics_tag": label,
            "acf": row["acf"],
            "drift_ratio": row["drift_ratio"],
            "robust_fraction": row["robust_fraction"],
        }
        base = {
            "name": name,
            "seed": seed,
            "x0": x0,
            "x1": x1,
            "rb": rb,
            "meta": meta,
        }
        result.append(base)
    return result


def _ucr_semi_bases(
    archive: zipfile.ZipFile, members: list[str], first_seed: int = 202712060003
) -> tuple[list[dict], list[str]]:
    # Filename order is randomized with a fixed seed.  Eligibility uses only
    # parseable train cut-point, finite train prefix, ACF-selected integer stride,
    # and the 2*T train-length requirement.  The annotated test interval is
    # not parsed or used for these semi-synthetic bases.
    candidates = [
        member for member in members if _train_length_from_name(member) >= 2 * T
    ]
    rng = rng_for(SEMI_UCR_SELECT_SEED, "UCR_ARCHIVE", "semi_filename_order")
    order = rng.permutation(len(candidates))
    selected: list[dict] = []
    selected_files: list[str] = []
    for index in order:
        member = candidates[int(index)]
        train_raw_len = _train_length_from_name(member)
        try:
            values = _read_series(archive, member)
        except (ValueError, UnicodeDecodeError):
            continue
        if train_raw_len > len(values):
            continue
        train = values[:train_raw_len]
        if not np.isfinite(train).all():
            continue
        acf = acf_summary(train)
        factor = downsample_factor(acf)
        train_ds = decimate_integer(train, factor)
        if len(train_ds) < 2 * T:
            continue
        seed = first_seed + len(selected)
        n0_start, n1_start = _choose_nonoverlapping_starts(
            len(train_ds), seed, member, "semi_normal_segments"
        )
        x0 = train_ds[n0_start : n0_start + T].copy()
        x1 = train_ds[n1_start : n1_start + T].copy()
        try:
            rb = robust_range(x0)
            robust_range(x1)
        except ValueError:
            continue
        stem = Path(member).stem
        name = f"UCRTRAIN_{stem}_{seed}"
        meta = {
            "source": "UCR Time Series Anomaly Archive 2021 train region",
            "source_file": Path(member).name,
            "downsample_factor": int(factor),
            "train_cut_raw": int(train_raw_len),
            "N0_source_range": [
                int(n0_start * factor),
                int((n0_start + T) * factor),
            ],
            "N1_source_range": [
                int(n1_start * factor),
                int((n1_start + T) * factor),
            ],
            "acf": acf,
            "selection": (
                "Seeded filename permutation using seed 202712060001; "
                "train cut >=2880 raw points, finite train prefix, ACF period "
                "rule, integer decimation, then >=2880 train samples; draw "
                "two non-overlapping T=1440 train-only segments."
            ),
        }
        selected.append(
            {
                "name": name,
                "seed": seed,
                "x0": x0,
                "x1": x1,
                "rb": rb,
                "meta": meta,
            }
        )
        selected_files.append(Path(member).name)
        if len(selected) == 4:
            break
    if len(selected) != 4:
        raise ValueError(f"only selected {len(selected)} UCR semi bases, expected 4")
    return selected, selected_files


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--seagate-csv",
        default="~/datasets/seagate_softsensing/sensor_data/anonymized.csv",
    )
    parser.add_argument(
        "--ucr-zip",
        default="~/core2612/S3_DATA/ucr_raw/UCR_TimeSeriesAnomalyDatasets2021.zip",
    )
    parser.add_argument(
        "--renderer",
        default="~/i96_r1/code_v5/vendor_i94/i94_pipeline.py",
    )
    parser.add_argument("--out-dir", default="~/core2612/S3_DATA/conf3_semi")
    args = parser.parse_args()

    seagate_csv = Path(args.seagate_csv).expanduser()
    ucr_zip_path = Path(args.ucr_zip).expanduser()
    renderer_path = Path(args.renderer).expanduser()
    archive, outer_sha, inner_sha, inner_nbytes = _inner_archive(ucr_zip_path)
    try:
        members = _members(archive)
        if len(members) != 250:
            raise ValueError(f"expected 250 UCR files, found {len(members)}")
        seagate_sha = sha256_file(seagate_csv)
        bases = _seagate_bases(seagate_csv, seagate_sha)
        ucr_bases, semi_ucr_files = _ucr_semi_bases(archive, members)
        bases.extend(ucr_bases)
        if [base["seed"] for base in bases] != list(
            range(202712060001, 202712060007)
        ):
            raise AssertionError("SEMI base seed list is not 202712060001-006")
        cases = []
        for base in bases:
            cases.extend(conditions_for_base(base).values())
        if len(cases) != 6 * 29:
            raise AssertionError(f"CONF3_SEMI expected 174 cases, got {len(cases)}")
        manifest = write_dataset(
            cases,
            bases,
            args.out_dir,
            renderer_path,
            {
                "dataset": "CONF3_SEMI",
                "source_urls": {
                    "ucr_official": UCR_URL,
                    "ucr_figshare_record": UCR_FIGSHARE,
                    "seagate_repository": (
                        "Seagate Soft Sensing dataset README/LICENSE in "
                        "~/datasets/seagate_softsensing"
                    ),
                },
                "source_licenses": {
                    "seagate": "Apache-2.0",
                    "ucr": UCR_LICENSE,
                },
                "source_archives": {
                    "ucr_outer_filename": ucr_zip_path.name,
                    "ucr_outer_sha256": outer_sha,
                    "ucr_inner_filename": "UCR_TimeSeriesAnomalyDatasets2021.zip",
                    "ucr_inner_sha256": inner_sha,
                    "ucr_inner_bytes": inner_nbytes,
                    "seagate_csv_filename": seagate_csv.name,
                    "seagate_csv_sha256": seagate_sha,
                },
                "selection_rules": [
                    "No labels, measurement column, detector outputs, scores, or method results are read.",
                    "Seagate: parse only sensor columns s_1..s_329 for candidate ranking, then only the two selected sensor channels across the source; never parse measurement/label columns. N0 is the first 1440 rows; N1 is the earliest later fixed-grid 1440-row segment with finite values and robust detrended range >1e-12.",
                    "Seagate: for N0 require robust detrended range / full detrended range >=0.10 as a label-free anti-degeneracy screen.",
                    "Seagate correlated/periodic-like channel: on N0, maximum ACF peak in lags 24..240 >=0.20; choose highest peak, deterministic channel-index tie-break.",
                    "Seagate drift channel: distinct channel with N0 linear trend excursion/std >=0.35 and ACF peak <0.20; choose highest trend ratio, deterministic channel-index tie-break.",
                    "UCR semi files: sorted archive filenames permuted with S3:CONF3:v1 seed stream keyed by 202712060001; eligibility uses train cut >=2880, finite train prefix, ACF-derived decimation and >=2880 train samples only. No test annotation/value statistic selects a file or normal slice.",
                    "N0/N1: two uniformly seeded, non-overlapping T=1440 slices drawn only from the Seagate row sequence or UCR train prefix.",
                    "ACF: linearly detrend; first local maximum at lag>=24 with ACF>=0.15, else maximum ACF over lags 24..240. If estimated period >240, integer factor round(period/120); otherwise factor 1.",
                    "Each selected UCR filename is excluded from CONF3_UCR selection.",
                ],
                "semi_ucr_excluded_filenames": semi_ucr_files,
                "base_seed_list": [int(base["seed"]) for base in bases],
                "views_encode_budget": len(cases) * 21,
            },
        )
        print(
            json.dumps(
                {
                    "dataset": "CONF3_SEMI",
                    "bases": [
                        {
                            "name": base["name"],
                            "source": base["meta"]["source"],
                            "source_file": base["meta"].get("source_file"),
                            "channel": base["meta"].get("channel"),
                            "downsample_factor": base["meta"]["downsample_factor"],
                            "N0_range": base["meta"]["N0_source_range"],
                            "N1_range": base["meta"]["N1_source_range"],
                            "seed": base["seed"],
                            "acf": base["meta"]["acf"],
                        }
                        for base in bases
                    ],
                    "n_cases": manifest["n_cases"],
                    "n_views": manifest["n_views"],
                    "visibility": manifest["visibility"],
                    "cases_npz_sha256": manifest["cases_npz_sha256"],
                    "semi_ucr_excluded_filenames": semi_ucr_files,
                    "manifest_path": str(Path(args.out_dir).expanduser() / "manifest.json"),
                },
                ensure_ascii=False,
            )
        )
    finally:
        archive.close()


if __name__ == "__main__":
    main()

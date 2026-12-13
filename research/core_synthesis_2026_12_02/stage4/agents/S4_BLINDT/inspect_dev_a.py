#!/usr/bin/env python3
"""Blind, label-aware waveform audit on a seeded DEV-A sample only."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path, PurePosixPath

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SCRATCH = Path(
    "/private/tmp/claude-501/-Users-kuo-Desktop-code-time-series-research-discovery/"
    "5fb41114-37c0-41ee-8ecd-4fa51445ddbd/scratchpad/data"
)
TSB_ZIP = SCRATCH / "TSB-AD-U.zip"
UCR_ZIP = SCRATCH / "UCR_TimeSeriesAnomalyDatasets2021.zip"
SEED = 20261206


def select_rows() -> tuple[pd.DataFrame, pd.DataFrame]:
    split = pd.read_csv(ROOT / "data_manifests/dev_split_v1.csv")
    split = split.loc[split["split"].eq("DEV-A")]
    manifest = pd.read_csv(ROOT / "data_manifests/dev_series_v1.csv")
    rows = manifest.merge(
        split[["series_id", "group_id", "group_family"]],
        left_on="source_file",
        right_on="series_id",
        how="inner",
        validate="one_to_one",
    )
    rng = np.random.default_rng(SEED)
    tsb = rows.loc[rows["dataset"].eq("TSB-AD-U")].copy()
    selected = []
    # One independently sampled source group per family, plus five distinct
    # UCR-linked TSB groups. This is a waveform audit, not event-length sampling.
    for family, block in tsb.groupby("group_family", sort=True):
        groups = sorted(block["group_id"].unique())
        if family == "UCR-linked-source":
            chosen_groups = rng.choice(groups, size=min(5, len(groups)), replace=False)
        else:
            chosen_groups = rng.choice(groups, size=1, replace=False)
        for group in chosen_groups:
            candidates = block.loc[block["group_id"].eq(group)]
            selected.append(candidates.iloc[int(rng.integers(len(candidates)))])
    tsb_sample = pd.DataFrame(selected).sort_values(["group_family", "source_file"])

    ucr = rows.loc[rows["dataset"].eq("UCR-Archive-2021")].copy()
    groups = sorted(ucr["group_id"].unique())
    chosen = rng.choice(groups, size=min(16, len(groups)), replace=False)
    ucr_sample = (
        ucr.loc[ucr["group_id"].isin(chosen)]
        .sort_values(["group_id", "source_file"])
        .drop_duplicates("group_id")
        .sort_values("source_file")
    )
    return tsb_sample.reset_index(drop=True), ucr_sample.reset_index(drop=True)


def read_tsb(names: set[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out = {}
    with zipfile.ZipFile(TSB_ZIP) as archive:
        members = {PurePosixPath(name).name: name for name in archive.namelist()}
        for name in sorted(names):
            with archive.open(members[name]) as stream:
                frame = pd.read_csv(stream, usecols=["Data", "Label"]).dropna()
            out[name] = (
                frame["Data"].to_numpy(dtype=np.float64),
                (frame["Label"].to_numpy(dtype=np.int64) == 1),
            )
    return out


def read_ucr(names: set[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out = {}
    with zipfile.ZipFile(UCR_ZIP) as outer:
        members = [n for n in outer.namelist()
                   if PurePosixPath(n).name == "UCR_TimeSeriesAnomalyDatasets2021.zip"]
        if len(members) != 1:
            raise RuntimeError(f"expected one nested UCR archive, found {len(members)}")
        nested_bytes = outer.read(members[0])
    with zipfile.ZipFile(io.BytesIO(nested_bytes)) as archive:
        members = {
            PurePosixPath(name).name: name for name in archive.namelist()
            if "UCR_Anomaly_FullData/" in name and name.endswith(".txt")
        }
        for name in sorted(names):
            stem = Path(name).stem
            train_end, event_start, event_end = map(int, stem.rsplit("_", 3)[-3:])
            x = np.loadtxt(io.BytesIO(archive.read(members[name])), dtype=np.float64)
            y = np.zeros(len(x), dtype=bool)
            y[event_start:event_end] = True
            out[name] = (x, y)
    return out


def runs(y: np.ndarray) -> list[tuple[int, int]]:
    edges = np.diff(np.r_[False, y, False].astype(np.int8))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def plot_sample(frame: pd.DataFrame, records: dict, out_path: Path, title: str) -> None:
    cols, rows = 4, int(np.ceil(len(frame) / 4))
    fig, axes = plt.subplots(rows, cols, figsize=(16, rows * 3.0), squeeze=False)
    for ax, row in zip(axes.ravel(), frame.itertuples(index=False)):
        x, y = records[row.source_file]
        train_end = min(int(row.train_end), len(x))
        # Draw a min/max envelope for long signals so isolated spikes survive
        # decimation; short signals are plotted at native sampling resolution.
        if len(x) > 6000:
            n_bins = 3000
            edges = np.linspace(0, len(x), n_bins + 1, dtype=int)
            lo = np.array([np.min(x[a:b]) for a, b in zip(edges[:-1], edges[1:])])
            hi = np.array([np.max(x[a:b]) for a, b in zip(edges[:-1], edges[1:])])
            center = (edges[:-1] + edges[1:] - 1) / 2
            ax.vlines(center, lo, hi, color="#315b86", linewidth=0.35, alpha=0.8)
        else:
            ax.plot(np.arange(len(x)), x, color="#315b86", linewidth=0.55)
        for start, end in runs(y):
            ax.axvspan(start, end, color="#d84a4a", alpha=0.18, linewidth=0)
        ax.axvline(train_end, color="#b17a00", linestyle="--", linewidth=0.65)
        ax.set_title(
            f"{row.group_family} | T={len(x):,} | events={len(runs(y))}"
            f" | labeled={int(y.sum()):,}",
            fontsize=8,
        )
        ax.set_xlim(0, len(x))
        ax.tick_params(labelsize=6)
        ax.grid(alpha=0.15, linewidth=0.35)
    for ax in axes.ravel()[len(frame):]:
        ax.axis("off")
    fig.suptitle(
        f"{title}: red=archive anomaly label, orange=train_end; sampled by DEV-A source group",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    tsb, ucr = select_rows()
    tsb_records = read_tsb(set(tsb["source_file"]))
    ucr_records = read_ucr(set(ucr["source_file"]))
    for frame, records, prefix, title in (
        (tsb, tsb_records, "tsb", "TSB-AD-U"),
        (ucr, ucr_records, "ucr", "UCR Archive 2021"),
    ):
        for begin in range(0, len(frame), 12):
            chunk = frame.iloc[begin:begin + 12]
            plot_sample(
                chunk,
                records,
                out_dir / f"dev_a_waveforms_{prefix}_{begin // 12 + 1}.png",
                title,
            )
    print(f"TSB sampled={len(tsb)} groups={tsb.group_id.nunique()}")
    print(f"UCR sampled={len(ucr)} groups={ucr.group_id.nunique()}")
    print("TSB sample:\n" + tsb[["source_file", "group_id", "group_family"]].to_string(index=False))
    print("UCR sample:\n" + ucr[["source_file", "group_id"]].to_string(index=False))


if __name__ == "__main__":
    main()

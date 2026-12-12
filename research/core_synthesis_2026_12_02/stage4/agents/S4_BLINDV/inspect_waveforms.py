#!/usr/bin/env python3
"""Plot selected DEV-A waveforms and labels before inspecting detector scores."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def record_path(data_dir: Path, series_id: str) -> Path:
    return data_dir / f"{hashlib.sha256(series_id.encode()).hexdigest()[:24]}.npz"


def event_intervals(label: np.ndarray) -> list[tuple[int, int]]:
    edges = np.diff(np.r_[False, np.asarray(label, dtype=bool), False].astype(np.int8))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def short_name(row) -> str:
    name = str(row.id).split("::", 1)[-1]
    if len(name) > 44:
        return name[:41] + "..."
    return name


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    selection = pd.read_csv(args.selection)
    if len(selection) != selection.group_id.nunique() or not selection.split.eq("DEV-A").all():
        raise ValueError("selection must be group-disjoint and contain DEV-A only")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    thumbs: list[tuple[np.ndarray, str]] = []
    for row in selection.itertuples(index=False):
        path = record_path(args.data_dir, str(row.id))
        with np.load(path, allow_pickle=False) as rec:
            if str(rec["id"].item()) != row.id:
                raise ValueError(f"record ID mismatch: {path}")
            x = np.asarray(rec["x"], dtype=np.float64)
            label = np.asarray(rec["label"], dtype=bool)
            raw_sha = str(rec["sha256"].item())
        if len(x) != int(row.T) or raw_sha != row.sha256 or len(label) != len(x):
            raise ValueError(f"manifest integrity mismatch: {row.id}")
        intervals = event_intervals(label)

        fig, (ax, ax_lab) = plt.subplots(
            2, 1, figsize=(12, 4.4), sharex=True, height_ratios=[3.3, 0.55],
            constrained_layout=True,
        )
        t = np.arange(len(x))
        ax.plot(t, x, color="#263746", linewidth=0.65)
        for a, b in intervals:
            ax.axvspan(a, max(a + 1, b), color="#e44747", alpha=0.20, linewidth=0)
        ax.set_ylabel("raw value")
        ax.set_title(
            f"{row.id} | {row.group_family} | T={len(x):,} | "
            f"events={len(intervals)} | event points={int(label.sum()):,}",
            fontsize=9,
        )
        ax.grid(alpha=0.2)
        ax_lab.fill_between(t, 0, label.astype(float), step="post", color="#d33636")
        ax_lab.set_ylim(-0.05, 1.05)
        ax_lab.set_ylabel("label", fontsize=8)
        ax_lab.set_xlabel("time index")
        ax_lab.grid(alpha=0.15)
        fig.savefig(args.out_dir / f"{hashlib.sha256(row.id.encode()).hexdigest()[:12]}.png",
                    dpi=120)
        thumb = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        thumbs.append((thumb, short_name(row)))
        plt.close(fig)

    cols, rows = 3, int(np.ceil(len(thumbs) / 3))
    fig, axes = plt.subplots(rows, cols, figsize=(18, 3.2 * rows))
    axes = np.asarray(axes).reshape(-1)
    for ax, (image, name) in zip(axes, thumbs):
        ax.imshow(image)
        ax.set_title(name, fontsize=8)
        ax.axis("off")
    for ax in axes[len(thumbs):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(args.out_dir / "contact_sheet.png", dpi=100)
    plt.close(fig)
    print(f"plotted {len(thumbs)} DEV-A series to {args.out_dir}")


if __name__ == "__main__":
    main()

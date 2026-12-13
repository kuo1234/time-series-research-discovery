#!/usr/bin/env python3
"""Render candidate visual encodings around DEV-A annotated events (no model)."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import blind_experiment as blind


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--upstream-src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ids", nargs="*", default=[
        "UCR2021::024_UCR_Anomaly_DISTORTEDInternalBleeding10_3200_4526_4556",
        "TSBADU::669_YAHOO_id_119_WebService_tr_500_1st_21",
        "TSBADU::811_Exathlon_id_2_Facility_tr_10766_1st_12590",
    ])
    args = ap.parse_args()
    selection = __import__("pandas").read_csv(args.selection)
    allowed = set(selection.loc[selection.split.eq("DEV-A"), "id"].astype(str))
    if not set(args.ids).issubset(allowed):
        raise ValueError("preview IDs must belong to the frozen DEV-A selection")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.upstream_src.resolve()))
    from preprocessing.preprocess import preprocess_time_series
    from preprocessing.draw_image import draw_image
    import s4_vit4ts as vt

    fig, axes = plt.subplots(len(args.ids), 3, figsize=(13, 3.6 * len(args.ids)))
    axes = np.asarray(axes).reshape(len(args.ids), 3)
    for ri, sid in enumerate(args.ids):
        data_file = args.data_dir / f"{hashlib.sha256(sid.encode()).hexdigest()[:24]}.npz"
        with np.load(data_file, allow_pickle=False) as rec:
            x = np.asarray(rec["x"], dtype=np.float64)
            label = np.asarray(rec["label"], dtype=bool)
        intervals = blind.np.diff(np.r_[False, label, False].astype(np.int8))
        event_starts = np.flatnonzero(intervals == 1)
        event_ends = np.flatnonzero(intervals == -1)
        if not len(event_starts):
            raise ValueError(f"no annotated event in {sid}")
        event_start = int(event_starts[0])
        starts = np.arange(0, len(x) - blind.W + 1, blind.STEP, dtype=np.int64)
        view_index = int(np.argmin(np.abs(starts - max(0, event_start - 120))))
        with tempfile.TemporaryDirectory(prefix="preview-", dir=args.out.parent) as tmp:
            _, line = vt.render_views(
                x, preprocess_time_series, draw_image, 2.0, Path(tmp) / "line"
            )
            _, rgb = blind.render_rgb_level_slope_curvature(
                x, preprocess_time_series, draw_image, 2.0
            )
            _, recurrence = blind.render_recurrence(x, preprocess_time_series)
            images = [
                np.array(line[view_index], copy=True),
                np.array(rgb[view_index], copy=True),
                np.array(recurrence[view_index], copy=True),
            ]
        for ci, (image, title) in enumerate(zip(images, ("upstream line", "RGB level/slope/curvature",
                                                           "recurrence ε=0.10"))):
            axes[ri, ci].imshow(np.transpose(image, (1, 2, 0)), vmin=0, vmax=1)
            axes[ri, ci].set_title(title, fontsize=9)
            axes[ri, ci].axis("off")
        axes[ri, 0].set_ylabel(
            f"{sid.split('::', 1)[-1][:42]}\nlabel interval [{event_start},"
            f"{int(event_ends[0])}); window start={int(starts[view_index])}",
            fontsize=8,
        )
    fig.tight_layout()
    fig.savefig(args.out, dpi=130)
    plt.close(fig)
    print(json.dumps({"out": str(args.out), "ids": args.ids}, sort_keys=True))


if __name__ == "__main__":
    main()

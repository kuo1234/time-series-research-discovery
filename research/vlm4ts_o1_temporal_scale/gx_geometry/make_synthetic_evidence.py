"""Reproduce geometry-only CPU evidence; no data loader, scorer or model exists."""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import pathlib
import platform
from xml.sax.saxutils import escape

import matplotlib
import numpy as np
import PIL
from PIL import Image

from .geometry import GX_FULL_240, GX_PAD_28, GX_PARTIAL_120, project_pixel_scores
from .renderer import render_window, canvas_background

VARIANTS = [(GX_FULL_240, "CENTER"), (GX_PAD_28, "LEFT"), (GX_PAD_28, "CENTER"),
            (GX_PAD_28, "RIGHT"), (GX_PARTIAL_120, "CENTER")]


def synthetic_windows() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(35)
    spike = np.full(28, 0.3); spike[14] = 0.9
    boundary = np.full(28, 0.3); boundary[[0, -1]] = 0.9
    plateau = np.full(28, 0.25); plateau[5:23] = 0.7
    return {"constant": np.full(28, 0.4), "small_amplitude": 0.4 + np.linspace(0, 0.0001, 28),
            "single_spike": spike, "linear_slope": np.linspace(0.2, 0.8, 28),
            "boundary_points": boundary, "time_reversal": np.linspace(0.8, 0.2, 28),
            "long_plateau": plateau, "seed35_numeric": rng.uniform(0.2, 0.8, 28)}


def generate(out: pathlib.Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    fixtures = synthetic_windows()
    (out / "synthetic_windows.json").write_text(json.dumps({k: v.tolist() for k, v in fixtures.items()}, indent=2) + "\n")
    rows = []
    images = {}
    background = canvas_background()
    for name, values in fixtures.items():
        for mode, placement in VARIANTS:
            rendered = render_window(values, mode=mode, placement=placement)
            mapping = rendered.mapping
            valid = mapping.valid_pixel_columns
            # Algebraic fixture: score at each supported pixel = represented
            # source-time coordinate. This is NOT a learned anomaly score.
            ramp = mapping.pixel_to_original_time
            projection = project_pixel_scores(ramp, valid, mapping)
            error = float(np.max(np.abs(projection.values - np.arange(28))))
            patch_columns = sorted(set((np.flatnonzero(valid) // 16).tolist()))
            same_blank = np.array_equal(rendered.image_rgb[:, ~valid], background[:, ~valid])
            assert same_blank and projection.observed_mask.all()
            rows.append({"fixture": name, "mode": mode, "placement": placement,
                         "shape": list(rendered.image_rgb.shape), "dtype": str(rendered.image_rgb.dtype),
                         "input_sha256": hashlib.sha256(values.astype('<f8').tobytes()).hexdigest(),
                         "rgb_sha256": hashlib.sha256(rendered.image_rgb.tobytes()).hexdigest(),
                         "roi_edges": [mapping.pixel_left, mapping.pixel_right],
                         "point_edges": [float(mapping.raw_point_x[0]), float(mapping.raw_point_x[-1])],
                         "pixels_per_raw_gap": mapping.x_pixels_per_sample,
                         "valid_pixel_columns": int(valid.sum()), "patch_grid_columns": patch_columns,
                         "observed_original_indices": np.flatnonzero(projection.observed_mask).tolist(),
                         "blank_equals_shared_background": same_blank, "ramp_max_abs_time_error": error})
            if name in ("single_spike", "long_plateau"):
                images[name, mode, placement] = rendered.image_rgb
    report = {"status": "CPU_SYNTHETIC_GEOMETRY_ONLY", "private_reads": 0, "model_forwards": 0,
              "new_image_encodes": 0, "anomaly_GT": "ABSENT", "geometry_risk": "PAD_OOD_RISK",
              "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                          "matplotlib": matplotlib.__version__, "Pillow": PIL.__version__, "backend": matplotlib.get_backend()},
              "pixel_center": "j+0.5", "full_endpoint_reconstruction": "nearest valid edge within0.5px",
              "rows": rows}
    (out / "geometry_evidence.json").write_text(json.dumps(report, indent=2) + "\n")
    table = ["# Synthetic valid-support table", "", "Eight synthetic numeric windows; no event truth or model scores. Every variant receives identical28 values for each fixture.", "",
             "| Mode | Placement | ROI edges | Vertex endpoints | Valid columns | Grid columns touched | Observed source points | Ramp error (source points) |",
             "|---|---|---|---|---:|---:|---:|---:|"]
    for row in rows[:len(VARIANTS)]:
        table.append(f"| {row['mode']} | {row['placement']} | {row['roi_edges']} | {row['point_edges']} | {row['valid_pixel_columns']} | {len(row['patch_grid_columns'])} | {len(row['observed_original_indices'])} | {row['ramp_max_abs_time_error']:.8f} |")
    table += ["", "Pixel columns outside the ROI are unsupported (NaN time), even where the common axes frame is visible. Patch-grid occupancy is a rectangle-intersection count, not an effective receptive-field or semantic-observability guarantee.",
              "FULL is source-pixel-parity checked separately in test_renderer.py; FULL's declared endpoint rule bounds ramp error by0.05625 source points. PAD/PARTIAL ramp roundtrips are exact to floating-point tolerance.",
              "8 fixtures×5 variants=40 rendered images are checked; only10 are embedded in the SVG gallery. No standalone PNG assets are committed."]
    (out / "VALID_SUPPORT_TABLE.md").write_text("\n".join(table) + "\n")
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1320" height="620" viewBox="0 0 1320 620">', '<rect width="1320" height="620" fill="#eef2f6"/>',
           '<text x="20" y="28" font-family="sans-serif" font-size="19">GX synthetic rendering — same global Y / same28 values per row; no model or GT</text>']
    for r, name in enumerate(("single_spike", "long_plateau")):
        for c, (mode, placement) in enumerate(VARIANTS):
            image = Image.fromarray(images[name, mode, placement]); b = io.BytesIO(); image.save(b, format="PNG")
            x, y = 15 + c * 262, 72 + r * 278
            svg += [f'<text x="{x}" y="{y-28}" font-family="sans-serif" font-size="11">{escape(name)}</text>',
                    f'<text x="{x}" y="{y-12}" font-family="sans-serif" font-size="11">{escape(mode+" "+placement)}</text>',
                    f'<image x="{x}" y="{y}" width="240" height="240" href="data:image/png;base64,{base64.b64encode(b.getvalue()).decode()}"/>']
    svg += ['<text x="20" y="605" font-family="sans-serif" font-size="12">White padding + shared axes frame stays visible to ViT. Invalid temporal support does not erase model attention.</text>', '</svg>']
    (out / "synthetic_gallery.svg").write_text("\n".join(svg) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path(__file__).parent / "evidence")
    args = parser.parse_args()
    report = generate(args.out)
    print(json.dumps({"status": report["status"], "rendered_images": len(report["rows"]), "model_forwards": 0, "out": str(args.out)}))


if __name__ == "__main__":
    main()

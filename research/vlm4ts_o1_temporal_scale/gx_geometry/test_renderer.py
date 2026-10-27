from __future__ import annotations

import ast
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import types

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np
import pytest
from PIL import Image

from gx_geometry.geometry import GX_FULL_240, GX_PAD_28, GX_PARTIAL_120
from gx_geometry.renderer import canvas_background, render_window


HERE = Path(__file__).resolve().parent
SOURCE_DIR = HERE / "sources"
PINNED_SOURCE = None  # Optional external public source, verified below.
SOURCE_MANIFEST = SOURCE_DIR / "SOURCE_MANIFEST.json"


def _extract_pinned_draw_image():
    from gx_geometry.p2_readiness import verify_public_checkout
    external = os.environ.get("GX_UPSTREAM_CHECKOUT")
    if not external:
        pytest.skip("optional public checkout absent; historical source parity NOT_ASSESSED")
    root = Path(external)
    blockers = verify_public_checkout(root)
    assert not blockers, blockers
    source_path = root / "src/preprocessing/draw_image.py"
    raw = source_path.read_bytes()
    manifest = json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8"))
    entry = next(item for item in manifest["files"] if item["upstream_path"] == "src/preprocessing/draw_image.py")
    git_blob = b"blob " + str(len(raw)).encode("ascii") + b"\0" + raw
    assert hashlib.sha256(raw).hexdigest() == entry["sha256"]
    assert hashlib.sha1(git_blob).hexdigest() == entry["git_blob_sha1"]
    source = raw.decode("utf-8")
    tree = ast.parse(source, filename=str(source_path))
    function = next(
        node for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "draw_image"
    )
    isolated = ast.Module(body=[function], type_ignores=[])

    class Tensor:
        def __init__(self, chw):
            self.chw = chw
            self.shape = chw.shape

        def cpu(self):
            return self

        def numpy(self):
            return self.chw

    class ToTensor:
        def __call__(self, image):
            values = np.asarray(image, dtype=np.float32) / 255.0
            return Tensor(values.transpose(2, 0, 1))

    environment = {
        "os": os,
        "np": np,
        "plt": plt,
        "Image": Image,
        "transforms": types.SimpleNamespace(ToTensor=ToTensor),
        "BytesIO": BytesIO,
    }
    exec(compile(isolated, str(source_path), "exec"), environment)
    return environment["draw_image"]


@pytest.mark.parametrize("fixture", [
    "constant", "small_amplitude", "single_spike", "linear_slope",
    "boundary_points", "time_reversal", "long_plateau", "seed35_numeric",
])
def test_full_renderer_matches_pinned_upstream_draw_image_pixels(tmp_path, fixture):
    from gx_geometry.make_synthetic_evidence import synthetic_windows
    source_draw = _extract_pinned_draw_image()
    values = synthetic_windows()[fixture]
    full = render_window(values, mode=GX_FULL_240)
    with matplotlib.rc_context(matplotlib.rcParamsDefault):
        chw, mask = source_draw(
            "synthetic-source-parity",
            str(tmp_path),
            values,
            np.arange(28, dtype=np.float64),
            anomaly_intervals=None,
            save_image=False,
            image_size=(240, 240),
            dpi=100,
            plot_params=("-", 1, "*", 0.1, "black", (0, 1)),
            transform_type="line",
        )
    reference = np.rint(np.transpose(chw, (1, 2, 0)) * 255).astype(np.uint8)
    assert mask.shape == (240, 240)
    assert np.array_equal(reference, full.image_rgb)


@pytest.mark.parametrize(
    "mode,placement",
    [
        (GX_FULL_240, "CENTER"),
        (GX_PAD_28, "CENTER"),
        (GX_PARTIAL_120, "CENTER"),
    ],
)
def test_render_and_background_reset_ambient_matplotlib_layout_and_spine_settings(mode, placement):
    values = np.linspace(0.1, 0.9, 28)
    baseline = render_window(values, mode=mode, placement=placement)
    baseline_background = canvas_background()
    hostile = {
        "figure.autolayout": True,
        "figure.constrained_layout.use": True,
        "savefig.bbox": "tight",
        "axes.linewidth": 8.0,
        "axes.spines.left": False,
        "axes.spines.top": False,
        "axes.grid": True,
        "lines.antialiased": False,
    }
    with matplotlib.rc_context(hostile):
        changed = render_window(values, mode=mode, placement=placement)
        changed_background = canvas_background()
    assert np.array_equal(changed.image_rgb, baseline.image_rgb)
    assert np.array_equal(changed_background, baseline_background)


@pytest.mark.parametrize(
    "mode,placement,roi_width",
    [
        (GX_FULL_240, "CENTER", 240),
        *((GX_PAD_28, side, 28) for side in ("LEFT", "CENTER", "RIGHT")),
        (GX_PARTIAL_120, "CENTER", 120),
    ],
)
def test_renderer_canvas_support_and_padding_pixels(mode, placement, roi_width):
    values = np.linspace(0.05, 0.95, 28)
    rendered = render_window(values, mode=mode, placement=placement)
    mapping = rendered.mapping
    assert rendered.image_rgb.shape == (240, 240, 3)
    assert rendered.image_rgb.dtype == np.uint8
    assert mapping.valid_pixel_columns.sum() == roi_width
    assert np.array_equal(
        rendered.image_rgb[:, ~mapping.valid_pixel_columns],
        canvas_background()[:, ~mapping.valid_pixel_columns],
    )
    assert np.any(rendered.image_rgb[:, mapping.valid_pixel_columns] != 255)


@pytest.mark.parametrize(
    "values",
    [
        np.full(28, 0.5),
        0.5 + np.linspace(-1e-4, 1e-4, 28),
        np.eye(1, 28, 13, dtype=np.float64).ravel() * 0.9 + 0.05,
        np.linspace(0, 1, 28),
        np.linspace(1, 0, 28),
        np.r_[np.full(14, 0.2), np.full(14, 0.8)],
        np.r_[np.zeros(27), 1.0],
        np.r_[1.0, np.zeros(27)],
    ],
)
def test_extreme_geometric_fixtures_render_deterministically(values):
    for mode, placement in (
        (GX_FULL_240, "CENTER"),
        (GX_PAD_28, "LEFT"),
        (GX_PAD_28, "CENTER"),
        (GX_PAD_28, "RIGHT"),
        (GX_PARTIAL_120, "CENTER"),
    ):
        first = render_window(values, mode=mode, placement=placement)
        second = render_window(values, mode=mode, placement=placement)
        assert np.array_equal(first.image_rgb, second.image_rgb)
        assert np.all(np.isfinite(first.mapping.pixel_to_original_time[first.mapping.valid_pixel_columns]))
        assert np.isnan(first.mapping.pixel_to_original_time[~first.mapping.valid_pixel_columns]).all()


@pytest.mark.parametrize(
    "mode,placement",
    [
        (GX_FULL_240, "CENTER"),
        *((GX_PAD_28, side) for side in ("LEFT", "CENTER", "RIGHT")),
        (GX_PARTIAL_120, "CENTER"),
    ],
)
def test_rasterized_single_point_vertex_tracks_analytic_mapping(mode, placement):
    location = 13
    baseline = np.full(28, 0.5, dtype=np.float64)
    impulse = baseline.copy()
    impulse[location] = 0.9
    flat = render_window(baseline, mode=mode, placement=placement).image_rgb.astype(np.int16)
    marked = render_window(impulse, mode=mode, placement=placement).image_rgb.astype(np.int16)
    changed = np.abs(flat - marked).max(axis=2).sum(axis=0)
    measured = float(np.dot(changed, np.arange(240) + 0.5) / changed.sum())
    mapping = render_window(impulse, mode=mode, placement=placement).mapping
    expected = mapping.raw_index_to_pixel(location)
    # Segment antialiasing affects both neighboring intervals. A generous
    # 35% of one data-point gap remains less than half the FULL point spacing.
    assert abs(measured - expected) <= 0.35 * mapping.x_pixels_per_sample


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros(27),
        np.zeros((28, 1)),
        np.r_[np.zeros(27), np.nan],
        np.r_[np.zeros(27), np.inf],
        np.r_[np.zeros(27), -1.0],
        np.r_[np.zeros(27), 1.01],
    ],
)
def test_renderer_rejects_wrong_shape_nonfinite_and_non_global_y_scale(bad):
    with pytest.raises(ValueError):
        render_window(bad)



@pytest.mark.parametrize("field", ["labels", "anomaly_intervals", "targets"])
def test_renderer_rejects_label_like_metadata(field):
    # Opaque sentinel only: no invented anomaly/event truth fixture.
    with pytest.raises(TypeError):
        render_window(np.full(28, 0.4), **{field: object()})

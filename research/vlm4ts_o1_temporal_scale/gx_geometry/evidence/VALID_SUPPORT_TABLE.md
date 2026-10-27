# Synthetic valid-support table

Eight synthetic numeric windows; no event truth or model scores. Every variant receives identical28 values for each fixture.

| Mode | Placement | ROI edges | Vertex endpoints | Valid columns | Grid columns touched | Observed source points | Ramp error (source points) |
|---|---|---|---|---:|---:|---:|---:|
| GX-FULL-240 | CENTER | [0.0, 240.0] | [0.0, 240.0] | 240 | 15 | 28 | 0.05625000 |
| GX-PAD-28 | LEFT | [0.0, 28.0] | [0.5, 27.5] | 28 | 2 | 28 | 0.00000000 |
| GX-PAD-28 | CENTER | [106.0, 134.0] | [106.5, 133.5] | 28 | 3 | 28 | 0.00000000 |
| GX-PAD-28 | RIGHT | [212.0, 240.0] | [212.5, 239.5] | 28 | 2 | 28 | 0.00000000 |
| GX-PARTIAL-120-CENTER | CENTER | [60.0, 180.0] | [60.5, 179.5] | 120 | 9 | 28 | 0.00000000 |

Pixel columns outside the ROI are unsupported (NaN time), even where the common axes frame is visible. Patch-grid occupancy is a rectangle-intersection count, not an effective receptive-field or semantic-observability guarantee.
FULL is source-pixel-parity checked separately in test_renderer.py; FULL's declared endpoint rule bounds ramp error by0.05625 source points. PAD/PARTIAL ramp roundtrips are exact to floating-point tolerance.
8 fixtures×5 variants=40 rendered images are checked; only10 are embedded in the SVG gallery. No standalone PNG assets are committed.

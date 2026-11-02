# O1-GX：X geometry / supported time mapping

**P0/P1 CPU-only delivery; metadata-only readiness amendment.** New independent work from `bbff185a5a1d608f23f5fef0464c48cd4ba84874`, [Issue35](https://github.com/kuo1234/time-series-research-discovery/issues/35). No encoder, model scoring runner, data loader, GT interface, grant or claim. [Current readiness report](GX_P2_READINESS.md): **BLOCKED_PROVENANCE**, not execution-ready. `GX_P2_MATRIX.json` fixes the198-image/144-pair job plan; missing real source receipts are not filled with synthetic hashes. Historical H5 remains unchanged.

Same28 globally normalized values, fixed Y(0,1), 240×240 RGB, black line1/star0.1, Agg/dpi100. FULL is pixel-identical to the pinned source renderer under the recorded CPU runtime. PAD28 and PARTIAL120 use explicit temporal ROIs, a shared axes/background frame, and no implicit per-window normalization. Ambient Matplotlib layout/spine settings are reset to fixed defaults so they cannot silently move axes or change the image. Pixel support fixes downstream geometry; it does not remove padding from Transformer attention.

![X/Y/patch/time dataflow](mapping_dataflow.svg)

## Run only the synthetic CPU checks

From the repository root, use Python3.14 (verification used3.14.6) in a separate environment:

```sh
python3 -m venv /tmp/gx-cpu
/tmp/gx-cpu/bin/python -m pip install -r research/vlm4ts_o1_temporal_scale/gx_geometry/requirements-cpu.lock.txt
/tmp/gx-cpu/bin/python -m pytest -q research/vlm4ts_o1_temporal_scale/gx_geometry
/tmp/gx-cpu/bin/python -m research.vlm4ts_o1_temporal_scale.gx_geometry.make_synthetic_evidence --out /tmp/gx-evidence
```

Only local numeric fixtures are used; no download of model/data or remote host connection is required by these commands. `requirements-cpu.txt` lists compatible runtime dependencies; the lock records this verification environment including pytest. Different Matplotlib/platforms can rasterize differently, so don't claim historical cache identity from a same-environment renderer parity test. The five upstream source copies have been removed; optional historical-renderer parity requires `GX_UPSTREAM_CHECKOUT=/path/to/public/checkout` (all five source hashes verified before AST extraction). Without it eight parity cases explicitly skip; no model imports or automatic source downloads occur.

## API and validity

```python
from research.vlm4ts_o1_temporal_scale.gx_geometry import (
    render_window, project_pixel_scores, aggregate_time_windows,
    reduce_score_map,
)
# x is exactly28 finite values on the existing global[0,1] scale.
r = render_window(x, mode="GX-PAD-28", placement="CENTER", window_start=70)
m = r.mapping
# Synthetic coordinate ramp, NOT a learned score:
p = project_pixel_scores(m.pixel_to_original_time, m.valid_pixel_columns, m)
assert p.observed_mask.all() and p.values.shape == (28,)
```

`mapping.window_indices` names the28 original indices; `pixel_to_original_time` is NaN for invalid columns. `observed_time_mask` on the rendering mapping means all28 input vertices were represented; the projection's `observed_mask` separately records whether supplied score support actually allowed reconstruction. `reduce_score_map` accepts only explicitly supported finite entries and leaves unsupported columns missing before row-top25%. Any future branch structural validity must be intersected first. `aggregate_time_windows` merges supported values directly at original indices, sorts contributions for deterministic means, rejects mixed mode/placement, and leaves holes/tails NaN. No padding becomes a normal score or a new source observation.

Three prescribed modes: `GX-FULL-240`; `GX-PAD-28` with LEFT/CENTER/RIGHT; `GX-PARTIAL-120-CENTER`. [Source audit](GX_SOURCE_GEOMETRY_AUDIT.md) gives the formulas and FULL half-pixel endpoint bound0.05625 source points. [Support table](evidence/VALID_SUPPORT_TABLE.md) records valid columns240/28/120 and exact patch-grid occupancy15/(2,3,2)/9.

![Synthetic geometry examples](evidence/synthetic_gallery.svg)

## Review boundaries

[GX_REVIEW.md](GX_REVIEW.md) separates verified engineering corrections from `PAD_OOD_RISK` and unmeasured score sensitivity. [GX_EXPERIMENT_PROTOCOL.md](GX_EXPERIMENT_PROTOCOL.md) is a **non-executable P2 draft**, proposing198 image encodes and a15-minute GPU-forward cap only after independent source/data/seal review and explicit owner approval. Data hashes/provenance remain unresolved; no score, rank, feature drift or detection-quality result exists here. No percentage can uniquely divide “real signal” and rendering geometry.

The committed source/evidence manifest is P0/P1 only. Publication is a Draft PR; keep Issue35 open and STOP. Do not use the prior H5 Recovery grant/claim for GX or overwrite any H4/H5 artifacts.

## Metadata-only P2 readiness (no forward)

```sh
/tmp/gx-cpu/bin/python -m research.vlm4ts_o1_temporal_scale.gx_geometry.p2_readiness \
  --metadata research/vlm4ts_o1_temporal_scale/gx_geometry/GX_P2_PENDING_METADATA.json \
  --public-checkout /path/to/public/checkout --out /tmp/gx-readiness-new.json
```

Expected exit4 with `BLOCKED_PROVENANCE` for the committed pending receipts. Source-checkout input reads only five public source files; metadata checks never open the data/checkpoint/embedding subjects. Reports are exclusive-write and never overwrite prior failure/stop records. Consistent synthetic receipts return only `METADATA_CONSISTENT_ONLY`, always underlying-bytes-verified=false and execution-authorized=false. The new readiness seal supersedes the old current-tree source-fixture seal; the accepted old seal remains unchanged in Git history. No grant/claim or model execution is available in this CLI.

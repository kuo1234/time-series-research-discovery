# GX Source & Geometry Audit — P0/P1 only

2026-10-27 · [Issue35](https://github.com/kuo1234/time-series-research-discovery/issues/35) · base `bbff185a5a1d608f23f5fef0464c48cd4ba84874` · upstream `0be0fc57112debc488b646202884547465d4a0fa`.

**Verified engineering issue, untested model hypothesis.** Window-to-pixel geometry and historical stitch/time geometry differ. A correct supported projector is necessary for a new experiment, but does not establish that stretching caused H5's zero verified components or that padding improves detection. H5 remains `H5_NO_INCREMENT / LABELS_NOT_READ / QUALITY_NOT_ASSESSED`. This branch changes no historical code/result/seal/claim.

## Pinned source facts

Five public source files are identified by exact paths, Git blob SHA1/SHA256, byte counts and attributed permalinks in [sources](sources/SOURCE_MANIFEST.json). The readiness amendment removes the original verbatim copies; see [attribution](sources/ATTRIBUTION.md). Optional parity verifies an external public checkout, extracts only the original `draw_image` function AST and uses a NumPy conversion stub, no anomaly intervals or Torch/torchvision. Eight source-parity cases skip if that checkout is absent; the accepted c8b9571 result remains historical evidence, not a skipped-test pass.

| Stage | Source and lines at fixed upstream SHA | Meaning |
|---|---|---|
| Global normalization | [preprocess.py L37](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/preprocessing/preprocess.py#L37), L179–188 | linear detrend then min/max over entire series before windowing; standardization sets Y=(0,1); count indices by default |
| Render configuration | [preprocess.py L289](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/preprocessing/preprocess.py#L289), L194–206 | CLI240×240,dpi100,black '-',linewidth1,star marker0.1; stride=int(window/4) |
| Draw transform | [draw_image.py L111](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/preprocessing/draw_image.py#L111), L135–151 | supplied X,Y, fixed Y limits; no ticks; axes flush to canvas; margins0; save PNG pad_inches0. No explicit xlim/backend/rc pin in original |
| Encoder | [vision_inference_subproc.py L19](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/models/vision_inference_subproc.py#L19), L64–85; [model_utils.py L16](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/models/model_utils.py#L16) | CLIP_AD ViT-B-16-plus-240,patch16,15×15; Large/Mid/Patch are spatial branches, not temporal w240/w28 |
| Frozen scores | [vision_inference_subproc.py L68](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/models/vision_inference_subproc.py#L68), L77–85 | few_shot, harmonic maps, raw spatial fusion then nan_to_num, bilinear. The known harmonic idx+1 defect is preserved, with H5 recovery support semantics |
| Column reduction and stitch | [model_utils.py L266](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/models/model_utils.py#L266), L293–340 | top ceil(H*.25) rows per image column; then stitch width240 with step60 irrespective of raw window size |
| Historical time alignment | [evaluation_utils.py L133](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/evaluation/evaluation_utils.py#L133), L157–178 | rescale the stitched pixel lattice to w+(N−1)s; original upstream extrapolates tail; no padding support |

ViT4TS denotes the stage-one visual scorer of the VLM4TS repository; no Stage2 language model is involved. The original inference entry also accesses GT-shaped dataset fields, so it is unsuitable as an unmodified future label-free GX runner. This delivery imports none of it.

## Explicit coordinates and original mismatch

Pixel column j occupies [j,j+1); center c=j+0.5. In our pinned Agg runtime, full axes span continuous X edges0..240. With zero margins, w28 data endpoints map to0 and240, giving240/27=8.888889 px per raw gap. Raster columns only range0..239, so a raster-centroid estimate such as239/27≈8.85 is a different quantity; do not mix edge transforms, pixel centers and measured antialiased vertex centroids.

Historical step60 corresponds to raw stride7, so between-window scale60/7≈8.571429 differs from the within-window scale240/27. For w240, corresponding scales are240/239≈1.004184 and60/60=1. Source establishes this mismatch; old G1 sampled parity tests establish only tolerance on their tested probes, not exact equivalence or model harm. See unchanged [G1 mapper](../g1/g1_mapping_parity.py), [G1 controlled matrix](../G1_CONTROLLED_MATRIX.md), [P0](../g2/g2_p0_harness.py) and [H4 mapper](../h4/h4_cpu_harness.py). H4/H5 explicitly preserve unsupported tails but retain the fixed240/60 pixel lattice. They are not reused for GX padding.

GX-FULL retains original source renderer pixels in the fixed local runtime but uses the new explicit time projector. Thus **engineering projection correction** and **renderer geometry intervention** are separate. A future score contrast must run every arm through the same new projector and retain old projector output only as a named historical diagnostic.

## Forward and inverse maps

Let a be absolute source-window start and i∈[0,27]. FULL: x(i)=240i/27, ROI[0,240). PAD width28 and PARTIAL width120: choose integer left L (CENTER=(240−width)/2), x(i)=L+0.5+i(width−1)/27, ROI[L,L+width). Every renderer retains the same fixed axes frame; padding is the shared empty-axis canvas (white plus that common frame), not a renderer-specific removal of borders. For valid pixel center c, t(c)=a+(c−x(0))/scale; padding has t=NaN, valid=false. PAD-CENTER vertices106.5..133.5, so it is exactly1px per raw gap; PARTIAL vertices60.5..179.5 have119/27≈4.407407px per gap. These are prespecified operations, not tuned optimal widths.

`geometry.py::make_mapping` exposes every valid column, absolute time coordinate and all28 source indices. A 2D valid-pixel mask is the column mask broadcast over rows, further intersected with any structural branch support if future scoring provides it. Validity means the temporal plot region, not a claim that every white pixel inside that region is an observed Y value.

`project_pixel_scores` samples at each x(i) only from valid adjacent pixel centers; invalid holes cannot be bridged. FULL's two vertices lie half a pixel outside the first/last pixel centers, so an explicitly bounded half-pixel nearest-edge extension is used; its affine-ramp time error is at most27/480=0.05625 source points. PAD/PARTIAL point vertices lie within their supported centers. This endpoint rule is a declared reconstruction approximation, not new observed time samples. Projection returns exactly28 values plus actual scored-support mask; missing points stay NaN.

`aggregate_time_windows` averages contributions on absolute original time indices after each window's own projection. Inputs are sorted deterministically; overlap is order-independent, invalid samples do not contribute, uncovered tail stays NaN. No240-wide blank lattice is stitched into time. `reduce_score_map` requires supported finite row entries and invalid entries unobserved before top-row reduction; a missing contributor invalidates its column. The future scorer must mask blank columns before this reduction, never insert a zero normal score for padding.

## Patch occupancy and identifiability limits

FULL covers15 patch columns. PAD28 is1.75 patch widths, but LEFT/RIGHT touch2 grid columns while CENTER touches3 (boundaries112,128). PARTIAL120 centered touches9 columns (ROI[60,180) intersects columns3..11). Exact intersections are reported by the synthetic evidence table. Patch receptive regions, overlapping Large/Mid tokens, absolute positions and attention can include blank background even when final pixel projection is masked. Support-aware projection cannot erase those internal effects.

`PAD_OOD_RISK` applies before scoring: a central thin stripe is a substantial input-distribution intervention. PAD score drift would not itself mean preserved real time-series semantics or a worse detector. The alternative is a240-point original-coordinate context view whose central28 vertices stay at106.5..133.5, comparing genuine ±106-point context against blank background; proposal details are in `GX_EXPERIMENT_PROTOCOL.md`.

For fixed normalized signal x, changing renderer g identifies conditional intervention sensitivity S(x,g,M), not a unique percent of score arising from “real signal.” Predeclared signal-order and geometry interventions can support a family-conditional variance summary; large renderer×signal or memory interactions must be reported rather than forced into a geometry%+shape%=100% decomposition.

## Existing evidence reuse

Only committed source and manifest/aggregate metadata were inspected. [H3 inventory](../h3/inventory.json) lists5 cached token files and historical w28 render-array availability, but lacks sufficient per-image renderer/input/environment hashes to certify GX identity. Status for reusable controlled-model artifacts is `NOT_VERIFIED`; no cache/score array payload or private raw series was opened. Historical G1 A3 ΔAUPRC+0.2451, NAB Art−0.0984 and AdEx−0.1633 remain joint changes in window length, X stretching, memory and window count, not X-only effects.

Future reuse requires exact input-window, preprocessing, renderer/environment, RGB, checkpoint/transforms, token geometry and memory provenance. Changing RGB to PAD/PARTIAL requires new encodes. Matched and mixed-renderer memory regimes must be named separately. Current P0/P1 performed zero private scoring/GT/forward/weight loading and offers no model sensitivity or quality result.

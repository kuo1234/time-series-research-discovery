# GX engineering + methods review

Historical P0/P1 report for `c8b9571`. Current readiness/licensing amendment is recorded in `GX_P2_READINESS.md`. Original P0/P1 seal bytes are retained as history; its removed source-fixture pins are not asserted to validate the current tree.

2026-10-27. Decision: **P0/P1 engineering delivery complete; STOP for review.** Geometry support contract is testable; model sensitivity, feature drift, novelty and detection quality are `NOT_ASSESSED`. P2 remains `DRAFT_NOT_AUTHORIZED / NOT_EXECUTABLE`, and PAD carries `PAD_OOD_RISK`.

## Verification evidence

- CPU Python3.14.6,NumPy2.5.4,Matplotlib3.11.2,Pillow13.0.0,pytest9.1.1. Exact environment in `requirements-cpu.lock.txt`; no Torch/CLIP dependency or model weights installed/loaded.
- Final targeted command: `/tmp/o1-gx-cpu-venv/bin/python -m pytest -q research/vlm4ts_o1_temporal_scale/gx_geometry` → **54 passed in1.34s**. Do not run repository-wide research runners to “broaden” these pure geometry checks.
- Eight pure numeric windows cover constant, globally small amplitude, one-point peak, linear slope, source boundaries, reversal, plateau and seed35 values. FULL matches every pinned source RGB pixel for all eight, using the original draw function AST with no module imports/GT. Pixel parity is in this local raster runtime, not a certificate for historical private image bytes.
- Forty renders cover FULL/PAD LEFT/CENTER/RIGHT/PARTIAL. All have240×240 RGB uint8; paired input digests are identical across geometry; maps expose exactly28 original indices and padding has no temporal support. Reconstructing the synthetic coordinate ramp gives maximum error0.05625 source points for the declared FULL half-pixel rule and floating-point-zero error for PAD/PARTIAL. Missing support, all-invalid input, score-map empty rows, nonfinite inputs, wrong shapes/globalY, hostile rc settings and label-like extra keyword fields are rejected or remain unobserved as specified.
- Overlap aggregates source-index means with contributor counts and deterministic ordering, rejects mixed geometry, preserves gaps/tail, and never promotes padding to normal data. No score-map aggregation accepts filled zeros as a substitute for unobserved columns.
- Reproduced all four generated synthetic artifacts in a second output directory byte-for-byte. Two SVGs were rasterized with bundled sharp/librsvg at native1320×620 and1200×760 dimensions and visually checked: all five variants and all dataflow columns visible, labels legible. Only SVGs are committed; preview PNGs stay temporary.
- Verified public source Git blob SHA1/SHA256 manifests. Verified old H5 preparation11pins, runner21pins and recovery44pins remain valid. `git diff bbff185 --name-only` was empty before adding GX, proving no pre-existing tracked file changed; final diff must consist only of `gx_geometry/` additions. No H4/H5 claim, failure, result, upstream implementation, threshold, gate or grant changed.

## Independent challenge and repairs

The independent read-only reviewer found two concrete defects: ambient `figure.autolayout`, spine/linewidth settings could move pixels without changing declared mapping; and an empty-height score map could pass vacuous validity. Both were fixed with full Matplotlib default isolation plus explicit pins, and zero-height/nonfinite-fraction rejection. Reviewer independently ran the final54 tests and four hostile-rc probes, each producing0changed pixels after the fix. The final suite includes eight-fixture source parity and opaque label-field rejection. Final artifact review verified all23 GX pins, four protected historical trees, three H5 seal hashes, both SVG structures and the P0/P1-only boundary; no material findings remained. Source audit also corrected a tempting patch-count shortcut: centered PAD28 touches3 columns, and centered PARTIAL120 touches9 despite widths1.75 and7.5 patch units.

## Self-refutation and what the experiment cannot identify

1. An engineering time-map correction cannot establish a new model method, and no model output is available here. Original G1 ranking differences changed multiple factors. H5's0verified pairs is not attributed to stretching, padding, source NaNs or memory without new evidence.
2. PAD28 leaves a narrow stripe and many background tokens; positional embeddings and attention still see blank space. Lower PAD scores could be feature OOD, not improved fidelity to “true” time-series information. LEFT/CENTER/RIGHT controls and the fixed-central-ROI true-context alternative are essential falsifiers, not optional explanations after seeing scores.
3. A matched-renderer memory contrast changes both query and reference domains. The proposed complete3×3 geometry/reference matrix supports separate mixed-reference and matched-deployment interpretations plus actual interactions. Never call a mixed-renderer deployment fair solely because source M12 indices match.
4. Geometry and shape effects depend on the chosen input and intervention family. This small budget does not fully cross shape with geometry, cannot estimate a unique variance allocation, and cannot return a universal real-signal% vs geometry%. Large interactions must remain interactions.
5. Three exploratory series, four G/M queries each, and smaller secondary subsets cannot deliver a generalization claim. Preserve per-series values, common-support denominators, undefined normalization/CKA/ranks, and series-resampled descriptive intervals. Do not create effective sample size by counting overlapping pixels/tokens as independent.
6. Historical artifacts lack enough rendering/input provenance for controlled reuse now. PAD/PARTIAL need new encodes if P2 is ever approved. Source/data hashes and NAB lawful provenance are not established in this task; the198-image/900s GPU proposal is not executable or a runtime measurement.

The non-executable model proposal has clear stop labels `GX_NO_MECHANISM`, `GX_UNIDENTIFIABLE` or `GEOMETRY_COMPARISON_UNIDENTIFIABLE` and `PAD_OOD_RISK`. Pure CPU correctness does not imply model utility. Keep this PR Draft, Issue35 open, and stop without P2 or any grant/claim.

Whitespace check excludes the five verbatim upstream `.py.txt` fixtures because their original trailing whitespace is part of the verified Git blob bytes. All newly authored files pass `git diff --check`.

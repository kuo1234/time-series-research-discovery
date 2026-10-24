# Phase 0B decision — keep the two hypotheses separate

2026-10-24. [Issue #22 instruction](https://github.com/kuo1234/time-series-research-discovery/issues/22#issuecomment-6381702362).

**Unique Phase 0B gate: `O2B_GO_TO_NATIVE_BASELINE_AUDIT`.** This applies narrowly
to **B, full-pool coverage**, and means only that a minimum native interface/scorer
audit may be **proposed for separate review**. This does not authorize executing
that audit, downloading weights, GPU inference, training, latency sweeps or Phase 1.

**A, compression of already-diverse50, is negative for this snapshot and is
de-prioritized.** Do not replace its 50→40 question with a random50 positive result.
The historical [Draft #23](https://github.com/kuo1234/time-series-research-discovery/pull/23)
remains Draft/unmerged at `078169f0f7f1e68bd26d8f1091d1901d8b326c42` with unique
Phase 0 gate `O2_DATA_OR_BASELINE_BLOCKED`. Its raw evidence and prior #13/#16/#19
verdicts were not modified. Neither gate is a TSAD quality or efficiency PASS.

## Four requested answers

| Question | Answer from this bounded audit | Practical limit |
|---|---|---|
| Can the diverse50 proxy naturally become G<=40? | **NO:** G=50 in all four predeclared rho/cap settings. | Proxy is not the official MLLM4TS selected channel list. No forced merges or dynamic rescue. |
| Can G<=50 show more original channels? | **YES for numerical curve coverage:** primary full-pool partition yields C=200/G=50. Useful nonrepeated task information remains **NOT_PROVEN**. | 150 extra curves versus one representative/group are not 150 new independent signals. Frozen-pair and partition stability differ. |
| Does a genuine smaller encoder Tensor/token route exist? | **YES at the pinned source/config contract:** HF CLIPVisionModel with overridden processor and interpolation, or current OpenCLIP configured resolution/position resize. | No weights/forward/profile; latency, checkpoint feature quality, native scorer/memory compatibility remain unverified. |
| Is there visibility failure? | **YES:** C200 similarity overlay has 3/200 invisible leave-one-out channels at224, 6/200 at168; high crowding and severe vertical quantization. | Positive pixel contribution does not prove recoverable identity/shape. Unsupported SEP_C200/168 is recorded, not fabricated. |

Evidence: [source contract](CLIP_RESOLUTION_AUDIT.md),
[source and split custody](DATA_MANIFEST.md), [full result interpretation](GROUPABILITY_RESULTS.md),
[raw measurements](artifacts/groupability_results.json.gz).

## Why this narrow gate

The owner explicitly allowed B to be evaluated independently from A. Natural
fit-only groups exist in the 321-channel pool; primary frozen coverage groups have
holdout median rho .857, minimum .676, **33/300 pairs below .8** and refit pairset
Jaccard **.103**. These expose instability, not a stable-group acceptance. They
justify at most checking whether a native model could even consume the proposed
layout/size/scoring inputs before considering further research. Random grouping
has comparable or larger marginal raster changes; there is no demonstrated
similarity-specific quality advantage.

For a concrete source-supported candidate, use HF
`openai/clip-vit-large-patch14` at the pinned model revision in the audit, target
168x168, processor resize/crop explicitly set to168 and
`interpolate_pos_encoding=True`. Source patchification gives 12x12+CLS=145 tokens
versus 16x16+CLS=257 at224. Patch-aligned168 avoids the border loss of B/16 at168.
These are **calculated** token counts, not observed tensors or latency. Learned
position interpolation changes features; native VLM4TS's B/16 checkpoint and
multiscale scorer cannot be silently replaced by an L/14 route. A source-supported
OpenCLIP B/16 configured-size path is an alternative to inspect, with explicit
floor-grid border behavior; no model is chosen by a score result here.

The source audit removes the blanket claim that all CLIP implementations are fixed
224. Original OpenAI CLIP and an unchanged 224 processor still supply counterexamples:
smaller PNGs alone provide no token saving; bypassing preprocessing on an
unmodified fixed position table can fail. MLLM4TS's rendering formula does not
identify its actual processed/tensor sizes without original executable code.

`O2B_COVERAGE_ONLY` would omit the now source-established input/token construction
path; `O2B_NO_USEFUL_GROUPABILITY` would overgeneralize A's negative result to B's
explicitly separate question. `O2B_DATA_OR_ENCODER_UNVERIFIED` is not selected
because the actual licensed numerical publisher snapshot and relevant source APIs
were pinned and inspected. This does **not** resolve the original meter-ID, date
relabeling or unit-conversion gaps described in the manifest, nor prove normality.
Any audit needing original physical recording identity must stop on those gaps.

## What may be proposed next, not started now

A bounded, initially source-only native baseline audit for B should identify one
existing executable visual scorer and trace its exact renderer→processor→tensor→
patch-token→memory/scorer shapes. Verify whether position interpolation, masks,
fixed-grid reshapes and score stitching support the smaller tensor; determine
which normal references must be rebuilt. Keep official and modified model names
separate. Do not score historical SWaT/HAI events or claim MLLM4TS reproduction.

Before any weight loading or profiling, obtain separate authorization with a
specific checkpoint/version, call budget, resource cap and score/cost protocol.
The audit must confront the observed 168-pixel information loss before proposing
GPU work. If matching native grid/scorer requires rebuilding the full method, or
if grouping's only advantage is raw line count, stop/de-prioritize. No dynamic
groups, LoRA, different dataset search or threshold sweep to rescue A or B.

## Verification

CPU `kuo` tests: **13 passed**. Independent review identified global patch-grid,
rounding/clamping, leave-one-out denominator, unsupported panel-budget and feature-
dimension wording problems; all were corrected before the final evidence run.
The raw result uses fit-only scale and membership, separate chronological holdout,
fixed colors across arms, full contributor IDs, full-canvas patch coordinates and
explicit unsupported results. Execution/source/artifact hashes are recorded and
checked. No neural network execution or test-anomaly label access occurred.

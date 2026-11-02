# O2 — Similarity-Aware Plot Overlay, Phase 0 review

2026-10-24 (Asia/Taipei). [Issue #22](https://github.com/kuo1234/time-series-research-discovery/issues/22).

**One gate: `O2_DATA_OR_BASELINE_BLOCKED`.** CPU grouping/rendering is feasible,
but a fresh source-verified normal fit/calibration/test episode manifest and an
integrated native visual anomaly scorer are not established. Real anomaly quality,
novelty and actual end-to-end/model cost reduction are **NOT_PROVEN**. This is not a
claim that the hypothesis is false, nor authorization for Phase 1.

There is a concrete architecture-level cost candidate in PRISM's CNN autoencoder;
therefore we do not conclude that all cost paths are impossible. Fixed-input CLIP
has no encoder saving merely from reducing subplot count. A render-only CPU
saving could also exist but has not been measured as a complete inference pipeline.

## Source and reproduction audit

Checked public sources and refs on the date above; no model, benchmark archive,
GPU inference, training or paid API was used. Small source files, metadata and
papers were read. Repo snapshots:

| Project | Pinned SHA | Relevance and limit |
|---|---|---|
| [PRISM](https://github.com/Smendowski/PRISM/tree/492ba91e69335972c4b3c04611fccab469b60a81) | `492ba91e69335972c4b3c04611fccab469b60a81` | Open TS2I/CNN-AE and ResNet18-AE baseline; not CLIP or MLLM4TS |
| [VLM4TS](https://github.com/ZLHe0/VLM4TS/tree/8ab8c16414eb2c1a861dfc3e76f458180035a879) | `8ab8c16414eb2c1a861dfc3e76f458180035a879` | Optional second encoder only; native scoring/memory and old STOP boundaries must remain |
| [TSB-AD](https://github.com/TheDatumOrg/TSB-AD/tree/303dffbfc11612995b17b06633f8c9d0ea0e38e5) | `303dffbfc11612995b17b06633f8c9d0ea0e38e5` | Benchmark inventory and original-source license pointers |
| [CATCH](https://github.com/decisionintelligence/CATCH/tree/3647c69be5eb56649b072596cf89098e689e20c3) | `3647c69be5eb56649b072596cf89098e689e20c3` | Nonvisual channel clustering precedent/control |
| [ToMe](https://github.com/facebookresearch/ToMe/tree/af95e4b1befa172dadccd8c81e223b10090f9579) | `af95e4b1befa172dadccd8c81e223b10090f9579` | Internal token merging; distinct intervention from overlay |

[MLLM4TS arXiv](https://arxiv.org/abs/2510.07513) and the
[final TMLR PDF](https://paparrizos.org/papers/LiuTMLR26.pdf) describe composite
per-channel plots and numeric/visual fusion. Section 3.3 of the final PDF gives
`H=W=min(max(C*p,H_min),H_max)`, p=5, H_min=224, H_max=420, with default
CLIP-ViT-L/14. This is a paper rendering rule; exact encoder transforms and
position embeddings still need executable-source verification. The high-channel
Electricity/Traffic ablation is forecasting, not anomaly-detection evidence.

Public GitHub repository search for `MLLM4TS`, paper links and supplementary
references did **not verify** official complete runnable code or an independent
end-to-end reproduction artifact. This is a bounded search result, not proof that
none exists. Do not reconstruct a CLIP-only system and call it MLLM4TS.

PRISM's pinned
[LineGraph](https://github.com/Smendowski/PRISM/blob/492ba91e69335972c4b3c04611fccab469b60a81/src/transformations/time_series_to_image/naive/line_graph.py)
uses a ceil(sqrt(F)) channel grid with per-channel patches, resized to a configured
square image. Its [config](https://github.com/Smendowski/PRISM/blob/492ba91e69335972c4b3c04611fccab469b60a81/configs/default.yaml)
sets image size 64, window length 20, stride 1. The
[CNN AE](https://github.com/Smendowski/PRISM/blob/492ba91e69335972c4b3c04611fccab469b60a81/src/models/cnn_autoencoder/model.py)
has three stride-2 convolutions and matching transpose convolutions: 64->32 is a
structurally plausible route to smaller spatial computation for dimensions
divisible by eight. That is source-level reasoning, **not an executed checkpoint
compatibility or quality result**. Its
[ResNet18 decoder](https://github.com/Smendowski/PRISM/blob/492ba91e69335972c4b3c04611fccab469b60a81/src/models/resnet18_autoencoder/model.py)
targets 64x64. Changing size requires separate validation, and likely matched
training; the CNN cost route cannot be transferred to that decoder or CLIP.

PRISM's
[loader](https://github.com/Smendowski/PRISM/blob/492ba91e69335972c4b3c04611fccab469b60a81/src/data/time_series/loaders/tsb_ad_m.py)
parses `tr_N`, fits MinMaxScaler on the prefix, and transforms the suffix. Its
[image pipeline](https://github.com/Smendowski/PRISM/blob/492ba91e69335972c4b3c04611fccab469b60a81/src/pipelines/transform_time_series_to_images.py)
enables PCA; train image writing excludes positive-labelled windows. For O2's
all-original-curves premise, PCA cannot silently precede rendering. An overlay
insertion therefore needs a named baseline variant and scorer/evaluation parity
checks. A readable repo and CPU CLI are not a reproduced baseline.

## Closest method-level prior art

| Prior art | Already covers | O2-specific question still untested |
|---|---|---|
| MLLM4TS | Color-coded channel plots, layout/size tradeoffs, numeric-visual fusion | Similarity-based all-curve overlay at a fixed input budget for TSAD |
| PRISM | Multiple multivariate TS2I projections, visual reconstruction scoring and cost tools | Controlled overlay vs random/representative/mean at matched pixels/scorer |
| CATCH | Learned channel clustering/fusion for anomaly detection | Static normal-only groups used for drawing, without learned channel fusion |
| [MTV](https://arxiv.org/abs/2112.05734) | Multivariate time-series visual analytics and anomaly investigation | Machine anomaly-score retention and measured inference costs |
| ToMe | Reducing internal ViT tokens via merging, with supported-model integrations | Reducing rendered regions while retaining original curves; orthogonal mechanism |

Superimposed curves, correlation clustering and channel selection are established
techniques. No novelty claim follows from combining those names. The narrow
candidate contribution would require a demonstrated condition under which
normal-only similarity grouping beats the simple controls on a measured
quality/cost frontier. ToMe's documented timm/SWAG/MAE paths do not establish a
drop-in CLIP path. This review does not establish priority or patent novelty.

## Data, labels, splits and permission

TSB-AD-M is the preferred metadata candidate. The benchmark's MSL summary reports
55 features; raw files were not fetched, so per-file dimensions, sensor semantics,
normality and sample cadence remain unverified. At the pinned source,
[full inventory](https://github.com/TheDatumOrg/TSB-AD/blob/303dffbfc11612995b17b06633f8c9d0ea0e38e5/Datasets/File_List/TSB-AD-M.csv),
[tuning list](https://github.com/TheDatumOrg/TSB-AD/blob/303dffbfc11612995b17b06633f8c9d0ea0e38e5/Datasets/File_List/TSB-AD-M-Tuning.csv)
and [evaluation list](https://github.com/TheDatumOrg/TSB-AD/blob/303dffbfc11612995b17b06633f8c9d0ea0e38e5/Datasets/File_List/TSB-AD-M-Eva.csv)
contain MSL IDs 1–16: IDs 3/10 are tuning; the other 14 are evaluation. These are
disjoint file IDs, **not proof of independent source episodes**. For example,
`002_MSL_id_1_Sensor_tr_500_1st_900.csv` encodes a 500-row training boundary;
that filename alone does not certify normal fit or sufficient calibration.

The [dataset README](https://github.com/TheDatumOrg/TSB-AD/blob/303dffbfc11612995b17b06633f8c9d0ea0e38e5/Datasets/README.md)
links the multivariate archive and says source licenses vary. TSB-AD curation's
Apache-2.0 and PRISM code's MIT do not automatically grant redistribution of every
source dataset. No raw benchmark data is included here. Original MSL permission,
episode/event annotation provenance and a sufficiently long independent normal
calibration recording must be established before a pilot. Existing repository
cautions about MSL/SMAP benchmark quality remain relevant.

`ssh kuo` connected to `spark-3994`, Python 3.12.3, NumPy 1.26.4, Pillow 10.2.0.
A bounded directory-name inspection under `/home/p76141495/codex-research` and
`/home/p76141495/research` (depth <=3) found no directory named MSL/TSB/PRISM;
this is not a whole-host absence claim. No existing test labels or old HAI/SWaT
cases were loaded. A new source-reviewed bounded data acquisition would be needed
for real-data validation; the full archive is unnecessary for this Phase 0 smoke.

## Two separate experiments and cost accounting

| Comparison | Fixed | Changed | What can be concluded |
|---|---|---|---|
| Information | Data, 224 canvas/model input, checkpoint, scorer/reference rules, scale/style | Five layouts; G arms same panels | Synthetic smoke: raster sensitivity only; future held-out test: TSAD quality |
| Encoder cost | Same native model and valid supported configuration | Actual image/token budget, if supported | Needs measured encoder/scorer/quality; panel count is insufficient |
| End-to-end cost | Same quality/alarm gates, hardware/batch and complete stages | Group/render overhead and any supported encoder budget | Paired total p50/p95, memory and amortized setup |

For a single composite image per window, the fixed-input CLIP accounting is:

| Subplots | Final-paper render-rule square (if C were replaced by G) | Smoke canvas / assumed fixed model input | B/16 patch tokens + CLS | L/14 patch tokens + CLS | Output embedding dimensions B/16; L/14 |
|---:|---:|---:|---:|---:|---:|
| 50 | 250x250 | 224x224 | 196+1 | 256+1 | 512; 768 |
| 32 | 224x224 | 224x224 | 196+1 | 256+1 | 512; 768 |
| 16 | 224x224 | 224x224 | 196+1 | 256+1 | 512; 768 |
| 10 | 224x224 | 224x224 | 196+1 | 256+1 | 512; 768 |

Replacing C with G in the paper rule is a **hypothetical overlay adaptation**, not
an official implementation. At fixed model input, image count stays one per
window and token count/embedding dimension do not vary with panels. Token counts
are analytical input accounting, not measured FLOPs or proof of unchanged total
latency. [CLIP model source](https://github.com/openai/CLIP/blob/main/clip/model.py)
constructs positional embeddings from input resolution and patch size;
[model configuration](https://github.com/mlfoundations/open_clip/blob/main/src/open_clip/model_configs/ViT-B-16.json)
also distinguishes vision width from output embedding dimension. Do not arbitrarily
feed a 250/420-sized image to an unverified fixed-resolution checkpoint. Native
VLM4TS's multiscale/per-channel image processing is a different count; this table
does not claim its forward count is one or its official scorer has been reproduced.

Fewer Pillow strips might lower CPU dispatch work, but still draws C lines.
This tool does not use matplotlib axes, so it does not measure matplotlib savings.
Include group fit O(T*C^2), scale, render, transforms, H2D, encoder, memory/scorer,
and projection/fusion where present; report amortization and peak memory. Fixed
224 quality comparisons and a PRISM 64->32 cost comparison must be separate
experiments. No O2 GPU-hour estimate is defensible before baseline workload and
normal reference counts are known: **Phase 0 budget = 0 GPU hours; future budget
UNESTIMATED, not zero**. First obtain a bounded baseline profiling authorization,
not a full benchmark sweep. Cheap alternatives are representative curves,
group means, fixed-size encoder and numerical-only anomaly detection.

## CPU mechanism evidence and limits

See [CPU_SMOKE.md](CPU_SMOKE.md) and [artifacts/summary.json](artifacts/summary.json)
for executed commands, hashes, environment, five-arm trace mapping and pixel/patch
results. Code is [o2_plot_overlay.py](../../tools/o2_plot_overlay.py); tests are
[test_o2_plot_overlay.py](../../tests/test_o2_plot_overlay.py). All inputs are
explicitly synthetic, with a frozen normal-only grouping/scaler.
The minimal fit tool explicitly supports at most eight channels to preserve its
palette identities; it has not established 55-channel MSL readiness. Inputs beyond
the fixed scaled viewport saturate and are counted. No real-data
quality, actual ViT activations, encoder timing, scorer timing or GPU memory was
measured. A changed 16x16 pixel patch need not survive patch projection, attention
or native anomaly scoring. All-source mapping proves bookkeeping, not visual
recoverability of fully coincident channels.

Likely failure modes: occlusion of a single anomalous line, compression of many
channels into too few vertical pixels, scale/viewport loss, incompatible units or
phase/mode mixing, style/color shortcuts, unstable fit groups and calibration
false alarms. Synthetic controls probe those mechanisms without choosing a winning
configuration. The old P2/HAI failures are neither overwritten nor reinterpreted.

## Disposition

The Phase 0 deliverables are reviewable, with the single blocked gate stated
above. [PROTOCOL_DRAFT.md](PROTOCOL_DRAFT.md) records future metrics, paired timing,
quality/cost thresholds and their missing justification. Before reconsideration:
verify source permission and normal/episode manifest; integrate one named native
baseline; estimate baseline variability and sample size; then seal a separately
authorized pilot. No automatic Phase 1, dynamic grouping or LoRA rescue follows.

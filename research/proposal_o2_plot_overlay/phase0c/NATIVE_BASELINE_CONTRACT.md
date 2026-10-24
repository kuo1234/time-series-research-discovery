# O2 Phase 0C — native scorer contract audit

2026-10-24, Asia/Taipei. Authority: [Issue #22 Phase 0C](https://github.com/kuo1234/time-series-research-discovery/issues/22#issuecomment-6382170220);
[independent #24 review](https://github.com/kuo1234/time-series-research-discovery/pull/24#pullrequestreview-5637578272).

**Decision: `O2C_NATIVE_SCORER_BLOCKED_STOP`.** Neither inspected release supplies
the complete requested native multichannel, matched-resolution,
normal-calibrated scoring contract as shipped. There are identifiable adaptation
paths, but accepting image dimensions is insufficient to declare this contract
ready. Stop/de-prioritize O2 here; no model pilot is authorized or proposed as
ready. This is an interface/protocol blocker, **not evidence that overlays or
CLIP cannot detect anomalies**.

**Scope performed:** small pinned source/configuration reads and repository
tree/release metadata only. No data acquisition or label inspection, model imports,
checkpoint access/load, tensor/model forward, GPU, training, profiling or paid API.
No implementation was changed. #23 and #24 remain Draft/unmerged with their original
results; #20 and historical #13/#16/#19 verdicts are untouched.

## 1. Pinning, access and baseline choice

| Baseline | Inspected source | Checkpoint / license contract | Disposition |
|---|---|---|---|
| PRISM CNN-AE | [`492ba91e69335972c4b3c04611fccab469b60a81`](https://github.com/Smendowski/PRISM/tree/492ba91e69335972c4b3c04611fccab469b60a81) | [MIT code](https://github.com/Smendowski/PRISM/blob/492ba91e69335972c4b3c04611fccab469b60a81/LICENSE); pinned tracked tree has no detector weight files, public releases list empty at audit. Suite trains a fresh AE per dataset/projection; best state is kept in RAM, CSV results are persisted. | Closest native multivariate renderer/scalar scorer. Shape-compatible existing trainer/scalar scorer; no released trained detector. Chronological event/calibration contract unresolved. |
| VLM4TS / ViT4TS | [`8ab8c16414eb2c1a861dfc3e76f458180035a879`](https://github.com/ZLHe0/VLM4TS/tree/8ab8c16414eb2c1a861dfc3e76f458180035a879) | Native encoder is OpenAI ViT-B/16 via `pretrained='openai'`; [registered URL](https://github.com/mlfoundations/open_clip/blob/v3.2.0/src/open_clip/pretrained.py#L231-L239), publicly named checkpoint. This audit did not request its bytes or verify current cache/access. [OpenAI CLIP license](https://github.com/openai/CLIP/blob/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6/LICENSE) is MIT; VLM4TS README claims MIT but its pinned root tree has no LICENSE file. Do not infer unrestricted redistribution from that claim. | Reusable pretrained patch scorer, but shipped API/renderer is univariate and transductive; smaller-grid wiring and time projection require changes. |

PRISM's ordinary existing CNN trainer is **not model redesign**. No released
checkpoint does **not** make that approach impossible and is **not alone the STOP
criterion**. Routine baseline training remains an option for separate review;
this task does not impose a frozen/pretrained-only research constraint. The STOP
rests on the combined unresolved original-time score/label ledger, independent
normal calibration and matched selection/layout/size control contract below.
Checkpoint persistence and per-arm training would also need a declared budget.
MLLM4TS's official complete runnable implementation remains unverified; neither
candidate is a reproduction of its numeric/visual fusion or learned task head.

## 2. PRISM: complete native contract and exact limits

All links below pin PRISM to the SHA above.

1. **Numerical source and fit:** [TSB loader L29–83](https://github.com/Smendowski/PRISM/blob/492ba91e69335972c4b3c04611fccab469b60a81/src/data/time_series/loaders/tsb_ad_m.py#L29-L83)
   drops missing rows, reads final column as labels, parses `tr_N` into a prefix/
   suffix split, and fits MinMaxScaler on the entire prefix before filtering
   anomalous training windows. It also estimates metric `slidingWindow` from the
   full first feature. PCA is optionally fit on the prefix, but the LineGraph
   function ignores the passed `pca` keyword: it draws the original supplied
   features. A strict normal-fit/calibration protocol must validate prefix
   normality, preserve row/timestamp identity through dropna and separate normal
   fit, validation and calibration. None of those data checks occurred here.
2. **Window/image/labels:** [image writer](https://github.com/Smendowski/PRISM/blob/492ba91e69335972c4b3c04611fccab469b60a81/src/data/images/create.py#L12-L38)
   enumerates `range(0,len(X)-window_len,stride)` (last otherwise-valid endpoint
   omitted), calls the renderer once per multivariate window, writes RGB PNG,
   labels a window positive if **any** source label in it is positive, and excludes
   positive windows only for training. [LineGraph L9–65](https://github.com/Smendowski/PRISM/blob/492ba91e69335972c4b3c04611fccab469b60a81/src/transformations/time_series_to_image/naive/line_graph.py#L9-L65)
   clips fit-scaled values to [0,1], resamples each curve to a small square patch,
   and uses a ceil(sqrt(F)) grid. F=50 gives 8x8 cells; F=200 gives 15x15 cells,
   **not 50 overlay panels**. It is grayscale replicated to RGB, without channel
   color or overlay provenance. A new renderer hook and frozen selection/group
   manifest are needed for the requested representations; native LineGraph is
   retained as a named baseline rather than silently relabeled as an overlay.
3. **Processed tensor:** [config](https://github.com/Smendowski/PRISM/blob/492ba91e69335972c4b3c04611fccab469b60a81/configs/default.yaml#L1-L16)
   defaults to window=20, stride=1, image=64. [Image loader L9–32](https://github.com/Smendowski/PRISM/blob/492ba91e69335972c4b3c04611fccab469b60a81/src/data/images/loaders.py#L9-L32)
   uses `Resize((image_size,image_size))` and `ToTensor`; the
   [suite L78–130](https://github.com/Smendowski/PRISM/blob/492ba91e69335972c4b3c04611fccab469b60a81/src/pipelines/full_experimental_suite.py#L78-L130)
   passes that same size to writing and loading. Thus a 168 PNG with loader size224
   is still tensor224. Both configuration sites must agree. There is no ViT patch
   grid, positional embedding, CLIP normalization or reference-token memory here.
4. **Model and checkpoint:** [CNN L4–25](https://github.com/Smendowski/PRISM/blob/492ba91e69335972c4b3c04611fccab469b60a81/src/models/cnn_autoencoder/model.py#L4-L25)
   has three k3/s2/p1 Conv2d layers and three matching transpose convolutions.
   Analytical shapes: 224→112→56→28→56→112→224 and
   168→84→42→21→42→84→168. The **same weight shapes** can operate at both sizes;
   this was not instantiated or tested. Smaller spatial maps imply a theoretical
   convolution-work path, not a measured speedup. The
   [suite L104–150](https://github.com/Smendowski/PRISM/blob/492ba91e69335972c4b3c04611fccab469b60a81/src/pipelines/full_experimental_suite.py#L104-L150)
   constructs and trains a new AE for each condition (default up to100 epochs).
   [EarlyStopping](https://github.com/Smendowski/PRISM/blob/492ba91e69335972c4b3c04611fccab469b60a81/src/models/early_stopping.py)
   retains its best state in RAM; [suite L162–202](https://github.com/Smendowski/PRISM/blob/492ba91e69335972c4b3c04611fccab469b60a81/src/pipelines/full_experimental_suite.py#L162-L202)
   writes CSV and deletes generated images, not a released reusable checkpoint.
   Random splitting of overlapping images into train/validation is not independent
   chronological validation or normal alarm calibration.
5. **Score and timeline:** [evaluation L15–43](https://github.com/Smendowski/PRISM/blob/492ba91e69335972c4b3c04611fccab469b60a81/src/models/evaluation.py#L15-L43)
   computes one full-image reconstruction MSE, averaging RGB and H,W; repeats
   each **batch array** `stride` times, concatenates scores and any-window labels,
   then calls TSB `get_metrics(...,version='opt',thre=250)`. At native stride1 this
   is a window-sequence score, not reconstruction projected to each raw time point
   or channel. At stride>1 repetition is batch-block order, not `np.repeat` of
   individual chronological window scores: do not claim correct original-timeline
   alignment. It returns metrics, not a timestamped calibrated event-score ledger.
   Any future event protocol needs explicit window support/onset matching and
   score export; default metrics are not recall at a normal alarm budget.
   **Chronology is also absent at stride1:** images are saved as
   `<label>/sample_<start>.png`; ImageFolder enumerates by sorted class then
   lexicographic filename ([official torchvision v0.24.1 L82–94](https://github.com/pytorch/vision/blob/v0.24.1/torchvision/datasets/folder.py#L82-L94)),
   and test `shuffle=False` preserves that order. It groups normal/anomalous
   windows and places `sample_100` before `sample_20`, without restoring source
   starts. Common score/label permutation need not invalidate window AP/AUROC,
   but adjacency-sensitive VUS/range/event interpretation cannot assume original
   chronology. This is a source-level protocol hazard, not a rerun verdict on
   the paper's reported metrics. A numeric-start ledger and original labels would
   be required; no such fix or new evaluation was executed here.

**ResNet correction to earlier source-level shorthand:** its
[five doubling decoder stages](https://github.com/Smendowski/PRISM/blob/492ba91e69335972c4b3c04611fccab469b60a81/src/models/resnet18_autoencoder/model.py#L8-L46)
are not universally fixed to64. With native ResNet downsampling, 64→2→64 and
224→7→224 work geometrically; 168→6→192 mismatches an input168 reconstruction
loss. No decoder modification is proposed. Earlier #23/#24 artifacts stay intact;
this is an explicit refinement of that source interpretation.

## 3. ViT4TS: pretrained features do not complete the requested contract

All ViT4TS links pin `8ab8c16414eb2c1a861dfc3e76f458180035a879`;
OpenCLIP implementation is the native requirements' **v3.2.0**, not latest-main.

- [Input conversion](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/preprocessing/data_utils.py#L8-L33)
  reads `timestamp,value` into one 1-D series. [Predict path](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/models/vit4ts.py#L134-L190)
  performs full-supplied-series detrending/minmax, temporal windows224/stride56,
  then [draw_image](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/preprocessing/preprocess.py#L104-L138)
  renders **one line**, ToTensor only. OpenCLIP's returned resize/crop/normalization
  transforms are discarded in [CLIP_AD L79–94](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/models/clip_vision.py#L79-L94).
  Applying HF's standard normalized processor is a new feature variant, not an
  unchanged native reproduction. A pre-rendered-image bridge can reuse scoring
  primitives but bypasses the public univariate API and must be labeled modified.
- Requested arms each mean **one composite image per temporal window**, with one
  series-class memory per arm. They do not mean 50 independent image forwards or
  50 group memories. [Native inference L270–360](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/models/vit4ts.py#L270-L360)
  uses [build_memory](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/models/model_utils.py#L119-L176)
  to encode **all evaluated windows** (one at a time), then re-encodes them for
  scoring. This is transductive assumed-normal reference construction, not
  held-out fit-normal memory. Removing test labels does not make it normal-only.
- [CLIP_AD](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/models/clip_vision.py#L60-L144)
  requests OpenAI ViT-B/16 and scores 768-wide final patch features, not the512
  pooled output. At224 the backbone has197 tokens; scorer banks hold196 raw,
  169 pooled2x2 and144 pooled3x3 tokens per window. If the actual grid were168,
  these become101 backbone /100 raw /81 mid /64 large tokens. These are calculated
  shapes; weights and model were not loaded.
- [Patch distance](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/models/model_utils.py#L45-L117)
  takes a positional median across windows then matches each query to **any**
  reference patch (row-wise option is not enabled); global matching can mix
  channels/panels. Scale maps are harmonically projected onto the patch grid,
  averaged and upsampled. [Row aggregation/stitch L180–254](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/models/model_utils.py#L180-L254)
  takes top25% of image rows per column and stitches columns as time. A tiled
  multi-column panel grid invalidates this column→time interpretation; full-width
  vertically stacked panels preserve it geometrically but offer only4.48/3.36
  vertical pixels per panel at224/168, below one16-pixel patch. This can at most
  produce a global timeline score, not channel attribution or separate identity.
- **168 is not one argument away:** [constructor L74–112](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/models/vit4ts.py#L74-L112)
  does not pass image_size to CLIP_AD/model. OpenCLIP v3.2.0
  [force_image_size](https://github.com/mlfoundations/open_clip/blob/v3.2.0/src/open_clip/factory.py#L430-L439)
  and [checkpoint position resize](https://github.com/mlfoundations/open_clip/blob/v3.2.0/src/open_clip/factory.py#L200-L222)
  support a smaller configured grid, but the native `vision_cfg={'output_tokens':True}`
  kwargs are [shallow-overwritten last](https://github.com/mlfoundations/open_clip/blob/v3.2.0/src/open_clip/factory.py#L492-L501).
  Simply adding force_image_size can therefore lose the target config; a bridge
  must preserve the complete vision config, output-token flag, positional grid
  and pooling masks together, with strict checkpoint/activation parity checks.
  The v3.2.0 loader's exact checkpoint-format compatibility is not verified here;
  past loader recovery evidence does not authorize a new load.
- **Time geometry also changes:** stitch sets `window_width=W` and
  `step=int(W/window_step_ratio)`. Native224/ratio4 gives56; tensor168 gives42,
  although fixed raw224-point windows still start56 samples apart. Subsequent
  global interpolation is not proof of exact support alignment. Keeping raw
  windows/time coordinates fixed requires explicit per-window coordinate
  reprojection or a rigorously verified stride mapping, not only position resize.
  Shrinking raw windows224→168 instead changes temporal information and confounds
  the resolution comparison. No such adapter was implemented or validated.
- [get_intervals](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/models/vit4ts.py#L213-L252)
  smooths and thresholds the **evaluated score vector**, with Gaussian mean/std
  threshold; it does not expose independent normal alarm calibration. A prefix-only
  bank and normal-derived threshold are named protocol modifications requiring
  regenerated references/calibration per arm/size, not stock native behavior.
  VLM second-stage API is excluded entirely.

## 4. Requested one-composite contract matrix

Legend: **S** = source supports shape only, **A** = adapter/config change needed,
**B** = blocked as shipped. No row has been executed. PRISM entries refer only to
CNN-AE (not ResNet). Both arms use identical raw window times; C/G are explicit.

| Representation / tensor | PRISM native CNN image scorer | ViT4TS native scorer | Reference / interpretation limit |
|---|---|---|---|
| SEP_DIVERSE50 @224 | S: loader/model/MSE accept tensor; native grid renderer is available after selecting50. No trained detector provided. | B at public API; A composite renderer bridge. Full-width50-panel vertical layout needed for native x→time. | Source selection≠official MLLM4TS; one image/window, not50. |
| SEP_DIVERSE50 @168 | S with renderer **and loader** size168; same CNN weight shapes. | B stock; A model/mask/config + temporal mapping, not PNG resize only. | New size calibration; no unchanged checkpoint score validity. |
| OVERLAY_C200_G50 @224 | A: explicit50-group renderer and same scalar MSE; routine per-renderer AE fit needed. | A: pre-rendered vertical composite bridge; patch matcher unchanged but mixes panels. |200 source traces, not200 independent signals;121/321 omitted by prior selection. |
| OVERLAY_C200_G50 @168 | Same A, shape S for CNN168; no new head required. | B stock; same A plus grid/time support changes. | Prior raster evidence has6 zero-LOO channels and83.5% overlap; acceptance of shape cannot restore hidden signal. |
| REP_G50 @224 / @168 | A frozen representative/channel manifest; same CNN MSE shapes at both. | A bridge at224; B stock168 plus above adaptations. |50 actual curves from same200-channel cohort; explicitly lossy. |
| RANDOM_OVERLAY_C200_G50 @224 / @168 | A seeded random renderer, same200 IDs, identical group-size distribution. | Same bridge/grid/time caveats as similarity overlay. | Must reuse cohort and styles; shuffle groups before test exposure, not from scores. |

Every representation needs its **own** trained AE state or ViT reference bank,
and normal score calibration for every evaluated size. Sharing a224 bank with168
is not validated: token counts and distributions differ. Even where a same CNN
state can execute both sizes, score calibration and domain shift remain open.
Comparing SEP_DIVERSE50 to overlay200 changes both coverage/selection and layout.
Separating those requires same-cohort SEP_C200 versus overlay/random/representative,
plus diverse50 and numerical-only controls on the same timeline and labels.
SEP_C200 at168 cannot allocate one pixel row/panel in vertical layout; a tiled
PRISM grid changes time rendering, while ViT4TS's native column projection cannot
interpret that tiled image. This failed control cannot be silently dropped.

## 5. Cost conclusion, disposition and unexecuted alternatives

- At fixed tensor size, one composite per window gives identical image counts and
  sequence lengths regardless of50 versus200 drawn curves. Overlay offers no
  automatic encoder/scorer savings. Group computation, rendering and all native
  memory passes must be counted; no timing or memory benefit was measured.
- Phase0B's HF L/14 **257→145** at224→168 is theoretical, but neither inspected
  native baseline uses that scorer/checkpoint. Switching to L/14 is not an unchanged
  ViT4TS B/16 pipeline. B/16's theoretical197→101 also drops the right/bottom8
  pixels at168. PRISM's CNN has no ViT tokens; nominal pixel work ratio .5625 says
  nothing about measured total latency or detection quality.
- There is a plausible **new renderer + existing trained CNN-AE** study, and a
  plausible **modified global ViT4TS** bridge. Neither is proven impossible or a
  new head by necessity. The former needs a chronological window-score ledger
  and separately specified normal calibration/selection controls as well as routine
  training; the latter lacks the
  matched multichannel/time/reference contract and independently calibrated native
  event score. We therefore do not upgrade shape plausibility into readiness.
- No bounded GPU/model pilot is proposed as ready: the instruction makes that
  proposal conditional on a credible existing native path. In particular no
  arbitrary training/forward budget or synthetic threshold is invented to bypass
  this gate. If the owner later explicitly chooses a trained PRISM variant or
  modified ViT4TS, it needs a fresh scope, source/label/split/license/checksum
  manifest, same-cohort layout/size controls, numerical baseline, normal alarm
  calibration, event/window-support protocol and complete cost budget **before**
  any model execution. That is a new decision, not automatic work after this PR.

Phase0B A stays negative for its diverse50 snapshot; B stays raw-line coverage
only, with33/300 held-out pairs below rho=.8 and low refit Jaccard not equivalent
to universal pairwise collapse. Similarity's advantage over random, useful added
information, real TSAD quality and novelty remain unproven. Stop here without
dynamic grouping, new detector construction, LoRA or a dataset search rescue.

**Verification:** two independent source explorations plus root inspection of
the exact cited code; constructor/config overwrite, score projection and CNN/
ResNet shapes checked from formulas and source, without importing the models.
This is one documentation file; no runtime tests or previous benchmark suite were
run because the authorized work is code reading, not experiment execution.

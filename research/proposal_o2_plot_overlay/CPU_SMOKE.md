# O2 CPU renderer mechanism smoke

Executed 2026-10-24 on `ssh kuo` / `spark-3994` in
`/home/p76141495/codex-research/o2-overlay-phase0-20261024`.
Python 3.12.3, NumPy 1.26.4, Pillow 10.2.0, pytest 9.1.1.
No Torch/model imports, checkpoint, GPU forward, training, real benchmark data or
paid API. `CUDA_VISIBLE_DEVICES=''` was set for the remote commands.

```sh
python3 -m pytest -q tests/test_o2_plot_overlay.py
python3 tools/o2_plot_overlay.py --smoke artifacts > smoke_stdout.json
sha256sum tools/o2_plot_overlay.py tests/test_o2_plot_overlay.py artifacts/summary.json
```

Remote focused suite: **11 passed**. Local repository suite: **99 passed, 1 skipped**;
the existing upstream-dependent provenance test skips without
`VLM4TS_OFFICIAL_ROOT`. No new test was skipped. An independent review found
misgroup/provenance/palette defects; all were corrected before this final run.

Exact copied-file SHA256 (local and remote matched):

| Artifact | SHA256 |
|---|---|
| `tools/o2_plot_overlay.py` | `a60f83f42e9073af6375f2809525ffd8d9aec7624efa6934ae84813316e4f826` |
| `tests/test_o2_plot_overlay.py` | `352d3617e55b38184114ad2542198582d07e751f6febc435d40fe5b7404429cc` |
| `artifacts/summary.json` | `cab000ca2dd56557fd714492ae9030044195bc7e6f3e60c6d29cd91ced11953b` |

[Summary](artifacts/summary.json) retains environment, source/fit/scaler/channel
hashes, full fit configuration, all arm/scenario mappings and off-viewport counts.
[File manifest](artifacts/sha256.json) covers the summary and PNGs. Regeneration
changes measured CPU durations; compare semantic results and pinned versions,
not JSON hashes alone. The source SHA is the exact executed byte sequence.

## Fixed inputs and rendering

All data are synthetic: 128 samples, four slightly different sine channels and
four slightly different cosine channels. Unit tag `u` and sample rate 1 are fixture
metadata, not audited sensor units. Fit-normal is the generated unperturbed array.
Positive average-tie Spearman rho >=0.8, deterministic greedy complete-link rule;
smoke cap **2** (the function default is 4), seed 17. This cap is fixed for the
mechanism fixture, not selected using a quality result.

Similarity groups: `[[0,1],[2,3],[4,5],[6,7]]`; random groups:
`[[1,0],[6,4],[2,7],[5,3]]`. Both have G=4 with size-two groups. SEP_C has C=8.
Representatives are the first channel in each similarity group; MEAN_G averages
fit-scaled curves, retaining contributor mapping. Fit scaling is per-channel
min/max; constant spans use denominator 1, preserving later deviations.

All arms use a 224x224 RGB canvas, one-pixel lines, fixed channel palette,
alpha 0.55, no supersampling (AA factor 1), identical time coordinates and fixed
scaled viewport [-0.5,1.5]. Out-of-viewport values are explicitly clamped and
counted, so original source retention **does not imply all values survive pixels**.
Palette capacity is **8 channels**: the tool rejects larger fits rather than
repeating colors. It is not ready for 55-channel MSL. The synthetic forced-misgroup
test deliberately bypasses fit selection; production grouping must use fit().

## Pixel/patch sensitivity, not anomaly-score results

Each cell is `changed pixels / changed 16x16 raster patches`, normal versus
perturbed under the **same** frozen arm configuration. There are 196 raster
patches. No actual ViT patch projection or model was executed.

| Perturbation to channel 1 | SEP_C | OVERLAY_SIM_G | OVERLAY_RANDOM_G | REP_G | MEAN_G |
|---|---:|---:|---:|---:|---:|
| Spike: samples [64,68), +2 | 31 / 3 | 56 / 3 | 56 / 3 | 0 / 0 | 42 / 3 |
| Short step: [70,78), +0.75 | 36 / 2 | 53 / 4 | 53 / 4 | 0 / 0 | 43 / 4 |
| Phase lag: replace by sin(t-0.4) | 391 / 21 | 498 / 32 | 498 / 32 | 0 / 0 | 458 / 28 |
| Spike, forced sine/cosine misgroups | 31 / 3 | 56 / 5 | 56 / 5 | 56 / 5 | 39 / 3 |

The forced grouping `[[0,4],[1,5],[2,6],[3,7]]` preserves G=4 and group sizes.
Both normal and perturbed data use that same mapping, separately from the
layout-only comparison in JSON. In this stress row the arm named
OVERLAY_SIM_G uses the forced mapping, and OVERLAY_RANDOM_G deliberately uses the
same forced mapping; this row is **not** a similarity-versus-random experiment.
REP_G includes channel 1 under this mapping, explaining its nonzero difference.
Four spike values are outside the fixed viewport in both spike scenarios; step
and phase-lag have zero. Pixel counts do not measure anomaly amplitude fidelity.
For SEP_C/overlays/REP_G the viewport counts describe all supplied input channels,
including channels omitted by REP_G; they are not counts of visibly clipped curves.
MEAN_G counts its rendered aggregate values after fit scaling.

The first three fixtures produce equal sensitivity counts in similarity and random
overlays; they provide **no similarity-specific quality evidence**. REP_G deletes
channel 1 in those cases and is pixel-identical after its anomaly; MEAN_G changes
but aggregates away channel identity. These are expected mechanism controls, not
real-data comparisons or evidence that mean curves perform well in TSAD.

Exact coincident, same-color opaque two-curve drawing versus one-curve drawing:
**0 pixels / 0 patches** change. Thus a source mapping cannot certify visual
identity retention. Isolated nuisance changes without a signal anomaly produce:
color **891 / 66**, alpha **891 / 66**, supersampling AA **4396 / 81**. These can
exceed the spike's raster change, illustrating why style must be fixed; they do
not establish model reliance on a shortcut. The opaque control is a deliberate
adversarial configuration, not the default alpha/palette.

Baseline images: [SEP_C](artifacts/SEP_C.png),
[similarity overlay](artifacts/OVERLAY_SIM_G.png),
[random overlay](artifacts/OVERLAY_RANDOM_G.png), [representatives](artifacts/REP_G.png),
[means](artifacts/MEAN_G.png). Scenario images use `scenario_<scenario>_<arm>.png`.

The persisted per-arm CPU times are single fixed-order render samples including
some Python metadata work. They have no warmup/repetition/paired total latency
design and are **not speedup evidence**. Group fit, image preprocessing, H2D,
encoder, native scorer and GPU memory were not profiled as a full pipeline.
The only gate remains `O2_DATA_OR_BASELINE_BLOCKED`, as explained in REVIEW.md.

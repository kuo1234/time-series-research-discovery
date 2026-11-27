# Track B: ordered matching synthetic probe

**Status:** exploratory, synthetic-only. No benchmark/holdout data, labels, score arrays, or result files are inputs to this experiment.

## Question

Does a small temporal-position constraint add useful localization when local plot patches are familiar but their order changes, while retaining tolerance to benign phase and period shifts? The published ViT4TS ablation is a counterweight to any same-position assumption: its flexible cross-patch method outperforms position-aligned and same-row variants, and the paper attributes the benefit to seasonal/trend variation in Yahoo. Its method matches without spatial-position restriction. This probe tests a narrower phase-tolerant temporal band on synthetic waveforms only.

## Frozen source and encoder

- Upstream source: `ZLHe0/VLM4TS@0be0fc57112debc488b646202884547465d4a0fa`.
- Source SHA-256: `draw_image.py=7838a40d69a7a5ff5efde70d73f58f8315d0f1798ea105ddc1a474d2d0221432`; `model_utils.py=1a71411ce0a9ccfe67fb758161ed6060d4544cb5c62dc892134d80af1f25efc3`; `clip_vision.py=4bdedd3cc63b21b0c2f8735e7f46e8170a43a3fa9b2e3a23be11d890ea21313f`.
- Backbone: ViT-B-16-plus-240, `laion400m_e31`; 240×240 images; patch size 16; P grid 15×15; raw patch width 896.
- HF checkpoint: `timm/vit_base_patch16_plus_clip_240.laion400m_e31@6dbe024bee4f13f90ad3676d92957e68868a616d`, `open_clip_model.safetensors`, 833,543,412 bytes, SHA-256 `f65b63daa30d38e9c4afe87ebd40140cee700cf0a1091711248f512f48706840`.
- Local official OpenCLIP `.pt` SHA-256 `8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba`; direct CPU comparison with safetensors passed for all 302 tensors / 208,377,345 scalar values (all keys, shapes and dtypes equal; zero mismatches; max absolute difference 0). The synthetic forward uses the exact pinned HF safetensors.
- The pinned 3.2.0 OpenCLIP Python package is isolated under `/tmp`; PyTorch, torchvision, NumPy, Pillow, Matplotlib and SciPy versions are recorded in the run output. No environment package was changed.

## Label-free geometry gate

1. Render synthetic 240-point windows with the pinned `draw_image` source, black 1-pixel line, markersize 0.1, fixed y range [0,1], and no axes/labels.
2. Render a same-parameter all-NaN empty-plot control to identify fixed Matplotlib spines/frame pixels. Report raw nonwhite occupancy and curve-only occupancy after subtracting those fixed pixels. The raw rendered image sent to CLIP remains unchanged. A curve-only foreground P token has at least one nonwhite pixel outside the empty-frame mask. Record per-row/per-column occupancy and how many time columns have no curve-only foreground patch. This is a pixel-occupancy mask, not an encoder attention mask.
3. Verify the P grid is row-major: flattened index `15*r+c` writes back to score-map cell `(r,c)`. Rows are vertical signal amplitude; columns are time. No row-mass normalization exists in upstream `few_shot`; it L2-normalizes individual features and computes `0.5*(1-cosine)`.
4. For foreground query tokens, record the nearest reference row/column and whether it is foreground or blank. Score reporting separates foreground-query scores from blank-query scores; background matches are diagnostics, never detection evidence.
5. The original optional `row_wise=True` means same **image row** across all columns, not same time column; its source references `math.sqrt` without importing `math`. It is not the temporal-band method tested here.

## Synthetic design

- Deterministic seed: 20261124. Each family has six support windows, six normal calibration windows, and six test windows per condition. All signals are generated in memory and drawn by the upstream renderer.
- **Order scramble:** clean sequence repeats three smooth 16-point local motifs A→B→C five times. Query swaps B and C in cycle 3. Each moved motif was present in the clean support bank; event columns are 7–8 (sample interval [112,144)). This is a local-order perturbation, not a claim of real-world anomaly.
- **Benign phase/period:** five-cycle sine wave with [0,1] y-range. Test phase shift is +8 samples. Test period shift is +4% (50 samples vs. 48-sample support center). Both are labeled benign by construction.
- Renderer inputs are already normalized synthetic values; no real-series detrending, min–max fitting, window selection, or dataset code is used.

## Frozen matcher ladder

All arms use the same held-out support features. Query rows are scored only where the rendered pixel patch is foreground; the memory-bank variants are reported both with all P tokens and with foreground-only P tokens. Features are L2-normalized. Distances are raw cosine dissimilarities scaled by upstream 0.5.

1. Per-window universal NN: each query patch matches the nearest token from every support window at any row or column.
2. Per-window banded NN: same bank, all vertical rows allowed, but time columns must satisfy `|c_query-c_ref|≤1`; this gives ±16 samples of phase tolerance.
3. Median-map universal NN: coordinate-wise lower median across support windows, then upstream universal matching.
4. Median-map banded NN: same median map with the temporal band above.

The conditional OT gate is frozen before interpreting synthetic event scores: run same-column balanced OT only if at least 50% of columns have two or more curve-only foreground rows **and** the mean per-reference max-token collision share on the six normal calibration windows is at least 0.10 under foreground-only universal NN. The mass is uniform over visible query/reference patches within each column pair; reference column is `round(c_query-delta_samples/16)` after the same synthetic raw-waveform lag estimate; entropic epsilon is 0.05 for 80 Sinkhorn iterations; per-window expected query-token costs are aggregated by the same lower median. If either gate fails, OT is not run. Monotone alignment is omitted from this first probe.

## Scoring and reporting

- P-map score is reshaped row-major to 15×15 and checked against known synthetic cell indices.
- Per-column localization score is the maximum score among foreground query rows in that column. Per-arm threshold is the 99th percentile of foreground per-column scores over that family’s normal calibration windows. This is synthetic calibration only.
- Order-scramble event localization: event-column recall, non-event false-positive rate, and IoU between thresholded columns and the two swapped motif columns.
- Benign phase and period controls: per-window any-alert rate and foreground-column alert fraction at the frozen calibration threshold.
- Numeric baselines: raw waveform Matrix Profile (z-normalized subsequences, length 32, stride 4; unrestricted nearest normal subsequence) for per-sample localization, plus nearest-normal subsequence DTW over full windows with Sakoe–Chiba radius 24.
- Runtime: total and per-window encoder time, per-window matching time by arm, and Matrix Profile/DTW time.

## Stop conditions and limits

- A checkpoint SHA mismatch, upstream source hash mismatch, nonfinite feature, unexpected 225×896 P geometry, or P-map writeback failure stops the run.
- OT is not run unless its geometry and many-to-one prerequisites pass.
- The experiment is a single frozen synthetic mechanism probe, not benchmark evidence, not an end-to-end three-scale reproduction, and not a general claim that ordered matching should replace unrestricted matching.

## Run

```bash
python research/cross_paradigm_discovery_2026_11_23/experiments/track_b_ordered_matching_2026_11_24/v1/track_b_probe_v1.py \
  --source-cache /tmp/trackb_pinned_source \
  --checkpoint /tmp/trackb_hf_cache/models--timm--vit_base_patch16_plus_clip_240.laion400m_e31/snapshots/6dbe024bee4f13f90ad3676d92957e68868a616d/open_clip_model.safetensors \
  --open-clip-package /tmp/trackb_openclip_3_2_0
```

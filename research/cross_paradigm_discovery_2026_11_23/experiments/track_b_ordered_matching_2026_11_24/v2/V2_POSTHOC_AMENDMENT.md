# V2 post-hoc exploratory amendment

**Status:** written after inspecting V1 results to correct a stimulus-geometry alias. V2 is a new exploratory probe, not a confirmatory continuation of a preregistered result. Keep all V1 code and result JSON unchanged.

## Why V2 exists

V1 swapped adjacent B/C motifs at columns 7 and 8. The ±1-column matcher could retrieve the same familiar motif from the neighboring column, so a universal/banded tie did not identify whether long-range order changed. V1 also used a +8-sample shift on a 16-sample patch grid; its lag-centred and identity bands admitted the same discrete columns. V2 changes these synthetic stimulus geometries and the random seed. The matcher implementation is unchanged; V2 adds a shared-threshold paired contrast and a conditional OT eligibility gate.

## Fixed V2 design

- Seed `20261125`; same six support, six normal calibration, and six test windows per condition as V1.
- Same pinned VLM4TS source, renderer parameters, 240×240 image, 15×15 P grid, exact HF checkpoint/revision, OpenCLIP 3.2.0, feature normalization, matcher definitions, DTW/Matrix Profile settings, and per-window reference set/cross-window lower-median aggregator. Retain per-arm q99 calibration summaries, and add one paired operating point: the per-window universal NN's normal-calibration q99 threshold is shared unchanged by universal and lag-band NN comparisons within each family.
- **Nonadjacent familiar-motif order change:** use five distinct smooth 16-sample motifs A–E in the normal order A→B→C→D→E repeated three times. Exchange B at column 1 with D at column 8 (seven columns apart). Each motif still appears in two other support positions. The changed event occupies two disjoint intervals: samples `[16,32)` and `[128,144)` (P columns 1 and 8). Endpoints and slopes meet at 0.5, so the exchange does not add a jump at block boundaries.
- **Benign phase stress:** period-64 support waveform; test is shifted right by +24 samples. Estimate lag by raw-waveform cross-correlation over ±32 samples. The lag-centred band remains radius ±1 P column around `c_query - delta/16`; the identity band remains radius ±1 around the original column.
- **Benign period stress:** preserve the +4% period arm (period 64 → 66.56), unchanged from V1’s intended control.
- Same P-only probe; no M/L fusion, training, benchmark, or holdout.

## Conditional next rung

Do not run OT or a monotone path unless all are true on the V2 output:

1. At the shared universal-normal q99 threshold, compare the six order test windows pairwise. Lag-band NN has a clear descriptive order-localization increment only if event recall is not lower, event IoU improves by at least 0.10 **or** event recall improves by at least 1/6, and event non-event false-positive rate does not increase.
2. At the same shared family-specific threshold, on normal, +24 phase, and +4% period controls the lag-band window-alert rate and foreground-column alert fraction must be no higher than universal NN. These are paired descriptive rates, not significance tests.
3. The foreground-only geometry/many-to-one capacity gate passes: at least half of columns have ≥2 curve-only foreground rows and mean per-reference max-token collision share is ≥0.10.

If any condition fails, stop after NN and report the exact failed gate. Only six examples are used per condition, so report paired values descriptively and make no inferential claim. Passing these gates would only make an additional transport/path pilot eligible for review; it would not establish a research gain.

## Artifacts and command

All V2-only files belong under `v2/`:

- `track_b_probe_v2.py`
- `geometry_preflight.json`
- `synthetic_probe_results.json`
- `run.log`
- `V2_RESULT.md`

Run using the already hash-verified temporary inputs, writing outputs only to the V2 directory:

```bash
python research/cross_paradigm_discovery_2026_11_23/experiments/track_b_ordered_matching_2026_11_24/v2/track_b_probe_v2.py \
  --source-cache /tmp/trackb_pinned_source \
  --checkpoint /tmp/trackb_hf_cache/models--timm--vit_base_patch16_plus_clip_240.laion400m_e31/snapshots/6dbe024bee4f13f90ad3676d92957e68868a616d/open_clip_model.safetensors \
  --open-clip-package /tmp/trackb_openclip_3_2_0
```

# Track B result: ordered matching

**Status:** `INCONCLUSIVE`. This is exploratory evidence only, not a detector or benchmark conclusion. V1's adjacent B/C swap is not identifiable against a ±1-column band: the moved motif can be retrieved from the neighboring column, so a universal/banded tie cannot support a no-go.

## What was run

- 54 synthetic images: per family, six support and six calibration windows; six tests per condition. Inputs were rendered from scratch and passed to the frozen encoder without changing the source-rendered RGB values.
- Exact pinned `draw_image`, `clip_vision`, and `model_utils` source hashes are in [the protocol](TRACK_B_PROTOCOL_V1.md); the exact HF checkpoint SHA is recorded in [checkpoint_parity.json](checkpoint_parity.json). The local official `.pt` and HF safetensors compare exactly across 302 tensors / 208,377,345 scalar values, with zero mismatches and max absolute difference 0.
- CPU run used OpenCLIP 3.2.0, Torch 2.14.1, torchvision 0.29.2, NumPy 2.4.6, and Matplotlib 3.11.2. The encoder processed 54 images in 7.96 seconds (0.147 s/image); matching took 1.99 seconds. The full per-method metrics, per-window diagnostics, and numeric baseline runtimes are in [synthetic_probe_results.json](synthetic_probe_results.json).
- No benchmark/holdout inputs, labels, score arrays, or result files were used. No weights were trained or changed.

## Geometry and correspondence checks

- Raw nonwhite occupancy, including Matplotlib frame pixels, ranged 104–149 P patches (median 142). After subtracting an identically rendered all-NaN empty-frame control, curve-only foreground ranged 55–109 patches (median 95); the raw CLIP input image was unchanged. Curve-only blank count ranged 116–170 (median 130), so blank cells remain a large part of the 225-token grid.
- Every synthetic time column had at least two curve-only foreground rows. P is row-major, `15*r+c`; rows represent vertical signal amplitude and columns represent time. The source P mask returned exactly indices 0–224, and P-map writeback probes `(3,11)=56` and `(14,14)=224` passed.
- There is no row-mass normalization in upstream `few_shot`: it L2-normalizes each token and returns `0.5*(1-cosine)`. For diagnostics, per-query vertical-row matched mass was normalized explicitly; nonempty row sums equal 1 (maximum error 1.1e-16). The order family’s foreground matches stayed in the same vertical row (mean diagonal mass 1.00); phase-family diagonal mass was about 0.70–0.83 depending on memory representation.
- Foreground query patches rarely chose blank reference patches in the order controls (about 0.6–0.9%). In the phase controls, blank-reference matches were higher (about 2.3–9.7% across all-token methods). Foreground-only banks removed those matches, but also changed calibrated false-alarm rates; those changes are reported, not treated as a gain.
- Capacity/OT was skipped by the predeclared gate. Visible-row occupancy passed (1.00 of columns had ≥2 foreground rows), but normal-calibration foreground NN reuse was not many-to-one: mean max reference-token collision share was 0.0227, below the 0.10 gate. There was no identified capacity bottleneck to test.

## Findings

1. **Reordered familiar motifs:** swapping two familiar 16-sample motif blocks gave the per-window universal NN event recall 1.00, non-event false-positive rate 0.154, and IoU 0.500 at the synthetic q99 calibration threshold. Identity-band and lag-centred ±1-column band were identical at 1.00 / 0.154 / 0.500. The median-map universal arm scored 1.00 / 0.167 / 0.483; its bands were unchanged. Foreground-only reference banks were slightly worse (FPR 0.179, IoU 0.472 for per-window NN). This probe did not show a localization benefit from the position constraint.
2. **Benign phase/period controls:** cross-correlation estimated lag 0 for the order scramble, +8 samples for the phase shift, and +5 samples for the +4.17% period shift. With all-token memory, per-window universal, identity-band, and lag-band arms all alerted on 6/6 phase-shift and 6/6 period-shift test windows at their separate q99 calibration thresholds. The per-window universal foreground-only bank alerted on 5/6 phase-shift and 0/6 period-shift windows; this reversal under foreground filtering shows that the small synthetic FA estimate depends on the reference-bank definition. Median-map arms alerted on all phase and period controls. There is no stable false-alarm reduction from the lag-centred band in this design.
3. **Position-band identifiability:** a P column spans 16 pixels/samples. The +8-sample phase shift is only 0.5 column, and the +5-sample period lag is 0.31 column. With a ±1-column radius, both lag-centred and identity bands admit the same discrete columns for these shifts. Therefore the test does not identify the effect of centering the band at a nonzero lag; it only shows that this band did not improve the tested metrics.
4. **Numeric baselines:** for the order scramble, Matrix Profile (32-sample, stride 4) and DTW profile (32-sample, stride 8, radius 6) both had recall 1.00, with FPR 0.269 / IoU 0.364 and FPR 0.231 / IoU 0.400 respectively. Full-window DTW (radius 24) alerted on all six reordered windows. On the benign phase shift, Matrix Profile and DTW profile alerted on all six windows; full-window DTW also alerted on all six phase and period controls. These short-window baselines were not reliably phase-tolerant at the chosen calibration thresholds.

## Interpretation

The synthetic order test does not identify the ordered-matching question: the adjacent swapped motifs are within the band radius, so no gain over universal matching is not evidence against a band on a nonadjacent order change. This aligns with the ViT4TS paper’s published ablation, which reports unrestricted cross-patch matching outperforming position-aligned and same-row variants on Yahoo (Table 3: 0.671 vs. 0.514 and 0.565) and motivates that result by seasonal/trend variation. The paper’s claim is prior-art context; this synthetic probe neither reproduces nor contradicts those benchmark results.

The phase-control result is also inconclusive: this token grid cannot separate identity-centred from lag-centred ±1-column neighborhoods when the estimated shift is less than one column. A larger but still benign synthetic phase displacement is needed to identify that design question. A separate post-hoc v2 amendment will address these two geometry aliases; v1 results and code remain unchanged.

## Limits

- P scale only: no M/L pooling, harmonic fusion, window stitching, full-series scoring, or anomaly threshold pipeline.
- Six examples per role/condition and one deterministic seed do not support uncertainty estimates or generalization claims.
- Foreground masks are pixel occupancy after subtracting a blank-frame control; the encoder does not expose an explicit foreground/attention mask.
- Cross-correlation lag centering is an oracle diagnostic using only the synthetic query and clean support waveform; it is not presented as a deployable alignment stage.
- The source’s optional `row_wise=True` is same image row across all columns (not same time column), and references `math.sqrt` without importing `math`; it was not used.
- Upstream L/M harmonic writeback and three-scale fusion were not exercised. The published source’s `harmonic_aggregation` combines zero-based P-grid indices with `idx+1`; this probe avoids that path by testing the direct P map only.

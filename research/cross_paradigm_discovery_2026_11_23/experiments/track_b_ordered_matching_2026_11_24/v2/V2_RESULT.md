# Track B V2 result

**Status: scoped exploratory no-go for the tested ±1 temporal band as an incremental replacement in this synthetic P-scale mechanism.** V2 is a post-hoc amendment prompted by V1's adjacent-motif alias; it is descriptive only, with six test windows per condition and no inferential claim. It does not establish a general TSAD conclusion. No benchmark or holdout inputs, real labels, score arrays, or existing result files were read or used.

## Design and reproducibility

V2 used seed `20261125`, five smooth 16-sample motifs repeated over 15 time columns, and swapped familiar motifs at columns 1 and 8. The injected event occupies `[16,32)` and `[128,144)`. The benign arms use a +24-sample phase shift and a +4% period change (`64 → 66.56`). The lag-centred band is radius ±1 column around the cross-correlation lag; identity-band and unrestricted NN are controls. Both the per-window six-reference memory and the independent median-map memory are reported below.

The pinned VLM4TS source is commit `0be0fc57112debc488b646202884547465d4a0fa`. The exact HF checkpoint is `timm/vit_base_patch16_plus_clip_240.laion400m_e31`, revision `6dbe024bee4f13f90ad3676d92957e68868a616d`, SHA256 `f65b63daa30d38e9c4afe87ebd40140cee700cf0a1091711248f512f48706840`. The local `.pt`/HF safetensors tensor parity evidence is in [V1 checkpoint parity](../v1/checkpoint_parity.json). All 54 inputs were freshly rendered synthetic images; frozen encoder execution was CPU-only (7.90 s total, 0.146 s/image), with 1.94 s total for image matching. Full per-window metrics, lags, geometry, and runtimes are in [the results JSON](synthetic_probe_results.json); renderer and P-grid checks are in [geometry preflight](geometry_preflight.json).

## Geometry checks

Raw nonwhite occupancy including the renderer frame was 102–134 patches (median 125.5). Subtracting the pixel mask from an identically rendered all-NaN control gave 54–88 curve-only foreground patches (median 78.5); 137–171 patches remained blank (median 146.5). The original rendered RGB images passed to CLIP were unchanged. Every time column had at least two curve-only foreground rows. P tokens use row-major index `15*r+c`; P-map writeback checks `(3,11)=56` and `(14,14)=224` passed. The diagnostic vertical-row matched-mass maps normalize each nonempty query row to 1; upstream scoring itself uses L2-normalized feature vectors and `0.5*(1-cosine)`, with no row-mass normalization. Results are evaluated on the injected event and foreground columns, not inferred from background matches.

## Shared-threshold paired comparison

For each family, the threshold is the per-window universal-NN q99 over its six normal calibration windows (90 calibration column values), shared unchanged by universal and lag-band comparisons.

| Family / condition | Universal NN | Lag-band NN | Lag-band minus universal |
|---|---:|---:|---:|
| Order event: recall / non-event FPR / IoU | 1.000 / 0.397 / 0.280 | 1.000 / 0.397 / 0.280 | 0 / 0 / 0 |
| Phase normal: alert windows / foreground-column alert fraction | 0.333 / 0.022 | 0.667 / 0.056 | +0.333 / +0.033 |
| Phase +24 samples: alert windows / foreground-column alert fraction | 1.000 / 0.356 | 1.000 / 0.556 | 0 / +0.200 |
| Period +4%: alert windows / foreground-column alert fraction | 1.000 / 0.089 | 1.000 / 0.167 | 0 / +0.078 |

The order event has no paired localization gain: all six windows have zero paired deltas. Thus the order-increment gate fails its required IoU gain of at least 0.10 or recall gain of at least 1/6. The benign-control gate also fails: the lag band raises normal alert rate and foreground-column alert fraction, and raises foreground-column alert fractions under both benign shifts.

## Memory representation and per-arm q99 summaries

The following use each arm's own normal-calibration q99 threshold, so they are separate from the shared-threshold paired table above.

| Order event, per-window memory | Recall | Non-event FPR | IoU |
|---|---:|---:|---:|
| Universal NN | 1.000 | 0.397 | 0.280 |
| Identity band | 1.000 | 0.397 | 0.280 |
| Lag-centred band | 1.000 | 0.397 | 0.280 |
| Foreground-only lag band | 1.000 | 0.410 | 0.274 |

| Order event, median-map memory | Recall | Non-event FPR | IoU |
|---|---:|---:|---:|
| Universal NN | 1.000 | 0.449 | 0.259 |
| Identity band | 1.000 | 0.449 | 0.259 |
| Lag-centred band | 1.000 | 0.449 | 0.259 |
| Foreground-only lag band | 1.000 | 0.462 | 0.253 |

For the +24 phase arm, per-window universal versus lag-band alert fractions were 1.000/0.356 versus 1.000/0.533; median-map values were 0.833/0.067 versus 1.000/0.222. For the +4% period arm, per-window values were 1.000/0.089 for both arms; median-map values were 0.167/0.011 for both. The phase lag estimate was 24 samples (1.5 P columns); period-shift estimates were 5 samples (0.3125 columns).

## Numeric baselines and conditional gate

At each baseline's normal-calibration q99, order-event Matrix Profile (window 32, hop 4) had recall 1.000, non-event FPR 0.487, IoU 0.240 (0.012 s); DTW profile (window 32, hop 8, radius 6) had 1.000 / 0.423 / 0.267 (8.203 s). Full-window DTW (radius 24) alerted on 6/6 order windows (0.305 s). On normal / +24 phase / +4% period windows, Matrix Profile alerted on 2/6 / 0/6 / 0/6 (0.016 s), DTW profile on 3/6 / 0/6 / 0/6 (10.757 s), and full-window DTW on 1/6 / 6/6 / 6/6 (0.396 s).

The conditional same-column OT gate **failed and OT did not run**. Foreground occupancy passed (1.000 of columns had at least two foreground rows; gate 0.5), but mean max foreground-reference-token collision share was only 0.0185 against the 0.10 capacity threshold. The shared-threshold order-increment and benign-no-harm gates also failed. No monotone path or other transport/path method was run.

The evidence supports only this scoped result: in this synthetic P-scale setup, the ±1 band did not improve event localization over unrestricted NN and increased benign alert burden at the shared operating point. V1 remains `INCONCLUSIVE` because its adjacent motif swap was inside the band radius. Neither result supports claims about other data, model scales, or a deployable detector.

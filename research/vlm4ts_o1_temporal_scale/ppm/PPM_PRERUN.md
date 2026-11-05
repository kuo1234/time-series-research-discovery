# PPM Stage A — pre-run record (written and pushed BEFORE the six-group run)

Status: exploratory, on read data. The owner decided on 2026-11-05 that read data may be reused because every method here is
zero-shot and training-free. No never-read data is used: the 720 reserved SMD channels stay untouched.

## What is new
**PPM (patch-phase memory)** changes only the ViT4TS memory comparison, and the frozen encoder is unchanged. Patch q of window j is an
admissible match for patch p of window i only if (j-i)*60 + 16*(col_q - col_p) is 0 mod P (+-2 points). The period P is the
highest ACF peak above 0.2 in lags [16, min(T/3, 1000)). Rows are free. The score of p is the mean of the 3 smallest
per-window distances over windows with |i-j| > 3, using the overlap-exclusion rule from MM. When no period is found, PPM
falls back to AP_k3_ovl. Everything downstream of the memory is upstream VLM4TS@0be0fc5: harmonic (FIXED), (L+M+P)/3,
bilinear, top-25 % stitch and align.

## How the candidates were chosen (disclosed)
They were chosen after an ad-hoc dev run on A3 (n=100) and NABDEV (n=11), kuo jobs 0175af14, 12722f5f and e0b3d0ad.
Dev VUS-PR, A3 / NABDEV:
- A0: 0.440 / 0.336
- A0_APk3_ovl: 0.456 / 0.540
- A0_PPM: 0.481 / 0.584
- A0_M0|H_max: 0.816 / 0.264
- A0_PPM|H_max: 0.824 / 0.400

Synthetic attribution (2 seeds, n=48 contextual series): PPM - APk3_ovl +0.091 [0.039, 0.142] contextual AP;
PPM - cardinality-matched random columns +0.165; PPM - window-level phase +0.125.
Rejected during dev (not carried forward): residual-guided adaptive sharpening (NABDEV -0.27), vision-gated residual
(NABDEV -0.08 to -0.10), and input-gradient saliency (synthetic contextual collapse).

## Fixed before this run
- Groups and data: the E-HYB Stage A six groups, unchanged: A3 100, A4 100, NABDEV 11, NABU (labelled, 33), ELB_SMD 40,
  ELB_OTHER 4. Labelled series only.
- Primary candidates:
  - C1 = A0_PPM, vision only.
  - C2 = A0_PPM|HMAX = max(rank(A0_PPM), rank(DIFF)).
- Comparators: A0_M0 (upstream, parity-gated), A0_APk3_ovl, A0_RANDk3_ovl, A0_PHWINk3_ovl, A0_M0|HMAX (E-HYB H_max),
  A0_APk3_ovl|HMAX, DIFF, POLY, NV_max = max(rank(POLY), rank(DIFF)), and the oracle dataset router. B7_PPM is
  descriptive only.
- Metric: VUS-PR exactly as in E-HYB (generate_curve 'opt', 250 thresholds, window = find_length_rank), no smoothing.
- Admissibility: the E-HYB rule, group-mean dVUS vs A0_M0 >= -0.02 in all six groups.
- Labels: PPM_HMAX_NONINFERIOR_ALL_GROUPS if C2 is admissible, else PPM_NONINFERIOR_ALL_GROUPS_VISION_ONLY if C1 is
  admissible, else NO_PRIMARY_NONINFERIOR. These labels describe this run and are not a confirmation.
- CIs: 95 % bootstrap (10,000 resamples, seed 20261105). ELB_SMD resamples machine clusters, as in E-HYB. All other groups
  resample series.
- Gate: A0_M0 must reproduce the stored A0/FIXED vector, max |d| <= 1e-4, on every series, or the run stops (exit 7).
- Parameters frozen from dev: TOL=2, k=3, |i-j|>3 exclusion, period rule above. Nothing is tuned on these results.

## Known limitations
- All groups are read.
- A3/NABDEV are where the candidates were chosen. A4, NABU and ELB were not looked at with PPM before this run, but they
  were used in earlier studies (MM-2, E-HYB, E-LAYER).
- Even a non-inferior result here would be hypothesis-generating. Source-disjoint confirmation still needs new data.

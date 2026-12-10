# Stage 6 W1 Execution Report

**Status:** BLOCKED_DURING_W3_SCORING
**Date:** 2026-12-10  
**Authorized by:** Owner, following Sonnet `READY_TO_RUN` audit 3  
**Plan:** Frozen S6-A4; no analysis rules changed.

## Authorized pre-score fixes and test result

The first remote test run had two errors, both corrected before any
study-material scoring:

1. `test_w1_real_group_scores_flow_through_analysis_route_and_json` raised
   `ValueError: e2e-periodic/normal: missing W1a arms`: `_score_method_group`
   omitted `A_X30` from its analyzer-facing `scores` mapping. It now includes
   `A_X30`, preserving
   `analyze_w1a`'s required-arm validation. The required W1a score keys are
   normal: `A/B/C/D/A_X30/DELETE`; weak adds `DF_Q0/DF_Q1`. The W1b output
   includes all four unmasked and masked cells and the A4 render-clipping map.
2. `test_cross_backbone_score_group_uses_real_grid_and_cuda_scoring` raised
   `KeyError: 'w1a_q1_clipping'`: its mocked `_encode_group` fixture lacked
   the A4 metadata. The fixture now supplies per-target
   `w1a_q1_clipping`, and the CUDA test checks that the real scoring path
   emits the clipping field.

The complete remote suite passed **55/55** with CUDA enabled; remote compilation
also passed. Log:
`~/core2612/S6/agents/S6_W0/logs/S6_A4_prerun_tests_fixed_20261209T174633Z.log`.

## Pre-score execution

The initial render-audit attempt failed because `lab.py` defaulted to an
unavailable local `/private/tmp/...` cache. As authorized, the Kuo launch
configuration was corrected without changing `lab.py`: `launch_s6_kuo.sh`
now exports and validates writable `S4LAB_CACHE` (defaulting to
`$HOME/core2612/S4_MAIN/lab_remote/cache`) and configures the related Stage 4
environment. The audit then passed:

- 40 groups audited; W1b applicable: 33; seam quality passed: 24; render
  clipping quality passed: 32; primary W1b subset: 23.
- W1a Q1 spike clipping: 38/40 groups per target (95%) were truncated; mean
  clipped-point fraction was 0.0103646. This is reported as a diagnostic,
  not an exclusion.
- Audit status: `PASS_S6_A4_RENDER_AUDIT`; input material manifest SHA-256:
  `227132941d02606f758c1405ea9e5c3990c7caacb29447c510d859b956ad6179`.
- Log: `~/core2612/S6/agents/S6_W0/logs/S6_A4_render_audit_20261209T175052Z.log`.

The W1c manifest was frozen before scoring: status
`FROZEN_BEFORE_SCORING`, 24 groups, 340 events, zero groups without events,
seed 20261215. Its SHA-256 is
`7f257f974966c0521940deb1180f0a9f99676fafc01a8f17b10caa2e8b3329ad`.
The source W1 material manifest SHA-256 matches the render audit above.
Freeze log: `~/core2612/S6/agents/S6_W0/logs/S6_W1c_manifest_freeze_20261209T175253Z.log`.

## W3 synthetic timing preflight

The initial stdin/`Path(__file__)` bookkeeping failure was corrected as a
tool-script issue by saving and running the preflight as a file. With
`NUMBA_NUM_THREADS=8`, the 650,000-point synthetic preflight passed:

| Operation | Elapsed |
|---|---:|
| STUMPY Matrix Profile, m=64 | 136.808 s |
| Official HYDRA, window 30 | 900.647 s |
| Stage 4 VUS-PR, sw=100 | 11.097 s |

All returned point scores were finite; peak RSS was 1.174 GiB. Official
HYDRA auto-selected its sklearn backend because `hnswlib` was unavailable.
This was synthetic timing only, not study-series scoring. The result and log
are `results/S6_W3_timing_preflight.json` and
`~/core2612/S6/agents/S6_W0/logs/S6_W3_timing_preflight_fixed_20261209T180400Z.log`.

## W1 zero-shot arms

W1 completed with status `SCORED` for all 40 groups and all three arms
(`pcw_k3`, `denoise_pcw_k3`, `clear_pcw_k3`). Estimates below use the frozen
group-level 10,000-replicate bootstrap; intervals are 95% CIs. Δ values are
the analyzer's label-free, method-scaled contrasts.

| Arm | Target | ΔQ [95% CI] | ΔR [95% CI] | Weak DF−R1 [95% CI] |
|---|---|---:|---:|---:|
| PCW-k3 | Normal | 1.358 [1.038, 1.737] | −0.732 [−1.090, −0.405] | — |
| PCW-k3 | Weak | 0.300 [0.190, 0.420] | −3.770 [−4.845, −2.803] | 2.539 [1.665, 3.538] |
| Denoise-k3 | Normal | 1.347 [0.995, 1.772] | −0.854 [−1.229, −0.499] | — |
| Denoise-k3 | Weak | 0.203 [0.111, 0.302] | −4.370 [−5.740, −3.158] | 2.839 [1.761, 4.091] |
| CLEAR-k3 | Normal | 0.743 [0.523, 0.985] | −1.568 [−2.353, −0.885] | — |
| CLEAR-k3 | Weak | 0.248 [0.131, 0.373] | −9.809 [−12.526, −7.369] | 4.839 [2.045, 7.654] |

For the preregistered PCW-k3 route, Q1/Q2/Q3 and R1/R2 passed their
intersection tests; Holm-adjusted intersection p-values were 0.00090 (Q) and
0.00020 (R). The resulting route table is `FULL_W2_Q` and `W2_R`. This records
the frozen routing output; it does not authorize any subsequent W2 work here.

W1b had 33 ACF-applicable groups, 24 seam-quality passes, 32 render-quality
passes, and 23 primary groups. For PCW-k3, primary estimates (n=23) were
`c_ctx=0.833 [0.277, 1.492]` and `c_ctx−c_ctx_mask=0.679 [0.235, 1.200]`;
the all-applicable sensitivity (n=33) gave 1.142 [0.636, 1.699] and
0.925 [0.502, 1.384], respectively. W1a Q1 was truncated in 38/40 groups
(95%) for each target. This remains diagnostic only; the untruncated ΔQ
sensitivity uses only two groups (normal 0.370 [0.150, 0.589]; weak 0.108
[−0.090, 0.306]) and is not used to exclude groups or route.

Full analyzer output: `results/S6_W1_scores_analysis.json` (remote
`~/core2612/S6/agents/S6_W1/results/S6_W1_scores_analysis.json`).

### W1 interaction, MAD sensitivity, low-IQR, and leave-one-group-out

The interaction I and interval estimates below are the existing W1 analyzer
outputs. MAD columns are the analyzer's bootstrap sensitivity summaries
(estimate [95% CI]); they do not replace the primary fixed-floor z-scale
results above.

| Arm | Target | I, z-scale [95% CI] |
|---|---|---:|
| PCW-k3 | Normal | 0.030 [−0.135, 0.212] |
| PCW-k3 | Weak | −0.346 [−0.598, −0.118] |
| Denoise-k3 | Normal | 0.021 [−0.141, 0.205] |
| Denoise-k3 | Weak | −0.320 [−0.573, −0.070] |
| CLEAR-k3 | Normal | −0.444 [−1.112, 0.158] |
| CLEAR-k3 | Weak | −3.536 [−5.178, −2.038] |

| Arm | Target | MAD ΔQ | MAD ΔR | MAD I | MAD DF−R1 |
|---|---|---:|---:|---:|---:|
| PCW-k3 | Normal | 1.738 [1.301, 2.278] | −0.858 [−1.252, −0.492] | 0.026 [−0.166, 0.234] | — |
| PCW-k3 | Weak | 0.358 [0.227, 0.502] | −4.844 [−6.280, −3.569] | −0.429 [−0.712, −0.165] | 3.333 [2.107, 4.815] |
| Denoise-k3 | Normal | 1.758 [1.266, 2.394] | −1.014 [−1.469, −0.590] | 0.004 [−0.196, 0.224] | — |
| Denoise-k3 | Weak | 0.253 [0.131, 0.381] | −5.591 [−7.358, −4.045] | −0.429 [−0.738, −0.135] | 3.639 [2.187, 5.393] |
| CLEAR-k3 | Normal | 0.890 [0.624, 1.186] | −2.013 [−3.131, −1.096] | −0.503 [−1.336, 0.298] | — |
| CLEAR-k3 | Weak | 0.291 [0.152, 0.436] | −12.407 [−15.734, −9.281] | −4.043 [−6.041, −2.209] | 6.224 [2.825, 9.690] |

All three arms had **4 low-IQR groups out of 40** under their method-specific
calibration. The method-specific epsilon_M values were 0.004193 (PCW-k3),
0.003595 (Denoise-k3), and 0.004286 (CLEAR-k3).

Leave-one-group-out ranges below are the analyzer's existing ranges for
z-scale group-mean estimates; the JSON does not provide MAD-scale LOO ranges.
For each W1a cell the order is ΔQ / ΔR / I / DF−R1 (the last is weak-target
only).

| Arm | Target | Leave-one-group-out ranges |
|---|---|---|
| PCW-k3 | Normal | 1.244–1.396 / −0.773–−0.633 / −0.027–0.055 / — |
| PCW-k3 | Weak | 0.273–0.318 / −3.850–−3.565 / −0.391–−0.272 / 2.305–2.647 |
| Denoise-k3 | Normal | 1.203–1.385 / −0.901–−0.774 / −0.027–0.048 / — |
| Denoise-k3 | Weak | 0.178–0.220 / −4.470–−4.058 / −0.387–−0.253 / 2.553–2.963 |
| CLEAR-k3 | Normal | 0.670–0.775 / −1.614–−1.334 / −0.563–−0.287 / — |
| CLEAR-k3 | Weak | 0.221–0.271 / −10.048–−9.170 / −3.710–−3.146 / 4.247–5.552 |

W1b MAD sensitivity and z-scale leave-one-group-out ranges are summarized as
`C_ctx / C_ctx_mask / (C_ctx−C_ctx_mask)`. MAD entries are estimate [95% CI];
LOO entries are min–max ranges.

| Arm | W1b subset (n) | MAD C_ctx / C_ctx_mask / contrast | z-scale LOO C_ctx / C_ctx_mask / contrast |
|---|---|---|---|
| PCW-k3 | Primary (23) | 0.923 [0.309, 1.621] / 0.193 [−0.010, 0.396] / 0.731 [0.246, 1.298] | 0.640–0.894 / 0.121–0.194 / 0.519–0.735 |
| PCW-k3 | All applicable (33) | 1.370 [0.756, 2.053] / 0.274 [0.121, 0.433] / 1.095 [0.564, 1.659] | 1.019–1.194 / 0.196–0.246 / 0.823–0.977 |
| Denoise-k3 | Primary (23) | 0.885 [0.283, 1.577] / 0.149 [−0.074, 0.358] / 0.736 [0.254, 1.287] | 0.570–0.783 / 0.084–0.155 / 0.485–0.654 |
| Denoise-k3 | All applicable (33) | 1.317 [0.707, 1.973] / 0.226 [0.062, 0.386] / 1.091 [0.560, 1.652] | 0.940–1.086 / 0.157–0.205 / 0.778–0.900 |
| CLEAR-k3 | Primary (23) | 0.103 [−0.113, 0.312] / 0.001 [−0.114, 0.108] / 0.103 [−0.156, 0.351] | 0.039–0.151 / −0.020–0.032 / 0.046–0.164 |
| CLEAR-k3 | All applicable (33) | 0.225 [0.036, 0.414] / −0.006 [−0.099, 0.088] / 0.231 [0.002, 0.453] | 0.131–0.208 / −0.020–0.015 / 0.140–0.224 |

## CLEAR batching parity audit

The initial W1c attempts stopped after CLEAR attention's full-group allocation
requested 13.67 GiB with only 5.84 GiB free. Following explicit authorization,
`clearclip_visual_tokens` was changed to process bounded image batches
(default 32) and return retained tokens on CPU. No score, analysis, or
selection rule changed. Before resuming W1c, a CUDA audit compared the original
full-batch and batched paths on two already-scored W1 groups:

| Group | Unique images | W1a normal/weak score max difference | W1b score max difference | Token max difference |
|---|---:|---:|---:|---:|
| G013b81115915 | 41 | 0 | n/a | 0 |
| G3cc650798f69 | 47 | 0 | 0 | 0 |

Both saved PCW states reproduced. The audit passed all frozen gates (token
maximum absolute difference ≤1e−5; score difference ≤1e−6). The complete Kuo
S6 test suite passed **56/56**. Audit:
`results/S6_CLEAR_batch_equivalence.json`; remote test log:
`~/core2612/S6/agents/S6_W0/logs/S6_CLEAR_batch_tests_20261209T221237Z.log`.

## W1c descriptive analysis

W1c completed on the frozen manifest (SHA-256
`7f257f974966c0521940deb1180f0a9f99676fafc01a8f17b10caa2e8b3329ad`) with
status `DESCRIPTIVE_ONLY`: **24 groups, 340 events**, and official HYDRA
called successfully for 24/24 groups. The analysis JSON SHA-256 is
`6d742e7d820bb7aaabda329d83919f609436cfa9d88f0be14f8918f5c52a9da0`.

Operation I contains 6,773 scored covering views and two unavailable views.
Scores are grouped by whether the same event-center view also contains another
event; these are descriptive view-level summaries, not independent-event
inference.

| Method | Other event absent (n; mean / median) | Other event present (n; mean / median) |
|---|---:|---:|
| CLEAR | 1,227; 0.3122 / 0.3260 | 128; 0.3510 / 0.4053 |
| Denoise | 1,227; 0.3891 / 0.4076 | 128; 0.4058 / 0.4331 |
| HYDRA | 1,227; 6.2166 / 5.7093 | 128; 6.5109 / 4.9053 |
| LEFT | 1,225; 0.3824 / 0.4011 | 128; 0.3938 / 0.4306 |
| PCW | 1,227; 0.3861 / 0.4042 | 128; 0.4038 / 0.4309 |

Operation II has 340 events × five methods = 1,700 event-method rows. Each
replay holds that event/method's baseline reference count fixed, replaces five
nearest references, and uses seed 20261215. Deltas are replacement score minus
baseline score:

| Method | Random-normal replay available; mean / median Δ | Other-event replay available; mean / median Δ |
|---|---:|---:|
| CLEAR | 340; 0.009925 / 0.000002 | 334; −0.070007 / −0.031544 |
| Denoise | 340; 0.004371 / 0.000172 | 334; −0.033372 / −0.019459 |
| HYDRA | 340; 0 / 0 | 334; 0 / 0 |
| LEFT | 332; 0.005122 / 0.000213 | 291; −0.026431 / −0.018004 |
| PCW | 340; 0.004729 / 0.000352 | 334; −0.032992 / −0.020478 |

Full descriptive output: `results/S6_W1c_scores_analysis.json`.

## W3-mini stop: DENOISE sensitivity error on Kuo

W3-mini was launched on Kuo after W1c completion. It exited before writing
`S6_W3_scores_analysis.json`. The traceback occurred while building the CLIP
DENOISE-k3 sensitivity in the common pipeline:
`denoise_reference_patch_mask` raised
`AssertionError: DENOISE removed every patch from a reference window`.
Therefore the frozen W3 contracts, their three primary paired comparisons,
and W3 sensitivity summaries are **not available**; no partial feature-bank
data is treated as a scored result.

The remote host manifest remains `IN_PROGRESS`; partial feature files and the
log are retained at `~/core2612/S6/agents/S6_W3/results/` and
`~/core2612/S6/agents/S6_W0/logs/w3_20261210T001714Z.log`. This is a result-path
error, so execution stopped without retrying or changing DENOISE behavior.
Under the same stop rule, the subsequent cross-backbone probe was **not
launched**.

## Not performed

- Completion of W3-mini or its primary/sensitivity analysis.
- Cross-backbone Q/R probe and visual-Transformer-specificity comparison.
- Any P5-result access, commit, or push.

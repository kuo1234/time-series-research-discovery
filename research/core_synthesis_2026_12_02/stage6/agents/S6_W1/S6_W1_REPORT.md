# Stage 6 W1 Execution Report

**Status:** BLOCKED_DURING_W1C_SCORING  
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

## Stop condition: W1c scoring OOM

W1c scoring was started from the frozen 24-group/340-event manifest, but did
not produce its final analysis JSON. The first attempt hit CUDA OOM with the
default 0.08 allocator fraction. As an environment-only response, the Kuo
launcher gained an opt-in startup wrapper and was retried at fractions 0.10
and 0.12; no `lab.py`, scoring, analysis, or selection logic was changed.
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` was also used on the last
attempt.

The final attempt failed in the W1c CLEAR token-generation path:
`clearclip_visual_tokens`'s full-group attention allocation requested 13.67
GiB while only 5.84 GiB was free; the process already used 10.18 GiB. The
runner exited before writing `S6_W1c_scores_analysis.json`. Completing this
would require changing how the result-producing CLEAR path batches or stores
activations, which could alter token scores. Under the research-result stop
rule, I did not modify that path or make another attempt. The final-attempt
log is `~/core2612/S6/agents/S6_W0/logs/w1c_20261209T214232Z.log`; earlier
resource-failure logs are `w1c_20261209T185509Z.log` and
`w1c_20261209T210920Z.log` in the same directory. S6 locks were released.

## Not performed

- Completion of W1c scoring or its descriptive analysis.
- W3-mini scoring and analysis.
- Any P5-result access, commit, or push.

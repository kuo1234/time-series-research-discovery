# Stage 6 W1 Execution Report

**Status:** COMPLETED — W1, W1c, W3-mini, and cross-backbone descriptive probes
**Date:** 2026-12-10  
**Authorized by:** Owner, following Sonnet `READY_TO_RUN` audit 3  
**Plan:** Original W1 scoring followed frozen S6-A4; this addendum is the post-hoc S6-A7.2 analysis only.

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

## W3-mini initial interruption (resolved)

The first Kuo W3-mini attempt stopped before writing its analysis output. While
building the CLIP DENOISE-k3 sensitivity, the old mask path raised
`AssertionError: DENOISE removed every patch from a reference window`.
The interrupted run was not treated as scored data.

Under the confirmed S6-A5 rule, fully removed reference windows are filtered
from the reference bank; k is reduced when fewer than three legal references
remain, and queries with no legal references are not stitched. The runner was
repaired and resumed on Kuo after verifying and retaining the existing
feature banks; it completed without replacing those banks. W1 was not
recomputed: its already-completed DENOISE paths had no full-window-removal
exception.

The complete remote S6 suite passed **58/58** after the A5 changes. The
additional real-shape CUDA parity test for k3/x30 with a fully removed
reference row passed **1/1**. Logs:
`~/core2612/S6/agents/S6_W0/logs/S6_A5_tests_20261210T013324Z.log` and
`~/core2612/S6/agents/S6_W0/logs/S6_A5_filter_cuda_test_20261210T051504Z.log`.

## W3-mini completion and paired comparisons

W3-mini completed on Kuo: **30/30 eligible groups**, zero exclusions, and
official HYDRA called successfully for **30/30** groups. The two frozen
contracts are the native-reference pipeline and the zero-shot common pipeline.
Each table reports paired **CLIP minus comparator** differences, 95% source-
group bootstrap CIs (10,000 replicates), and the analysis' two-sided bootstrap
p-value. Random-ViT seeds were averaged within group before evaluation.

### Native-reference pipeline

| Comparator | Average precision [95% CI] (p) | Candidate recall @1% [95% CI] (p) | VUS-PR [95% CI] (p) |
|---|---:|---:|---:|
| DINOv1 | −0.0101 [−0.0645, 0.0468] (0.72693) | −0.0148 [−0.0671, 0.0282] (0.56574) | +0.0468 [+0.0062, 0.0951] (0.02120) |
| Random ViT | +0.3458 [+0.2372, 0.4480] (0.00020) | +0.2750 [+0.1767, 0.3825] (0.00020) | +0.4259 [+0.2985, 0.5488] (0.00020) |
| Raw | +0.2646 [+0.1438, 0.3832] (0.00020) | +0.2779 [+0.1541, 0.4094] (0.00020) | +0.3973 [+0.2472, 0.5412] (0.00020) |

### Zero-shot common pipeline

| Comparator | Average precision [95% CI] (p) | Candidate recall @1% [95% CI] (p) | VUS-PR [95% CI] (p) |
|---|---:|---:|---:|
| DINOv1 | −0.0248 [−0.0813, 0.0271] (0.37756) | +0.0165 [−0.0373, 0.0694] (0.53835) | +0.0560 [+0.0191, 0.0966] (0.00100) |
| Random ViT | +0.2497 [+0.1604, 0.3488] (0.00020) | +0.2896 [+0.1812, 0.4083] (0.00020) | +0.3202 [+0.2263, 0.4128] (0.00020) |
| Raw | +0.2739 [+0.1873, 0.3726] (0.00020) | +0.3309 [+0.1913, 0.4723] (0.00020) | +0.3877 [+0.2898, 0.4846] (0.00020) |

The DINOv1 differences in average precision and candidate recall include zero
in both contracts; CLIP's VUS-PR difference is positive in both. The CLIP
contrasts against random ViT and raw are positive across all three metrics in
both contracts. These are paired descriptive comparisons, not a new routing
decision.

Full output:
`results/S6_W3_scores_analysis.json` (Kuo:
`~/core2612/S6/agents/S6_W3/results/S6_W3_scores_analysis.json`), SHA-256
`604a1d4b8c4090a99d0b4135e10ce6be844f52d624cf33dd8a8a24840f3dc83b`.

### A5 DENOISE full-window-removal diagnostics

Across the 30 CLIP DENOISE sequences, **5 reference windows** were fully
removed, all in `534_SMAP_id_4_Sensor_tr_1968_1st_4370.csv`. The five reference
starts were 4200, 4260, 4320, 4380, and 7634. All 129 query windows in that
sequence had their reference set affected (100%), but none had zero legal
references or was omitted from stitching; 124 reference windows remained.
Across all sequences, 129/25,435 query windows were affected (0.507%).

| Sequence | group_id | Fully removed references | Affected queries | Invalid queries |
|---|---|---:|---:|---:|
| `159_Stock_id_11_Finance_tr_500_1st_5.csv` | `G1b686b0d3779` | 0 | 0/331 (0.0%) | 0/331 (0.0%) |
| `254_SVDB_id_18_Medical_tr_30824_1st_30924.csv` | `G1bdb5544b79c` | 0 | 0/3837 (0.0%) | 0/3837 (0.0%) |
| `452_UCR_id_150_Facility_tr_10000_1st_35774.csv` | `G215da1143adc` | 0 | 0/664 (0.0%) | 0/664 (0.0%) |
| `160_Stock_id_12_Finance_tr_500_1st_14.csv` | `G2e6e8cf0e339` | 0 | 0/331 (0.0%) | 0/331 (0.0%) |
| `066_WSD_id_38_WebService_tr_3320_1st_3420.csv` | `G339b5218c886` | 0 | 0/303 (0.0%) | 0/303 (0.0%) |
| `853_OPPORTUNITY_id_12_HumanActivity_tr_808_1st_908.csv` | `G3df053de79c1` | 0 | 0/148 (0.0%) | 0/148 (0.0%) |
| `038_WSD_id_10_WebService_tr_4042_1st_4142.csv` | `G444f4417ac1f` | 0 | 0/299 (0.0%) | 0/299 (0.0%) |
| `207_SMD_id_30_Facility_tr_7174_1st_21230.csv` | `G4af5ebc7f9f0` | 0 | 0/476 (0.0%) | 0/476 (0.0%) |
| `548_SMAP_id_18_Sensor_tr_2094_1st_5600.csv` | `G4b0746d36287` | 0 | 0/137 (0.0%) | 0/137 (0.0%) |
| `288_TODS_id_2_Synthetic_tr_500_1st_65.csv` | `G4fc32cf888f3` | 0 | 0/81 (0.0%) | 0/81 (0.0%) |
| `120_WSD_id_92_WebService_tr_2329_1st_2429.csv` | `G5161d34d3ae2` | 0 | 0/288 (0.0%) | 0/288 (0.0%) |
| `534_SMAP_id_4_Sensor_tr_1968_1st_4370.csv` | `G520d60c9514c` | 5 | 129/129 (100.0%) | 0/129 (0.0%) |
| `100_WSD_id_72_WebService_tr_4559_1st_10254.csv` | `G5f1dea2cb6f6` | 0 | 0/301 (0.0%) | 0/301 (0.0%) |
| `258_TAO_id_2_Environment_tr_500_1st_4.csv` | `G81014a545eeb` | 0 | 0/164 (0.0%) | 0/164 (0.0%) |
| `013_NAB_id_13_Traffic_tr_623_1st_2084.csv` | `G81835d533def` | 0 | 0/39 (0.0%) | 0/39 (0.0%) |
| `141_MSL_id_2_Sensor_tr_500_1st_550.csv` | `G8fe124588bb3` | 0 | 0/35 (0.0%) | 0/35 (0.0%) |
| `077_WSD_id_49_WebService_tr_3310_1st_3716.csv` | `Ga886744d630e` | 0 | 0/218 (0.0%) | 0/218 (0.0%) |
| `163_Stock_id_15_Finance_tr_500_1st_3.csv` | `Gab3b02b1c4f5` | 0 | 0/164 (0.0%) | 0/164 (0.0%) |
| `175_MITDB_id_6_Medical_tr_27274_1st_27374.csv` | `Gac67e7f3359f` | 0 | 0/10831 (0.0%) | 0/10831 (0.0%) |
| `054_WSD_id_26_WebService_tr_2409_1st_2509.csv` | `Gb126df0cc52c` | 0 | 0/304 (0.0%) | 0/304 (0.0%) |
| `165_Stock_id_17_Finance_tr_500_1st_7.csv` | `Gb984b5c61a3b` | 0 | 0/331 (0.0%) | 0/331 (0.0%) |
| `111_WSD_id_83_WebService_tr_3934_1st_7531.csv` | `Gb9e77759ad15` | 0 | 0/260 (0.0%) | 0/260 (0.0%) |
| `091_WSD_id_63_WebService_tr_500_1st_363.csv` | `Gc352ae3fb343` | 0 | 0/301 (0.0%) | 0/301 (0.0%) |
| `256_SVDB_id_20_Medical_tr_6264_1st_6364.csv` | `Gc751e17b75c9` | 0 | 0/3837 (0.0%) | 0/3837 (0.0%) |
| `190_SMD_id_13_Facility_tr_7119_1st_15849.csv` | `Gcb4dcb86b304` | 0 | 0/472 (0.0%) | 0/472 (0.0%) |
| `046_WSD_id_18_WebService_tr_2357_1st_2457.csv` | `Gcca0e0cd0cb2` | 0 | 0/301 (0.0%) | 0/301 (0.0%) |
| `006_NAB_id_6_Traffic_tr_2579_1st_5839.csv` | `Gcee34c491f5f` | 0 | 0/169 (0.0%) | 0/169 (0.0%) |
| `041_WSD_id_13_WebService_tr_4296_1st_5196.csv` | `Gdb1e41224183` | 0 | 0/284 (0.0%) | 0/284 (0.0%) |
| `135_WSD_id_107_WebService_tr_3779_1st_3879.csv` | `Ge684ef9f3117` | 0 | 0/256 (0.0%) | 0/256 (0.0%) |
| `275_IOPS_id_16_WebService_tr_1482_1st_1582.csv` | `Gf3567334509b` | 0 | 0/144 (0.0%) | 0/144 (0.0%) |

The removed-window exception occurred only in the CLIP DENOISE arm. The other
backbone arms do not apply DENOISE. W1's completed DENOISE results predate this
repair and had no fully removed reference windows.

## Cross-backbone W1 Q/R probe

The descriptive Kuo probe evaluated CLIP, DINOv1, two independently seeded
random ViT controls, and raw-patch features over the same 40 groups. Each
representation/seed used its own clean-anchor scale floor. Values below are
plain group means (no bootstrap, inferential test, or routing).

| Representation | Normal ΔQ | Normal ΔR | Weak ΔQ | Weak ΔR |
|---|---:|---:|---:|---:|
| CLIP | +1.358 | −0.732 | +0.300 | −3.770 |
| DINOv1 | +1.232 | −0.328 | +0.230 | −3.467 |
| Random ViT seed 20261213 | +1.245 | −0.006 | +0.573 | −0.932 |
| Random ViT seed 20261214 | +1.047 | −0.090 | +0.918 | −0.764 |
| Raw-patch features | 0.000 | −0.253 | 0.000 | −0.445 |

For the W1b primary subset (23 groups), the descriptive context contrast
`C_ctx − C_ctx_mask` was +0.679 for CLIP, +0.303 for DINOv1, −0.210 and
+0.118 for the two random ViTs, and 0.000 for raw-patch features. Across the
visual representations, positive ΔQ is not unique to pretrained CLIP: it is
also present for DINOv1 and both random ViTs, while the raw representation is
zero. This is consistent with a visual-token/ViT representation dependence,
not evidence of a CLIP-specific or semantic-pretraining-specific effect.
Negative ΔR is largest for CLIP and DINOv1, smaller for random ViTs, and also
present for raw features. Because these are independently scaled descriptive
means without uncertainty estimates, they do not establish visual-Transformer
specificity or a causal mechanism.

Full output:
`results/S6_W1_cross_backbone_descriptive.json` (Kuo:
`~/core2612/S6/agents/S6_W1/results/S6_W1_cross_backbone_descriptive.json`),
SHA-256
`998ae277ed2e462d8c9e3aac352f7284e2671ff86aea0fe558f92ec4a1249a26`.

### Post-hoc exploratory group-bootstrap CIs (S6-A7.2)

This analysis is **post hoc and exploratory**. It uses only the existing
group-level JSON; no feature extraction or scoring was rerun. CIs are
percentile 95% intervals from 10,000 paired source-group bootstrap samples
(seed `202712100611`, CPU). The random-ViT ensemble averages the two
seed-specific effects within each group before resampling. The input JSON
contains the raw A/B/C arm scores, so raw-distance effects are computed as
`C − A` for ΔQ and `B − A` for ΔR, without scale-floor division.

| Representation | Normal ΔQ [95% CI] | Normal ΔR [95% CI] | Weak ΔQ [95% CI] | Weak ΔR [95% CI] |
|---|---:|---:|---:|---:|
| CLIP | +1.358 [1.039, 1.728] | −0.732 [−1.102, −0.411] | +0.300 [0.190, 0.418] | −3.770 [−4.837, −2.832] |
| DINOv1 | +1.232 [0.813, 1.711] | −0.328 [−0.495, −0.166] | +0.230 [0.150, 0.319] | −3.467 [−5.352, −2.089] |
| Random ViT seed 20261213 | +1.245 [0.492, 2.094] | −0.006 [−0.354, 0.315] | +0.573 [0.124, 1.068] | −0.932 [−1.711, −0.303] |
| Random ViT seed 20261214 | +1.047 [0.343, 1.833] | −0.090 [−0.446, 0.232] | +0.918 [0.333, 1.537] | −0.764 [−1.314, −0.288] |
| Random ViT, within-group seed mean | +1.146 [0.473, 1.918] | −0.048 [−0.373, 0.247] | +0.745 [0.268, 1.257] | −0.848 [−1.488, −0.314] |
| Raw | 0.000 [0.000, 0.000] | −0.253 [−0.380, −0.147] | 0.000 [0.000, 0.000] | −0.445 [−0.670, −0.254] |

Paired differences below are **first representation minus CLIP**; because
representations use different scale floors, normalized differences are
direction references only.

| Contrast | Target | ΔQ difference [95% CI] | ΔR difference [95% CI] |
|---|---|---:|---:|
| Random ViT, within-group seed mean − CLIP | Normal | −0.212 [−0.866, 0.554] | +0.684 [+0.261, +1.124] |
| Random ViT, within-group seed mean − CLIP | Weak | +0.445 [−0.075, 0.992] | +2.922 [+1.887, +4.031] |
| DINOv1 − CLIP | Normal | −0.127 [−0.374, 0.123] | +0.404 [+0.129, +0.736] |
| DINOv1 − CLIP | Weak | −0.070 [−0.201, 0.065] | +0.302 [−1.118, +1.444] |

Raw-distance paired differences (no scale-floor division) are:

| Contrast | Target | Raw ΔQ difference [95% CI] | Raw ΔR difference [95% CI] |
|---|---|---:|---:|
| Random ViT, within-group seed mean − CLIP | Normal | −0.00286 [−0.00857, 0.00327] | +0.00389 [+0.00006, +0.00773] |
| Random ViT, within-group seed mean − CLIP | Weak | +0.00425 [−0.00019, 0.00893] | +0.02106 [+0.01364, +0.02858] |
| DINOv1 − CLIP | Normal | +0.00019 [−0.00288, 0.00305] | +0.00124 [−0.00083, 0.00325] |
| DINOv1 − CLIP | Weak | +0.00039 [−0.00076, 0.00160] | −0.00098 [−0.00836, 0.00577] |

The JSON contains normalized and raw-distance CIs for every representation
(including both random seeds and their within-group mean), plus the paired
differences. These intervals are exploratory and do not alter the earlier
descriptive interpretation or any routing.

## Validity limitations

- **Readout support and the protected W1b column.** The P-only readout's
  column interpolation has neighboring/center/neighbors support weights
  `.1875 / .625 / .1875`. The W1b source interval `[112,128)` (the nominal
  central/crossfade column) is a literal copy of the same donor for paired
  context cells, but the readout mixes its adjacent columns. Therefore byte-
  identical source samples in that column do not make W1b a score-level,
  single-column isolation test.
- **A local raw-patch comparator is already positive.** The raw-patch kNN
  local comparison was `C_local = +1.10 [0.52, 1.77]`, AUC `0.67`, with
  positive values in 20/23 primary groups. This is an important local-geometry
  baseline and limits a context-only interpretation.
- **The W1b primary mean hides period heterogeneity.** Within the same 23
  primary groups, 13 have `P = 30` and 10 have another period. The table gives
  unbootstrapped subgroup means for `C_ctx` and `C_ctx − C_ctx_mask`; these
  are descriptive splits, not additional inferential tests.

  | Arm | P=30, n=13: C_ctx / contrast | Other periods, n=10: C_ctx / contrast |
  |---|---:|---:|
  | PCW-k3 | −0.112 / −0.053 | +2.062 / +1.629 |
  | Denoise-k3 | −0.072 / +0.037 | +1.744 / +1.340 |
  | ClearCLIP-style ablation | +0.074 / +0.097 | +0.113 / +0.075 |

- **CLEAR terminology.** The legacy `CLEAR` / `CLEAR-k3` label should be read
  as **ClearCLIP 式部分末層刪除消融（移除末層 residual 與 FFN，未改
  attention affinity）** (*ClearCLIP-style partial final-layer deletion
  ablation*). The old label remains in the original result tables and JSON
  keys so their values and routing are unchanged.
- **W1c event coverage and replay semantics.** Only 42 events across 11 groups
  truly had both kinds of covering views for the same event; the larger
  view-level counts in the W1c table are not counts of independent paired
  events. Operation II replaces the time-nearest references, not the
  embedding-most-similar references. HYDRA's zero replay deltas are technical
  behavior of this fixed probe/replay path, not evidence of no anomaly or
  context effect.

## Not performed

- W1b′ and E1 implementation or execution (assigned to the separate S6_E1
  workstream).
- Any P5-result access, commit, or push.

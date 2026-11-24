# Round 5 result memo — frozen ViT4TS scale × view plug-in

**Decision:** `SCALE_ONLY_EXPLAINS_GAIN` for the tested, frozen construction. The deterministic scale-view candidate does **not** pass its ViT4TS improvement gate. Do not proceed to Phase 4 training from this result.

**Scope:** synthetic mechanism falsification only. It is not real-source confirmation, a benchmark result, or a novelty claim. Every event is centered at timestamp 360; the primary scoring domain is `[180,540)` (360 points). Test uncertainty resamples 30 independent base seeds, stratified across three generators (10 each), with 10,000 paired cluster bootstrap replicates.

## Phase 0: parity and geometry

- Pinned ViT4TS source commit: `0be0fc57112debc488b646202884547465d4a0fa`; all four source hashes passed.
- Frozen checkpoint: `timm/vit_base_patch16_plus_clip_240.laion400m_e31`, revision `6dbe024bee4f13f90ad3676d92957e68868a616d`, SHA-256 `f65b63daa30d38e9c4afe87ebd40140cee700cf0a1091711248f512f48706840`.
- Runtime: OpenCLIP 3.2.0, Torch 2.14.1, TorchVision 0.29.2, NumPy 2.4.6, SciPy 1.17.1, Matplotlib 3.11.2; CPU, eval mode, inference mode, all parameters frozen.
- P/M/L token shapes were `225×896`, `196×896`, and `169×896`. Official P-only and LMP reconstructions matched exactly (maximum absolute error `0`). Largest observed per-view projection discrepancy was `2.68e-7`; stitched LMP discrepancy was `3.21e-8`.
- The 720-point series uses nine 240-point views at step 60. Coverage by 60-point band is `[1,2,3,4,4,4,4,4,4,3,2,1]`; the common four-view interval is `[180,540)`. Full timestamp/view/phase keys and peer identities passed. P/M/L projected values were finite after the declared A5 handling; the upstream M/L maps each contained nine NaNs, with no infinities.
- The pairwise-support operator differed from MIN/MAX/MEDIAN/MEAN and fixed-view selectors on the frozen sentinel. Its phase-slot permutation was invariant to `1.33e-15`, as expected for the symmetric A2 statistic.

The first Phase 0 attempt used the default Python 3.14, which lacked `huggingface_hub`; it is retained as an environment failure record and produced no scores. Attempt 2 used the existing `clipts` environment and passed. The canonical preflight link points to attempt 2. No source code or protocol was changed after the runner hash was sealed: `0955f428c96ff4175cfdc5eb9f66a0b41a8352ffac4efa1c41ccb8600a10a7da`.

## Frozen run and audit artifacts

- The fixed reference memory used a separate bank of 12 normal support series. Raw-score encoding produced 366 series: 18 rank-fit, 18 gate-calibration, and 30 test bases × 11 paired conditions. The three generators were `near_resonant_ar2`, `two_frequency_chirp`, and `regime_switch_oscillator`.
- All 366 raw files exist with shape `9×240×4` (`P`, `M`, `L`, `LMP`); every value is finite. Total compressed score-array size is 21,566,905 bytes. No benchmark data were used. Event-condition labels were accessed only during the separate evaluation mode.
- `series_manifest.json` was serialized in compact JSON to reduce repository size from 70,981,698 to 16,899,380 bytes; its parsed contents and semantic SHA-256 still match `encode_manifest.json` exactly.
- No primary random-support donor was missing in `[180,540)`; all primary comparisons used the same 360 timestamps. Donor maps were paired across each base seed's condition variants.
- Encoding took 1,604.7 seconds total. Runner-reported shared encoding/render/readout averaged 4.25 seconds per series (0.472 seconds per view), excluding shared support encoding. Evaluation post-processing took 10.12 seconds; that reported timer excludes encoder work, AP/bootstrap computation, and report writing.
- Raw arrays and aligned keys are in `raw_scores/`, `series_manifest.json`, and `timestamp_mapping_manifest.json`. Calibration state, metrics, and the exact runner/configuration hashes are retained alongside them.

## Primary result

Primary local-detail macro point AP, averaged over the paired test base seeds:

| Arm | Macro AP |
|---|---:|
| `LMP_RAW` | 0.3289 |
| `P_RAW` | 0.5309 |
| `LMP_CAL` / `S00` | 0.2704 |
| `P_CAL` | 0.5370 |
| `E_ONLY` | 0.4730 |
| `S10` (calibrated LMP + scale excess) | 0.4778 |
| `REDUCER_MEAN` | 0.4778 |
| `S01` (calibrated LMP + view support) | 0.2991 |
| `S11` candidate | 0.3321 |
| `S11_PHASE_SLOT_PERM` | 0.3321 |
| `S11_RANDOM_VIEW_SUPPORT` | 0.2692 |

Paired contrasts (95% cluster-bootstrap intervals):

| Contrast | Mean Δ AP | 95% CI | Reading |
|---|---:|---:|---|
| `S11 − S00` | +0.0616 | [+0.0312, +0.0915] | Positive increment over calibrated LMP |
| `S10 − S00` | +0.2074 | [+0.1530, +0.2621] | Scale-excess constituent improves over base |
| `S01 − S00` | +0.0286 | [+0.0084, +0.0555] | View-support constituent also has a small positive increment |
| `S11 − S10` | −0.1458 | [−0.2024, −0.0920] | Candidate is substantially worse than scale-only constituent |
| `S11 − S01` | +0.0330 | [+0.0101, +0.0583] | Candidate exceeds view-only constituent |
| `S11 − LMP_RAW` | +0.0031 | [−0.0280, +0.0368] | Fails the required raw-LMP gain and CI gate |
| `S11 − P_CAL` | −0.2050 | [−0.2693, −0.1412] | Candidate is below calibrated P-only |
| `S11 − P_RAW` | −0.1988 | [−0.2600, −0.1382] | Candidate is below raw P-only |
| `S11 − random support` | +0.0629 | [+0.0316, +0.0936] | Aligned support beats the equal-cardinality random donor control |
| Operational factorial contrast | −0.1744 | [−0.2338, −0.1174] | Strongly negative for this fixed construction |

The A8 precedence therefore returns `SCALE_ONLY_EXPLAINS_GAIN`: `S10−S00` is positive with a CI lower bound above zero, while `S11−S10` has no positive increment. This label is **not** evidence that every view signal is useless: `S01−S00`, `S11−S01`, and `S11−random support` are positive. The supported conclusion is narrower: the proposed support-gated combination loses substantially to the scale-excess arm, and the full candidate fails to improve over the existing P-only path. `REDUCER_MEAN` exactly matches `S10`; the candidate is 0.1458 AP below that simple control.

## Family behavior and guards

Descriptive point AP (threshold-free) and q99-thresholded event recall (30 paired test bases; primary event families):

| Family | `LMP_RAW` AP | `P_CAL` AP | `S10` AP | `S11` AP | `S11` event recall |
|---|---:|---:|---:|---:|---:|
| `spike4` | 0.5489 | 0.8263 | 0.7581 | 0.4827 | 0.3333 |
| `reversal8` | 0.1089 | 0.2477 | 0.1976 | 0.1814 | 0.0958 |

`S11` is descriptively above raw LMP on `reversal8`, but below P-only and the simple scale-excess arm on both primary families. On `spike4`, candidate event recall is 0.3333 versus 0.2917 for `P_CAL`; point AP is 0.4827 versus 0.8263, and event IoU is 0.1038 versus 0.1419. These family summaries are descriptive; the preregistered inferential gate is the paired local-detail macro AP above.

The candidate's mean `S11−S00` local-detail AP was heterogeneous by generator: `−0.0003` on AR2, `+0.1793` on regime-switch oscillator, and `+0.0058` on chirp. Even in the regime-switch group, `S11` (0.4568) remained below `P_CAL` (0.6133) and `S10` (0.6147). This is a scoped clue for any future design, not evidence of generalization.

- Medium/long point-estimate guards passed their frozen margins separately. For `medium16`, AP change was `+0.0114` with CI `[−0.0410, +0.0650]` and event-recall change `0.0000` `[−0.0063, +0.0063]`; the AP interval crosses the −0.03 margin, so this is not statistically established noninferiority. For `long64`, AP change was `−0.0080` `[−0.0206, −0.0005]` and event-recall change `+0.0031` `[0.0000, +0.0094]`, both within the point-estimate guard.
- Relative benign FAR/episode gates passed their frozen point-estimate margins for normal, +8 phase, +3% period drift, line-width 2, and expanded-y nuisance. The benign FAR/episode guard uses the full 720-point domain; the primary event AP comparisons use the common four-view `[180,540)` mask. Point-FAR changes versus `LMP_CAL` ranged from `−0.00310` to `+0.00194`; episode changes ranged from `−0.1` to `+0.267` per series. The original evaluator omitted the protocol-required paired CIs for these benign deltas. The supplemental [benign guard CI audit](ROUND5_BENIGN_GUARD_CI_ADDENDUM.json) replays the fixed evaluator in memory and uses the same 10,000-resample seed; it confirms the stored means. Every FAR CI upper bound is below the `+0.01` margin, but the `phase_plus8` episode CI is `[−0.200, +0.667]`, crossing the `+0.5` margin. Thus the frozen point-estimate guard passes, while phase-shift episode no-harm is not established by its interval. This remains a relative screen, not a calibrated absolute FAR guarantee: full-domain held-out normal FAR was 4.31% for `S11` and 4.40% for `LMP_CAL`, versus 1.00% on the gate-calibration interval. Under expanded-y, full-domain FAR was 0.31% for `S11` versus 0.11% for `LMP_CAL`; this passed the frozen relative benign margin.
- `spike1` remains weak: `S11` point AP was 0.5402 versus 0.5903 for `P_CAL`, with event recall 0.8000 and 45.5% mean point false-positive fraction. The anomaly-under-renderer-nuisance secondary `spike4_linewidth2` had `S11` AP 0.3086 versus 0.6486 for `P_CAL`; it was not treated as a benign FAR case.
- Within-timestamp phase-slot label permutation changed `S11` by at most `1.33e-15`, as the A2 pair statistic is symmetric. This arm is an invariance diagnostic, not a destructive phase-mismatch test. The random-donor null did reduce AP; no claim is made that phase-specific correspondence itself was tested.

## Decision and next gate

This frozen plug-in is a scoped no-pass for ViT4TS improvement. Do not train a residual gate or adapter and do not claim a method-ready result. A follow-up, if selected, must be a new pre-registered experiment that directly addresses the strong P-only baseline and the lost gain versus `S10`/mean reduction; it should add a true cross-phase donor-mismatch control if phase alignment is part of the proposed mechanism. The current synthetic result does not satisfy the real-source gate: no eligible real dataset or external-owner confirmation was established, so any real confirmation remains outstanding.

Artifacts: `ROUND5_PROTOCOL.md` and Amendments A1–A8; `round5_scale_view_plugin.py`; `phase0_preflight.json` (canonical link to attempt 2); `encode_manifest.json`; `generator_seed_manifest.json`; `series_manifest.json`; `timestamp_mapping_manifest.json`; `raw_scores/`; `rank_calibration_tables.npz`; `calibration_state.json`; `round5_metrics_by_seed.json`; `round5_result.json`; and the supplemental `audit_round5_benign_cis.py` / `ROUND5_BENIGN_GUARD_CI_ADDENDUM.json`.

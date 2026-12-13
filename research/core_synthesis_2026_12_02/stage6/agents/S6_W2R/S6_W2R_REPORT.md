# S6 W2-R run and analysis report

**Primary analysis complete — `W2R_NOT_SUPPORTED` (2026-12-13).**
Only R3 passed. C improved on B on the natural task, but the registered
VUS-PR comparison with C-shuffle was inconclusive, the masking contrast
reversed under the common denominator, and the normal-repeat guard failed.
Under §6 this is “other”; none of the positive W2-I §2 rows applies.
There is no established pairing-consistency benefit or repair of copy masking.
C-xshuffle and C-scalar were **not executed** (W2-A1); vector necessity is untested.

## Primary results and audit

[Archived analysis](analysis.json.gz): Kuo `~/HDD/S6_W2R_RUN_20261210/training/analysis.json`,
00:45:57 +08:00, 10,945,522 bytes uncompressed. Verified original SHA-256
`b7b2d12407ccc00909b1cb0059e98009e10413ee01709e290b85cea16121034d`.
`PASS_W2R_PREREGISTERED_R1_R4_ANALYSIS` means the analysis ran successfully.
Recomputing R1–R4 from archived group and seed data reproduced the decision
and numerical outputs within 1e-10. All intervals below are paired group
bootstrap 95% intervals (10,000 draws, seed 202712100601) unless marked
one-sided. Three-seed point probabilities were averaged before scoring.

### Natural task (511 sequences, 381 equally weighted source groups)

| Contrast | VUS-PR [95% CI] | AP [95% CI] |
|---|---:|---:|
| C − B | +0.007813 [0.002727, 0.012979] | +0.008452 [0.003106, 0.013933] |
| C − C-shuffle | +0.003211 [−0.002332, 0.008479] | +0.007378 [0.001866, 0.013116] |
| C-shuffle − B | +0.004601 [−0.000672, 0.010130] | +0.001074 [−0.004896, 0.006945] |
| B − A | +0.034583 [0.023221, 0.046515] | +0.037188 [0.025718, 0.049274] |

B − A AP was calculated from the archived group maps with the frozen bootstrap;
the JSON's named AP contrasts contain the first three rows. A is the query-feature
baseline conditional on shared PCW fitted across the sequence, not a reference-free pipeline.

**R1 failed.** C − C-shuffle VUS-PR includes zero and seed 20261210 is
negative. Positive secondary AP cannot replace this endpoint. P5 RR − RR-shuffle
VUS-PR reference: +0.0044 [−0.003, 0.011]. Seed points in order 20261208/09/10:

| Contrast | VUS-PR | AP |
|---|---|---|
| C − B | +.006411 / +.007033 / +.002260 | +.002853 / +.009799 / +.004625 |
| C − C-shuffle | +.004350 / +.000910 / −.004190 | +.003568 / +.001163 / +.003693 |
| C-shuffle − B | +.002061 / +.006123 / +.006450 | −.000715 / +.008636 / +.000932 |

| Group means or differences | A | B | C | C-shuffle |
|---|---:|---:|---:|---:|
| VUS-PR | .810643 | .845226 | .853039 | .849827 |
| AP | .423940 | .461129 | .469581 | .462202 |
| VUS-PR, MULTI (313 groups) | .85809 | .88024 | .88606 | .88429 |
| VUS-PR, NONUCR (41) | .76248 | .77467 | .78124 | .78025 |
| VUS-PR, UCR (29) | .35424 | .55840 | .58702 | .57020 |
| VUS-PR minus PCW_x30 | +.061440 | +.096023 | +.103836 | +.100625 |
| AP minus PCW_x30 | +.049270 | +.086458 | +.094910 | +.087532 |

Strata are nonadditive: one MULTI/UCR and one MULTI/NONUCR group overlap.
At 1% budget, event recall differences were C − B +.005230 [−.009335, .019645]
and C − C-shuffle +.001166 [−.013204, .015434]. Both event-length cutoffs
were one point, leaving the middle bin empty. The “long” bin (>1 point,
268 groups) gave +.010140 [−.009001, .029748] and +.002738 [−.015664, .021175],
respectively. These are event hits, not within-event point coverage.

### P-REF (16 UCR groups)

Masking = A − F5 (perturbed; smaller is better); normal repeat = E5 − A0.
These are **conditions** within each arm. Own z divides each group's raw
difference by max(arm A-condition anchor IQR, arm ε); fixed z uses B's IQR
and ε for all arms. ε is the 10th percentile across the 16 evaluation groups.
The small denominators amplify raw differences. All 11-anchor group IQRs
are in `p_ref_arm_specific_anchor_iqr_by_group`.

| Quantity | A | B | C | C-shuffle |
|---|---:|---:|---:|---:|
| Median anchor IQR | .1291851 | .0282296 | .0129556 | .0058794 |
| ε | .02558734 | .00023466 | .00058388 | .00014504 |
| F5 masking, own z | 0 | 281.648 | 101.178 | 256.061 |
| F5 masking, fixed B z | 0 | 281.648 | 271.140 | 217.859 |
| F5 masking, raw | 0 | .199026 | .198178 | .173557 |
| Normal repeat, own z [95% CI] | 0 | −10.941 [−27.954, −.392] | −15.536 [−32.638, −.957] | −35.243 [−92.651, −.317] |
| Normal repeat, fixed B z [95% CI] | 0 | −10.941 [−27.954, −.392] | −22.623 [−58.223, −.075] | −2.994 [−13.451, 4.300] |
| Normal repeat, raw | 0 | −.040438 | −.052660 | −.025742 |
| C5 masking, own / fixed / raw | 0 | 331.342 / 331.342 / .256212 | 109.078 / 302.597 / .253245 | 363.840 / 289.737 / .249374 |
| Exact F5, own / fixed / raw | 0 | 288.200 / 288.200 / .211036 | 115.228 / 292.559 / .219045 | 302.981 / 251.424 / .188255 |
| Exact C5, own / fixed / raw | 0 | 345.843 / 345.843 / .263169 | 120.064 / 312.011 / .260232 | 387.033 / 302.641 / .256571 |

K=8 support after deduplication: F5 averaged 1.308 copied slots per patch
(0–2), C5 3.969 (0–5). Across patches the mean distinct starts per query
were 4.8125/5 and 5/5 respectively; both pooled unions were 5/5. F5 does
not test simultaneous masking by many copies in long events.

| Contrast | Own z [95% CI] | Fixed B z [95% CI] | Raw [95% CI] |
|---|---|---|---|
| Masking C − C-shuffle | −154.883 [−372.097, 12.308] | +53.281 [−1.714, 127.952] | +.024621 [−.021249, .066320] |
| Masking C − B | −180.470 [−404.167, 6.683] | −10.508 [−46.505, 15.734] | −.000848 [−.038153, .042696] |
| Repeat C − C-shuffle | +19.707 [−13.196, 71.152] | −19.629 [−48.023, .056] | −.026918 [−.060276, −.004022] |
| Repeat C − B | −4.595 [−23.506, 11.847] | −11.682 [−38.191, 3.353] | −.012222 [−.035125, .005187] |

Intervals not directly emitted (including R4 two-sided limits) use the same
bootstrap on the archived paired group differences. Seed masking differences:

| Contrast | Own z (08 / 09 / 10) | Fixed B z | Raw |
|---|---|---|---|
| C − C-shuffle | −1659.609 / −2305.322 / +14.804 | −364.723 / +18.186 / +345.398 | −.033975 / +.018968 / +.088870 |
| C − B | −870.419 / +185.621 / +306.421 | −581.658 / +80.535 / +55.388 | −.075993 / +.017983 / +.055467 |

- **R2 failed:** the two-sided upper limit is positive, fixed B reverses
  sign, and the third seed is positive. C-shuffle − B masking = −25.587 z
  (absolute gap > .25), triggering `PREF_SHUFFLE_UNRELIABLE`. The extra
  C − B gate also fails (upper limit +6.683).
- **R3 passed as a point guard only:** C − B VUS-PR ≥ 0 and both masking
  estimates ≤ 0. This is not noninferiority or evidence of masking repair.
- **R4 failed:** own-z C − C-shuffle +19.707 exceeds +.25. One-sided 95%
  upper bounds (C − C-shuffle, C − B) are +62.976, +9.444 for own z and
  −1.329, +2.644 for fixed B. The rule uses points, not these bounds.

### R11 §11 checklist and W2-A2 limits

- **Pair disruption:** donor distance and Δt travel together, while q − r is
  recomputed against the current query. This tests joint consistency. In
  P-REF, anchor selections can themselves change with copy condition.
  Correct → shuffled means below use equal sequence weights for natural
  data (cosine sampled on up to eight queries), equal group weights for
  cache-only probe diagnostics. Valid fraction = 1 − masked fraction.

| Scope | Valid fraction | Distance | Δt (points) | cos(q,r) |
|---|---|---|---|---|
| Natural | .8325 → .7497 | .32539 → .32534 | −59.26 → −63.03 | .3490 → −.0009 |
| F5 query | .6194 → .4821 | .38062 → .39716 | −870.61 → −61.23 | .2388 → .0217 |
| A anchor | .4829 → .4126 | .39117 → .38947 | −60.34 → −57.43 | .2177 → −.0204 |

All 511 natural permutations stayed within sequence (261 circular shifts,
zero small-n cross-sequence fallbacks); mean label agreement 76.42%.
Mean attention entropy C / C-shuffle: 1.845 / 1.671 (1,533 receipts each).
The archive retains rank masses, five recall budgets, seed contrasts, nine
P-REF conditions, five exact supplements, and 28 K=8 support rows.

- **N1:** C OOF, 765 events in 202 groups, matching preflight. Event-reference
  removal minus five matched random removals: −.002865 [−.005893, −.000022].
  Relative to full: −.002450 vs +.000415. Mean fractions removed that were
  in the top-K union: 99.23% vs 95.83%. Events were averaged within group
  first. This label-based diagnostic does not establish causality or a
  deployable intervention.

| N1 subset | Events / groups | Difference [95% CI] |
|---|---:|---:|
| MULTI | 737 / 189 | −.003049 [−.006314, −.000056] |
| NONUCR | 26 / 13 | −.000186 [−.003343, .002940] |
| UCR | 2 / 1 | Counts only (<8 groups) |
| Early | 243 / 103 | −.008742 [−.013994, −.003929] |
| Middle | 314 / 145 | −.002397 [−.006955, .001657] |
| Late | 208 / 109 | +.001865 [−.001602, .005353] |

- **OOF:** verified 60 distinct fold/arm/seed bindings and 6,132 prediction
  hashes against held-out membership in the receipt; no train/test group
  overlap, none of the ten excluded groups in training. All 27 common-set
  audits passed. Training-only scalers matched, all checkpoints were final
  epoch 10. The `e142a3d` index fix restricts the mapping to each partition
  while preserving global indices; 511 unique indices, ten partition
  fingerprints and matching determinism checks. Sampling was reconstructed
  from recipe/seeds; no in-fit sample digests were logged. Store identity
  uses conversion and backup hashes plus fit dtype, not fit-time store hashes.
- **Precision:** A/B used fp32 storage, C/C-shuffle fp16, all compute inputs
  fp32. Conversion hashes match. Label-free C diagnostic (fold 1, seed
  20261208; four sequences, 32 queries): fixed selection max |Δp| .000121,
  RMSE .0000158; reselected .007178 and .000330. Any pair changed on
  .264% of query patches, mask disagreement zero. This subset does not
  establish full-pool equivalence, particularly for C − B.
- **Scope:** `PASS_R1_R4_CODE_AUDIT_PENDING_SECONDARY_CHECKS`. W1a halo ΔQ,
  INCART D-B and LEFT-k3 have no results. The primary decision is complete;
  the secondary checklist is not. Analysis runtime field: 10,782 s, peak RSS
  43.89 GiB. The 176,098 fit-seconds in the five fold receipts cover only
  the 30 C/C-shuffle fits. No result-driven rerun is called for.

## Run history

Frozen contract: `stage6/PREREG_W2.md` v3, preregistration commit `639d44b`.
As of **2026-12-12 +08:00**, the validated 511-sequence store, all 60
W2-A1-authorized A/B/C/C-shuffle fits, and all 6,132 OOF files pass inventory
checks. The fp16/float32 diagnostic and P-REF selection-count preflight pass.
After an initial environment-only import failure was corrected, P-REF stopped
with `UnboundLocalError` at `run_w2r_pref_scores.py:528`: the exact-score arm
loop was outside its exact-condition guard. Some query scores were computed in
memory, but the failed attempt wrote **no score file or receipt**. The owner
authorized the one-line indentation fix; three focused regression tests passed,
and the source scan found no similar unguarded conditional-use pattern. The
Kuo staged full suite had one unrelated supervisor-test/API mismatch (28
passed, 1 skipped when that test is deselected). The stale slot-9 lock was
verified as a dead same-host W2-R owner, backed up, and cleared. The
P-REF→N1→primary-analysis ran under a single-attempt `nohup` coordinator.
P-REF and N1 wrote receipts. The first primary
analysis stopped before loading either receipt or labels: its R11 support
audit requires deduplicated K=8 fields absent from the older cache-only
selection-count receipt. The process had already checked OOF identity,
coverage, and finiteness, but computed no outcome metrics and wrote no
`analysis.json`. A cache-only, no-encoder regeneration validated all 28
deduplicated K=8 support rows and confirmed that selection geometry and
non-diagnostic legacy fields are unchanged. The only receipt differences are
640 shuffle-marginal floating-point values (maximum absolute delta
2.98×10⁻⁸). The R11 adapter was corrected for the preflight's direct
single-row A-anchor schema; its targeted contract suite passed (28 passed,
1 skipped, 1 unrelated supervisor-API test deselected). At 16:38 PID 4066931
failed during reporting (`analysis_only_retry_20261212_111254.log`), before
writing a result. The primary seed summary now reads `_analyze_pref`'s
`per_seed_z` instead of `per_seed_primary_z`; imported `os` for atomic rename.
Both denominator summaries, N1 aggregation, strict JSON and rename passed a
smoke check. The original runner is backed up under `recovery/`. At 21:44:51
PID 1414877 restarted analysis only via `nohup setsid` (CPU, nice 10, 118 GiB
available); a fresh SSH session verified PPID 1, SID 1414877 and no TTY.
See `analysis_seed_key_20261212.log` for hashes and execution output.
W1a halo ΔQ, INCART D-B, and LEFT-k3 remain pending; C-xshuffle and C-scalar
remain deferred under W2-A1. No commit or push was performed.

The **08:50 +08:00** training-progress checkpoint and the detailed run notes
below are historical; they do not indicate that workers or a coordinator are
still active.

**Protocol disclosure:** model training proceeded without waiting for the
preregistered Claude Sonnet `READY_TO_RUN` review gate, following the owner's
explicit instruction to continue after smoke and parity passed. This is a
protocol deviation; it is not represented as a completed review.

## Implemented

The W2-R directory contains the pair selector and cache format, PCW/RR feature
preparation, all six equal-capacity model definitions, natural and
cross-sequence shuffle interventions, group-equal batch sampling,
training/retry primitives, inference/stitching, P-REF z and R1–R4 analysis, N1
replay, and the preflight scripts. The active score/analysis inventory is
limited to A, B, C, and C-shuffle; W2-A1 deferred-arm contrasts are explicitly
marked not executed, and C-scalar interpretation is not applicable until that
arm is completed. P-REF selection and label-only N1 counts are saved alongside
this report.

## Pre-training checks and counts

- Frozen P5 pool/fold map: **PASS** — 511 sequences, 381 groups, 101,998
  windows; exact sequence/group/fold match.
- P-REF fold membership: **PASS** — all 16 primary groups map to their held-out
  P5 fold.
- Selection parity: **PASS on CPU**, including the frozen P5 `knn_grid`
  implementation on `lab`.
- P-REF correct-pair copy counts: **PASS, cache-only** — all 32 required L12
  batches (1,600 unique rendered images) were present and read; zero encoder
  calls, labels, checkpoints, or model scores were used.
- N1 label-only applicability: **765 events / 202 groups** (counted under the
  frozen “overlaps another event” rule; windows overlapping only the target
  event are not event references):
  - MULTI: 737 / 189
  - NONUCR: 26 / 13
  - UCR: 2 / 1

Mean selected copied positions / mean masked K=8 slots per query-patch block
for the perturbed-copy mode:

| P-REF condition | Copies | Masked |
|---|---:|---:|
| A | 0.0000 | 3.1236 |
| B1 | 0.7178 | 3.1028 |
| C5 | 3.9689 | 2.4181 |
| D5 | 2.7222 | 2.7653 |
| F5 | 1.3078 | 3.0444 |
| DF5 | 1.2175 | 3.0975 |
| F8 | 1.8958 | 3.2167 |
| E5 | 4.7722 | 2.0642 |
| A0 | 0.0000 | 3.1019 |

For P-REF C-shuffle query transfers (mean selected copied positions / mean
masked K=8 slots):

| Condition | Copies | Masked |
|---|---:|---:|
| A | 0.0000 | 4.1369 |
| B1 | 0.1198 | 4.1308 |
| C5 | 0.5797 | 4.1281 |
| D5 | 0.4148 | 4.1267 |
| F5 | 0.9988 | 4.1431 |
| DF5 | 0.9692 | 4.1450 |
| F8 | 1.4978 | 4.1341 |
| E5 | 0.8215 | 4.1034 |
| A0 | 0.0000 | 4.1369 |

The A-condition cyclic anchor transfer averages **0.0000 copied positions /
4.6995 masked slots** over 176 anchor-patch blocks. Per-group post-mask KS
comparisons for distance, Δt, mask, and cos(q,r)—for both query transfers and
A-condition anchor transfers—and exact-copy supplements are in
`w2r_pref_selection_counts.json`. The completed score-based check is reported under R2.

## Cost and storage estimate

- 30 target fits (5 folds × 2 arms × 3 seeds), 10 epochs, effective batch 256,
  **91,440 optimizer steps**. The active microbatch is 16 with gradient
  accumulation; the optimizer batch and training recipe remain unchanged.
- Current planning estimate is about **9–10 wall hours** with two fold workers,
  based on the early optimized median of about 0.72 s per optimizer step.
  This excludes analysis and is subject to load and fold variation.
- Fully materialized float32 feature footprint: **160.2 GB** for the pool;
  **125.4–134.8 GB** for one outer-fold training partition, before Python and
  runtime overhead. The compact selection cache is 1.29 GB; expanded
  in-memory selection arrays are about 4.22 GB.
- Implemented a disk-backed memmap store with resume validation and
  per-sequence memmap residency release. Batch reference gathering now
  deduplicates across the whole batch, sorts by global token-file row, reads the
  memmap once, then gathers on device while prefetch overlaps model compute.
  On real fold-2 C batches (256 windows), median materialization fell from
  **1.560 s to 0.870 s** (1.79×); subsequent training logs showed fold-2
  medians of **0.823 s to 0.421 s**. Details are in
  `W2R_IO_BENCHMARK_20261211.json`. Two in-memory C fits were interrupted after
  1,778 / 1,762 optimizer steps, without receipts; those seeds restarted from
  step 0 in the same output tree. Fold concurrency is capped at two. Sampling,
  batch membership, effective batch 256, seeds, epochs, and optimizer recipe
  are unchanged.
- **Storage disclosure:** the C-family restart reads token vectors from a
  float16 backing file and casts them to float32 for training/inference
  computation. The original float32 token file is retained. Conversion covered
  all **511 sequences / 101,998 windows**; independent output-file SHA-256,
  source index/receipt backups, store contract, and CPU tests passed (19
  passed, 1 skipped). Float32→float16 token rounding RMSE was
  `6.9412e-6`, maximum absolute element error `2.4414e-4`, and maximum
  per-patch L2-norm error `1.8758e-4`. Logical store bytes fell from
  `87,903,622,406` to `46,778,028,806`. The first conversion attempt stopped
  safely because it compared raw-L12 provenance hashes to PCW-transformed
  memmap values; the corrected converter preserves the former and records
  separate hashes for both stored PCW banks. Its 41.1-GB partial sidecar was
  retained as `pcw_tokens.float16.failed_attempt1.tmp`; the logical store-size
  comparison excludes this preserved failed-attempt artifact.

Full per-sequence counts and cost details are in `w2r_preflight_counts.json`.

## Historical validation and run log

- Synthetic end-to-end training/inference smoke, CUDA/CPU selection parity,
  and actual P5 `knn_grid` parity passed; maximum observed distance delta was
  below `6e-8`. Latest formal Kuo contract tests: **23 passed, 1 skipped**.
  Stage 7 shared-fraction/stale-lock checks: **2 passed**.
- P-REF cache-only selection/count preflight and N1 label-only applicability
  counts passed. The queued coordinator now exports the required `S4LAB_*`
  overrides for the VUS-PR metric import.
- W1a fold-isolation preflight passed for all **40 groups**: each group is in
  the frozen P5 pool and assigned to its held-out fold; all **10** lineage-
  excluded groups are absent from the training pool. This audit read no labels,
  scores, or metrics. Receipt: `w1a_lineage_preflight.json`.
- Float16 conversion validation completed at **2026-12-11 00:15 +08:00**.
  The active format is `S6_W2R_PCW_TOKEN_MEMMAP_F16_V1`; the original
  float32 file and matching index/receipt backups are present. Initial
  two-fold training restart was launched at about **00:17 +08:00**.
- The earlier legacy workers were stopped only after the real-data batch
  benchmark showed a clear speedup. The replacement uses global batch-level
  token-row deduplication and 16-window microbatches with 16-way gradient
  accumulation; the effective optimizer batch remains 256. At the earlier
  **03:25 +08:00** observation, optimized C/seed `20261208` had reached
  optimizer steps 1,877/3,120 (fold 1) and 1,921/3,020 (fold 2). Recent median
  optimizer-step times were 1.345 s and 1.400 s; materialization medians were
  0.344 s and 0.366 s.
  The interrupted legacy C fits had no complete receipts; the lost in-memory
  steps are recorded in
  `training/io_optimization_restart_20261211.json`.
- **Failure audit:** earlier legacy training recorded a CUDA OOM in fold 1;
  the supervisor consequently returned a nonzero status and the pipeline
  retried while preserving outputs. This is classified as a resource/runtime
  failure, not a scoring or analysis failure. The incomplete legacy C fits
  without receipts were restarted from step 0 under the optimized two-worker
  setup; current logs show successful optimizer steps with microbatch 16 and
  effective batch 256. At that historical training-recovery point, scoring
  and analysis had not started.
- **Sequence-index incident and impact audit (2026-12-11):** the first
  post-C attempt to construct the fold-local C-shuffle training source raised
  `ValueError: natural shuffle sequence indices do not match fold sequences`.
  The fold runner correctly supplied the frozen **global 511-sequence P5
  `sequence_index` map**, while `build_selection_interventions` incorrectly
  required its keys to equal the current fold partition. The exception occurred
  during C-shuffle source construction, before any C-shuffle selection,
  optimizer fit, or C-shuffle OOF write. The fix keeps the original global
  index values and filters only keys from other folds; it does not reassign
  folds, alter the within-fold donor derangement, or change the registered
  seed `NATURAL_SHUFFLE_SEED + sequence_index`. The regression test passed.
  A CPU audit on three real fold-1 training sequences found the C-path selected
  pairs and gathered pair-token tensors bit-identical to the stored selections;
  global-map and fold-only-map C-shuffle selections and receipts were also
  bit-identical, with seeds 20261216, 20261217, and 20261219. Receipt inventory
  confirmed **15 A + 15 B + 6 C fits**, zero completed C-shuffle fits, and zero
  C-shuffle OOF files at restart. Thus no completed fit was affected and the
  active C-shuffle schedule does not need to stop. Full audit and checkpoint /
  receipt hashes: `training/sequence_index_bug_impact_audit.json`; recovery
  record: `training/recovery_events.jsonl`.
- At this historical checkpoint, Stage 7 retry10c's full-pool encode was
  stopped/incomplete and deferred C-xshuffle/C-scalar remained unscheduled.
  Stage 7's full-pool encode subsequently completed on 2026-12-12; this does
  not change W2-A1's deferred-arm scope.
- At that observation, available RAM was **93 GiB** and W2-R remained at two
  workers. Kuo load average was about **20.4**, so the `<16` scale-up condition
  was not met. Stage 7 had resumed two retry10c shards at 03:22; its measurable
  30-minute rate window is being observed before any scale-up decision. Shared
  GPU fraction was
  **0.85/0.95** (two W2-R workers at 0.05 each, E1 at 0.25, and two Stage 7
  shards at 0.25 each).
- A guarded cleanup watcher (PID `1831996`) is waiting for the passing
  float16/float32 diagnostic. It will remove only
  `feature_store/pcw_tokens.float32`, after validating the diagnostic,
  conversion and file hashes, and confirming no process still maps that file.
  It preserves the float16 store, receipt/index backups and failed-attempt
  sidecar.
- The replacement resource helper/supervisor now uses the canonical
  `S4_LEDGER` slot locks, `free -g` available **≥6 GiB before launches**, pauses
  running work only below **4 GiB** (resuming at 6 GiB), removes the single-
  process RSS ceiling, and enforces at most **10 GPU PIDs** and total estimated
  fraction **≤0.95**. Unknown GPU owners are conservatively budgeted at 0.25.
  Retry-safe stage coordination and the persistent Kuo watchdog are deployed
  and active. Fold receipts capture batch-materialization time, synchronized
  optimizer-step time, physical bytes read, major page faults, and process CPU
  time. The early optimized median is about 0.72 s per optimizer step.
- The natural analysis now includes the preregistered PCW_x30 baseline. The
  cached-grid readout smoke passed on a real 4,031-point sequence. The
  score-dependent P-REF shuffle reliability check triggered the additional
  C − B rule, as reported above.
- Not yet run: W1a halo ΔQ scoring, INCART D-B scoring, and the LEFT-k3
  comparison. They will be reported as not completed if they cannot be
  finished within the current run; no substitute or inferred result will be
  presented.

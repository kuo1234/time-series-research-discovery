# S6 W2-R run and analysis report

**Status: `W2_A1_C_AND_C_SHUFFLE_RUNNING — ANALYSIS_PENDING`.**

Frozen contract: `stage6/PREREG_W2.md` v3, preregistration commit `639d44b`.
The validated 511-sequence store is active on Kuo. The original float32 token
bank and provenance receipts remain preserved. Under W2-A1, only C and
C-shuffle are being trained (5 folds × 3 seeds each); C-xshuffle and C-scalar
are deferred and must be reported as **not executed**. The 30 completed A/B
fits and all 3,066 A/B OOF predictions were retained. The optimized restart is
active under coordinator PID `1710095`, supervisor PID `1805953`, and fold
workers `1805983` / `1805990` (folds 1 / 2); the effective W2-R concurrency cap
is two. At the latest check these workers were training C, seed `20261208`,
without a completed C receipt yet. No outcome analysis is complete.
No commit or push was performed.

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
`w2r_pref_selection_counts.json`. The score-based
`PREF_SHUFFLE_UNRELIABLE` flag cannot be evaluated before model scores exist.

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

## Validation, active run, and remaining work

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
  accumulation; the effective optimizer batch remains 256. On the latest
  observation, optimized C/seed `20261208` had reached optimizer steps 737/3120
  (fold 1) and 756/3020 (fold 2), with recent materialization around 0.35–0.50 s.
  The interrupted legacy C fits had no complete receipts; the lost in-memory
  steps are recorded in
  `training/io_optimization_restart_20261211.json`.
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
  score-dependent P-REF shuffle reliability check and conditional R2 rule
  remain pending model scores.
- Not yet run: W1a halo ΔQ scoring, INCART D-B scoring, and the LEFT-k3
  comparison. They will be reported as not completed if they cannot be
  finished within the current run; no substitute or inferred result will be
  presented.

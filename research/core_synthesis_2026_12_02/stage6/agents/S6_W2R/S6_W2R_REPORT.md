# S6 W2-R run and analysis report

**Status: `C_FITS_RUNNING_ON_VALIDATED_FP16_STORE — ANALYSIS_PENDING`.**

Frozen contract: `stage6/PREREG_W2.md` v3, preregistration commit `639d44b`.
The validated 511-sequence store is active on Kuo. The original float32 token
bank and provenance receipts remain preserved; the C-family fits were restarted
from their beginning against the audited float16 token bank. Coordinator PID
`1436770` and watchdog PID `1436771` are active, with two fold workers
(`1436844`, `1436852`). The 30 completed A/B fits and all 3,066 A/B OOF
predictions were retained. No C fit receipt or outcome analysis is complete yet.
No commit or push was performed.

**Protocol disclosure:** model training proceeded without waiting for the
preregistered Claude Sonnet `READY_TO_RUN` review gate, following the owner's
explicit instruction to continue after smoke and parity passed. This is a
protocol deviation; it is not represented as a completed review.

## Implemented

The W2-R directory contains the pair selector and cache format, PCW/RR feature
preparation, all six equal-capacity model arms, natural and cross-sequence
shuffle interventions, group-equal batch sampling, training/retry primitives,
inference/stitching, P-REF z and R1–R4 analysis, N1 replay, and the preflight
scripts. The code includes fail-closed input, shape, finiteness, and result
checks. P-REF selection and label-only N1 counts are saved alongside this
report.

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

- 90 fits (5 folds × 6 arms × 3 seeds), 10 epochs, **274,320 optimizer steps**.
- Heuristic training estimate: **5.2–26.2 GPU hours**, anchored conservatively
  to the P5 EGR-RR receipt (69.14 s / 3,020 steps) and a 3×–15× pair-compute
  factor. This is a planning range, not a benchmark.
- Fully materialized float32 feature footprint: **160.2 GB** for the pool;
  **125.4–134.8 GB** for one outer-fold training partition, before Python and
  runtime overhead. The compact selection cache is 1.29 GB; expanded
  in-memory selection arrays are about 4.22 GB.
- Implemented a disk-backed float32 memmap store with resume validation and
  per-sequence memmap residency release. After the initial five-worker C run
  showed sustained I/O waits, the incomplete C fits were stopped; no C
  checkpoint or receipt existed. Batch reference gathering was changed to
  group by sequence, deduplicate token rows, sort mmap reads, then restore the
  original batch order. Fold concurrency is capped at two; sampling, batch
  membership, seeds, steps, and optimizer recipe are unchanged.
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
  below `6e-8`. Formal Kuo contract tests: **19 passed, 1 skipped**. Stage 7
  shared-fraction/stale-lock checks: **2 passed**.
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
- At **00:18 +08:00**, `free -g` showed **64 GiB available**. Stage 7 PID
  `1417374` remained untouched. The active GPU processes were that Stage 7
  process plus W2-R fold PIDs `1436844` and `1436852`; their shared slot
  fractions were each **0.25**, total **0.75**, with a configured maximum of
  two concurrent W2-R folds. No vLLM process was present. Both workers were
  still loading/mapping data; there were not yet new C fit receipts.
- The replacement resource helper/supervisor now uses the canonical
  `S4_LEDGER` slot locks, `free -g` available **≥6 GiB before launches**, pauses
  running work only below **4 GiB** (resuming at 6 GiB), removes the single-
  process RSS ceiling, and enforces at most **6 GPU PIDs** and total estimated
  fraction **≤0.95**. Unknown GPU owners are conservatively budgeted at 0.25.
  Retry-safe stage coordination and the persistent Kuo watchdog are deployed
  and active. Fold receipts capture batch-materialization time, synchronized
  optimizer-step time, physical bytes read, major page faults, and process CPU
  time; the first restarted C receipt will establish an empirical runtime
  estimate.
- The natural analysis now includes the preregistered PCW_x30 baseline. The
  cached-grid readout smoke passed on a real 4,031-point sequence. The
  score-dependent P-REF shuffle reliability check and conditional R2 rule
  remain pending model scores.
- Not yet run: W1a halo ΔQ scoring, INCART D-B scoring, and the LEFT-k3
  comparison. They will be reported as not completed if they cannot be
  finished within the current run; no substitute or inferred result will be
  presented.

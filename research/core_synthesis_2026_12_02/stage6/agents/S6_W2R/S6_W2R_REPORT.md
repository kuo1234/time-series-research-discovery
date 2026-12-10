# S6 W2-R pre-training implementation report

**Status: `PRETRAINING_CHECKS_PARTIAL — NOT READY_TO_RUN`.**

Frozen contract: `stage6/PREREG_W2.md` v3, preregistration commit `639d44b`.
No W2-R training, metric scoring, commit, or push was performed.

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
- The present batch-source API expects materialized sequence feature objects.
  A disk-backed/mmap path or explicit high-RAM capacity confirmation is
  required before any fold run.

Full per-sequence counts and cost details are in `w2r_preflight_counts.json`.

## Validation hosts and remaining gates

- `lab` (CPU): **14 tests passed**, including actual P5 `knn_grid` parity.
- `kuo` (CPU): frozen pool/fold, label-only N1, and P-REF cached-token
  preflights. No CUDA tests were run; shared-GPU capacity was not cleared for
  a safe CUDA/CPU parity run.
- Local `compileall` and `git diff --check`: pass.
- Still required before any training: CUDA/CPU selection parity; the
  preregistered Claude Sonnet read-only review; a disk-backed fold data path
  and end-to-end fold training/scoring integration. The P-REF shuffle
  structural marginals are now computed; the registered score-dependent
  reliability flag and conditional R2 check remain post-training gates.

Therefore this report does **not** declare `READY_TO_RUN`. The registered
training stop was respected.

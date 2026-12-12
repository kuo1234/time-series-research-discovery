# S6_ALIGN implementation and readiness report

## Scope and status

This follows `stage6/PREREG_ALIGN.md` v1 as amended by ALIGN-A1/A2
(`7e71a29`, `adf53f5`). The four arms and AL1–AL4 are unchanged. ALIGN-A1
reuses W2-R `B` and `C` as `B` and `C-full`; only `C-align` and `C-misalign`
are newly trained: **15 fits per arm, 30 total** (5 folds × 3 seeds × 2 arms).
No natural-data fit, OOF prediction, P-REF score, or research metric has been
produced.

The W2-R primary completion gate expects **15 `C` and 15 `C-shuffle` fits,
30 primary fits total**. It separately verifies 15 `B` fits for reuse. The
current W2-R supervisor records all five C/C-shuffle folds as complete; B is
represented by its per-fit receipts rather than those fold receipts. The ALIGN
run failed at step 3 before a preflight receipt was written. No smoke test,
ALIGN fit, P-REF score, or AL1–AL4 analysis has started.

## A2 implementation

- **Reuse binding:** the preflight now records one composite SHA-256 binding for
  all 30 reused W2-R `B`/`C` checkpoints, fit receipts and held-out OOF files;
  the five fold receipts and supervisor; per-fold scaler state; seeds and arm
  map; the pool manifest; and the verified fp16 store receipt, token file,
  selection arrays, masks and fold indexes. It also binds the registered
  `lab.vus_pr` implementation, its metric-vendor Python sources, and the
  S6_ALIGN analysis evaluator. Fold training, P-REF scoring and analysis
  validate that same binding; any changed W2-R/evaluator artifact fails closed
  and requires a new whole-set preflight/rebinding.
- **Diagnostics:** OOF receipts and analysis now report, overall and by
  `UCR`/`MULTI`/`NONUCR`, the confidence-valid lag histogram, fallback rate,
  clipping rate, realized C-align/C-misalign candidate-band overlap (including
  overlap fraction and Jaccard), and the rate at which C-align's top-cosine
  band candidate equals the frozen C-full patch. Seed-level summaries are also
  emitted. Pooled counts use one selected query-patch/reference pair per seed;
  a lag is valid at the frozen confidence threshold.
- **Tests and fixed rules:** confidence failure sends both alignment arms to
  the same frozen C-full patch. Equal correlation maxima deterministically
  choose the numerically smallest signed lag (the most-negative lag on the
  ascending lag grid). The lag estimator accepts only raw waveform windows;
  label permutation is tested against the frozen selection and candidate
  gather, while labels remain available only to the target builder.

## W2-R receipt schema correction and resume gate

- **Original ALIGN assumption (incorrect):** every W2-R `fold_receipt.json`
  contains `run_phase == "primary"` and lists all reusable arms. This caused the
  2026-12-12 step-3 preflight failure; no W2-R receipt was changed to satisfy
  the assumption.
- **Observed W2-R schema:** `training/W2R_RUN.json` names `C` and `C-shuffle`
  as the executed training arms, with `C-xshuffle` and `C-scalar` deferred.
  Each of the five fold receipts has no `run_phase` key and lists six fit rows
  for `C`/`C-shuffle` only. The `B` arm is instead evidenced by its own
  `PASS_TRAINED` fit receipt per fold/seed; it is not inferred from
  `C-shuffle`, nor falsely expected in the C/C-shuffle fold roster.
- **New fail-closed decision:** verify manifest protocol/path/folds/arm rosters;
  exact fold/seed/status for every B, C, and C-shuffle fit receipt; fold and
  seed identities for the nested C/C-shuffle receipts; expected recipe fields
  and parameter count; and stable canonical SHA-256 hashes of the recipe
  settings actually present in receipts. W2-R does not serialize a recipe hash,
  so ALIGN computes that hash from the receipt fields and records the missing
  upstream hash explicitly. Dynamic GPU fraction and fold-derived `pos_weight`
  are validated and recorded separately, not mistaken for invariant recipe
  fields.
- **Artifact binding:** independently verify the read-only store inventory and
  copy-receipt SHA; hash all B/C/C-shuffle checkpoints and fit receipts; verify
  B/C OOF identity and geometry; hash the exact C/C-shuffle OOF file roster;
  and add the W2-R manifest, adjacent store receipt, and C-shuffle checkpoint,
  fit-receipt, and OOF hashes to the composite reuse binding. Preflight rejects
  any inventory, arm, seed, settings, or SHA mismatch.
- **Delayed-arm timing:** W2-R fit receipts have no JSON timestamp field.
  ALIGN records their filesystem `st_mtime_ns`; if deferred artifacts exist,
  their supervisor `started_unix` and receipt mtimes must prove they started
  after every primary receipt. In the observed run, no deferred supervisor,
  status file, or deferred output root exists, so the receipt records
  `DEFERRED_PHASE_NOT_STARTED`.
- **P5 crop correction:** the first corrected step-3 attempt then found an
  ALIGN raw-length assumption: a `crop=True` MITDB CSV contains the full source
  signal (650,000 points), while the frozen P5 sequence is its first 40,000
  points (`T=40,000`, 664 windows). P5's registered rule is first-40k cropping.
  ALIGN now reads only `Data`, applies that exact crop when the manifest says
  `crop=True`, and still requires an exact length match for uncropped series.
  Preflight, smoke, and fold input loading use the same rule; a regression test
  checks both the crop boundary and fail-closed uncropped behavior.
- **Shared resource guard:** the AL1–AL4 analyzer now checks the W2-R central GPU
  ledger and critical-memory pause guard at startup, every ten sequences, and
  before writing results. Its analysis receipt records each observed GPU
  fraction and memory check.
- **Negative tests:** wrong arm/fold/seed identity, missing recipe fields,
  changed checkpoint/OOF SHA, and deferred-start ordering violations must fail.
- **Safe continuation:** the unattended runner accepts only
  `--resume-from-step 3` or `--resume-from-step 4` for this exact FAILED run,
  or step 4 if durably waiting on a higher-priority gate. It revalidates durable
  PASS evidence and the preflight binding, rejects
  existing downstream outputs, active orchestrators, and active ALIGN workers.
  A step-4 process may also be safely restarted only when its durable progress
  proves it was waiting on higher-priority GPU work; the interrupted attempt is
  preserved in state history.
- **GPU priority update (2026-12-12):** the order is S7 four-ID re-encode,
  Stage 8 G1′/Qwen4, then ALIGN. Before any ALIGN GPU work, the scheduler waits
  for an explicit successful S7 repair status proving four IDs or a previously
  observed S7 encode process to end, and reads only
  `~/vlm4ts_stage8/g1prime_a4_20261212_r2/g1prime_waiter_status.json`.
  Stage 8 releases the gate only for exact `COMPLETE` or `FAILED_CLOSED` status
  with `service_closed: true`; missing, malformed, `FAILED_CLOSURE_UNVERIFIED`,
  `RUNNING`, `waiting_for_s7`, and all other values keep ALIGN waiting. The old
  `g1prime_a4_20261212/service_status.json` is not read. Wait reasons are
  written to orchestrator progress. ALIGN still uses at most two folds, slots
  6–9, and the shared 0.95 GPU-fraction ceiling.
- **Priority-gate observations:** S7 retry 3 is now running
  `reencode_four_ids_frozen_tree` for the four target IDs; its status is
  `RUNNING`, so no successful four-ID completion receipt exists yet. The new
  G1′ waiter status is `RUNNING` with stage `waiting_for_s7` and
  `service_closed: false`, so the priority gate remains closed.
- **Smoke resume correction:** after preflight PASS, the first real-data smoke
  stopped before fitting because `run_align_smoke.py` did not import the raw
  signal loader. The import is fixed; no fold training directory or fit receipt
  exists. Resume from step 4 is waiting before GPU smoke; after both
  higher-priority jobs complete, it will rerun smoke and then launch fits.

## Interpretation limits (ALIGN-A2)

- **AL1 is not a single-factor alignment effect:** C-align versus C-full changes
  the search-range restriction, row constraint, and hard-versus-soft
  aggregation. AL2, using the same finite-band/soft pooling, tests whether the
  estimated center helps relative to the misaligned center.
- C-misalign is **not a strict no-signal negative control**: with bandwidth
  one, centers two columns apart share one candidate column.
- AL3 is a **point-estimate guard only**; passing it does not establish a
  positive increment over B.
- Even if every criterion passes, the maximum claim is: “Under this frozen
  pairing and supervision contract, estimated temporal alignment is more
  useful than the misaligned control.” No novelty claim over RegAD or InCTRL.

## Verification and gate

- Local S6_ALIGN tests: **41 passed, 3 skipped**; skips require PyTorch, which
  is absent in the local Python environment. The new receipt tests cover arm
  identity, missing recipe fields, checkpoint/OOF SHA mismatch, B's actual
  base-receipt schema, and delayed-arm ordering. `py_compile`, pilot shell
  syntax, and `git diff --check` passed.
- The A2 CPU-only binding tests cover 15-per-arm/30-total counts and fail-closed
  detection of checkpoint, OOF, and evaluator changes. The full label-source
  permutation test requires the Kuo PyTorch environment and has not yet been
  rerun there for A2. The remote S6_ALIGN suite passed **47 tests** with the
  designated G1′ waiter-status contract.
- No new ALIGN fit has started; no P-REF score or AL1–AL4 result has been
  produced. No commit or push was made.

Before starting formal fits, rerun the corrected step-3 preflight against the
existing read-only store receipt and registered evaluator paths. Any unverifiable
B provenance, missing recipe field, arm mismatch, or changed SHA must stop the
run. The latest run passed the full step-3 preflight and created the A2 binding,
then step 4 failed before GPU work because of the now-corrected smoke import.
Resume step 4 validated the PASS preflight evidence and is now waiting at the
priority gate: S7 retry 3 is still running, while the designated Stage 8
G1′ waiter status is `RUNNING`/`waiting_for_s7` with `service_closed: false`.
No smoke GPU run or ALIGN fit has started. The same unattended runner will
continue automatically only after successful S7 and a `COMPLETE` or
`FAILED_CLOSED` G1′ status with `service_closed: true`; retain the A2 binding
and diagnostics throughout.

# S7-P3 implementation status

Date: 2026-12-11

## Scope and safety

- Implemented only under `stage7/agents/S7_P3/`. `S7_P1/`, `S7_P2/`, and all
  `PREREG_*` files remain unchanged.
- P2 modules are imported read-only. P3 delegates the common input construction,
  fold/scaler orchestration, group sampling, targets, stitching, and score
  persistence to the P2 implementation.
- No production labels, P2 scores, or EDB labels/scores were opened. No formal
  fit was started; no commit or push was made.
- The runner is restricted to `kuo` GPU slots 6–9 and shares P2's 10-process,
  0.95 aggregate GPU-fraction, 6-GiB start RAM, and 4-GiB in-run RAM guards.
  It requires receipt-bound 589-ID tokens, Phase-1 result/unlock, completed P2,
  a passing P3 synthetic preflight, and the main-model notification before
  invoking a fit callback. The unlock must carry the current ten A4 bindings;
  the notification binds the Phase-1 result, unlock, P2 receipt, and preflight.
  Formal adapters enforce the registered three seeds, P2 recipe, CUDA device,
  and built-in trainer; runtime checks are required during training.

## Added

- `p3_model.py`
  - P3-RANK reuses the exact P2 model and adds one deterministic,
    train-fold-only event/hard-normal pair per sampled event, with the
    preregistered tie-breaks, group-equal weights, margin 1.0, and lambda 0.25.
  - P3-PATH implements the four-way `[P1, B0, local, contextual]` gate with a
    shared APP head and the preregistered local branch.
  - Reuses P2's seed, sampling, optimizer, hidden-context refresh, stitcher,
    clipping, and one-retry policy.
  - Provides a synthetic P2-vs-P3 batch timing utility and exact trainable
    parameter counter.
- `p3_pipeline.py`
  - Wraps the read-only P2 nested/final pipelines.
  - Writes per-fold input identity hashes for tokens, fixed expert scores,
    starts, context, train-only labels, source-group scaler IDs, and Phase-1
    outer selection. Compares fold assignments, expert order, scaler/context
    receipt, and Phase-1/token SHA bindings to the completed P2 receipt.
  - Passes only training-fold labels into each trainer.
- `p3_eval.py`
  - Computes paired group-bootstrap VUS-PR contrasts, centered bootstrap p
    values, two-arm Holm adjustment, fail-closed decision priority, all
    preregistered secondary contrasts, fixed 1% candidate/long-event metrics,
    per-seed/per-fold reporting, PATH gate distribution/entropy, and RANK pair
    counts.
  - Adds the P3−P2 patient-unit adapter for the frozen P5 INCART D-B bootstrap.
  - Implements the P3 portion of S7-EDB-A7 with fixed RANK → PATH selection.
- `p3_runner.py` and `p3_preflight.py`
  - Validate formal receipt chains, acquire/release only a P3-owned 6–9 slot,
    enforce runtime/RAM/shared-GPU limits, and block until the synthetic
    parameter/runtime preflight passes. Preflight must be run on `kuo` with
    CUDA and binds the current P3 model/pipeline/eval/runner/preflight and
    preregistration hashes.
  - Formal fitting requires an explicit audited callback; the runner does not
    itself load labels.
- `test_s7_p3_synthetic.py`
  - Exercises pair deduplication and group weighting, outer-label permutation
    invariance through synthetic P1 selection/P2 input construction/P3 nested
    orchestration, including each epoch's sampled RANK pairs and checkpoint
    fingerprint; also checks P2 input-identity diffs, Holm/decision order,
    synthetic OOF evaluation, D-B wiring, EDB ordering, and runner/preflight
    fail-closed behavior.

## Formal runner receipt contract

`run_authorized_formal()` accepts an authorization object with schema
`s7-p3-run-authorization-v1`, `host: "kuo"`, and six receipt bindings
(`p2_token_aggregate`, `phase1_result`, `phase1_unlock`,
`p2_training_receipt`, `p3_synthetic_preflight`, and
`main_model_notification`), each shaped as `{ "path": "...", "sha256": "..." }`.
The A4 unlock must contain its current ten `bound` SHA-256 fields and match the
589-ID cohort. The P3 notification schema is
`s7-p3-main-model-authorization-v1`; it requires `authorized: true`,
`authorized_by: "main_model"`, a nonempty note/time, and matching Phase-1,
unlock, P2-receipt, and preflight file hashes. This is the frozen receipt
interface the authorized caller must satisfy; no such formal receipts were
present or consumed in this implementation session.

## Verification

- `py_compile`: passed for all P3 Python files.
- P3 synthetic tests: **16 passed, 2 skipped**.
- P2 synthetic regression suite: **32 passed, 2 skipped, 6 subtests passed**.
- Combined: **48 passed, 4 skipped, 6 subtests passed**.
- The two P3 skips require PyTorch. PyTorch is not installed in this local
  environment, so the actual model parameter count, PATH softmax forward test,
  and P2-relative synthetic batch timing were not run here.
- The synthetic preflight command returned
  `BLOCKED_TORCH_UNAVAILABLE`; this is intentional and blocks formal training
  rather than substituting estimated timing or parameter values. The registered
  expected counts remain P2/RANK 530,212 and PATH 530,277; they still need the
  implemented counter and batch benchmark on the authorized kuo environment.
- Formal training, official P3 metrics, INCART score evaluation, and EDB scoring
  remain **NOT RUN**.

## S7-EDB P3 artifact compatibility

- A local synthetic integration test serializes the `evaluate_oof()` and
  `summarize_incart_p5_db_transfer()` outputs as JSON, then passes both objects
  unchanged into `S7_EDB.s7_edb_system_selector._validate_phase3()`. The reader
  accepts both P3 arms and their per-ID/INCART evidence; no interface mismatch
  was found. `S7_EDB/` was not modified.
- Latest local P3 synthetic run: **17 passed, 2 skipped**. The two skips remain
  PyTorch-dependent tests; no real labels or scores were used.

## 2026-12-14 update: retry, parallel evaluation, P2 fail-early (P4-A6)

- Numerical retry (R13 §1.2): `p3_isolated.fit_once` retries once, with the same seed,
  only when the child explicitly reports `FloatingPointError`. Any other error stops
  the run. Receipts record `attempt_count` and `numerical_retry_count`.
- Parallel official metrics (`s7_parallel_metrics.py`, installed by every controller).
  Each worker calls the unchanged `p2_eval.official_metrics_by_id` on one record.
  Workers are forked, single-threaded, at most 12, adaptive to load and RAM, and only
  start with at least 6 GiB available. Longest series go first; results are collected
  in the original order. Bootstrap, decisions and Holm are not touched. If the pool
  breaks (for example a worker is killed), the run recomputes serially.
- Verification on kuo with the real S4 harness:
  - 36 synthetic series with pool-sampled lengths: all 216 values bitwise identical,
    decisions identical. Serial 192.2 s, parallel 28.5 s (6.7×, 12 workers).
  - 3 real series (T = 1,000 / 23,703 / 900,000; zero-shot B0/R2/T7 scores only, no
    P2/P3/P4 outputs read): all 18 values bitwise identical.
  - The P3, P4 and PT dry-run evaluation JSONs are byte-identical to the earlier
    serial dry runs.
- Fail-early (`s7_p2_crosscheck.py`, P4-A6 / audit F2): before any GPU fit, the run
  recomputes VUS-PR from the loaded P2 OOF scores for 20 fixed IDs
  (seed 202712140058) and compares with P2's evaluation JSON, tolerance 1e-9. On a
  mismatch it stops with `P3_FAILED` and `failed_stage=P3_P2_CROSSCHECK`. The receipt
  is in `STATUS.json` (`p2_crosscheck`).
- kuo deployment `code_a2/`: PID 4077878 took over 3275319 from the same status file;
  the old status file was kept as `STATUS.pre_par.json`. 27 tests and the dry run pass.

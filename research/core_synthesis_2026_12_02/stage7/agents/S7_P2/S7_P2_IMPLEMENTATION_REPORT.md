# S7 Phase 2 implementation status

Date: 2026-12-11

## Added

- `encode_s7_p2_tokens.py`: frozen S4_BENCH renderer/encoder path; writes only
  layer-12 P-token column means `[n_windows, 15, 896]` (fp16 default), per-ID
  receipts, an aggregate receipt, and forward-batch rows to the central ledger.
  It is limited to slots 6–9 and requires a verified 589-ID Phase-1 completion
  receipt or the latest workflow log's successful full-pool encode marker. A
  0.05 CUDA allocator cap remains as a per-process safety ceiling; after the first
  forward batch, the owner record and ledger declaration are calibrated to the
  larger of the PyTorch reserved-memory fraction and the `nvidia-smi` process
  footprint. The 10-process/0.95-fraction and 6-GiB RAM gates remain enforced.
- `p2_data.py`: S7-A4 Phase-1 selection binding, B0/P1 score loading contract,
  P5-compatible per-column rank logits, token receipt checks, and train-only
  context scaling.
- `p2_model.py` / `p2_pipeline.py`: P5 APP-based APP, P2 gated, and gate-only
  arms; P5 A1-2 sampling/optimizer recipe; fold-local scaling; five outer folds;
  seed-mean probabilities; train-only final-model export; one retry on numeric
  failure.
- `p2_eval.py`: official S4 harness metrics, group bootstrap comparisons
  P2−P1 and P2−B0, the preregistered UCR/stratum decision guards, APP/gate-only,
  AP, per-seed, gate-weight, fixed-budget, and P5 D-B patient-bootstrap adapters.
- `test_s7_p2_synthetic.py`: synthetic rank/token contracts, fold-specific P1
  expert-source checks, A1's two identical B0 slots, scaler isolation, decision
  thresholds, and nested held-out-label isolation. No real label or score is
  loaded by these tests.

## S7-P2-A1 context implementation

The unresolved mapping is settled by S7-P2-A1 in `PREREG_S7_P2.md` §2. The
implementation computes six statistics from the sequence's two fixed experts:
mean/std/skew of each expert's P5 `grid_max` values, ordered as the outer-fold
Phase-1 selection then B0 (or full-pool final selection then B0). `ctx32` is
concatenated in the model, giving the gate its 38-D sequence context.

Both fixed slots are always retained. If the Phase-1 selection is B0, both
slots receive identical point scores, grid maxima, rank logits, and context
triplets. Context statistics are generated per outer fold, not shared across
folds. Nested and final training receipts include a context receipt with
`a1_commit_sha=beffae02c5667df870f8b6ab31ae396b203b29a1`, the Phase-1 result
SHA, ID fingerprint, exact feature definition, and per-scope statistic hashes.
The old unresolved-definition fail-closed check is removed; receipt/A1 SHA and
input-hash validation remain.

For the score-to-column input, the implementation uses the maximum of each
16-point segment before applying P5's average-tie rank-logit transform, matching
P5's `grid_max` contract. This transformation has an exact synthetic test.

## Execution status

- The premature P2 encoder attempt (PID `1789685`) is **stopped**. It encoded
  zero IDs and ran zero forward batches. The central ledger shows it briefly
  acquired slot 7, then exited on the second schedule check and released its
  lock. P1's `full_pool_workflow_retry10b_20261211.log` records that the extra
  process triggered `S7 GPU process count > 3`; that workflow stopped with
  zero completed shards. Slot 7 is now owned by `S6_W2R` and was left
  untouched. Retry10c also stopped with zero completed shards; retry10d was
  active at the last check. The new
  gate accepts only a verified 589-ID completion receipt or the newest
  workflow log's successful six-shard encode marker. No P2 restart is running.
- No real Phase-2 training, real-data candidate metric, or INCART unsealing was
  run. The local suite has 19 tests (17 passed; 2 PyTorch-dependent tests
  skipped on macOS). The earlier 19-test remote CPU-only suite passed before
  the schedule correction. Updated schedule-gate tests pass locally; they were
  not rerun on `kuo` while Phase 1 is active, to avoid creating another process
  that its monitor could count.


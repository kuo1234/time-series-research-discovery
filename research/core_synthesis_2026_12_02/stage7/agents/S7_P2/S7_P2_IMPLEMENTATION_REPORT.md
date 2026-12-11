# S7 Phase 2 implementation status

Date: 2026-12-11

## Added

- `encode_s7_p2_tokens.py`: frozen S4_BENCH renderer/encoder path; writes only
  layer-12 P-token column means `[n_windows, 15, 896]` (fp16 default), per-ID
  receipts, an aggregate receipt, and forward-batch rows to the central ledger.
  The standard path requires a verified 589-ID Phase-1 completion receipt or the
  latest workflow log's successful full-pool encode marker. Its separate
  S7-P2-A2 exception is restricted to lab2, requires the passing three-ID
  parity receipt and pinned S4 metadata receipt, and does not authorize training.
  It is limited to slots 6–9. A 0.05 CUDA allocator cap remains as a per-process
  safety ceiling; after the first
  forward batch, the owner record and ledger declaration are calibrated to the
  larger of the PyTorch reserved-memory fraction and the `nvidia-smi` process
  footprint. The 10-process/0.95-fraction and 6-GiB RAM gates remain enforced.
- `s7_p2_render_cache.py`: CPU-only renderer restricted to the pinned ARM64 S4
  host. It writes lossless RGB8 PNG archives with sidecars bound to the raw and
  normalized series hashes, S4 artifact/code hashes, upstream commit, image
  hash, renderer provenance, and archive SHA. The lab2 A2 encoder validates each
  cache and decoded image SHA before any GPU forward; missing caches fall back to
  the local renderer, whose pinned image-SHA gate remains fail-closed.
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

- The earlier standard-path P2 encoder attempt (PID `1789685`) is **stopped**;
  it encoded zero IDs and ran zero forward batches. It briefly acquired slot 7,
  then exited on the Phase-1 schedule check and released its lock. Slot 7's
  Phase-1 ownership was left untouched.
- S7-P2-A2 parity passed on lab2 for three IDs, with relative-L2 errors
  `0.0002229132`, `0.0002206090`, and `0.0002223410` (limit `1e-3`). The
  589-ID raw/normalized SHA preflight passed. No Phase-2 training or label
  unsealing was run.
- Cross-architecture image-SHA mismatches are handled by rendering only the
  affected ID on the pinned ARM64 host, transferring its validated cache, then
  resuming on lab2. The encoder has not relaxed or skipped the pinned image-SHA
  check. At the latest status check, the resume run was active on lab2 and 66 of
  589 eligible IDs had complete token receipts; the aggregate receipt remained
  `partial`. IDs 172 and 173 are complete with shape `[10830, 15, 896]` and
  encoder `ViT-B-16-plus-240@0be0fc57112debc488b646202884547465d4a0fa`.
  ID 174 is excluded from the eligible cohort. ARM64 cache archives for eligible
  IDs 175–177 were transferred and their SHA-256 values verified on lab2; their
  token receipts were not yet present at this check. Final counts and receipt
  hashes will be recorded after the full-pool run completes.
- The current synthetic suite has 24 tests: 22 passed and 2 PyTorch-dependent
  tests were skipped because PyTorch is unavailable in the local macOS
  environment.


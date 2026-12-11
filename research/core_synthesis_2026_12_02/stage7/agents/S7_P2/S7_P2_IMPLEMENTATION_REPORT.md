# S7 Phase 2 implementation status

Date: 2026-12-11

## Added

- `encode_s7_p2_tokens.py`: frozen S4_BENCH renderer/encoder path; writes only
  layer-12 P-token column means `[n_windows, 15, 896]` (fp16 default), per-ID
  receipts, an aggregate receipt, and forward-batch rows to the central ledger.
  The standard path requires a verified 589-ID Phase-1 completion receipt or the
  latest workflow log's successful full-pool encode marker. Its separate
  S7-P2-A2 exception is restricted to lab2, requires the passing three-ID
  parity receipt, pinned S4 metadata receipt, and a validated ARM64 cache for
  every ID; it does not authorize training or local rendering. It is limited to
  slots 6–9. A 0.05 CUDA allocator cap remains as a per-process safety ceiling;
  after the first
  forward batch, the owner record and ledger declaration are calibrated to the
  larger of the PyTorch reserved-memory fraction and the `nvidia-smi` process
  footprint. The 10-process/0.95-fraction and 6-GiB RAM gates remain enforced.
- `s7_p2_render_cache.py`: CPU-only renderer restricted to the pinned ARM64 S4
  host. It writes lossless RGB8 PNG archives with sidecars bound to the raw and
  normalized series hashes, S4 artifact/code hashes, upstream commit, image
  hash, renderer provenance, and archive SHA; the loader additionally computes
  an ordered digest of each PNG byte stream and the decoded-image digest.
- `s7_p2_render_cache_pool.py`: runs disjoint ID shards in an 8-process CPU pool
  with CUDA hidden and one BLAS/OpenMP thread per worker. It records every
  rendered ID, cache/archive SHA, and worker failure in a batch receipt; an
  incomplete or failed batch is not eligible for transfer or encoding. The
  lab2 A2 encoder now requires the cache and validates its decoded image SHA
  before any GPU forward; its local renderer fallback is disabled.
- `p2_data.py`: S7-A4 Phase-1 selection binding, B0/P1 score loading contract,
  P5-compatible per-column rank logits, strict per-ID/aggregate token-receipt
  checks, and train-only context scaling.
- `p2_model.py` / `p2_pipeline.py`: P5 APP-based APP, P2 gated, and gate-only
  arms; P5 A1-2 sampling/optimizer recipe; fold-local scaling; five outer folds;
  seed-mean probabilities; train-only final-model export; one retry on numeric
  failure.
- `p2_eval.py`: official S4 harness metrics, group-bootstrap comparisons with
  CIs for P2−P1, P2−B0, P2−APP, and P2−gate-only, fail-closed harm-first
  decision guards, APP/gate-only, AP, per-seed, gate-weight, fixed-budget, and
  P5 D-B patient-bootstrap adapters.
- `test_s7_p2_synthetic.py`: synthetic rank/token contracts, fold-specific P1
  expert-source checks, A1's two identical B0 slots, scaler isolation, formal
  evaluation-entry fail-closed negatives, an end-to-end Phase-1-selection to
  Phase-2 outer-label-permutation test, and the 589-token training gate. No
  real label or score is loaded by these tests.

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

## S7-P2-A3 implementation

- Decision evaluation validates the overall and all three strata summaries
  before applying the registered order: `READOUT_HARMFUL` → `READOUT_EFFECTIVE`
  → `READOUT_POSITIVE_SMALL` → `READOUT_NO_GAIN`. Missing strata, empty
  series/group counts, non-finite estimates or CI endpoints, and reversed CIs
  fail closed through `summarize_oof`; synthetic negative cases exercise that
  formal entrypoint.
- The required descriptive VUS-PR contrasts P2−B0, P2−APP, and P2−gate-only
  each carry paired group-bootstrap CIs. If the P1 and B0 fixed expert slots
  have identical inputs, both P2 and gate-only reports use their summed gate
  weight under `P1+B0 (merged identical experts)`; the formal gate report
  requires an identical-slot flag for every evaluated ID. The UCR guard is a
  registered double safeguard, not a formal non-inferiority test, and INCART
  remains exposed data rather than new external validation.
- Token receipts are v2. Every per-ID receipt binds raw and normalized input
  hashes, the ordered PNG-byte digest, decoded-image digest, renderer and
  renderer-program hashes, encoder weights, fp16 token bytes/shape, explicit
  window order, and the exact 240/60 Phase-1 start list/hash. The aggregate
  lists all IDs and binds each token/metadata file hash. Both nested and final
  real-training entrypoints reject training unless the aggregate validates as
  complete for exactly 589 IDs; synthetic-only tests use the explicit
  synthetic-context bypass on small fixtures (never the formal 589-ID cohort)
  and never use real labels.
- Previously complete v1 fp16 token arrays can be receipt-upgraded without a
  new encoder forward only after their exact inputs, weights, token bytes, and
  pinned ARM64 render cache are revalidated. The existing 73 v1 IDs therefore
  still need pinned ARM64 cache coverage before the new 589-ID receipt gate can
  pass; the current 516-ID cache batch does not include them.
- The nested permutation test runs a synthetic Phase-1 outer selector and the
  Phase-2 pipeline twice, permuting only fold k's labels. It verifies fold k's
  selected combination is applied to every train/test ID, and that its scaler,
  model inputs, deterministic synthetic checkpoint bytes, and predictions are
  unchanged while label-dependent metrics change.

## S7-EDB-A6: P2-route preparation checklist (planning only)

No EDB scoring or P2 final model training is implemented here. If the A6 P2
route is qualified, freeze and receipt the following before opening EDB scores:

1. **Route decision and inputs:** require `READOUT_EFFECTIVE`; P2−B0 must meet
   `COMBINATION_EFFECTIVE` on the same DEV outer-fold cohort (estimate ≥ +.02,
   CI lower > 0, and all three stratum estimates ≥ −.03); UCR P2−B0 estimate
   ≥ −.02 with CI lower > −.05; and the exposed INCART P2−P1 estimate ≥ −.02.
   Missing or invalid prerequisites stop the route; otherwise use the A6 P1
   eligibility fallback or remain `BLOCKED`.
2. **Full-pool training receipt:** bind the exact eligible 589 IDs, Phase-1
   final result SHA and full-pool selection, complete token aggregate SHA,
   fixed P1/B0 expert definitions, full-sequence context statistics and
   train-fitted scaler, recipe/dependency/code SHAs, and training-label source.
   Preserve three deterministic final seeds (20261208/09/10) without seed
   selection.
3. **Three final model artifacts:** save the registered full-pool P2 checkpoint
   for each of seeds 20261208/09/10, with checkpoint SHA,
   architecture/config, optimizer/training receipt, scaler, expert/encoder
   provenance, and a reproducible loading contract. APP/gate-only remain
   descriptive unless a separately frozen use is authorized.
4. **EDB 45-segment inference contract:** for each eligible EDB record, treat
   each of its 45 contiguous 40,000-point segments as an independent sequence;
   normalize/render only within that segment; produce 240-point views at stride
   60 with explicit starts/order; run frozen full-pool P1 and B0 experts plus
   the pinned layer-12 appearance encoder; compute the complete segment-level
   context and apply the saved scaler/model for each of the three seeds. Specify
   point-score overlap aggregation, segment/record ID mapping, output shape and
   ordering, finite-value/error gates, deterministic replay, and all artifact
   and dependency hashes. No EDB fitting, threshold tuning, or model selection.
5. **A6 custody/score binding:** rebuild the scorer, receipts and dependencies
   around the selected P2 system; retain the required custody/path/audit-hook
   controls, failure sensitivity, complete 45-segment manifest and score hashes.
   MDD must be derived by the orchestrator from the frozen DEV vector, and
   `READY_TO_SCORE` must review the actual selected system before unsealing.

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
  check. At the latest status check, 73 of
  589 eligible IDs had complete token receipts; the aggregate receipt remained
  `partial`. IDs 172 and 173 are complete with shape `[10830, 15, 896]` and
  encoder `ViT-B-16-plus-240@0be0fc57112debc488b646202884547465d4a0fa`.
  ID 174 is excluded from the eligible cohort. Resume 8 stopped as designed at
  ID 179 because the x86_64 image SHA
  `0c71b4ce79bf70692f2518c67fcb233fe4e02b574d2d26299b9cc6fdce5ab0f9` differed
  from pinned ARM64 SHA
  `30fbc1a043694772e1ebb33ee6350ed43b2f3d3d1bca7ffc5a360da1555f9037`.
  An ARM64 cache was rendered on `spark-3994`; archive SHA-256
  `6a3933b5c9b1773c33c2d7359a901045c338fa5615061a9092fd24805a6e9f20` matched
  after transfer. Resume 9 then stopped as designed at ID 183, where the
  x86_64 image SHA
  `91ac25244e5d098cfa9a9debb1af2a394f886a45818ce9d6e2206e6438364e1d` differed
  from pinned ARM64 SHA
  `35ad2f05d91f6c9b4f531cdf8e20d31d4a33f37de9ff7ab01764b2ff6363ec60`.
  The verified complete-receipt count is now 73/589 with no missing token
  files; the old aggregate remains partial and is not an A3 v2 receipt.
  The A3 training gate will require a pinned ARM64 cache for those 73 IDs as
  well, so their existing fp16 tokens can be receipt-upgraded; the active
  516-ID cache batch does not include that separate migration batch. In response to the revised execution
  plan, the remaining 516 eligible IDs are being rendered from the pinned S4
  artifacts on `spark-3994` before any further lab2 encoding. The 24-ID SMD
  cache batch already completed successfully; the 8-process CPU-only pool
  render and SHA-verify the full 516-ID remainder (including those 24) from a
  receipt-derived ID list. Its first launch failed before rendering because the
  worker could not import the helper from its separate directory; the failed
  receipt/log are preserved and the runner now takes an explicit `--renderer-dir`.
  Retry 1 (PID `2643645`) was active with eight workers at the last remote
  process check. This A3 implementation did not inspect, signal, or interrupt
  remote render/encode jobs; the last check found no active encoder.
  lab2 encoding will resume only after all 516
  cache pairs have been transferred and archive SHA-verified; the encoder
  requires ARM64 caches and cannot fall back to local rendering. Final counts
  and receipt hashes will be recorded after the full-pool run completes.
- The current synthetic suite has 30 tests: 28 passed and 2 PyTorch-dependent
  tests were skipped because PyTorch is unavailable in the local macOS
  environment; six fail-closed input cases are covered as subtests.


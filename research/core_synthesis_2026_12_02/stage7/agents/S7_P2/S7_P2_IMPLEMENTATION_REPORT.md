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
   S4 artifact SHA and pinned ARM64 render cache are revalidated. If the decoded
   image SHA differs, the old v1 array is preserved under `superseded_v1/` with
   a superseded receipt before the replacement is installed. The ARM64 renderer
   accepts S4 manifest statuses `ok` and `aliased`; both still require the
   per-ID artifact, input hashes, and rendered-image SHA to validate. Final
   audit confirmed all 73 existing v1 IDs have the same decoded ARM64 image SHA
   and were receipt-upgraded without changing token bytes; none required
   supersession.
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

- The earlier standard-path P2 encoder attempt (PID `1789685`) stopped before
  encoding or running a forward batch because it lacked Phase-1 completion
  authorization. S7-P2-A2 remains the separate, explicit lab2 pre-Phase-1
  authorization; it does not permit training or label access.
- The three-ID A2 parity check passed on lab2 with relative-L2 errors
  `0.0002229132`, `0.0002206090`, and `0.0002223410` (limit `1e-3`), and the
  589-ID raw/normalized input-hash preflight passed. The frozen eligible cohort
  was independently rederived as 589 IDs with 11 exclusions.
- On `spark-3994`, the 480 missing ARM64 caches were rendered using eight
  CPU-only workers, with CUDA hidden and one OMP/BLAS thread per worker. The
  pool receipt is `52f6fe846ff86345c82adca40b649771758ab9c7d430ba6919ed53dd2dd5baba`
  (480/480, no missing IDs, worker failures, or duplicates). Together with the
  existing cache pairs, all 589 IDs were transferred in the 3,490,150,400-byte
  archive whose SHA-256 is
  `520554967d169aecd735c1caeda44f8fc5b44c7e1e3149b6b67a6443436e6976`.
- lab2 verified the archive SHA and decoded every cache through the pinned
  loader. Validation completed for 589/589 IDs, including 69 S4 `aliased` rows;
  there were no cache, provenance, or image-SHA mismatches. The cache
  validation receipt SHA-256 is
  `9e28db2a5469986977ddc43519dfd535ed34d99cfac45b4098fd44a15936bc56`.
  All 73 legacy v1 image SHAs match their decoded ARM64 cache images; all 73
  were subsequently receipt-upgraded, with no legacy token requiring
  supersession.
- Initial full-cohort launch attempts stopped at launcher preflight checks (an
  incorrect S4 harness path, then Bash's reserved `GROUPS` variable); neither
  started an encoder or used the GPU. The deployed pinned harness was located
  under the lab2 staged research tree and its `s4_vit4ts.py` SHA matches the
  pinned source. Both issues are corrected; the rerun passed the 589-cache,
  metadata, and parity preflights and entered the encoder's slot-6/resource
  gate (PID `2072846`). It completed 448/589 IDs (73 receipt upgrades and 375
  forward-encoded IDs), then exited at
  `UCR2021::108_UCR_Anomaly_NOISEresperation2_30000_168250_168250` before the
  next batch because the 3,300-second slot deadline entered the 75-second
  batch-reserve window. The process ended and released slot 6; the aggregate
  checkpoint is partial at 448/589. A checkpoint resume correctly skipped
  completed IDs and reacquired slot 6, but the already-deployed launcher still
  had its old 3,300-second setting; PID `2234007` advanced to 555/589 and then
  hit the same reserve timeout at
  `UCR2021::217_UCR_Anomaly_STAFFIIIDatabase_38211_150720_151370`. The launcher
  was then deployed with the runtime override and started PID `2297348` under
  `nohup`, with log redirection and a 21,600-second slot reservation. It resumes
  from the 555/589 receipt checkpoint; the slot owner and process arguments
  both confirmed the extended reservation. It completed the remaining 34 IDs;
  the aggregate is now complete at 589/589 with SHA-256
  `b835ea26b06fa90771f877dbb78a7a1886e1f713d599b1068e28b88cdabdfafa`.
- The final token audit passed for 589/589 IDs: 516 were forward-encoded and
  73 legacy tokens were receipt-upgraded with unchanged bytes; all 73 legacy
  image SHAs matched, with zero superseded tokens. Total forward batches were
  522,757. The final audit receipt SHA-256 is
  `5ea376f2a07fa58b5613dd20b780bbf4fba741d69ee8fc8e74a3beba2f2f9a09`.
  The token/receipt/ledger transfer archive is 16,442,408,960 bytes with
  SHA-256 `5c90e0382cef8eecbf27870a65d868af3cbc78ec9863ea7d1a2ddf7f10400df5`.
  Direct lab2-to-kuo SSH to `192.168.65.11` failed in BatchMode with
  `Permission denied (publickey,password)`, so the unattended finalizer stopped
  after the completed audit. The first local-Mac stream was stopped before
  completion and was not restarted. After the owner authorized Kuo-initiated
  direct rsync using the dedicated `id_ed25519_kuo_to_lab2` key, the transfer
  completed to `.direct.part` (done marker timestamp `2026-12-12T09:46:25+08:00`).
  Kuo verified the 16,442,408,960-byte archive SHA
  `5c90e0382cef8eecbf27870a65d868af3cbc78ec9863ea7d1a2ddf7f10400df5`, the
  transfer receipt, and the embedded aggregate/audit receipt SHAs and 589/589
  counts before renaming and extraction to
  `~/core2612/S7_P2_A3_tokens_kuo_20261211/`. Post-extraction checks confirmed
  589 token arrays and matching receipt SHAs. The stale
  `S7_P2_A3_tokens_589_lab2_transfer_20261211.tar.part` (16,442,408,960 logical
  bytes; 17,137,664 allocated) and
  `S7_P2_A3_tokens_589_lab2_transfer_20261211.tar.new.part` (280,035,328 bytes)
  were deleted after verification; sizes and cleanup are recorded in
  `direct_pull_cleanup_20261212.json` in the destination directory.
- No real labels were read, no Phase-2 training was run, and
  `PREREG_S7_P2.md` remains unchanged. The current synthetic suite has 34 tests:
  32 passed and 2 PyTorch-dependent tests were skipped because PyTorch is
  unavailable in the local macOS environment; six fail-closed input cases are
  covered as subtests.


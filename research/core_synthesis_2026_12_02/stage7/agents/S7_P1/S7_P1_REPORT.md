# Stage 7 Phase 1 Implementation Report

**Date:** 2026-12-10
**Branch:** `research/stage4-2026-12-06`
**Protocol:** `stage7/PREREG_S7.md`, adopted at commit `b775b86`

### Current implementation status (2026-12-10)

The focused Sonnet read-only review returned **FIX_BEFORE_ENCODE**. Its E1/E2,
M1, and M3 findings are fixed below, along with the S4 point-readout mismatch
found by the requested CUDA comparison. The fresh implementation is ready for
Sonnet re-review; it is **not yet authorized to encode or run endpoint parity**.

Local checks: **41 tests, 36 passed and 5 CUDA/PyTorch tests skipped** because
local PyTorch is unavailable; `py_compile`, JSON/shell syntax checks, and
`git diff --check` pass. On `kuo`, the complete 41-test suite passed with CUDA
and the S4 reference path enabled (execution record below).

The Owner resolved the parity scope as **589 lineage-eligible IDs**. S7-A1
item 1 re-encodes only the Stage 7 data pool after lineage exclusions; item 2
checks the end-to-end flow and data Stage 7 will actually use. Thus the 11
lineage-excluded IDs are neither encoded nor included in endpoint parity.
This interprets S7-A1 item 2 as superseding PREREG §6.1's original 600-ID
parity clause. The encoder/checker use the 589-ID cohort and still require the
S4_BENCH reference table to cover its complete 600-ID source table.

No S7 token encoding or new endpoint parity has started. Next gates are a
passing read-only review, the required `kuo` runtime/disk/slot preflight, and
the fixed five-ID encode-plus-parity pilot in PREREG S7-A2. Only after the pilot
passes may the remaining eligible IDs proceed. Candidate selection/evaluation
remains outside this run and must not be executed. No commit or push is
authorized.

## Scope and implementation

Implemented the Phase 1 scoring primitives and nested-evaluation helpers in
`s7_p1.py`, plus synthetic tests, the B0-only parity checker, and the official
HYDRA smoke runner. The implementation covers R1a/R1b/R2 reference handling
and fallback, T7 non-overlapping pooling followed by L2 normalization and a
fresh PCW fit, H1's `lab.period_acf` gate and STUMPY profile, H2's official
interface, rank fusion/admission, group-based folds and bootstrap decisions,
official-harness metric callbacks, and the preregistered descriptive halo and
candidate-budget calculations. The visual distance scorer uses query batches
instead of retaining a full query×patch×reference distance tensor. Repeated
per-series score vectors and their official metrics are memoized across folds.

### S7-A1 implementation follow-up (2026-12-10)

The post-audit implementation now also includes:

- S4_BENCH CUDA PCW fitting, query-range scoring for resumable B0 parity, and
  an endpoint checker that persists per-series progress and uses the shared
  slot lock/host runtime gate.
- A lossless, chunked byte-shuffle/zlib container for the Stage 7-owned
  float32 P-token cache. Its loader validates shape, view starts, provenance,
  and the full token SHA-256. Encoding checkpoints individual view batches so
  a series can resume across bounded shared-GPU slots.
- Local readiness fixes now use the canonical `S4_LEDGER/gpu_slotN.lock`,
  account for other live S7 scratch reservations, guard worst-case cache size
  without assuming compression, enforce S4_BENCH package/render/runtime/
  scoring metadata, and ledger each forward batch exactly once. Parity holds
  the lock through preflight, refuses to run off `kuo`, has a shared fail-fast
  marker, and defers transient resource-gate failures without recording a
  parity failure.
- A deterministic five-ID encode/parity pilot and fail-closed saved-fp16 token
  diagnostic are preregistered. Neither has run; the updated implementation
  still needs focused read-only review.
- Endpoint parity now decodes tokens to a disk-backed memmap, checks code/input/
  parameter fingerprints and partial-grid hashes, uses the per-ID S4 scoring
  blocks, batches interpolation, and stops at the first parity failure.
- The M6 runner wiring for official score/metric preflight, common fail-closed
  accounting, nested selection outputs, and descriptive halo/budget outputs.
- Expanded realistic-shape tests, including formal CUDA distance parity,
  query-range equivalence, token-cache round-trip, and official metric error
  status propagation.

### Sonnet readiness corrections and `kuo` verification (2026-12-10)

- **E1/E2:** S4 `render_settings.memory_policy` is validated as the string
  `exact_all_refs` or `uniform_<n>_refs`, derived from the view/reference
  contract. The separate `gpu_runtime_policy` dict is checked in its actual
  location. Encode and parity share this validator. Parity now constructs the
  eligible `expected_ids` before validating that the official PCW_x30 reference
  table covers all 600 source IDs.
- **Fixtures/tests:** `fixtures/s4_dev_core_meta_shapes.json` records the
  structures of two real `dev_core_parity_v1` S4_BENCH artifacts read on `kuo`:
  one `exact_all_refs` UCR artifact and one `uniform_1500_refs` TSB-AD-U
  artifact. Tests preserve their string/dict field shapes and runtime/scoring
  metadata; the S4 metadata and 600-ID reference-table preflight helpers are
  directly exercised, without mocking `_check_locked` to bypass them.
- **M1:** parity checkpoint chunks are the largest configured chunk that is a
  multiple of that ID's S4 `query_batch`; the inner scoring chunk uses the same
  alignment. Checkpoints from the old boundary are rejected by their changed
  fingerprint. CUDA tests compare a nonzero resumed query range to S4.
- **M3:** full encode and full parity require a five-ID pilot parity summary
  with the current complete input fingerprint, exact pilot IDs, and matching
  current pilot token hashes. Both CLIs reject a missing/wrong/nonexistent
  central ledger; it must resolve to the existing
  `~/core2612/S4_LEDGER/stage4_ledger.jsonl`, so a typo cannot create a private
  slot root.
- **S4 readout correction:** the CUDA comparison exposed that S7 had selected
  the top 25% of the 15-row patch grid (4 rows), rather than using S4's
  `view_reduce` on the 240-row interpolated map (60 rows). S7 now calls the
  S4 reducer directly and preserves S4's aligned point-score dtype.
- Added `launch_s7_background.sh`, which launches an explicit command under
  `nohup setsid` and records its PID.

**Remote execution record:** the current S7_P1 sources and S4 harness files
were staged in an isolated tree on SSH host alias `kuo` (system hostname
`spark-3994`), under
`/home/p76141495/core2612/S7_P1_READINESS_20261210.t5r60v/`. Command:
`/home/p76141495/vlm4ts_phase_r/venv/bin/python3 -m unittest -v
test_s7_p1_synthetic.py`, run from its `.../stage7/agents/S7_P1/` directory.
The runtime preflight recorded 111 GiB available RAM, one other GPU process
(cap 6), no vLLM, and the authorized 0.08 memory fraction. The test process
held canonical shared GPU slot 1; `setUpClass` set CUDA memory fraction to 0.08.
Result: **Ran 41 tests in 270.968s — OK**. Both CUDA tests ran, including
S7-vs-S4 B0 patch-grid/point-readout equivalence with `query_batch=48`,
nonzero resume start, and a non-multiple final query block. Full log:
`/home/p76141495/core2612/S7_P1_READINESS_20261210.t5r60v/kuo_full_test.log`.
No cohort encoding, Stage 7 cohort-cache entry, real-data parity, or cohort
candidate selection/evaluation was run. The temporary shared slot was released.
The SSH alias `kuo` reported system hostname `spark-3994`; these tests did not
invoke the S7 CLI host guard; the subsequent host-guard correction and live-host
validation are recorded below.

### Sonnet two-item follow-up and `kuo` verification (2026-12-10)

- **Host guard:** `assert_kuo_host` now accepts only the explicit allowlist
  `{"kuo", "spark-3994"}` after lowercase short-host normalization. Encode and
  parity continue to use this shared guard, and `validate_central_ledger`
  remains a separate required check. Tests accept both allowed names (including
  FQDN forms) and reject `lab`, `local-dev`, and another host.
- **Official metric dtype:** `patch_grids_to_official_points` now returns
  float32, matching S4's persisted `score_*` arrays before official metrics.
  The CUDA/S4 and point-readout tests compare against `align_upstream` output
  cast to stored float32 and assert the output dtype.
- **Live guard preflight:** on `kuo`, `socket.gethostname()` was
  `spark-3994`; `assert_kuo_host()` returned `spark-3994`, and
  `validate_central_ledger()` resolved the existing canonical ledger at
  `/home/p76141495/core2612/S4_LEDGER/stage4_ledger.jsonl`.
- **Complete test run:** executed
  `/home/p76141495/vlm4ts_phase_r/venv/bin/python3 -m unittest -v
  test_s7_p1_synthetic.py` from the isolated
  `/home/p76141495/core2612/S7_P1_READINESS_20261210.t5r60v/research/core_synthesis_2026_12_02/stage7/agents/S7_P1/`
  tree, holding canonical shared GPU slot 1. The runtime preflight recorded
  108 GiB available RAM, one other GPU process, no vLLM, and memory fraction
  0.08. **Result: Ran 41 tests in 221.806s — OK; `exit_code=0`.** Both CUDA
  comparison tests ran. Full log:
  `/home/p76141495/core2612/S7_P1_READINESS_20261210.t5r60v/kuo_full_test_host_dtype_fix.log`.
- This run's slot lock was removed on completion. At the later post-run check,
  slot 1 had already been reacquired by a different owner; that lock was left
  untouched. No cohort encoding, endpoint parity, or pilot was started. The
  two corrections are ready for Sonnet's requested differential review; no
  commit or push was made.

On `kuo`, the earlier 22-test implementation passed `py_compile` and all
**22/22** synthetic tests, including CUDA checks. That result predates the
latest local changes summarized above. Candidate scoring/selection was not run.

The requested 589-ID encoding and end-to-end B0 parity have **not started**.
S7-A2 fixes the scope at 589 lineage-eligible IDs; the 11 excluded IDs are not
encoded or compared, while the official S4_BENCH table must still cover all
600 source IDs. The legacy 600-ID metric-only check below is not a substitute
for endpoint parity. No Stage 7 token values or new parity metrics have been
produced.

The later selection/evaluation pipeline was **not run**. The only historical
real-data metric computation was the 600-ID metric-only check below. No
candidate arm was scored on the cohort; no new encoding was performed.

The preregistered selection cohort is 589 IDs / 286 source groups after the
11 lineage-excluded IDs are removed. The endpoint parity uses the same cohort;
no new parity check has run.

## The three implementation checks

1. **Legacy metric-only check — passed; not endpoint parity.** The full 600-ID
   check recomputes
   only official whole-series VUS-PR from existing S4_BENCH B0 score artifacts
   via `stage4/harness/s4_metrics.py::evaluate_one`, then compares with the
   S4_BENCH per-series table at tolerance `1e-6`. Results: 600 compared; 597
   defined and 3 undefined on both sides; max absolute difference
   `1.1102230246251565e-16`, mean absolute difference
   `2.6714871493557016e-17`, 0 over tolerance. Runtime was 2,698 seconds
   (44m58s). Outputs are retained at `~/core2612/S7/out/` and copied to
   `b0_parity.json` / `b0_parity.csv` beside this report.
   An earlier 589-ID launch was stopped before producing output when the
   original full-600-ID clause was rechecked. This historical metric-only
   result does not meet S7-A1/S7-A2's end-to-end requirement.
2. **Synthetic implementation tests — passed.** `11/11` tests passed on `kuo`
   using `~/vlm4ts_phase_r/venv/bin/python3` (12.3 seconds). They cover
   exclusion/block boundaries and fallback, pooling/PCW refit, H1 gating,
   external admission and rank fusion, fold/selection/bootstrap behavior,
   batched patch scoring, and the descriptive metric helpers. `py_compile`
   also passed.
3. **Official HYDRA smoke — passed.** Three deterministic synthetic sequences
   of length 600 returned finite point scores of length 600 using
   `win_size=30`, `mode="approx"`; no detection metric or score values were
   reported. Per-sequence scoring times were 0.0129, 0.0058, and 0.0051
   seconds. Source: `thedatumorg/HYDRA` commit
   `5f76abee37833eed0365c2da69f1afc2d22ef0ab`, Apache-2.0
   (`LICENSE` SHA-256
   `1eb85fc97224598dad1852b5d6483bbcf0aa8608790dcc657a5a2a761ae9c8c6`).
   The environment has no `hnswlib`, so official `ann_backend="auto"` uses
   HYDRA's available sklearn fallback.

## Runtime estimate and cache limitation

The estimate uses the 600-ID B0 parity run as the official-metric throughput
anchor. The nested evaluator memoizes score vectors and metric results by
series/configuration. A conservative call-count bound for a complete nested
run, full-cohort final selection, and final-combo Eva evaluation is about
19,200 official metric evaluations (roughly 32× one 600-ID B0 pass); equivalent
configurations reduce this count. At the measured throughput that is about
24 serial metric-hours, not an observed Phase 1 runtime.

For scoring scale, S4_ROBUST reports 4,556.326 GPU-seconds for 289 series and
multiple arms. Linear scaling to 589 series is about 2.6 GPU-hours for a
comparable multi-arm pass; Stage 7's extra scales and expert work make an
approximate **2.5–5 GPU-hour** scoring allowance reasonable, subject to cache
coverage, series lengths, and the shared slot. Adding the 2.5–5 GPU-hour
allowance gives roughly **27–30 serial-equivalent hours**, plus unmeasured
CPU time for H1/H2. This is a coarse estimate; feature scoring and CPU metrics
may overlap in a future runner, while equivalent score vectors may reduce the
metric call count.

Historically, cache coverage was not proven ID-by-ID: 169 of 600 S4_BENCH
score artifacts contain `token12`; S4_MAIN has 531 globally image-hash-keyed
layer-12 cache files, whose exact overlap was not audited. Those caches are not
used as Stage 7 inputs. S7-A1 now requires a fresh Stage 7-owned float32 encode
for each eligible ID and a diagnostic against each eligible saved S4_BENCH
`token12`. No cache fill or encode has started.

## Stop boundary

No nested selection, outer-fold candidate evaluation, final selection, Eva
candidate evaluation, EDB transfer, or Stage 6 mechanism evaluation was run.
The first Claude Sonnet read-only review returned NOT READY_TO_RUN. A focused
post-fix encode/parity review is currently pending. No work past the requested
encoding and B0 parity checks is authorized here. No commit or push was made.
Existing unrelated Stage 5 changes were left intact.

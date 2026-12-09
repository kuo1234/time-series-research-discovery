# Stage 7 Phase 1 Implementation Report

**Date:** 2026-12-09
**Branch:** `research/stage4-2026-12-06`
**Protocol:** `stage7/PREREG_S7.md`, frozen at commit `d173aa2`

### Current implementation status (2026-12-10)

The focused Sonnet read-only review returned **NOT READY** for encode and
endpoint parity. The 589-ID scope ambiguity is resolved below; the remaining
findings are being addressed locally, including canonical shared-slot locks,
S4-matched x30 reduction/scoring blocks, streaming token decode, parity RAM/GPU/
disk bounds, checksum-keyed progress, fail-fast parity, and per-forward ledger
rows. This updated implementation has **not yet** been re-reviewed.

Current local checks pass: `py_compile`, `git diff --check`, and **32 synthetic
tests passed; 5 were skipped (37 total)**. The CUDA/PyTorch-dependent checks
were skipped because local PyTorch is unavailable; CUDA parity must still be
verified on `kuo`. The earlier `kuo` run covered a much older implementation.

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

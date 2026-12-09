# Stage 7 Phase 1 Implementation Report

**Date:** 2026-12-10
**Branch:** `research/stage4-2026-12-06`
**Protocol:** `stage7/PREREG_S7.md`, adopted at commit `b775b86`

### Current implementation status — S7-A3 (2026-12-10)

S7-A3's streaming implementation and synthetic verification are complete.
For each successfully completed sequence, the GPU encoder runs once in memory;
visual reference variants and T7 scales are scored without a persistent token
cache. H1/H2 are a separate CPU-only continuation after visual scoring, and
their fusion sensitivities use point-score ranks. The score store contains
only float32 point vectors and metadata/hashes. When both experts are available
it contains 338 arms; if official HYDRA is unavailable, that status is explicit
and no fabricated H2 scores are written. The saved-fp16 diagnostic remains
in-memory. Official metrics fail closed to B0 parity, which verifies the
supplied score hash against the stored B0 hash; the Phase 1 candidate runner is
disabled until R10.

Verification:

- Local: **46 tests passed; 5 CUDA-dependent tests skipped** because local
  PyTorch is unavailable. `py_compile` and `git diff --check` passed.
- `kuo` isolated tree: **46 tests passed in 276.893 seconds**, including the
  CUDA/S4 reference tests. At the gate: 106 GiB available RAM, two GPU
  processes, no vLLM, memory fraction 0.08. Canonical slot 1 was released
  after the run. Log:
  `/home/p76141495/core2612/S7_P1_READINESS_20261210.t5r60v/S7_A3_kuo_full_cuda_test_final.log`.

No cohort sequence encoding, B0 endpoint parity, pilot, full-pool run, candidate
metric computation, selection, or evaluation was started. The earlier S7-A2
token-cache disk shortfall is historical and its estimate no longer applies
to point-score-only storage; production storage/resource gates have not been
rechecked by running the encoder. S7-A3 now awaits Sonnet's read-only
differential review. `PREREG_S7.md` was not modified. No commit or push was
made for this follow-up; the S7-A3 baseline is commit `35a9615`.

### S7-A3 feasibility and audit follow-up (2026-12-10)

- **A — R1b:** `block_min_patch_distances` now groups legal reference columns
  and uses `np.minimum.reduceat`, replacing one Python/NumPy reduction per
  block. Synthetic tests compare it bit-for-bit against the former loop over
  all preregistered widths and temporal gaps. Query chunks are aligned to any
  positive S4 `query_batch`.
- **A — synthetic timing:** on `spark-3994`, 1,501 synthetic views
  (`T=90,240`) completed rendering in 6.533 s, ViT encoding in 14.075 s, and
  all 48 visual point-score arms in 130.836 s; total including model load was
  155.226 s. Linear projection to the longest 900,000-point sequence
  (14,997 views; 1,500 references) is 1,550.919 s / 25.85 min, below the
  3,300-second slot budget. This benchmark used random synthetic input only;
  it used canonical slot 0 after the slot was free, and temporary scores were
  removed from `/dev/shm`. At this benchmark gate 118 GiB were available, no
  other GPU process was active, and vLLM was absent. No checkpoint was added
  because the measured projection has about 1.75× headroom. This is a
  feasibility estimate, not a cohort measurement.
- **B — H continuation:** GPU encoding now writes the visual-only score store
  and releases its slot. `encode_s7_stream.py --experts-only` resumes H1/H2 on
  CPU without acquiring a GPU slot; it records the execution host and H2
  availability in per-series metadata. H2 import availability is determined
  once per continuation, so an unavailable installation is cohort-consistent.
  Full encode still requires current, H-complete pilot stores; B0 parity accepts
  complete visual-only stores and does not wait for H.
- **C — locks/shards:** occupied `owner.json` and `owner` metadata are parsed
  read-only (JSON and key=value); diagnostics identify agent/PID/host. Foreign
  locks are never renamed or deleted, and release refuses to remove a lock
  without proof of ownership. Full-run `--shard` is independent of `--slot`.
- **D/E/F:** official metric callbacks now compare their input SHA-256 with the
  stored per-ID B0 digest; variant query chunks use a general batch-alignment
  formula; the unreachable legacy candidate implementation was removed while
  the R10 fail-closed guard remains. HYDRA import errors are represented once
  for the whole CPU continuation instead of varying by sequence.
- **Verification:** local synthetic suite **51 passed, 5 CUDA-dependent tests
  skipped** (PyTorch unavailable). The isolated `kuo` CUDA suite passed
  **51/51 in 58.563 s**, exit code 0; all CUDA/S4 comparison tests ran. The
  test used canonical slot 1 and released it; at its resource gate there were
  108 GiB available RAM, one other GPU process, and no vLLM.
- Logs:
  `/home/p76141495/core2612/S7_P1_READINESS_20261210.t5r60v/S7_A3_followup_full_cuda_test_20261210.log`
  and
  `/home/p76141495/core2612/S7_P1_READINESS_20261210.t5r60v/S7_A3_synthetic_full_stream_benchmark_20261210.log`.
- No cohort encode, B0 parity, pilot, full-pool run, or candidate metric,
  selection, or evaluation was run. `PREREG_S7.md` remains unchanged. This
  follow-up is uncommitted and was not pushed; hand off for Sonnet's
  A/B/C differential review before any pilot authorization.

The authorized cohort remains **589 lineage-eligible IDs**; the 11 excluded
IDs are neither encoded nor included in endpoint parity. The official S4
reference table must still cover all 600 source IDs.

### S7-A3 implementation notes

- `encode_s7_stream.py` is the supported encoder entry point;
  `encode_s7_tokens.py` delegates to it and its legacy encode function rejects
  token-cache writes. Each completed score store is per-sequence float32 point
  arrays plus JSON metadata, including token/image/grid hashes and provenance.
- `s7_streaming_scores.py` computes the preregistered R variants together from
  shared distance passes per PCW scale (plus the raw-x30 helper pass used by
  R2). It covers R1a gaps 480/960, R1b widths 480/960/1920 for x30 and k3,
  R2 exclusions 5/10/20%, and T7 k=1/3/5 with PCW refit after pooling.
- H1's gated-off case preserves each visual score. H2 unavailability is
  recorded explicitly rather than replaced with synthetic values. Available
  experts receive score-level rank fusion at weights .3/.5/.7; no metric is
  computed by the score-store code.
- A visual-only score store can resume the H1/H2 layer from the raw series
  without re-encoding. This handles slot deadlines after visual scoring.
- Synthetic coverage includes a real token tensor shape `[24,225,896]`,
  point-score-only persistence and hashes, score-store validation, H2
  unavailable handling, metric-scope rejection, and shared distance-pass
  variants. `PREREG_S7.md` remains unchanged.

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
  diagnostic are preregistered. Neither has run; their launch remains gated on
  the disk headroom recorded below.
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
  two corrections were ready for Sonnet's requested differential review. They
  were later included in the S7-A3 baseline commit `35a9615`.

### S7-A2 mixed-profile preflight and disk gate (2026-12-10)

- The pinned Stage 4 manifest
  `S4_BENCH/out/dev_full_plus_rarity_v1/dev_core_v1/dev_core_manifest.json`
  has SHA-256
  `de903a2401803bdf563e8d38f574643cb755dff75157c301568f8d643111e62f`,
  schema `stage4-dev-core-manifest-v1`, and 600 unique logical IDs. Its
  authoritative artifact map is mixed by design: 512 `dev_core` and 88
  inherited `all_plus_rarity` rows. The artifacts use three `code_sha256`
  values (512 at `a775695c…`, 60 at `0a46280d…`, 28 at `a97c9f37…`); the
  full-profile rows have no `code_dependencies_sha256` field.
- The validator now resolves each selected ID through that exact manifest
  path, validates its manifest profile and B0-relevant render/PCW x30/P-only
  contract, and records the profile, artifact code SHA, manifest output SHA,
  alias status/source, and scoring blocks per ID. It does not require cohort-
  wide profile or code-SHA uniformity. The render image SHA is independently
  checked against a fresh render during encode. The S4 PCW x30 contracts
  checked for both profiles use P-only readout, IEEE FP32 scoring, P-scale
  centering/ZCA with shrinkage 0.1, x=0.30, and the same 240/60 window/stride
  and reference rule; each profile's overlap-exclusion representation is
  checked explicitly.
- S4 evidence: `S4_BENCH_REPORT.md` records two full-profile-to-`dev_core`
  series comparisons with 12/12 score-array comparisons equal, maximum
  absolute difference 0.0, and identical reference IDs. The separate
  `chunk_parity_verification.csv` has five `chunk_parity_verified=True` rows,
  each comparing 56 AP arrays with 0 differing keys; it is treated as
  chunking evidence, not as a cohort-wide mixed-profile equivalence test.
- The new read-only `kuo` preflight validated the pinned manifest and B0
  metadata for all 589 eligible IDs / 11 excluded IDs, including the five
  fixed pilot IDs, without reading score arrays or labels and without writing
  token cache or ledger rows. Pilot profiles are four `dev_core` plus one
  `all_plus_rarity` (`UCR2021::004…`); the TSBADU `331…` row is an S4 manifest
  alias. All five pilot artifact output hashes matched the manifest.
- The local suite passed **42/42** (5 CUDA-dependent tests skipped because
  local PyTorch is absent). On `kuo`, the complete CUDA-enabled suite passed:
  **42 tests in 268.921s — OK**, using canonical `gpu_slot2.lock`; the lock
  was released. Log:
  `/home/p76141495/core2612/S7_P1_READINESS_20261210.t5r60v/kuo_full_test_manifest_slot_agnostic.log`.
  At that run's gate: 104 GiB available RAM, two other GPU processes, vLLM
  absent, fraction 0.08. No S7 encode/parity ran.
- **Disk gate blocks the pilot before any GPU work.** The conservative
  uncompressed cache upper bound for all 589 IDs is
  `491,694,517,005` bytes (`457.93 GiB`), plus the 1 GiB safety margin. The
  cache filesystem had `486,578,663,424` bytes available at preflight
  (`453.16 GiB`), a shortfall of about 5.76 GiB against that gate. A later
  read-only check found `486,538,350,592` bytes (`453.12 GiB`), still short by
  5.80 GiB. Pilot-only mode currently reserves the full cohort cache, so it
  cannot pass this gate either. The five pilot entries alone are estimated at
  12.32 GiB, but do not establish space for the required subsequent full run.
- No execution root was created; no encode/parity CLI, token cache write,
  fp16 comparison, pilot summary, or new S7 ledger row was produced. No
  candidate selection/evaluation was run. Resume only after adequate
  owner-authorized storage is available; then recheck disk/RAM/GPU/vLLM/slot
  gates and rerun the manifest preflight before the authorized pilot.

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
encoding and B0 parity checks was authorized at that point. This is the
historical pre-S7-A3 stop boundary; the later baseline is commit `35a9615`,
and the current uncommitted follow-up status is recorded above.
Existing unrelated Stage 5 changes were left intact.

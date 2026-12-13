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

At this initial S7-A3 verification checkpoint, no cohort encoding, B0 endpoint
parity, pilot, full-pool run, or candidate metric computation, selection, or
evaluation had started. The earlier S7-A2 token-cache disk shortfall is
historical and its estimate no longer applies to point-score-only storage;
production storage/resource gates are being exercised in the authorized
five-ID pilot recorded below. `PREREG_S7.md` was not modified. The A/B/C
feasibility follow-up was committed as `8ad4e51` (based on S7-A3 commit
`35a9615`) and not pushed.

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
- At this A/B/C checkpoint, no cohort encode, B0 parity, pilot, full-pool run,
  or candidate metric, selection, or evaluation had been run.
  `PREREG_S7.md` remains unchanged. The
  A/B/C implementation baseline is commit `8ad4e51` (not pushed); Sonnet's
  subsequent read-only differential review identified G1, which is addressed
  in the current follow-up below.

### G1 corrective follow-up (2026-12-10)

- `_visual_layer_complete` validates the stored visual score manifest and all
  48 visual-arm arrays/hashes, input provenance, and image SHA without
  consulting `expert_scores_present` or validating H arrays. The GPU path's
  storage estimate, per-ID skip, remaining-work estimate, and completion check
  all use it. Regression coverage re-enters the same completion gate after H
  append and verifies encode is skipped while every `.npy` file and `meta.json`
  remain byte-identical; visual-only and mismatched-provenance cases are also
  covered.
- H continuation checks `free -g` available RAM before each unfinished series
  and requires at least 20 GiB. `NUMBA_NUM_THREADS`, OpenMP/BLAS/NumExpr and
  related thread environment limits are capped at 8; `threadpoolctl` enforces
  the limit on already-loaded native pools, and the active Numba thread count
  is checked and recorded. Per-series start/completion ledger entries include
  available RAM and thread limits; completion rows also record per-series wall
  time.
- A nonblocking `flock` per pilot/full shard is shared by GPU encoding and
  `--experts-only`, preventing two processes from processing the same shard.
  Lock files are retained; process exit releases the advisory lock without
  stale-file deletion. H continuation acquires this lock before creating
  `/dev/shm` work directories, so lock contention leaves no orphan scratch.
- Sonnet's first G1 pass returned `FIX_BEFORE_ENCODE`: the retry test needed to
  exercise the production GPU-loop decision, negative visual-store cases
  needed coverage, and shard contention could leave a temporary directory.
  Those findings were addressed; Sonnet's second read-only G1 review returned
  `READY_TO_ENCODE` for the fixed five-ID pilot only.
- Local verification: **54 passed, 5 CUDA-dependent skipped**; `py_compile`
  and `git diff --check` passed.
- Owner-authorized resource-setting update: Stage 7 now requests per-process
  GPU memory fraction **0.25**; the S4 artifact/runtime metadata validator
  remains pinned to its recorded **0.08** S4 setting. The encoder's arrays,
  dtype, batches, model, and scoring paths are unchanged. Because the Stage 7
  source hashes and score provenance now reflect 0.25, the prior 1,073-point
  cache is not mixed into the new pilot; all five IDs will be regenerated
  consistently. The parity summary fingerprints the updated source files, and
  score provenance records `memory_fraction: 0.25`; allocation fraction does
  not affect numerical results.
- Post-update verification: local **54 passed, 5 CUDA-dependent skipped**;
  `py_compile` and `git diff --check` passed. The isolated `kuo` CUDA suite
  passed **54/54 in 89.269 s**, exit code 0, with CUDA/S4 comparison tests
  running. Resource gate: 112 GiB available; no vLLM; existing Stage 6 W3
  process at 0.08 plus the test process at 0.08 (projected aggregate 0.16);
  slot 1 was free and slot 0 was left untouched. Log:
  `/home/p76141495/core2612/S7_P1_READINESS_20261210.t5r60v/S7_G1_fraction025_full_cuda_test_20261210.log`.
- `kuo` full CUDA suite: **54/54 passed in 201.096 s**; CUDA/S4 comparisons
  ran, exit code 0. Resource gate: 95 GiB available RAM, one other GPU
  process, no vLLM. Test used canonical slot 1 and released it; slot 0's
  Stage 6 owner was left untouched. `threadpoolctl` version was 3.6.0.
  Log:
  `/home/p76141495/core2612/S7_P1_READINESS_20261210.t5r60v/S7_G1_full_cuda_test_round2_20261210.log`
  (ends `OK`, `exit_code=0`).
- **Sonnet gate and pilot state:** the second read-only G1 review returned
  `READY_TO_ENCODE`, limited to the fixed five-ID pilot. The initial 0.08
  attempt completed the T=1,073 visual sequence, then OOMed on the 900,000-point
  ID. Owner authorized Stage 7's per-process GPU memory fraction to increase
  to 0.25, subject to no vLLM, at most six GPU processes, at least 20 GiB host
  memory available, and aggregate fractions no greater than 0.9. The S7
  setting is separated from the unchanged 0.08 fraction recorded by existing
  S4 artifacts; this is allocator capacity only and does not change the
  scoring/numerical path. S7 score provenance records 0.25, and the parity
  input fingerprint reflects the updated source hashes. The prior 1,073-point
  output was not reused because its provenance was for 0.08; the 0.25 rerun
  regenerated it in 1.992 s.
- **0.25 rerun result / stop:** all 14,997 views of the 900,000-point ID were
  encoded, but visual scoring had not completed when the supervisor recorded
  **1,650.012 s** and sent SIGINT. The active scoring call did not promptly
  return from SIGINT, so the encoder was subsequently terminated with SIGTERM
  (PID 3882949); it produced no completed-series row. Thus the sequence
  exceeded the 1,650 s budget without a successful end-to-end completion time.
  The supervised run stopped; there was no OOM at fraction 0.25. Before any
  future run of this long shard, add in-sequence checkpoints and run that
  shard alone first. This is a stop/report boundary: no H continuation, B0
  parity, fp16 diagnostic, full-pool encode, or candidate-arm metric was run.
- Rerun resource gates remained within authorization: vLLM absent; two GPU
  processes (Stage 6 W3 at 0.08 and S7 at 0.25; aggregate 0.33); available host
  RAM stayed above 20 GiB (54 GiB minimum observed); slot 0 was untouched.
  After termination, the stale slot-1 owner/PID/run ID was verified and
  reclaimed using the canonical safe stale-lock path; no pilot process remains.
- Initial failed-attempt output root:
  `/home/p76141495/core2612/S7/out/S7_A3_G1_PILOT_20261210/`. The
  owner-authorized 0.25 rerun uses fresh output root
  `/home/p76141495/core2612/S7/out/S7_A3_G1_PILOT025_20261210/` to avoid
  stale 0.08 provenance. Logs and ledger are retained there:
  `pilot_supervisor.log`, `pilot_visual_encode.log`, and `pilot_ledger.jsonl`.
  The updated local and isolated CUDA suites passed before the rerun. The
  initial SSH waiter timed out, but the remote supervisor stayed attached to
  the encode and enforced the threshold; no duplicate run was started. This
  follow-up is uncommitted and not pushed; no commit or push was made.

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
used as Stage 7 inputs. S7-A1 requires a fresh Stage 7-owned float32 encode
for each eligible ID and a diagnostic against each eligible saved S4_BENCH
`token12`; the currently authorized work is limited to the fixed five-ID pilot.

## Stop boundary

No nested selection, outer-fold candidate evaluation, final selection, Eva
candidate evaluation, EDB transfer, or Stage 6 mechanism evaluation was run.
The 8ad4e51 A/B/C review identified G1; the focused read-only G1 review of the
current fix returned `READY_TO_ENCODE` for the five-ID pilot only. One pilot
ID completed at 0.08; the next 900,000-point attempt OOMed under that cap.
Owner then authorized a 0.25 Stage 7 memory fraction, and the fixed five-ID
rerun stopped at the supervised 1,650-second cutoff while visual scoring of
the longest ID was still incomplete; its successful end-to-end runtime is
unknown. Per the fail-stop rule, H continuation and pilot B0 parity (including
the selected fp16 diagnostic) were not run. A future attempt requires
in-sequence checkpoints and the longest shard run alone first. No full-pool
encode or candidate metric is authorized. This follow-up is uncommitted and
not pushed. The previous A/B/C baseline is commit `8ad4e51`, based on
`35a9615`; see the current gates above.
Existing unrelated Stage 5 changes were left intact.

### S7 query-checkpoint hardening (2026-12-10; implementation/test only)

- Following Sonnet's `FIX_BEFORE_ENCODE` review of `8c8c290`, the default
  query chunk is now one ID-specific S4 `query_batch`; larger requests must be
  positive integer multiples and pass a conservative GPU-quota estimate.
  For the real artifact setting `query_batch=48`, the default is 48. The
  estimate reserves 2 GiB for model/allocator overhead plus the normalized
  reference bank, distance workspace, and per-query outputs under the 0.25
  process fraction; the actual cap is the smaller of the memory-derived bound
  and this ID's view count rounded up to a whole query batch. The chunk size,
  query batch, alignment multiple and
  estimate are stored in score metadata. Pilot B0 parity checks the per-ID
  alignment and records it both on each result row and in
  `query_chunk_alignment_by_id`.
- Each query range now commits all arms for that scale in one atomic `.npz`
  archive with embedded metadata, a combined chunk SHA-256, per-arm array
  hashes, fingerprints and timings. It uses one file `fsync` and one rename;
  missing, stale, corrupt or hash-mismatched archives are rejected and
  recomputed. Resume reconstructs arrays in the original order before the
  unchanged S4 interpolation/stitch/alignment path. The final manifest records
  archive and arm hashes; transient archives are removed only after final
  metadata is installed.
- SIGINT/SIGTERM and the 3,300-second slot alarm set a stop request rather than
  interrupting an active scoring call. Encode batches and visual score chunks
  finish and commit before the worker pauses/releases its locks. The encode
  entry point now caps `--max-runtime-seconds` at 3,300.
- Per-series render/encode, PCW, kNN, interpolation, T7 and per-arm timings are
  retained. Chunk details go to the series-local `visual_timing.jsonl` and
  checkpoint archive/manifest; the shared central ledger receives only
  per-series/slot summaries, not per-chunk or per-forward timing rows. GPU
  slot owners now record their requested memory fraction. Before either S7
  encoder or parity acquires a slot, the guard sums active GPU-process
  fractions (unknown/unreadable processes count as 0.08) and refuses launch if
  adding this process's 0.25 would exceed 0.9.
- **M1 verification:** local `py_compile` and suite: **63 passed, 8 CUDA-only
  skipped**. On `kuo`, the final synthetic suite passed **60/60 with no skips**.
  The three dedicated CUDA tests passed **3/3** using the real GPU,
  `[view,225,896]` synthetic tokens, `query_batch=48` and
  S4 `reference_batch=512`, actual CUDA PCW fitting and official stitching.
  After a chunk-boundary stop and resume, all 48 saved
  point-score arrays including `B0.npy` matched the uninterrupted outputs
  byte-for-byte; `n_rejected_chunks_recomputed=0`. Separate CUDA checks rejected
  old chunks after program SHA, input and quota-fingerprint changes, and
  confirmed a stop leaves no temporary/partial archive and releases only its
  own slot lock. Final resource monitors observed no vLLM, RAM minima of
  114.64 GiB / 114.59 GiB, no pre-existing or unrelated GPU application
  before/after testing, and no canonical slot 1 use. Logs:
  `/home/p76141495/core2612/S7_P1_READINESS_20261210.t5r60v/S7_checkpoint_synthetic_cuda_final2_20261210.log`
  and
  `/home/p76141495/core2612/S7_P1_READINESS_20261210.t5r60v/S7_checkpoint_cuda_final2_20261210.log`.
- **Light items:** L2 is addressed by the parity alignment check/summary.
  L1 is not fully addressed: continuation still re-renders/re-encodes and
  re-fits PCW; the synthetic CUDA test reuses identical tokens and therefore
  does not prove a fresh ViT encode is bitwise reproducible. Fingerprint
  mismatch fails safely by rejecting old chunks, but could prevent progress.
  L3 (`classify_primary_result` NaN handling) remains deferred to the locked
  S7-A4 evaluation work and was not touched.
- No pilot/production encode, H continuation, B0 parity run, candidate metric,
  or selection was run. The evaluation lock and preregistration were not
  changed. These corrections are uncommitted and not pushed.

### S7-A4 follow-up queue (protocol commit `678115a`; not implemented here)

1. Change the official Eva output to the lineage-eligible Eva 343 and freeze a
   single common valid-ID population across every compared method; report
   missing/excluded counts. Keep Eva 350 only as historical context.
2. Before any evaluation unlock, complete the runner wiring and synthetic
   end-to-end tests for outer-label invariance, H1 gate-off no-op, the §2
   primary whitelist (not the 338 stored arms), and fail-closed NaN/empty
   results. Keep the evaluation lock in place and obtain Sonnet's read-only
   runner review before computing any candidate-arm metric.
3. Update H1 admission so correlation uses only gate-open series and requires
   at least eight active source groups; retain oracle gap and delta guards on
   all training series, with gate-off deltas exactly zero.
4. Add the descriptive five-R-level × T7-on/off interaction table
   `J(R,T)=M(R,T)-M(R,0)-M(0,T)+M(0,0)` for the full cohort and each stratum;
   do not feed it into selection.
5. Add a separate EDB preflight for the shared frozen codebook/parser, Stage 7
   external preregistration, current non-identification roster, and per-file
   freeze receipts. This gate must not block DEV work.
6. Apply the A4 wording: R1b means fixed different temporal blocks (not
   statistical independence or one-count-per-event); label outer-fold
   bootstrap intervals as conditional exploratory intervals and report the
   five-fold selection frequency. Keep the R1b mechanism probe out of Phase 1;
   its two-block W1 support necessarily falls back to B0.

`PREREG_S7.md` was read at commit `678115a` and was not modified. The five-ID
pilot remains stopped under the earlier 1,650-second fail-stop; any rerun still
requires Sonnet approval of these checkpoint changes first.

# Stage 7 Phase 1 Implementation Report

**Date:** 2026-12-09
**Branch:** `research/stage4-2026-12-06`
**Protocol:** `stage7/PREREG_S7.md`, frozen at commit `d173aa2`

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

The later selection/evaluation pipeline was **not run**. The only real-data
metric computation was the preregistered B0 parity check below. No candidate
arm was scored on the cohort; no new encoding was performed.

The preregistered selection cohort is 589 IDs / 286 source groups after the
11 lineage-excluded IDs are removed. B0 parity is checked on all 600 IDs, as
specified in preregistration §6; lineage exclusions do not narrow this
implementation check.

## The three implementation checks

1. **B0 parity — passed.** The full 600-ID check recomputes
   only official whole-series VUS-PR from existing S4_BENCH B0 score artifacts
   via `stage4/harness/s4_metrics.py::evaluate_one`, then compares with the
   S4_BENCH per-series table at tolerance `1e-6`. Results: 600 compared; 597
   defined and 3 undefined on both sides; max absolute difference
   `1.1102230246251565e-16`, mean absolute difference
   `2.6714871493557016e-17`, 0 over tolerance. Runtime was 2,698 seconds
   (44m58s). Outputs are retained at `~/core2612/S7/out/` and copied to
   `b0_parity.json` / `b0_parity.csv` beside this report.
   An earlier 589-ID launch was stopped before producing output when the
   full-600-ID requirement was rechecked; the full-cohort run supersedes it.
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

Cache coverage is not yet proven ID-by-ID: 169 of 600 S4_BENCH score artifacts
contain `token12`; S4_MAIN has 531 globally image-hash-keyed layer-12 cache
files, but their exact overlap with the eligible 589-ID cohort was not audited.
The new cache loader is read-only and raises on a miss; it never calls an
encoder. Therefore the runtime estimate is conditional on a complete existing
cache. No cache fill or encode was attempted.

## Stop boundary

No nested selection, outer-fold candidate evaluation, final selection, Eva
candidate evaluation, EDB transfer, or Stage 6 mechanism evaluation was run.
The preregistered separate Claude Sonnet read-only review was not performed;
no work past the requested implementation checks is authorized here. No
commit or push was made. Existing unrelated Stage 5 changes were left intact.

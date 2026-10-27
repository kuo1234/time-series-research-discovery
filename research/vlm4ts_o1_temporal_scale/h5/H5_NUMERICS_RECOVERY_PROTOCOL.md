# O1-H5 numerics recovery protocol v1

Scope: `OFFLINE_NUMERICS_RECOVERY_PREPARATION_ONLY`. Private execution is **not authorized**. Task: [Issue #20 review](https://github.com/kuo1234/time-series-research-discovery/issues/20#issuecomment-6406955112).

## Immutable ancestry and separate attempt

Keep every original H5/P0/H4 file, original seals and `results_cpu_kill` bytes unchanged. New code is explicitly named `h5_recovery_*`; the original `h5_cpu_runner.py` remains historical. Recovery seal schema: `o1-h5-numerics-recovery-seal-v1`. Future grant must independently use schema `o1-h5-numerics-recovery-authorization-v1`, bind this protocol, new seal and exact immutable pushed commit; the old grant is rejected. Future permanent claim is `h5_cpu_numerics_recovery_once.claim`, never `h5_cpu_kill_once.claim`. Preparation supplies no grant and consumes no claim.

The original run is terminal `H5_TECH_BLOCKED`; it is neither `H5_NO_ACTION` nor method FAIL. Recovery, if separately approved, remains exploratory on the same five A3 series and cannot be called independent confirmation. Preserve both attempts, even if recovery fails. No reset/reuse/retry of either grant or claim.

## Raw intermediate parity and numerical admission

For each large/mid branch derive expected unsupported cells exclusively from the actual validated zero-based cached mask: transpose its [kernel-area, window-count] entries and count membership of `idx+1` for each of225 cells. IDs must be integral0..224. A zero match count is the only permitted raw NaN support. It must be NaN in both source and explicit paths; Inf anywhere, NaN elsewhere, missing expected NaN, changed support, shape or dtype mismatch fails closed. Patch is entirely finite. Branch maps must have exact shape[1,15,15]; exact dtype is checked source-versus-explicit. Finite entries compare with original absolute tolerance1e-6, zero relative tolerance. Evidence emits aggregate counts and canonical Boolean-support SHA256 digests, never raw arrays, values or coordinates.

Run original pinned P0 independently as reference; compare captured raw branches, official POST-sanitization fused[1,1,15,15], bilinear[1,240,240], original top25%-column vector[1,240], and P0 time projection. Keep all seven parity barriers and exact projection support/dtype checks. Official scoring remains fuse THEN `nan_to_num(nan=0,posinf=0,neginf=0)` THEN bilinear; do not sanitize branches before official fusion. Unexpected raw nonfinite values are blocked even if P0 sanitization could hide them.

## Diagnostic extension, explicitly not upstream parity

Diagnostic-only branch maps use per-branch P0-style `nan_to_num` before bilinear. Alongside them, propagate unsupportedness through every positive bilinear interpolation contributor. A diagnostic column is valid only if every row is valid, because top-quarter selection cannot safely infer support from filled values. Require both native-vector interpolation endpoints valid at time projection. Intersect all three projected branch supports and official coverage to obtain `diagnostic_mask`.

Only this common support contributes to branch rank populations, disagreement, verification gain and branch-gated component admission. Unsupported positions cannot receive invented ranks that trigger query/admission. Official fine values, native vectors and coverage remain unchanged; GATE_OPEN remains the official-score control without branch gating. G4 permutation cannot confer diagnostic validity on an invalid component. q-only verification admission stays enforced. Empty diagnostic support contributes zero gain and cannot pass branch-gated admission. This conservative treatment is fixed before private execution, with no labels used to choose it.

## Unchanged study design and guards

No threshold, seed, common M12 geometry, 8+2 query budget, 23-arm control list, evaluator, or official scoring/projection change. Five A3 TS2/4/5/13/23 only; no A4/NAB/train/GPU/new encodes. Any future independently approved cached CPU attempt retains four threads and outer TERM900s/KILL+10s watchdog plus all-five no-label barriers. The new runner defaults inert and retains immutable source, remote commit, owner grant and permanent-claim checks. STOP on failure; no live execution is part of this task.

## Offline acceptance

Pure algebra/mocks cover zero-based15×15 masks, idx+1 final0/0, original-P0 finite output after fusion sanitization, raw branch NaN propagation, supported-value parity, wrong support/dtype/shape, unexpected Inf, diagnostic validity propagation, finite policy ranking/gain and q-only negative admission. Run original H5 suites for regressions and new recovery suites locally. Tests use synthetic numeric fixtures without event truth or newly fabricated anomaly labels. New seal pins protocol, memo, harness/modules/tests, original seals and complete failure evidence. STOP after local mock verification and review; commit/push for separate review with PR21 Draft and Issue20 open.

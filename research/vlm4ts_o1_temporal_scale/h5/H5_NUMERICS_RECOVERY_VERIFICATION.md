# H5 numerics recovery — offline verification

2026-10-26. Preparation only, no private execution authorization.

## Changes

New `h5_recovery_numerics.py`, `h5_recovery_scoring.py`, `h5_recovery_policy.py` and `h5_recovery_runner.py` form a separate version. They retain the source P0 fused-then-sanitized official path, admit only structurally expected raw NaNs, and carry conservative diagnostic validity into ranks, gains and branch admission. Recovery authorization schema and permanent claim are distinct from the consumed original attempt. Thresholds, seeds, M12,8+2,23 controls and evaluator remain unchanged.

Original source/protocol files, both old H5 seals, failure report and all original CPU artifacts are untouched. Verified 11/11 preparation pins and21/21 complete-runner pins. Every file under `results_cpu_kill`, plus `H5_CPU_KILL_RESULT.md`, was compared byte-for-byte to commit `cedd333eb758c912cba807e92c4308f101fae7b3`.

## Tests

Executed the five original H5 suites and five new recovery suites together with `/tmp/o1-h4-verify-venv/bin/python -m pytest -q` and explicit filenames. Result: **137 passed,54 subtests passed in31.57s**. Same local Python/NumPy/pytest environment as original H5 verification; no Torch installation or new dependency was added.

Recovery checks include zero-based mask IDs and idx+1 zero-count support, expected NaNs and unexpected Inf/missingness, exact shape/dtype/finite-support parity, finite official P0 fusion output, diagnostic bilinear/column/time support, missing-only ranks, zero disagreement/gain at invalid positions, empty diagnostic support, unchanged GATE_OPEN, G4 exclusion, and q-only negative admission. Run-control tests reject original grant schema, preserve claim collision guards, require immutable pushed source and preserve all-five no-label barriers.

The full-scorer integration uses temporary placeholder files, in-memory numeric token mocks and an independent NumPy bilinear implementation with align_corners=False. It invokes the unchanged P0 map/vector/stitch functions and actual H4 projection code, validates the new policy payload, and passes eight synthetic paid-view parity records through all seven runner barriers. Unexpected raw NaN/Inf cases fail before policy. These are no-label algebra/unit fixtures, not anomaly-detection trials or new event-truth fixtures.

## Independent review

An independent read-only reviewer compared recovery copies with originals and checked the numerical and run-control contracts. Review found an empty-diagnostic-support exception; it was fixed and covered. Final verdict: no unresolved material findings. Reviewer independently ran14 helper/policy tests and3 full-scorer tests. New seal generation and final source integrity were subsequently verified by the root agent.

## Limitations and stop

NumPy/mock verification does not establish actual PyTorch runtime behavior, private cache compatibility, successful live recovery, AP/F1/FP, conditional-query utility or novelty. The source-derived unsupported last patch is not a coordinate/count observation from private view58. The prior result remains `H5_TECH_BLOCKED`; method/quality remain `NOT_ASSESSED`.

No kuo connection, true cache scoring, label access, encodes or CPU pilot occurred. No grant was created and no permanent claim consumed/reset. STOP after this local verification and publication for separate review. A future real recovery requires new owner approval and a separate grant/claim, retains both attempts, and remains exploratory on the same five A3 series. PR21 stays Draft and Issue20 stays open.

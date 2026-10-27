# H4 protocol preparation verification

2026-10-25. **Preparation only; private pilot NOT RUN / execution NOT AUTHORIZED.**

Root independently ran:

```text
/tmp/o1-h4-verify-venv/bin/python -m pytest -q \
  research/vlm4ts_o1_temporal_scale/h4/test_h4_cpu_harness.py \
  research/vlm4ts_o1_temporal_scale/h4/test_h4_barriers.py
31 passed, 5 subtests passed
```

`h4_cpu_harness.py selftest` produced [H4_MOCK_VERIFICATION.json](H4_MOCK_VERIFICATION.json): `MOCK_GEOMETRY_ONLY`, labels_read0, new_encodes0, quality_metrics NOT_COMPUTED. The3 algebraic fixtures are window-overlap constants, interpolation with a missing endpoint, and last-window neighbor fallback; they contain no dataset, anomalies or labels. Tests directly compare interpolation masks/finite scores to unchanged P0 stitch source and candidate indices to unchanged FC source. These are geometry/source fixtures, not real-cache or quality evidence.

Independent barrier tests use only temporary paths and mocked source/grant/preflight stages, proving authorization denial and geometry/cache/score preflight errors block the label loader, retain terminal partial evidence and preserve the permanent claim across a second output attempt. **They do not issue an actual grant or validate a real remote/clean-Git authorization exchange.**

Worker-reported RED history, preserved rather than characterized as research outcomes: initial missing harness caused import failure; two interim test expectations/CLI assumptions were corrected; Orion test rejected the old Git-checkout assumption, then passed after blob-only pin verification; controlled wrong-root/schema mutations failed regression checks; newly added FC parity helpers initially failed2 tests as absent; a fifth-series mismatch test then showed8 premature memory-pool calls before refactoring all-five selector parity ahead of any pool. Independent review found3 concrete defects before any live execution: a typo in the official Orion common.py blob, a missing COARSE-arm evaluator argument, and partial-support loss incorrectly using net count decrease. Dedicated regression/plumbing/geometry fixtures now cover them. Root's claim above is the final independently observed GREEN, not an independent replay of every development failure.

Verification environment is local Python3.14.6, NumPy2.5.3, pandas3.1.0, SciPy1.18.1, scikit-learn1.9.1, pytest9.1.1. No Torch installed or model dependency loaded for these tests; this differs from the pinned existing kuo runtime and does not validate numerical private-score parity there. Test dependencies were installed only in a temporary local virtual environment, with no repository/runtime requirements changed.

Static AST inspection found no call to encoder/model construction functions in the new harness. Independent review returned SPEC COMPLIANCE PASS / CODE QUALITY PASS for preparation only after the3 fixes, with no material findings left; the reviewer did not rerun private integrations. Private arrays, cache shape/finite behavior, runtime package/source presence, M12 pool feasibility, real score parity, interval labels, AP/F1, FP guardrails, real runtime/peak memory and native-call watchdog behavior remain unverified. Whole-repository tests were not run: the current instruction allows no-label mock/parity preparation, while other research tests include unrelated synthetic-data paths. Targeted checks are confined to the delivered H4 contract.

Seal [H4_CPU_SEAL.json](H4_CPU_SEAL.json) binds exact protocol/harness/tests/fixtures and historical P0/FC/H3 inventory hashes; seal itself is bound by committed Git bytes. No owner authorization JSON, consumed live claim, private quality output or new method result is part of this commit. A later approved run must use this independently pushed seal (or an independently reviewed amended seal), and its result must be another commit.

# H4 CPU summary repair

2026-10-25. Owner instruction: “請自行修正”. **REPAIR_VERIFIED_LOCAL / PRIVATE_RERUN_NOT_PERFORMED**.

The failed pilot at `06b158f` is preserved separately in result commit `f1d3b59` and [H4_CPU_RESULT.md](H4_CPU_RESULT.md). It remains H4_TECH_BLOCKED; this development fix does not revise its outcome.

## Change

`_score_all_series` intentionally stores a reduced score record; candidate indices and anchors remain in its original geometry inputs. `_preflight_summary` incorrectly read those metadata fields from the reduced record. It now visits the completed score series and retrieves their geometry metadata from `records`, while all computed score/parity/coverage/hash fields still come from `scored`. This also prevents the next missing `P5_anchors` access. No selection, scoring, fusion, metrics, seeds, thresholds or execution barriers changed.

Two regression tests cover partial and all-five summaries and the actual `_score_all_series` → JSON persistence path. The latter uses algebraic arrays, fake cache loading and mocked per-window scoring/parity, while exercising real merging, interpolation, affine computation, summary generation and file writes. It captures first-record and fifth-record summaries and denies label-loader access. It does not validate Torch, real tokens, real numerical parity or private evaluators.

The worker reproduced the original `KeyError('S10_candidates')` using the committed pre-fix summary function loaded in memory. Root independently ran the complete bounded suite after repair:

```text
/tmp/o1-h4-verify-venv/bin/python -m pytest -q \
  research/vlm4ts_o1_temporal_scale/h4/test_h4_cpu_harness.py \
  research/vlm4ts_o1_temporal_scale/h4/test_h4_barriers.py
33 passed, 9 subtests passed in 0.17s
```

Existing denial, failed-preflight label blocking and permanent-claim second-attempt refusal tests remain GREEN. The amended protocol/seal record the repaired bytes; historical bytes and authorization remain bound to `06b158f`. Historical H4_PREPARATION_VERIFICATION.md and H4_MOCK_VERIFICATION.json describe the original preparation, not this repair.

## Execution boundary

No repair-stage private scoring or label/cache read was performed. Read-only SSH was used solely to verify hashes of already-produced terminal evidence. The original permanent claim remains consumed and unchanged. No new owner grant, claim removal/reset, alternate claim or retry was made. A future run requires an explicit new owner decision and reviewed claim-handling amendment. PR21 remains Draft; Issue20 remains open. Quality, NAB, A4 and confirm remain NOT_ASSESSED.

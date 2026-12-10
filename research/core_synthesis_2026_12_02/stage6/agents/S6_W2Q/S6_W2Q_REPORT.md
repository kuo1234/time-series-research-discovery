# S6 W2-Q execution report

**Status:** in progress; smoke artifacts are validation-only and no research
results are reported here.

## Frozen inputs and execution

- P5 pool: 511 sequences, 381 groups, 101,998 windows; frozen five-fold map.
- Frozen W1 material manifest: SHA-256
  `227132941d02606f758c1405ea9e5c3990c7caacb29447c510d859b956ad6179`.
- Frozen W1b' pre-count: 13 primary groups.
- Token-store parity, source-copy hashes, and the full token-store receipt passed.
- Retry4 completed and validated all intervention assets. Its smoke-training
  attempt stopped at the receipt gate before training because the frozen
  token-store lineage hash is nested under `inputs`; the reader has been fixed
  to accept that schema. The failed smoke log is retained.
- AP evaluation uses the existing Stage 6 threshold-group implementation;
  parity with `sklearn.metrics.average_precision_score` passed on 400
  deterministic tied-score/binary-label vectors, avoiding an undeclared
  scikit-learn dependency in the lab training environment.
- The full 40-group asset store is now built and validated. Its receipt records
  the one W1a point-seam fallback above.
- The principal adopted this operational fallback as S6-A11 in the plan.
- Retry5 has been launched from the validated retry4 assets. Its stage log is
  `logs/pipeline_continue_retry5.log`; retry4 failure logs remain untouched.

## Adopted S6-A11 operational handling

The frozen 40-group W1 set contains one naturally occurring query edge for
which no same-sequence one-point donor can satisfy the implementation's strict
seam threshold `2 × q95(|diff(clean)|)`. For group `Ga0a2572901d0`
(`319_UCR_id_17_Environment_tr_6166_1st_19280`), the threshold is about `0.4107`;
the minimum achievable maximum seam is about `0.4660`. The source segment is
label-clean, and the input query's corresponding local edge is larger still.

To preserve the frozen 40-group sample without changing labels, query location,
or threshold, the builder now uses the deterministic same-sequence donor with
the smallest maximum adjacent jump only when no donor passes the strict
threshold. It records the donor, measured seam, threshold, and failed quality
flag in the asset receipt. This fallback is expected only for the group above;
it does not silently count as a seam-QC pass. W1b' donor quality checks remain
strict and unchanged.

This implementation follows adopted S6-A11; no plan-file edit was made in this
worktree.

## S6-A11 descriptive sensitivity

The analysis will report the registered group-exclusion version for
`Ga0a2572901d0` alongside the main guard estimates. It drops that source group
from group-level estimates only; it does not retrain models or remove the
already-used pair from the common training pool. This scope will be explicit in
the analysis receipt and final report. The sensitivity is descriptive and does
not replace the primary full-group estimates. It will report all six guard
statuses and explicitly flag whether their combined pass/fail conclusion
differs from the primary analysis.

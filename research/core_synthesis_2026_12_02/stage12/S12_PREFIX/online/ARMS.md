# S12-PREFIX online C×R arms (frozen setup)

This is the implementation record for `../ONLINE_PLAN.md`; it does not alter any
`PREREG_*` or Part V. The cohort is the E==1-only, de-duplicated 109-series CSV
plus a deterministic synthetic period-shift fixture. No E==0 row or label is an
input.

## Arms

N is fixed at F1 (each W240 query window receives its own detrend/min-max before
rendering). The four C×R cells are kept at each K: C fits PCW statistics on
either the target's own prefix windows or leave-one-source-group-out donor
prefix windows; R uses the matching self-prefix or cross-source prefix reference
bank. K is 3, 16, 64, 256, and `min(available,1500)`. A cell is marked
unavailable when its self prefix cannot supply K or its query has fewer than
three legal references; it is not silently shrunk to another K.

The self-reference pool contains only windows fully inside `[0, train_end)`;
K references are sampled uniformly with the fixed seed. Prefix queries use only
fully-contained windows, test queries start at or after `train_end`, and
straddling windows are omitted. A query is scoreable only with at least three
non-overlapping references. A window score is the mean of its 225 B0 patch-map
values; this choice is frozen here before any new labels are read.

For the four C/R cells at each K, prefix queries use windows ending no later
than `train_end`; test queries start at `train_end` and later. The calibration
distribution contains only legal prefix-window scores. The fixed alert
threshold is the prefix 99th percentile after median/IQR calibration (std,
then 1, is the frozen scale fallback). Test-stream scores never update the
threshold. A query-window score is published only at `start+239`.

Cross-source donor windows are sampled equally across eligible donor groups,
with seed 20271217; the target's entire source group is excluded. The donor
selection is a cached, label-blind prefix token bank. The synthetic target has a
generated event and uses only E1 donor prefixes; it is a mechanism smoke test,
not an independent real-data confirmation.

## First execution gate

`run_preflight.py` is the first background phase. It runs CPU contract tests,
then an unlabeled GPU cost pilot on the longest eligible E1 sequence: F1 encode,
self/cross prefix PCW, self/cross reference readout, terminal window scores,
calibration, memory, and resource timings. It loads x only and records the
donor IDs/groups and hashes. No E1 labels are read in this phase. The broader
109-series plus synthetic scoring must not be started until this cost/resource
gate has been inspected; this preserves the ordering in `ONLINE_PLAN.md`.

Frozen cohort SHA-256:
`814c21a00f2e4629532e3645ca527ee09e9bd34c6428a441f83ddacd6cd4e047`.
Frozen config SHA-256 is recorded after commit in the handoff report.

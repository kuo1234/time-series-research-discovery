# Round 5 protocol amendment A8 — guard and result-precedence contracts

**Amendment status:** sealed before Phase 0 and before any Round 5 quality metric.
**Base protocol:** [ROUND5_PROTOCOL.md](ROUND5_PROTOCOL.md), with [A1](ROUND5_PROTOCOL_AMENDMENT_A1.md), [A2](ROUND5_PROTOCOL_AMENDMENT_A2.md), [A3](ROUND5_PROTOCOL_AMENDMENT_A3.md), [A4](ROUND5_PROTOCOL_AMENDMENT_A4.md), [A5](ROUND5_PROTOCOL_AMENDMENT_A5.md), [A6](ROUND5_PROTOCOL_AMENDMENT_A6.md), and [A7](ROUND5_PROTOCOL_AMENDMENT_A7.md).

## Primary random-support coverage

Before fitting thresholds or computing any quality metric, require a nonmissing A2 random-support donor for every timestamp in `[180,540)` for every gate-calibration and test base series. If any such donor is missing, stop evaluation and report `INCONCLUSIVE`; do not compute AP on an arm-specific primary mask. This keeps all primary comparisons on the same 360 timestamps. Full-domain edge summaries may report the random arm's missing timestamps separately.

## Separate anomaly and benign nuisance reporting

The benign false-alert gate applies to test `normal`, `phase_plus8`, `period_drift_plus3pct`, `linewidth2`, and `expanded_y` conditions. `spike4_linewidth2` contains a true event; report it as a paired anomaly-under-renderer-nuisance secondary, not as a benign false-alert or alert-episode gate.

## Medium and long guards

Apply the frozen `0.03` AP and `0.05` event-recall noninferiority margins separately to `medium16` and `long64`, each compared with `LMP_CAL`. One guard family cannot compensate for a loss on the other. Report both paired changes and pass both to clear the combined guard.

## Result precedence

After the Phase 0 and primary donor-completeness checks, define a constituent explanation as follows:

- `S10` explains the gain when its mean paired AP change over `S00=LMP_CAL` is positive with paired 95% CI lower bound above zero, while `S11−S10` has no positive paired increment (95% CI lower bound `≤0`).
- `S01` explains the gain under the analogous two conditions against `S00` and `S11−S01`.

Apply the frozen result precedence using these predicates: `INCONCLUSIVE` first; `SIMPLE_REDUCER_SUBSUMED` only when neither constituent explains a gain and the candidate's mean AP margin over the best simple reducer is `≤0.01`; then `SCALE_ONLY_EXPLAINS_GAIN` or `VIEW_ONLY_EXPLAINS_GAIN` when the corresponding predicate holds; then `SCALE_VIEW_PLUGIN_MECHANISM_PASS` only if every gate passes; otherwise `SCALE_VIEW_PLUGIN_SCOPED_NO_GO`.

No Phase 0 or quality metric had been run when these clarifications were sealed.

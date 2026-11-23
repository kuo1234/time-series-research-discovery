# G1A engineering amendment 2

After technical smoke seed 901, before development or heldout metric runs.
No model, training budget, scientific seed, or increment criterion changes.

- Invariant tests now use engineering seed 902 instead of 201. Prior invariant-only access to 201 cannot be undone and remains disclosed; no model scores were examined for it. The heldout bank is untouched by scientific tuning but not wholly untouched by engineering inspection.
- Add construction diagnostics that never feed models, selection, rejection, or thresholds. Linear truth distance is Euclidean distance from deep vector to shallow vector, with near-match radius 0.30. Nonlinear truth distance is from deep vector to the unit doubled-angle vector derived from shallow angle, radius 0.20. These fixed descriptive radii reflect generator noise scales and are not tuned detection thresholds. Report original rows, all constructed rows, and rows whose deep values changed; identify changed rows by array comparison, without reading labels. No truth relation exists for independent/null or marginal-shift fixtures, so diagnostic is inapplicable there.
- Smoke/development summaries are explicitly TECHNICAL_OR_EXPLORATORY_ONLY. Only heldout runs emit the frozen gate decision. Smoke single-seed bootstrap intervals are not scientific inference.
- Add known nonlinear relation NCE orientation test using engineering seeds 9001–9004.
- Reviewer performed read-only inspection, not test execution. No direct fitting/scoring/calibration leakage found. Reviewer warned that marginal-shift is an intended blind-spot diagnostic, not guaranteed finite-sample invariance.

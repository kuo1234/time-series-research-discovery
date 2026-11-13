# Implementation log

Root continued after subagent usage-limit failures. Generator implemented against the pre-execution amendment; no models trained and no scientific metrics computed.

- Initial RED: unittest discovery failed because `data` module did not yet exist. This is an import failure, not an observed failing behavioral assertion; do not claim strict behavioral TDD completion.
- GREEN: six unittest checks pass under `/Users/kuo/.pyenv/versions/3.14.6/bin/python`: derangement, deterministic independent draws, shape/finite values, nonlinear relation, exact marginal row-multiset preservation, and selected-coordinate marginal-shift integrity.
- Fixture tests instantiate seed201 only to check generator invariants. No scorer, labels-to-score comparison, anomaly metric or model selection occurred. This is disclosed technical fixture access, not a completed held-out experiment.
- Remaining: label-free model APIs and tests, frozen scoring/evaluation runner, independent code review, execution seal, development/heldout runs, then waveform/CLIP mechanism study if warranted. No new-method or thesis-success claim.

# Implementation log

Root continued after subagent usage-limit failures. Generator implemented against the pre-execution amendment; no models trained and no scientific metrics computed.

- Initial RED: unittest discovery failed because `data` module did not yet exist. This is an import failure, not an observed failing behavioral assertion; do not claim strict behavioral TDD completion.
- GREEN: six unittest checks pass under `/Users/kuo/.pyenv/versions/3.14.6/bin/python`: derangement, deterministic independent draws, shape/finite values, nonlinear relation, exact marginal row-multiset preservation, and selected-coordinate marginal-shift integrity.
- Fixture tests instantiate seed201 only to check generator invariants. No scorer, labels-to-score comparison, anomaly metric or model selection occurred. This is disclosed technical fixture access, not a completed held-out experiment.
- Remaining: label-free model APIs and tests, frozen scoring/evaluation runner, independent code review, execution seal, development/heldout runs, then waveform/CLIP mechanism study if warranted. No new-method or thesis-success claim.

## Model implementation

Implemented ten fixed reference-only arms, including separate marginal models, joint Gaussian/kNN, ridge/nonlinear prediction and NCE/shuffled/same-layer controls. Neural execution uses Torch CPU, fixed seeds, deterministic operations, 100 default epochs without early stopping. Tests use two epochs solely for finite-output/API checks; no scientific seed run.

Remote verification: `ssh kuo 'cd ~/tsad_next_round_20261113/g1a_dev && ~/vlm4ts_phase_r/venv/bin/python -m unittest discover -p "test_*.py"'` — **9 tests passed in 1.402s**. Runtime Torch2.13.0+cu130/sklearn1.7.2. Before implementation, model test import failed because models.py was absent; no claim of behavioral RED beyond that import error. Ridge control distinguishes known linear relation from sign reversal. Repeated scoring does not mutate reference normalization. Invalid inputs fail explicitly.

Still required before scientific execution: scorer/evaluator isolation and manifests, exact bootstrap and decision logic, stronger neural learning/control tests, code review and execution seal. No scientific gain has been measured.

## Evaluator and smoke execution

Commit4e7f563 adds separate reference-only scoring and label-bearing evaluation, calibration-only thresholds, per-seed fixture/score seals, complete outputs and Bonferroni-adjusted paired bootstrap contrasts. Remote unit verification: **12 tests passed in1.330s**. Independent reviewer requested again; no review outcome yet.

Started one technical smoke run, fixed seed901 (outside development/heldout), all four scenarios and100 epochs, output `kuo:~/tsad_next_round_20261113/g1a_smoke_4e7f563`. Unified exec handle48638 was live at last poll. No development or heldout launch. Next action is poll that same handle or inspect its authoritative process state, then inspect smoke outputs and independent review before further execution. Do not restart because an observation times out.

## Review corrections and freeze

Smoke 4e7f563 completed exit 0 in 29.92 s. Technical nonlinear AUROC: NCE .96922, joint kNN .96911, MLP predictor .97570. These are one engineering seed, not independent evidence or a gate decision. Original outputs retained unchanged.

Independent read-only Fable reviewer found no direct fit/score/calibration leakage, requested moving invariant seed and adding near-match diagnostics. Amendment 2 records both changes and their limits. Added learned-score orientation test on separate engineering seeds. Remote unit suite: **14 tests passed in 3.160 s**. No scientific dev/heldout score inspection before this freeze. Model definitions and budgets unchanged. Proceed with fixed development and heldout phases without adaptive tuning.

## Artifact verification

Development completed 20 scenario/seed fixtures (200 metric rows), unchanged settings, 136.59 s. No selection or tuning followed. Smoke/development complete manifests verified locally. Persisted-score metrics and paired bootstrap contrasts independently recomputed with the recorded remote environment: 40 smoke and 200 development rows pass.

An initial recomputation on local NumPy 2.5.3 failed a 1e-12 threshold comparison against remote NumPy 1.26.4: float32 quantile return precision changed across versions. Explicit float64 quantile on the same saved calibration scores reproduced the recorded value. No recorded score/metric was edited. Verifier now requires the recorded NumPy version; recomputation passes under 1.26.4. Preserve environment versions for reproduction.

Heldout run continues under original process handle 59498, unchanged model/scoring code. `verify_results.py` was added after launch as a separate read-only checker; it is not part of the frozen scientific scorer's code manifest.

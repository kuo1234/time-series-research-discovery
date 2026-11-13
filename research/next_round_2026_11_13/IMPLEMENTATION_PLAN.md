# Relation assay implementation plan

> For agentic workers: use subagent-driven-development; root integrates and independently verifies.

Goal: implement G1A of PROTOCOL.md as a falsifiable CPU feature-space assay, not a TSAD detector claim.
Architecture: separate synthetic generator/evaluator from label-free fit/score models; immutable per-run JSON/CSV outputs with hashes and split manifests.
Tech: Python, NumPy, sklearn, Torch CPU (existing remote environment).
Spec: `PROTOCOL.md` at commit 1806ee2 plus any pre-execution amendments.

## Global constraints

Keep all code under `research/next_round_2026_11_13/g1a/`; no historical edits. Models never accept labels/scenario names. Seed roles independent; labels only in generator/evaluator. Preserve failed runs and do not tune on results. Report the marginal-shift failure and standard joint-model comparisons. Source evidence is synthetic only.

## Review focus

- Permuting only deep rows must exactly preserve both view marginal multisets and invalidate appropriate relation pairs.
- Reference and calibration/test draws must be disjoint and deterministic; test labels cannot alter fit output.
- Positive and negative classifier examples must have identical empirical marginals; shuffled controls must eliminate intended pairing.
- All fit standardization from reference arrays only; thresholds from clean calibration scores only.
- Independent-null detection must remain near chance; constant/NaN scores fail clearly rather than silent substitution.

## Tasks

- [ ] Write `test_assay.py` first (unittest-compatible): exact marginal equality, reproducible/disjoint draws, labels absent from model APIs, normalization and threshold split, explicit tiny smoke learning. Run RED before implementation.
- [ ] Implement `data.py`: deterministic fixed scenarios and manifest, with feature arrays and separate labels; test exact pairing/permutation contracts.
- [ ] Implement `models.py`: fixed Gaussian/ridge/kNN/MLP models and controls, parameter count, fit/score only; test numerical shape/finite and relation-learning smoke. No best-epoch selection.
- [ ] Implement `run.py`: `--phase smoke|development|heldout --out PATH`; refuse occupied output path; logs, JSON config, per-seed metrics, prediction/fixture hashes, timing, seed-bootstrap summary. Separate score production from evaluation in code.
- [ ] Run unit tests on existing remote environment using CPU only in new `~/tsad_next_round_20261113/` directory. Root reviews exact files and tests, then seals runner before development/heldout experiments.
- [ ] Run fixed development then fixed heldout without adaptive changes; retain both, compute paired comparisons, report all negative controls and limitations.
- [ ] Fresh independent review and root verification; commit full outputs, review and interpretation before Draft PR.

## Execution log

- Baseline: 239 passed, 1 skipped. Native default Python lacks pytest; explicit pyenv Python works but lacks Torch. Existing remote Torch environment will execute assay without modifying historical scripts.
- Scientific review requested before implementation. Owner has already authorized autonomous design and experiments; no repeat approval gate.

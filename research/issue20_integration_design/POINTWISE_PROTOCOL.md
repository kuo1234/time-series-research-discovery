# P0.5 protocol: continuous pointwise feature fusion

Frozen design date: 2026-10-25 Asia/Taipei. Owner says continue advancing the integration plan. This is a new exploratory artificial-data pilot following SIMULATION_REFRAME, not a confirmation or rewrite of it. No benchmark data, old target scores, model downloads or GPU runs.

## Hypothesis

Keeping continuous point-level evidence as classifier inputs may avoid empirical-tail saturation and broad interval scores erasing spike localization. This changes the fusion head only: reuse simulate.py's fixed generator/descriptors/reference/scales. A fixed HGB head is a numerical pointwise classifier proxy, not a trained temporal decoder. No claim of novelty or effectiveness on real series.

## Frozen splits and representation

- Train seeds310000..310015 (16); validation320000..320005 (6); test330000..330011 (12). Each uses reference seed+1000000 and normal-calibration seed+2000000, separate streams. Query1024/reference2048/calibration1024. Same existing six anomaly families and four controls, all paired within seed. Same generator parameters across splits: only new noise/phase realizations, not an unseen-domain transfer test.
- Train each seed on one anomaly family cycling the six and the four all-normal controls; all-negative sequences retained. Validation/test include all six families and four controls. No test label input to fit/features/prediction; no validation selection or early stopping.
- Features: local median residual29, raw global mean3NN distance at widths1/17/65, raw conditional mean3NN at widths1/17/65: seven channels. Context never sees center for candidate selection; bank/reference and common validmask from sealed simulator. No new descriptors or learned encoders.
- For each channel fit mean/std(floor1e-6) using that seed's independent normalcalibration scores. Transform z to sign(z)*log1p(abs(z)). This preserves magnitude beyond calibration max; it is not an empirical p-value. Same calibration used for scaling and empirical alarm threshold: no independent conformal guarantee, report empirical FPR only.
- Fixed HGB parameters: max_iter100,max_leaf_nodes15,learning_rate0.1,l2_regularization1,early_stoppingFalse,random_state20261025; balanced point class sample weights. Four heads fit identical training rows/labels: local-only, local+global(4), local+conditional(4), full(7). No model/hyperparameter selection.

## Baselines, prediction and evaluation

- Raw local residual; continuous max of z(local+global3scales) as simple fixed fusion; global/conditional original empirical-tail unions and original local+conditional four-way tail union. All arms get same normal information, point mask and calibration.
- HGB raw probability is ranking score; do not quantize before AP. Preserve continuous baseline scores for ranking too. Alarm threshold for each method: normalcalibration score 99th quantile with method='higher'; strict > threshold for ties. Threshold is fixed without anomalous target labels; it is not per-series F1-max.
- Fit/serialize the models first; freeze hash and all scores before metric evaluation. Artificial scores and labels may be saved for independent reproduction, but evaluation-only labels must not influence model or threshold.
- Report per-seed/family AP, top1% point-budget event-hit fraction (inclusive events, no point adjustment), normal FPR, anomaly-point recall and control alarm fraction. Same-seed families not independent; bootstrap resamples seeds if intervals added.

## Predeclared separate outcomes

EXPLORATORY_POINTWISE_SIGNAL requires all:
1. Full head minus continuous-max interval-family macro AP >=0.03 (five interval families equal weight).
2. Full spike AP minus raw local AP >=-0.02.
3. Full clean/regime mean alarm fraction <=0.03.

Otherwise POINTWISE_STOP. This primary condition is deliberately narrower than the previous all-control gate; never compare its label as if the previous guardrail passed.

Separate mandatory flags (cannot be hidden by primary result):
- ALL_CONTROL_SAFETY: all four control alarm fractions <=0.03, including unseen regime and drift.
- CONTEXT_VALUE: full minus local+global learned head interval macro AP >=0.02.
- TRAINING_VALUE: full vs fixed continuous-max and vs each simpler learned head, report all deltas; do not choose best head as a new preregistered winner after results.
- Per-family full vs raw local and continuous-max AP; a macro benefit does not imply every family improved.

No posthoc tuning or reruns for scientific failures. Passing only warrants a new held-out-generator/real-data design; it does not solve #20.

## Execution and checks

Local CPU, OMP/OpenBLAS/MKL/NUMEXPR at most4threads; automatic subprocess timeout600seconds total experiment. Incremental per-seed score/evidence persistence so timeout means TECH_INCOMPLETE rather than efficacy failure. Preserve any partial attempt. Protocol commit and source/config manifest before full execution, no source edits while running. Seven earlier simulator tests remain, plus focused tests for continuous non-saturation, stream separation, alignment, no-test-label fit and strict tied thresholds. Independent bounded tester reviews before run and recalculates persisted metrics after run. Earlier Astra reviewer hit usage limit after its original simulation verification; that completed evidence is retained, and this new phase uses Luna tester plus root review rather than pretending Astra reviewed it.

## Pre-run clarification of normal-control supervision

All four normal-control mechanisms, including drift and the family named unseen_regime, are explicitly present as negative examples in head training. Thus unseen_regime means unseen to that seed's normal reference bank, NOT unseen to the classifier's training distribution. Test has fresh realizations only. Any improvement in these control FPRs must be reported as benefiting from this additional synthetic normal-supervision information; it does not demonstrate detection of arbitrary unseen normal states. Baseline arms do not fit these negative labels, while all four learned ablation heads share them. The fair attribution for conditional features is therefore full-head versus the simpler learned heads, not only versus non-trained baselines. This clarification changes no data or gate.

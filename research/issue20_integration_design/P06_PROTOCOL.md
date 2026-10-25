# P0.6 frozen-head transfer protocol

Date: 2026-10-25 Asia/Taipei. Status: SEALED_BEFORE_RESULTS after commit. Responds to PR27 review5641475747 and Issue26 comment6393391528 (`P0.6_CONDITIONAL_GO`). Owner previously authorized continuing the plan and bounded training/testing; this revision restricts execution to one CPU frozen-transfer Stage A AFTER this protocol/source/test freeze. No GPU, paid API, benchmark read, new head fit, memory update, threshold tuning or merge. Stage B below remains conditional and unexecuted until Stage A retains useful increment AND safety.

Historical `SIMULATION_REFRAME`, `EXPLORATORY_POINTWISE_SIGNAL`, `ALL_CONTROL_SAFETY=false`, TECH_FAILED and COST_CAP_INCOMPLETE remain unchanged. Stage A is exploratory cross-generator transfer, not a real-data confirmation. New combinations/noise/positions are held out from original P0.5 head fitting; known anomaly families are reused. We do not claim unseen semantic-anomaly-family generalization.

## 1. Exact frozen assets and normal-information budget

Use the original four P0.5 heads.pkl bytes, SHA256 **68eb90baa63cf6473d761f070913c5fba92c97350292e9d30558ada040ef8483**, with feature columns local(0), global(1,2,3), conditional(4,5,6). Verify SHA before unpickling; mismatch/unavailable/version incompatibility => TECH_BLOCKED, no refit/substitute. Local acquisition is explicit from the original execution directory documented in REVIEW_RESPONSE.md; `verify_p05_artifacts.py` checks model, score and metrics receipts without deserializing pickle. Only deserialize trusted bytes after hash verification. Artifacts are not silently downloaded or assumed present in a Git checkout.

Reuse immutable pointwise_fusion.py and simulate.py feature/scoring functions from the reviewed PR snapshot; record their SHA and the new source/protocol/model SHA in pre-run manifest. No changes to the old generators, models, metrics or existing evidence. New wrapper supplies independently generated inputs; width1/17/65, flank32, reference stride4/max512, mean3NN, conditional32 candidates, same 7 channels, signed-log standardized inputs for learned heads.

Each episode: independent reference2048, scaling calibration1024, alarm calibration1024 and base test1024 values. All nine arms receive the same four value streams. Scaling statistics and empirical tail conversion use scaling calibration only. Alarm threshold uses the *other* alarm-calibration realization's scores, quantile .99 method=higher, strict `score > threshold`. This separation is a protocol change from P0.5 and must be reported; it does not establish exchangeability/conformal guarantees. Reference is entirely normal in the main Stage A; no model is given regime IDs, anomalous labels, clean counterfactual values, or true parameters as features.

## 2. Generator and split, fixed before metrics

Twelve test episode seeds **340000..340011**. Parameter RNG seed **400000+i**, i=0..11. Random draws in the code are bound by source/config SHA; no favorable-subset selection. Per episode:

- primary period uniform from {24,48,96}; second period=2*primary; waveform sin(primary)+.45*sin(secondary), phase uniform[0,2pi).
- noise innovations sigma uniformly chosen from {.08,.25}; AR rho uniform[0,.4].
- regime dwell uniform from {96,192}; alternating amplitudes amp0~U(.6,.9), amp1~U(1.1,1.6).
- independent stream RNGs seed+1,000,000 reference; +2,000,000 scaling calibration; +3,000,000 alarm calibration; +4,000,000 base test; +5,000,000 anomaly injection. Different streams share process parameters, not samples or noise. Independent phases are drawn within each stream.
- scoring uses common center indices64..T-65 (896 points). Anomaly spans must be wholly within margins128..T-128, so every annotated point is scored. No boundary padding artifacts can identify the label.

Six paired test interventions on the *same* normal base realization per episode:

1. point: random valid position; random sign and magnitude U(3,8)*noise sigma.
2. level: random length integer16..96 inclusive; random valid start; shift sign*U(2,6)*noise sigma.
3. inversion: random length16..96/start; negate values in the span, old family retained, no fixed t400.
4. frequency: random length16..96/start; REPLACE the periodic component with changed primary period p*choice{.5,1.5} (secondary remains ratio2), retaining original noise and regime amplitude; no additive-sine substitution.
5. repeated: three disjoint random spans, length16..48 each and gap>=32; same signed shift severity U(2,6)*sigma; regenerate positions within a fixed bounded algorithm, never use scores/labels to choose positions.
6. omission/suppression: random length16..96/start; remove the periodic component, retain original noise (avoid noiseless-flat shortcut). This is waveform suppression, not proof of Anlu's rule-dependent semantics.

Four all-normal controls: base clean; independent same-process normal realization using seed+6,000,000 (regime); reference-unsupported amplitudes multiplied1.5 (same normal noise); gradual baseline drift0..U(.5,1.5)*mean(amp0,amp1). They are declared normal by the artificial task, but can lie outside reference support; no claim a detector can infer this normality from values alone. Drift amount fixed by parameter RNG; all draws/realizations get hashes. Normal-control mechanisms resemble P0.5 negatives while amplitudes/dwell/frequencies/combinations differ. No new supervised normal-control examples are fitted in this phase.

## 3. Arms and metrics

Nine immutable arms: raw local, continuous max(local+global z), original global/conditional tail unions, original local+conditional tail union, four frozen learned heads(local-only/local+global/local+conditional/full). No supervised linear arm in Stage A: that would require new fitting. All score arrays and threshold/stream hashes saved episode by episode before aggregate metrics. Labels live in evaluation artifacts and never enter input/reference selection/scaling/threshold calculations.

Report per-episode and per-family: raw point AP, fixed-alpha alarm event recall (each inclusive event counted at most once), precision=TP/(TP+FP) or null with no alarms, normal-point FPR on anomaly-bearing series, anomaly-point recall, top1% point-budget event hit fraction and event localization. Localization reports distance from each true event to the closest detected alarm point (0 if inside, unavailable if none) plus top1% hits; offline future flanks mean this is not causal detection delay. Report control alarm fraction individually. No point-adjustment or F1-max threshold selection; no averaging missing precision/AP as zero. Aggregate paired seed/episode bootstrap2000 replicates, RNG20261025, not individual points.

Predeclared gates for full frozen head:
- USEFUL_INCREMENT: five interval-family equal-weight macro AP minus continuous max >=.03 AND minus frozen local+global head >=.02. Report full minus local+conditional separately.
- POINT_RETENTION: spike AP minus raw local >=-.02; report ceiling and all top1% event hits as well.
- ALL_CONTROL_SAFETY: each of all four control alarm fractions <=.03 individually (never clean/regime average).
- NORMAL_POINT_SAFETY: normal-point FPR <=.03 in EACH of all six anomaly-bearing families. This is explicitly stricter than old P0.5 core gate; old P0.5 status cannot be relabeled from this gate.
- EVENT_UTILITY: each interval family alarm event recall >=.50 at the declared normal-calibration alpha=.01. Precision/localization are mandatory outputs; no posthoc threshold increase/decrease.

`TRANSFER_RETAINED` requires all five; otherwise **TRANSFER_FAIL/REFRAME**. Also report separate boolean flags so absence of retrieval benefit differs from safety failure. If technical checks fail/cost cap reached, TECH_BLOCKED/TECH_INCOMPLETE, not scientific FAIL. No retraining, bank update, new seed, threshold change or new family to rescue FAIL. Frozen result and failures are first-class outputs even if later methods differ.

## 4. Context contamination matched diagnostic (evaluation-only)

For each scored t/w, quantify fraction of left+right flanks that overlaps known anomaly labels, whether center has anomalies, and per-family/width rates. This uses labels only AFTER formal predictions are frozen; no implication flanks were normal in real scoring.

On a fixed evenly spaced subset of at most32 scored centers per episode/family at w65, compute a paired diagnostic with identical center descriptor, bank, scaler/calibration: observed-flank vs underlying normal counterfactual-flank context. Candidate retrieval alone changes; query center and matching-distance feature remain identical. Use all sampled centers and separately report contaminated ones; no score-driven selection. The counterfactual uses simulation ground truth and may overlap center-event support in the flanks; it is **ORACLE_CONTEXT_DIAGNOSTIC_ONLY**, not a deployable method, not a gate arm, not normal-data access available at inference. No label cleaning of formal detector inputs. Timing counts toward same CPU cap.

## 5. Conditional Stage B design (NOT AUTHORIZED by Stage A failure)

Only if Stage A reports TRANSFER_RETAINED: propose a separately sealed budget <=300 CPU seconds for two necessary equal-supervision arms:
- LogisticRegression on exactly the same 7 features/P0.5 training rows and balanced class weights, C=1,L2,solver=lbfgs,max_iter1000, no hyperparameter search. No new target-label fitting; same per-episode scaler/threshold split as Stage A. Compare nonlinear integration vs supervised linear combination.
- Matched pairing-destruction control: independently permute context-center correspondence within each reference bank, retaining identical bank membership/count and marginal feature distributions. Apply matching perturbation at both supervised training and test extraction for a separately reported full HGB arm with identical P0.5 rows/config, so a test-only corrupted feature distribution is not mistaken for causality. Also retain test-only pairing intervention as diagnostic, clearly separate.

Stage B protocol must pin training extraction, pairing seed, artifacts, runtime, labels and comparisons before execution. It is not run as part of Stage A, and never replaces frozen-transfer. No GPU/TCN/VLM/visual branch, no real-data comparison until safety and useful increment justify a new matched pilot.

## 6. Execution, artifacts and review response

CPU <=4threads, auto subprocess hard timeout600seconds for one Stage A attempt, including formal scores/diagnostics/metrics. A separate prepare-only preflight (<=60sec, no model inference) verifies hashes, generator validity/diversity, disjoint streams, destination empty and environment compatibility. Freeze protocol/source/tests in a commit and record remote ref before scientific execution. No source edits during a run. Save metrics source SHA, original source SHA and any technical-only repair receipt separately if needed; never rescore after scientific failure.

Runner accepts an explicit model path and an empty output path, refuses nonempty output and writes execution status on success/error/timeout. Store model/source/config hashes, environment/package versions, all four stream hashes, score hashes and per-episode progress. Raw artificial score NPZ artifacts retained locally with acquisition/verification commands; submit derived CSV/JSON and receipts to Git. New checkout can rerun to an empty directory with supplied verified original model; if unavailable, fail honestly rather than train a substitute. Hashes prove consistency, not absence of all possible external label access.

Review response must map **finding -> code/evidence -> repair -> test -> remaining limitation**, covering P0-A/B/C and P1-D/E. PR27 remains Draft, #26 remains open, #20/#22 separate. This protocol and Stage A frozen run are within continuing bounded CPU research authority; new fitting/GPU/large experiments require a distinct later scope and frozen budget.

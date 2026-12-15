# S11_CLOCK preregistered plan

**Status:** frozen before opening run labels or calculating evaluation scores  
**Date:** 2026-12-15  
**Question:** Can a shared, causal process-time alignment distinguish a whole-process speed change from cross-channel desynchronization, at a fixed normal false-alarm rate?

## Dataset and scope

Use Batch Distillation v1.1.3, Zenodo record [22250958](https://zenodo.org/records/22250958), DOI `10.5281/zenodo.22250958`. The record describes 119 runs on one laboratory-scale plant, sensor and actuator time series sampled at 1 s, paired fault-free/anomalous runs, and expert annotations. This is one apparatus, not 119 independent plants. The paper states that run durations are 1–8 h; perturbations last about 2–20 min and recovery may take seconds to 30 min. The annotation’s observable-anomaly intervals were assigned by expert review after each run. These make this at most a small, within-apparatus exploratory test, not independent-source validation.

Only the conventional sensor time series are model inputs. Candidate analog channels, fixed before examining labels:

`FT703, FT704, FYI702, PDI701, PDI702, PY23, T703, T705, T709, T711, T712`.

If the exact export lacks a named channel, or a channel is unusable under the fixed missing-data rule, exclude it from **all** arms and record why; do not substitute channels based on test outcomes. Exclude actuators, operation logs, anomaly labels/metadata, simulation, NMR/GC, audio, and images from inference. Labels/annotations may be read only after this plan is saved, for cohort definition and evaluation. No future samples or post-run metadata are available to a scoring function.

The user-mandated download directory on `lab` is `~/explore_2612/batchdist/`; no EDB or Stage 7 execution directory is involved. CPU only. At the observed pre-download host check, `lab` had 32 cores, load average `1.00, 1.03, 1.36`, and 26 GiB available memory. Keep total worker count at or below 25; use one worker unless measured CPU load supports more.

## Split and leakage control

1. Define each **condition group** from metadata-only path identity as `(recipe/mixture identity, operating-point identity)`; include setup identity if the exported paths distinguish setups. Do not use anomaly status, labels, outcome measurements, or run content to assign groups.
2. Sort the unique group keys. Assign each group by the last 8 hex digits of `SHA256("S11_CLOCK|116|" + canonical_group_key) mod 10`: buckets 0–5 = reference, 6–7 = calibration, 8–9 = evaluation. Save the realized group and run manifest before scoring. Do not move groups to improve counts or results.
3. The three group sets are mutually exclusive. Reference data may include only fault-free runs for building normal references. Calibration data may include only fault-free runs for threshold selection. Evaluation includes every otherwise eligible run in held-out evaluation groups; its annotations are never inputs.
4. If the reference or calibration split has no usable normal runs, if evaluation has no eligible events, or if an evaluation group shares recipe/operating-point identity with either other split, report the protocol as infeasible; do not silently change the split. Also report the actual split counts and the limited number of independent recipe/condition groups.

## Frozen preprocessing and alert protocol

- Use 120-s trailing windows, score every 10 s, and keep every input causal (the score timestamp is the last sample in that window).
- Use a symmetric Sakoe–Chiba band of 24 samples (±20% of the window) for all DTW arms. A path must start/end at its window endpoints and be monotone. Resample neither time nor values.
- Robust-scale each channel using reference-normal medians and MADs only. Drop a window for every arm if any selected channel has a missing/non-finite sample; do not interpolate in the detector.
- Use the same channels, reference templates, windows, scaling, path band, timestamps, and alarm postprocessing for every arm. A candidate template always refers to one and the same reference run across all channels.
- Merge positive scores separated by at most 30 s into one alarm episode. No arm-specific smoothing, persistence, suppression, or minimum-duration filter.
- Choose each arm’s threshold using **normal calibration runs only**, targeting 1 merged false-alarm episode per normal operating hour; choose the nearest attainable calibration rate if exact matching is impossible, and report achieved calibration FAPH. Do not tune thresholds on evaluation anomalies or use operation/fault logs to adjust them.

## Arms (each emits a causal score)

1. **Common DTW:** multichannel cost under one shared monotone path.
2. **Independent DTW:** mean per-channel best DTW cost, allowing each channel its own path.
3. **Independent − common:** per-channel independent cost minus the common-path cost, using the same selected template. A large positive gap indicates that separate clocks fit better than one clock.
4. **Cross-correlation delay:** dispersion of pairwise channel lag estimates in the same window, searched only within ±24 s; a common shift of all channels should not create relative-lag evidence.
5. **Single-channel residual:** maximum per-channel normalized residual / individual-DTW cost; this is a strong “one bad channel” baseline, not evidence of cross-channel conflict.
6. **Path feasibility:** raise conflict only when every selected channel individually has a feasible path to the same candidate template under its normal-calibration channel tolerance, but no single shared path satisfies those same per-channel tolerances. If any common path works for any candidate template, do not call a clock conflict. Missing channels or individually infeasible paths are “unknown / ordinary anomaly,” not conflict.

Where multiple reference runs are candidates, per-channel comparisons for an event use the same candidate run; for conflict, no candidate may jointly satisfy all channels. Report ordinary-anomaly scores separately from conflict claims.

## Synthetic sanity checks (run before touching evaluation labels/scores)

Generate deterministic clean multichannel smooth signals and inject:

- a common early shift and a common late shift applied to every channel;
- one group of channels early and another group late, and the reverse assignment, with matched per-channel marginal shifts;
- per-channel affine amplitude/offset changes with no timing change;
- a small acquisition delay on one channel, explicitly treated as an ambiguous measurement-timing negative control rather than a process fault.

Fit synthetic thresholds on synthetic clean calibration signals only. Report each arm’s hit rate on the four timing cases and false-positive rate on clean/amplitude/acquisition-delay cases. Sanity criterion for the proposed conflict evidence is: common early/late alert rate ≤10%, opposite-group-shift detection ≥90%, amplitude-only conflict rate ≤10%. A single-channel acquisition delay may be detected as relative timing evidence, but must not be interpreted as a process root cause.

## Measured-data evaluation

- After saving this plan and the metadata-only split manifest, inspect expert annotations solely to determine whether the held-out test contains observable multi-channel events. Distinguish “documented multi-channel event” from “ground-truth process desynchronization”; an expert anomaly label does **not** establish a shared-clock violation.
- Use observable anomaly intervals from expert annotations for scoring only. Count an event as detected when an alarm intersects its observable anomalous interval; compute event recall, delay from annotated observable onset to first intersecting alert, and total alert duration. Report missed/unknown annotations separately. Also report precision only as descriptive because annotations are not asserted exhaustive.
- Compare arms at the same achieved normal calibration false-alarm rate (target 1 episode/hour). Provide per-run and per-event results, not only pooled averages. Do not report validation as an independent-plant generalization result.
- Separately count potential cross-channel candidates using only annotation observations of the predeclared channels: same anomaly ID with at least two observed channels and onset separation greater than the frozen 24-s timing band. This is an audit count, **not** a claim that physical desynchronization is labeled. Manually summarize event types from annotations only after model scores are locked.
- If this audit yields no meaningful candidates, limit the measured claim to ordinary event detection. If selected arms cannot be evaluated without logs, future data, or annotations as inputs, mark the method unevaluable rather than relaxing the causal restriction.

## Decision rule

Do **not** upgrade this into an independent-paper lead if any of the following holds: it only passes synthetic tests; no relevant multi-channel measured candidates exist; it fails the frozen split or normal-calibration feasibility checks; or it does not beat the strongest simple baseline (cross-correlation delay or single-channel residual) on event recall/delay at matched normal FAPH. A positive outcome remains exploratory because all runs come from one apparatus and events are expert-annotated, not ground-truth clock conflicts.

## Execution addendum (before measured-data scoring)

The dataset’s modality description reports 3 chemical systems, 50 operating points, and 119 experiments. The archived operation labels have only one overall `Label (anomaly)` column (values 0–3); the YAML event annotations assign one event-level observable interval and list sensor observations, but do not give separate per-sensor onset/offset times. The held-out annotation audit found 120 events in 19 anomalous runs, of which 0 list observations on two or more predeclared channels. Therefore the measured stage, if run, is **general event detection only**; it cannot validate cross-channel desynchronization. This is a scope change required by the dataset, not a change to the split or decision threshold.

The uncertainty modality exposes `Data_interpolated`; for measured scoring only, exclude every window containing a row whose flag is nonzero, in addition to any non-finite selected sensor value. This is a pre-score data-quality rule, not an inference feature.

For measured scoring, select one reference template per chemical system from fault-free reference runs: the run with the most operation samples, breaking ties by lexical run ID. Scale each selected channel with the median and `1.4826 × MAD` from reference-normal samples only. At each causal query endpoint (120-s trailing window, every 10 s), compare with the same elapsed-time window from that system’s fixed template; if the template has no corresponding 120 s window, emit no score. Compute all arms on the identical query/template pair. A chemical system with no normal reference template is unscorable; do not borrow templates across systems. The prespecified annotation-feasibility audit necessarily reads held-out labels/metadata before scoring, solely to establish whether cross-channel events are represented; it does not pass labels or annotations into scoring or threshold selection. The raw-score pass reads only sensors and the interpolation mask. Open label-2 values for event metrics only in a separate post-score evaluation pass. The observable anomalous interval is label `2`; labels `1` (blind) and `3` (recovery) are not event-hit time. The unchanged target is 1 merged alert per normal operating hour, using normal calibration runs only.

For that measured pass, “most operation samples” means the most rows with `Data_interpolated == 0` and finite values in all selected channels. Derive the path-feasibility per-channel point tolerance as the 99.9th percentile of absolute same-elapsed-index residuals between each **normal calibration** run and its fixed reference template, after reference-only scaling; calibration runs without a full same-index template window contribute nothing. A sample index contributes at most once per run, even if it occurs in overlapping valid windows. An analysis arm is unknown for invalid windows; it does not impute them.

Implementation amendments to the synthetic driver are retained as separate JSON attempts: the initial constant-offset injection was incompatible with endpoint-constrained DTW, the final driver instead applies a smooth ±12-s bounded warp that returns to zero at each window boundary, and the signed `independent − common` cost is tested in its lower tail because a better independent fit makes that raw difference negative. No threshold criterion was relaxed. The final synthetic check remains a gate; failure means no paper-lead upgrade even if any comparator detects an injected shift.

## TRACE/VLM extension gate

Do not implement or run TRACE-like image/visual representations or VLM explanations in this stage. Only if the measured-data decision rule is positive, add a separate proposal covering causal snapshot construction, strict no-future-data timestamping, visual encoding, VLM explanation evaluation, and leakage/privacy controls.

## Execution results (after raw-score lock)

The raw-score pass completed before the separate label-evaluation pass. The frozen split remains unchanged: reference 25 groups/56 runs (16 normal), calibration 7 groups/27 runs (5 normal), evaluation 18 groups/36 runs (17 normal, 19 anomalous). Only two of the three chemical systems had a fault-free reference template; the binary system is unscorable under the no-cross-system-template rule.

Strictly requiring a fully valid 120-s query **and** reference window yielded only 14 normal-calibration windows (3 of 5 normal calibration runs; 140 s exposure) and 47 evaluation windows (16 runs had any window). All six arms therefore selected 0 calibration false alarms/hour as the nearest attainable rate to the 1/hour target; the target itself was not attained. Evaluation normal exposure was only 280 s. All arms emitted zero alerts, so the two label-2 events with any scored endpoint were both missed (0/2); the other 36 of 38 label-2 intervals had no scored endpoint and are unknown, not detector misses. These sparse results do not establish useful general event-detection performance.

The annotation audit found 120 YAML events in the held-out set: 74 mention exactly one selected channel, 46 mention none, and none mention two or more. In addition, annotations provide event-level intervals but no per-channel onset/offset. The shared-clock/desynchronization hypothesis is therefore unevaluable on this measured set. The frozen synthetic sanity gate also failed (maximum common-shift conflict alert rate 1.00; minimum opposed-shift detection 0.00; maximum amplitude-only conflict rate 1.00). No independent-paper lead is supported; limit any conclusion to the dataset’s lack of suitability for clock-conflict validation, and treat the generic detector run as inconclusive.

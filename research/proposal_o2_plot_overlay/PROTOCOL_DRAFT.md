# O2 — future evaluation draft, not execution authorization

2026-10-24; [Issue #22](https://github.com/kuo1234/time-series-research-discovery/issues/22).
This document specifies a future decision process. It is **not a frozen, executable
Phase 1 protocol**: the data manifest, native baseline integration and baseline
uncertainty measurements are outstanding. No GPU/model/API call or training is
authorized by this document. Historical #13/#16/#19 STOP evidence remains intact.

## 1. Data custody before any scores

Candidate: public TSB-AD-M MSL, subject to original-source permission, per-file
feature count, source recording identity, normal-training provenance and label
semantics checks. A benchmark filename's training prefix is not independent proof
of normality. The 55-channel dataset description is not a promise that every
benchmark file has 55 useful compatible curves.

Create a signed-off manifest containing source URL/version, SHA256, source episode,
channel ID/unit/sample cadence, missing-value policy, original train boundary,
fit/calibration/test row ranges and event annotation provenance. Fit and calibration
must be normal-only, chronologically separated with a full window guard; held-out
test recordings must be independent and previously unexposed. If only one source
recording exists, do not call windows independent episodes. Use the benchmark
tuning subset for development and its evaluation subset for final assessment;
also check shared raw recordings across those lists. Reject overlap, insufficient
normal calibration, uncertain permission or source episode identity. Do not reuse
the SWaT 48 cases or HAI #19 test2 / 17 exposed events as fresh confirmation.

Only a designated evaluator reads held-out labels after configuration and artifact
hashes are sealed. Record all exposure. Do not use test labels to select G,
thresholds, scaling, similarity, color, alpha, resolution or scorer settings.

## 2. Fixed representation contract

CPU mechanism candidate (not selected using anomalies): positive Spearman
correlation on fit-normal only, rho >= 0.8, group cap 4, deterministic tie handling;
only combine channels with compatible units and cadence. No lag search, dynamic
groups, learned adapter, metric sweep or threshold rescue. Freeze the implemented
linkage rule and representative rule, including constant-channel handling, in the
manifest. Reject groups that violate compatibility; G is a result of the rule,
not a test-set target. Report G, singleton fraction, within-group correlation and
fit-only stability across chronological fit blocks (co-membership/Jaccard and
group-size distribution). Do not retune low stability on test episodes.

Use fit-only per-channel min/max scaling (constant-channel denominator 1), preserve
every original curve in overlays, and retain
full channel-to-group mapping, input hashes, scaler and renderer settings. Use the
same global channel colors, alpha, line width, anti-aliasing, time samples, limits
and canonical canvas across the five arms. The CPU candidate uses a fixed scaled
viewport [-0.5,1.5]; values beyond it are clamped and counted per channel. Such
saturation is an explicit information limit, not numerical preservation in pixels.
No per-test autoscaling or silent clipping. Distinguish numerical source retention from pixel
visibility and from identity recovery by an encoder. A metadata mapping cannot
prove that two overlapping lines can be separately inferred from an image.

| Arm | Panels | Curves / information |
|---|---:|---|
| SEP_C | C | All original channels, one per panel |
| OVERLAY_SIM_G | G | All originals, fit-only similarity groups |
| OVERLAY_RANDOM_G | G | All originals, seeded random assignment; same size distribution and compatibility strata |
| REP_G | G | One real representative per similarity group; explicitly lossy |
| MEAN_G | G | Mean of fit-scaled group curves; explicitly lossy |

The quality comparison fixes **actual** model input size, token/patch count,
checkpoint, transforms, scorer, memory/reference count, calibration duration and
window/stride. SEP_C versus G arms includes the intended panel-space allocation
change. Among G arms the panel budget is identical. Report memory construction
cost separately and end-to-end; normal reference scores cannot be shared blindly
across representations. A CLIP-only adaptation is not official MLLM4TS and is not
native VLM4TS until the exact renderer/scorer interface has been validated.

## 3. Alarm and quality decision

Primary outcome: event recall at a predeclared normal alarm budget, **one alarm
episode per 24 hours** as a provisional operational target. Define alarm grouping
(consecutive above-threshold windows, separated by at least one full window),
event overlap, allowed detection delay and refractory duration before sealing.
No point adjustment, test-swept F1, test-based threshold calibration or best-case
event matching. Calibrate each arm using the same independent normal duration and
the same threshold selection rule; validate realized false alarms/hour on separate
normal recordings with uncertainty. If sampling units cannot be converted to time,
the operational budget is not evaluable. Insufficient normal exposure to resolve
that rate is a protocol STOP, not zero false alarms.

Report VUS-PR with fixed implementation/version and range buffer defined from fit
window duration, raw AP/AUROC as secondary descriptive metrics, event recall,
onset delay, false alarms/hour and per-episode breakdowns. Keep missed-event delay
censored rather than treating it as zero. Use paired episode-level uncertainty
(resample episodes, not heavily overlapping windows), disclose event/episode
counts and unresolvable power. Include a simple numerical-only detector chosen
before test exposure at the same alarm budget.

Candidate noninferiority margin: at most **5 percentage points** absolute event
recall loss versus SEP_C. This is a proposed practical tolerance (no more than one
additional miss per 20 events), **not empirically justified yet**. Before any
held-out scoring, the owner must accept this tolerance and a normal/development-only
baseline study must estimate event/episode variability and required sample size.
Noninferiority requires the one-sided paired 95% lower confidence bound on recall
difference to exceed -0.05, alongside the alarm-budget gate. Inadequate sample size
is INCONCLUSIVE. Similarity grouping must also show a useful improvement over
random/representative/mean controls; marginal parity with simpler controls is a
STOP for the similarity-specific method claim. Do not infer anomaly performance
from synthetic pixel differences.

## 4. True-cost experiment, separate from fixed-input quality

First prove a supported executable baseline with exact source/checkpoint hashes,
native-score and memory rules. For OpenAI CLIP at fixed 224 input, C->G changes
neither the image count nor ViT sequence length. Do not estimate GPU speedup from
subplot count. A variable-size model route requires documented positional
embedding handling, valid patch grid, scorer compatibility and checkpoint support.
A smaller image in PRISM requires an independently validated AE pipeline, and
possibly training; it cannot inherit a CLIP result or a training authorization.

Possible fixed-input end-to-end route: fewer matplotlib axes reduce CPU render
work. Test this explicitly; it may be immaterial when encoder/scorer dominates.
Include fit-time grouping O(T*C^2) cost, group caching lifetime and amortization
over a declared number of windows. Overlay still draws C lines. Report both cold
setup-inclusive cost and steady-state cost; avoid omitting grouping to manufacture
a speedup. Do not assume batch count changes.

For each arm and any separately approved resolution budget, collect at least
30 paired randomized-order repetitions after equal warmups on identical windows,
then separate cold-start trials. Predeclare hardware, CPU threads, device, batch,
dtype, synchronization, process memory definitions and background-load policy.
Measure group/scale, render, transforms, H2D, encoder, projection/fusion if used,
memory construction, scorer and total wall latency p50/p95, throughput, CPU peak
RSS and GPU peak allocated/reserved memory. CUDA timings require synchronization;
never add unrelated component percentiles to call them total p95. Retain raw
per-run measurements and paired intervals. Rendering-only smoke timings are not
encoder or end-to-end latency.

Candidate minimum benefit: **10% lower total p50 latency**, p95 no worse than
baseline, at the quality/normal-alarm gates. Ten percent is a provisional practical
threshold; repeat the unmodified baseline first and verify its noise/CI is smaller
than the target. Seal the final margin and trial count before testing; do not
choose a threshold from treatment results. Report whether peak memory actually
falls and include training cost for any trainable route. If repeated baseline
variation is too large, stop or improve measurement before held-out comparisons.

## 5. Decision and stops

One Phase 0 gate is recorded in REVIEW.md. No Phase 1 run follows automatically.
Stop and archive negatives when fixed-input information has no benefit, simple
controls match/beat similarity grouping, complete cost does not improve, prior art
covers the proposed method, calibration fails, or any grouping/render choice saw
test anomalies. No LoRA, dynamic clustering or new dataset search to rescue an
exposed failed test. A separately authorized proposal needs a fresh protocol and
unexposed confirmation data.

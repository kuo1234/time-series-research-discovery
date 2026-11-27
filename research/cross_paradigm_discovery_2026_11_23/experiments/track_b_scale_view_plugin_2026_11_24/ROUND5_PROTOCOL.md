# Round 5 protocol — frozen ViT4TS scale × view plug-in

**Status:** sealed before any Round 5 quality metrics; none had been computed at this protocol commit.
**Owner task:** Issue #89 Round 5, comment `7120508601`.
**Base:** shared Draft PR #90, branch `research/cross-paradigm-discovery-2026-11-23`, starting HEAD `e305a6160f662c4277214f1d989427565de7128c`.
**Scope:** frozen paper-era ViT4TS Stage 1; no real data, no CLIP/adapter training, no new PR.

This is a synthetic mechanism falsification, not a clean-source confirmation or a method-ready claim. Round 4 Track A still has no real confirmation source. All formulas, generators, seeds, arms, guards, thresholds, metrics, and decisions below must be committed before the score arrays are evaluated against the generated event intervals. If Phase 0 finds a parity or mapping defect, stop, amend this protocol append-only, and rerun Phase 0 before any quality metric is read.

## 1. Prior evidence and claim boundary

- P-only is an existing baseline, not a new contribution. The exposed E-CAUSE audit reported P−FULL AP `+0.036` for one view and `+0.065` for four views, interaction `+0.028 [0.018, 0.039]`; its A3/A4 target was exposed and exploratory. The current task's broader E-CAUSE summary likewise makes no clean-source claim.
- E-CAUSE found the P-only readout effect small relative to its patch-span effect in its tested point-event regime. Round 5 therefore tests only the narrower *calibrated fine-scale excess × same-timestamp overlap support* interaction; it does not retest P-only as a candidate.
- H4 already compared OWNER/MEAN/MAX/MIN/CENTER/RANDOM_OWNER on matched views and was classified low novelty; its full method screen failed. Round 5 will not claim generic overlap aggregation or a basic view reducer is new. Reducer arms below are explicit subsumption controls.
- The cross-view P−FULL result is exposed prior evidence. No Round 5 seed, label, or score is borrowed from E-CAUSE, H4, Paper11-Scale, Track B V1/V2, or another prior experiment.
- Read the existing report summaries and protocols only for the prior boundary. Do not open any benchmark labels or score arrays for this synthetic experiment.

Primary prior references: [E-CAUSE report](../../../ecause_2026_11_14/ECAUSE_REPORT.md), [PR #77 statistical audit](../../../ecause_2026_11_14/audits/AUDIT77_B_STATS_CONFOUNDS.md), [H4 CPU protocol](../../../vlm4ts_o1_temporal_scale/h4/H4_CPU_PROTOCOL.md), [H4 result](../../../vlm4ts_o1_temporal_scale/h4/H4_CPU_ATTEMPT2_RESULT.md). These are historical/exposed evidence and constrain interpretation; they are not Round 5 data.

## 2. Frozen source, encoder, memory, and renderer contract

- ViT4TS upstream: `ZLHe0/VLM4TS@0be0fc57112debc488b646202884547465d4a0fa`; source file hashes are recorded in the run manifest.
- Encoder: `ViT-B-16-plus-240` / `laion400m_e31`, checkpoint revision `6dbe024bee4f13f90ad3676d92957e68868a616d`, SHA-256 `f65b63daa30d38e9c4afe87ebd40140cee700cf0a1091711248f512f48706840`; frozen eval/no-grad only.
- Image: 240×240; window width 240 points; step 60; nine windows for each 720-point series; phase slot is zero-based `view_id mod 4`; `start_index mod 16` and each local point's `local_index mod 16` are also retained.
- Preprocessing: the pinned `preprocess_time_series` function (linear detrend then whole-series min–max to `[0,1]`) is applied independently to each generated series before windowing. Default renderer parameters match the pinned standardized line-plot path: line width 1, marker `*`, marker size 2, black, y limits `(0,1)`. The renderer-nuisance arms change only the declared line width or y limits after preprocessing.
- Memory: use the pinned `few_shot` coordinate-wise median-per-location reference construction over one fixed synthetic normal support bank. Its base seeds are disjoint from both calibration streams and test. Use the same support windows, checkpoint, preprocessing, renderer, and feature tokens for every score arm. Calibration and test queries are never included in their own memory; this split prevents self-match leakage while retaining the pinned scorer's memory rule.
- P/M/L: use the pinned `CLIP_AD.encode_image`, `few_shot`, and `harmonic_aggregation` functions. The original LMP arm must preserve upstream `ORIG` harmonic indexing (`isin(idx+1)`). Do not substitute E-CAUSE `FIXED` indexing (`isin(idx)`) into the original parity arm; record both labels if the corrected path is separately diagnosed, but do not use it in the primary comparison.
- Original LMP: directly compute upstream `nan_to_num((L+M+P)/3)`, bilinear upsample to 240×240, average the largest 60 row values at each pixel column, then stitch views by the pinned 240/60 overlap-mean rule. Because the top-row readout is nonlinear, never reconstruct this baseline by averaging separately read-out P/M/L vectors.
- P-only: direct P map → the same bilinear upsample, top-60-row column reducer, and overlap stitch. This is a named baseline only.
- Keep all missing view values as missing; never fill them with zero. Primary metrics use the common four-view support mask. Report full-domain guards separately, including edge coverage.

## 3. Phase 0 — parity, geometry, and coverage (before quality metrics)

Use only newly generated normal synthetic series. No event intervals or anomaly metrics are loaded in this phase.

1. Verify pinned source hashes and checkpoint hash, model/config versions, frozen eval mode, finite features, and P/M/L token shapes (P=225, M=196, L=169 tokens per view).
2. Compare direct upstream LMP and P-only maps, upsampled images, per-view 240-column vectors, and final stitched vectors against an independently implemented reference path on the same normal fixture. Require map/vector max absolute error ≤ `1e-6` and stitched error ≤ `1e-6`.
3. Confirm that averaging per-scale readouts is *not* substituted for the original fused-map readout. Include an explicit non-commutation check on the deterministic sentinel fixture.
4. Verify unique ordered view IDs `0…8`, starts `0,60,…,480`, phase slots, `start_index mod16`, local-to-absolute mapping `t=start+column`, every timestamp's view list, and coverage multiplicity. Expected coverage is 1/2/3/4/3/2/1 across 60-point bands; the common four-view mask is `[180,540)` (360 of 720 points). Retain the individual contributing view vectors and align/reconstruct the official stitch from them.
5. Verify that every supported per-scale observation and peer-support value is keyed by `(series_id, absolute_timestamp, view_id, phase_slot, local_patch_phase)`. Unsupported edge/tail support remains NaN/missing, not zero evidence.
6. Verify the operator with a hand-checkable fixture. With four views and excess vectors `(2,2,0,0)` and `(2,1,1,0)`, both have the same mean, max, median, and min, but their pair-support fraction differs. The plugin must preserve this difference and remain invariant to a permutation of the four phase-slot labels.

**Phase 0 gate:** all parity, source, shape, non-commutation, mapping, and coverage checks pass. Otherwise stop and record `INCONCLUSIVE`; no quality result may be computed.

## 4. Phase 1 — frozen zero-parameter plug-in

The plug-in has no learned weights and no label-selected scalar. Empirical calibration tables are normal-only state; thresholds and unit coefficients are fixed below. All rank maps are fit on a disjoint rank-fit stream and applied unchanged to gate-calibration and test observations.

For a pre-stitch view (v), absolute timestamp (t), scale (s\in\{P,M,L\}), raw per-view point score (x_{s,v,t}), and local patch phase \(\phi=(t-start_v)\bmod16\), define a scale-specific normal upper-tail transform:

\[
p_{s,\phi}(x)=\frac{1+\#\{c\in C_{s,\phi}:c\ge x\}}{|C_{s,\phi}|+1},\qquad z_{s,v,t}=-\log p_{s,\phi}(x_{s,v,t}).
\]

Use the same transform for the direct upstream per-view LMP score to obtain (B_{v,t}=z_{LMP,v,t}). Ties count as `>=`; the add-one smoothing, natural logarithm, local-phase strata, and larger-is-more-anomalous direction are fixed. Calibration maps are constructed from rank-fit base seeds only. The gate-calibration stream is scored against the same reference bank and sets (\tau_E), arm-specific q99 thresholds, and no formula coefficient.

Define per-view excess and aggregate it at the same timestamp using only pre-stitch values:

\[
E_{v,t}=\max(0, z_{P,v,t}-\max(z_{M,v,t},z_{L,v,t})),\quad
A_t=\frac{1}{m_t}\sum_{v\in V_t}E_{v,t}.
\]

Let (\tau_E) be the q95 of (E) on the gate-calibration normal observations with four-view support. Let (C_t) be the fraction of unordered view pairs for which both excesses exceed (\tau_E):

\[
C_t=\frac{\#\{(v,w):v<w,\ E_{v,t}>\tau_E,\ E_{w,t}>\tau_E\}}{\binom{m_t}{2}},
\]

with (C_t=0) when (m_t<2). The candidate timestamp score is (S_{11,t}=\operatorname{mean}_{v\in V_t}B_{v,t}+A_t C_t). The coefficient is exactly 1. It adds scale excess only when at least two distinct views independently exceed the normal-only excess threshold. Compute the interaction on each complete timestamp, then project the result back to every available view before the original overlap stitch; do not count a timestamp more than once in the final score.

### Frozen arms

- `LMP_RAW`: original upstream LMP path, direct and uncalibrated.
- `P_RAW`: original P-only path, direct and uncalibrated.
- `P_CAL`: per-scale calibrated P readout, overlap-stitched.
- `LMP_CAL` / (S_{00}): (B), calibration-only control on the original LMP vector.
- `E_ONLY`: (A) without the LMP channel.
- `SUPPORT_ONLY`: (C) without the LMP channel.
- (S_{10}=B+A): scale-excess-only increment on the same LMP channel.
- (S_{01}=B+C): view-support-only increment on the same LMP channel.
- (S_{11}=B+A C): one candidate plug-in.
- `REDUCER_MEAN/MEDIAN/MAX/MIN`: (B+R(E_{v,t})) over the same available views, using only the named simple reducer (R).
- `S11_PHASE_SLOT_PERM`: permute the phase-slot labels within the same timestamp before pair calculation. Because the candidate is symmetric, this is an exact invariance diagnostic, not a power test.
- `S11_RANDOM_VIEW_SUPPORT`: apply an independently seeded random derangement of peer timestamp support within exact coverage/phase/local-patch-phase strata; retain the target timestamp's (B) and (A). This preserves view cardinality and phase marginals while breaking same-timestamp support. No anomaly label is used to choose donors.

For test-time agreement evidence, the peer calculation excludes the target view. The pair score is only computed for views actually covering (t); no zero fill or edge extrapolation contributes support.

### Interaction and reducer identifiability

The factorial interaction estimand is the paired test-base-seed contrast

\[
\Delta_{int}=AP(S_{11})-AP(S_{10})-AP(S_{01})+AP(S_{00}).
\]

The candidate is also compared with each reducer on identical calibrated inputs. The sentinel vectors in Phase 0 must establish that (A C) is not algebraically equal to any one of MEAN/MAX/MEDIAN/MIN or a view-selection rule. A measured result still becomes `SIMPLE_REDUCER_SUBSUMED` if a simple reducer explains the same gain within the frozen margin.

## 5. Phase 2 — synthetic fixture, fresh seeds, and metrics

### Synthetic design and split

- Three deterministic normal base generators, each evaluated on a padded integer time axis `u=-32…751` and independently seeded: (a) near-resonant AR(2), `x[u]=1.90*x[u-1]-0.91*x[u-2]+ε[u]`, 500 burn-in values, `ε=0.025*t5/sqrt(5/3)`; (b) two-frequency chirp, `a(u)sin(2π[u/80+0.5*0.08*u²/(720*80)]+φ1)+0.30sin(2π[u/31-0.5*0.05*u²/(720*31)]+φ2)+0.015*t5/sqrt(5/3)`, `a(u)=1+0.08sin(2πu/240+φ3)`; and (c) phase-continuous regime-switch oscillator, `sin(θ(u))+0.25sin(2θ(u)+φ2)+0.02*t5/sqrt(5/3)`, where `dθ/du=2π/P(u)` and `P=64` for `u<240`, `72` for `240≤u<480`, and `60` for `u≥480`. The three `φ` values are independent Uniform(0,2π) per base seed. Use independent base waveforms, not one waveform with many views counted as replicates.
- For each base seed, derive paired normal controls without new noise: phase shift samples the padded signal at `u=t+8`; period drift samples at `u=t-0.03*t²/(2*720)`, which smoothly increases the period by at most 3% over the series. Interpolate linearly on the padded base signal; both warps are deterministic and label-free.
- Event scale `σ` is the base series median absolute deviation divided by `0.67448975`, computed before injection. Inject events into a copy of the normal raw series: 1-point spike `+5σ` at 360; 4-point spike `+3σ` on `[358,362)`; local reversal on `[356,364)` by reversing deviations from that segment's mean; medium 16-point bump `+2σ sin²(π(i+0.5)/16)` on `[352,368)`; long 64-point bump `+σ sin²(π(i+0.5)/64)` on `[328,392)`. Recompute the pinned detrend/min–max preprocessing independently for each resulting series.
- Renderer controls use the same preprocessed values and plot parameters except: line-width nuisance sets width 2 (normal marker/color/y-range retained); expanded-y nuisance sets y-limits `(-0.1,1.1)`; `spike4_linewidth2` combines the fixed 4-point spike with width 2.
- Fixed series length 720, window 240, stride 60, nine views. Events are centered at timestamp 360 and generated as paired variants of each test base waveform.
- Conditions: normal; 1-point and 4-point impulses; 8-point local reversal; 16-point medium event; 64-point long guard; benign +8-point global phase shift; benign +3% period drift; normal line-width-2 nuisance; normal expanded-y-range nuisance; and 4-point impulse rendered with line-width-2 nuisance.
- Fixed event intervals: point impulse `[360,361)`, 4-point impulse `[358,362)`, reversal `[356,364)`, medium `[352,368)`, long `[328,392)`. The reversal is a local reversal of the raw segment's deviations around its local mean. Medium/long events use the exact half-cosine bump equations above.
- Disjoint split by base seed: 12 normal support series; 18 rank-fit normal series; 18 gate-calibration normal series; and 30 independent test base seeds, allocated evenly across the three generators. All views/conditions from one test base remain in the same bootstrap cluster.
- Seed namespaces are fixed and fresh: support `202612051001–202612051012`; rank fit `202612052001–202612052018`; gate calibration `202612053001–202612053018`; test bases `202612054001–202612054030`; random-view control `202612059001`; paired bootstrap `202612059002`. They do not reuse E-CAUSE (`7201–7220`, `8101–8110`, `8201–8210`) or Track B V1/V2 seeds. Every signal/noise/condition stream is deterministically derived from its base seed and a named namespace.
- Calibration/test series use the same reference bank, renderer, normalization, memory, and exact scoring path. Test event intervals remain outside all reference and calibration inputs. The test generator, formulas, seeds, and evaluation code must be committed before computing the first quality metric.

### Primary/support masks and outcomes

- Primary domain: timestamps with all four overlapping views, expected `[180,540)`. Report coverage fraction, event coverage, and any missing points explicitly. The exact same mask is used for all arms.
- Also report full-domain edge guards using the same arm thresholds; unavailable peers are missing and (C=0) when fewer than two views exist.
- Primary local-detail family: macro-average of point AP for 4-point impulse and 8-point reversal, with equal weight to families and then equal weight to independent test base seeds.
- Required secondaries: 1-point impulse; 16-point medium and 64-point long event guards; anomaly-point AP; exact event recall/coverage and IoU; point false-positive fraction; contiguous false-alert episodes per series; benign normal/phase/period/render nuisance alert burden; runtime per view and per 720-point series.
- For normal-only conditions, AP is undefined; report point FAR and alert episodes instead. Do not use point-adjusted F1 as the sole success metric.
- Thresholds: one q99 threshold per arm fit on the gate-calibration normal primary-mask scores, with strict `score > threshold` alerts. Report the actual q99 and normal calibration FAR. No anomaly labels are used for normalization, support threshold, or operating threshold.
- Uncertainty: 10,000 paired bootstrap resamples of the 30 independent test base seeds using bootstrap seed `202612059002`; retain every condition variant within a base cluster. Report mean paired deltas and percentile 95% CIs. Do not bootstrap points or views as independent samples.

### Frozen decision margins

`SCALE_VIEW_PLUGIN_MECHANISM_PASS` requires **all** of:

1. Primary local-detail macro AP gain ≥ `+0.02` over both `LMP_RAW` and `P_CAL`, with each paired 95% CI lower bound > 0.
2. Factorial interaction (\Delta_{int}\) ≥ `+0.02` AP, with paired 95% CI lower bound > 0.
3. Candidate gain over each constituent arm (`S10`, `S01`) and `S11_RANDOM_VIEW_SUPPORT` has 95% CI lower bound > 0; candidate also exceeds the best simple reducer by ≥ `+0.01` AP with CI lower bound > 0.
4. The phase-slot permutation changes candidate scores by at most `1e-10` (invariance check); random timestamp support does not match the aligned candidate within the `+0.01` reducer margin.
5. On benign phase, period, and renderer controls, candidate point-FAR increase over `LMP_CAL` ≤ `+0.01` absolute and alert-episode increase ≤ `+0.5` per series.
6. On 16- and 64-point guards, macro AP loss versus `LMP_CAL` ≤ `0.03` and event-recall loss ≤ `0.05` absolute.

These are synthetic screening margins, not universal deployment tolerances. If the candidate does not clear all gates, classify the specific explanation under Phase 3. Do not relax margins after seeing results.

## 6. Phase 3 — result decision

Apply this order and report all component deltas:

1. Any Phase 0 technical/mapping failure or generator alias that prevents identification → `INCONCLUSIVE`.
2. If an ordinary MEAN/MEDIAN/MAX/MIN/view selector explains the effect within `0.01` AP → `SIMPLE_REDUCER_SUBSUMED`.
3. If (S_{10}) accounts for the local-detail gain and support/interaction adds no positive paired increment → `SCALE_ONLY_EXPLAINS_GAIN`.
4. If (S_{01}) accounts for it while scale excess adds no positive paired increment → `VIEW_ONLY_EXPLAINS_GAIN`.
5. If the candidate lacks the required paired increment or violates any frozen benign/long guard → `SCALE_VIEW_PLUGIN_SCOPED_NO_GO`.
6. Only if every mechanism and guard gate passes → `SCALE_VIEW_PLUGIN_MECHANISM_PASS`.

A synthetic PASS authorizes only a proposal to locate/acquire an eligible real source and preregister a separate confirmation. It does not establish external validity, deployment utility, or novelty.

## 7. Phase 4 boundary

No trainable residual gate, MLP/head, adapter, LoRA, or CLIP update is authorized by this protocol. If and only if a deterministic synthetic PASS is obtained, a separate plan may compare a trainable residual gate against the deterministic plug-in, equal-capacity frozen-feature head, and original ViT4TS. Any such pilot requires a separate user/reviewer decision and a real-source gate.

## 8. Required output artifacts

The sealed run directory must contain: this protocol; source/checkpoint hashes; Phase 0 parity and coverage JSON; frozen implementation and its SHA-256; generator/seed manifest; raw per-series/per-view/per-scale point-score arrays and aligned timestamp manifest; arm-wise per-seed metrics and paired-bootstrap CIs; result memo; and independent adversarial review. No benchmark labels or existing score arrays belong in the run directory.

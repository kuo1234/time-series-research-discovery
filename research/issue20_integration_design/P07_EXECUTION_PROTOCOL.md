# P0.7 execution protocol — draft v2

2026-10-25. **DRAFT_FOR_REVIEW / NO_SCIENTIFIC_EXECUTION_AUTHORIZATION**. Responds to [review5641643962](https://github.com/kuo1234/time-series-research-discovery/pull/27#pullrequestreview-5641643962): `P07_DESIGN_CONDITIONAL_ACCEPT / EXECUTION_PROTOCOL_NOT_READY`. This submission supplies numerical contract code, complete guarded generator draft/source hashes and fixture-test specifications. It does not seal or launch an experiment. P0.6 `TRANSFER_FAIL/REFRAME`, P0.5 outcomes, Stage B stop, PR Draft and Issue26 open remain unchanged.

## 1. Version, assets and execution guard

New method version **P07_MAD_REJECT_V2** replaces the *proposed* P07 floor policy; it does not change original P05/P06 source, scores, models or verdicts. Draft sources: [contract](p07_contract_draft.py), [generator](p07_generator_draft.py), [test specification](P07_UNIT_TEST_SPEC.md), [draft source manifest](P07_DRAFT_SOURCE_MANIFEST.json). The complete generator composes the pinned P06 periodic/noise helpers; both generator import checks and the draft manifest pin P06, simulate.py and pointwise_fusion.py, not only the wrapper.

The original four-head artifact remains SHA256 `68eb90baa63cf6473d761f070913c5fba92c97350292e9d30558ada040ef8483`. Future execution must verify trusted bytes and environment before unpickling; no refitting or substitute model. F is the seven-feature expert already containing local information, not interval-only. F input-feature standardization stays frozen to the existing P06 mean/std + signed-log transform using normal scale-cal; the outer L/F normalization below is a different, new fusion contract.

There is **no P07 experiment runner**. `generate_episode()` refuses every validation/confirm spec even if its flag is supplied; only the explicitly designated development fixture seed99500 can construct arrays for unit tests. The code is inspectable draft, not a security sandbox. Any later approved activation/runner needs a new execution-source SHA, environment manifest, cost cap and explicit authorization. Neither this review nor these test results unlock old Stage B or new fitting.

## 2. Robust normalization and failure policy (P0-1)

Raw arrays for both branches have original896 valid centers64..959. All operators use common centers72..951, **880 points**. On each episode's normal scale-cal common880 points, separately for b in {L_raw,F_raw}:

```text
m = median(b)
MAD = median(abs(b-m))
(q05,q95) = numpy.quantile(b,[.05,.95], method='linear')
r = 1.4826*MAD
r_min = max(1e-6, 1e-3*(q95-q05))
```

- Reject if raw input is nonfinite, statistics overflow, or `r <= r_min`. There is **no scale floor replacement, IQR/std fallback, clipping, branch drop or raw-L-only rescue**. The threshold constants are engineering eligibility choices fixed before data, not fitted FPR controls.
- If eligible, use z=(b-m)/r, including the original896 centers needed for the16-neighbor context. Reuse m/r for alarm-cal and query; do not re-estimate from their distributions. Raw/standardized nonfinite or `max(abs(z))>1e6` is ineligible; equality at1e6 is allowed. There is no winsorization. Float64 throughout.
- Before any query generation, a future authorized implementation must check **all24 episodes' normal scale-cal and alarm-cal**. One failure => whole confirmation `SCALE_NOT_ELIGIBLE / NOT_GO`; report the failing episode/branch/reason and all completed calibration checks. Do not drop failing episodes, replace seeds, retune normalization, or call this a harmless runtime repair. It is a failure of this method version's applicability, not measured AP inferiority.
- A query-time numerical eligibility failure likewise stops confirmation, preserves partial artifacts and leaves efficacy incomplete/NOT_GO. No successful subset can become confirm. This may block the current discrete HGB expert altogether; that risk is explicitly accepted for falsification, not assumed to have occurred.
- All max/mean/hard-gate/S/L/F comparisons share the same eligibility and normalization. Raw L/F ranks may be reported as an explicitly incomplete diagnostic only if separately authorized; they cannot rescue confirmation.

Audit every branch/episode/phase: count and nonfinite count, raw and normalized unique counts/fractions, largest exact-tie mass, median/MAD/q05/q95/r/r_min, rejection reason, standardized max absolute value. Audit HGB probability ties without calling them sensor quantization resolution. `p07_contract_draft.py` records fit-scale statistics and standardized extrema; the future runner must serialize both raw/normalized phase-level tie summaries. Stat overflow audit uses finite metadata/nulls, never invalid JSON NaN/Infinity.

## 3. Operators and one total alarm budget (P1-2)

Let L and F be the normalized score sequences above. For each common center:

```text
D[t] = max(0, L[t] - median(concat(L[t-8:t], L[t+1:t+9])))
w[t] = 1/(1+D[t])
S[t] = (1-w[t])*L[t] + w[t]*F[t]
```

Exactly8 neighbors per side, excluding center, no padding. S is a scalar convex mixture, not a guarantee of point rank or of independence between L and F. Compare L alone, F alone, max(L,F), mean(L,F), hard gate (`D > q95(D_scale-cal)` selects L else F) and S. Hard cutoff is fitted once from normal scale-cal D on the same880 centers; query must never choose its own cutoff. Existing learned local-only/local+global heads and original continuous max can be reported as extra engineering controls, not replacements for these identical-input must-beats.

Each operator uses its own **single** threshold =quantile.99(higher) of that operator's score on the same independent normal alarm-cal, and strict score>threshold. No branchwise alarm OR and no alpha_L=.01 plus alpha_F=.01. Nominal total alpha=.01 is an empirical normal-calibration budget only; serial dependence/shift prevents a generic conformal claim. Scores/ranks/AP and alarm metrics use the same880-point mask.

## 4. Complete prospective generator specification (P0-3)

The guarded [generator source](p07_generator_draft.py) plus pinned `p06_transfer.py` is the full algorithm. `plan(split)` only constructs integer/distribution descriptors, never RNG/series. Default RNG is NumPy PCG64 via default_rng; pin exact NumPy/SciPy/sklearn/Python versions in an eventual execution manifest. Current draft-source SHA is not a future scientific execution seal.

### 4.1 Assignment and counts

| Split | Episode seeds | Period values | Noise sigma values | Episodes per 12 strata | Dwell |
|---|---|---|---|---|---|
| Unit fixture | only99500 |24|.08|one hand-design fixture only|96|
| Validation draft |360000..360011|20,40,80|.10,.20|one each;12total|128 if stratum even,256 otherwise|
| Confirm draft |350000..350023|24,48,96|.08,.25|two each;24total|96 for replica0,192 for replica1|

Stratum k=0..11: period index k%3; noise index floor(k/3)%2; point severity band index floor(k/6). Two bands U[3,5.5) and U[5.5,8). Confirm i uses k=i%12, replica=floor(i/12). Point sign=(-1)^(k+replica), so each stratum has one positive/one negative spike and each dwell appears12times. Sign/dwell are partially coupled within a stratum; do not claim independent single-factor effects. Validation uses one replica, with signs alternating by stratum. All method comparisons are paired within episode.

No new training split: all expert weights and training labels are the oldP0.5 assets. Validation is separate, held-out artificial realizations for technical audit only, **not formula/threshold/window/head selection**. All formula constants and eligibility rules precede any validation. Confirm has different seed/period/noise/dwell assignments from validation, but anomaly semantics and waveform construction remain known artificial families. Describe results only as **held-out artificial realizations on this design**, not unseen-family, real-domain or universal generalization. OldP0.6 episodes are permanently exposed and never confirm.

### 4.2 Parameters, streams and lengths

Parameter RNG seed=episode_seed+7,000,000. In this order draw amp0~U(.6,.9), amp1~U(1.1,1.6), ARrho~U(0,.4), drift_amount~U(.5,1.5). Period/noise/dwell come from stratum, secondary period=2*primary. Alternating regime amplitude with dwell specified above; signal=amp(t)*(sin(2*pi*t/p+phase)+.45*sin(2*pi*t/(2p)+phase/2)). Innovation noise is N(0,sigma^2); AR recursion noise[t]=eps[t]+rho*noise[t-1], noise[0]=eps[0].

Offsets relative to episode seed: +1m normal reference2048; +2m normal scale-cal1024; +3m normal alarm-cal1024; +4m normal query background1024; +5m intervention RNG; +6m independent normal-control1024; +7m parameters. Each normal value-stream draws independent phase U[0,2pi) as its first RNG draw, then noise innovations. All identity offsets across both splits are disjoint; no shared noise samples. All families within an episode share the exact same query background unless a normal-control intervention explicitly specifies otherwise.

### 4.3 Six anomaly and four control constructions

All start/width integers are drawn from bounded intervention RNG, never selected using a score. Each intervention family resets episode_seed+5m, giving matched family RNG starts; this coupling is disclosed and not treated as independent observations.

- Point: position uniform integer128..895; signed amplitude=specified sign * U(point band)*sigma. Report both amplitude/innovation-sigma and amplitude/(sigma/sqrt(1-rho^2)) as theoretical stationary-noise SNR; the latter ranges approximately2.75..8. Seasonal background means neither is a guaranteed detection margin.
- Level/inversion/frequency/omission: width uniform integers16..96 inclusive; start uniform integer128..(896-width), end exclusive; all labels fully inside the common scoring mask. Level adds random sign * U(2,6)*sigma; inversion negates current values in the span.
- Frequency: retain original noise; replace periodic component with primary period times uniform choice{.5,1.5}, secondary ratio2, same query-stream phase and regime amplitude. Do not add another sine onto the old signal.
- Omission: subtract periodic component, retain original noise; not a noiseless-flat shortcut or new semantic missing-event family.
- Repeated: three spans with independent widths16..48, random starts in the same margin; reject collisions or gaps<32, maximum2000attempts then explicit GENERATOR_INVALID. Same signed level shift U(2,6)*sigma on the three spans. Sort final spans; no label/score-driven repair.
- Different anomaly families are separate paired query variants; they are never simultaneously stacked in one series. A family has one event, except repeated has three; one binary label per point. Normal streams/controls have no positive labels.
- Clean control equals the original +4m query background. Regime control is the +6m independent normal realization with the same admitted parameters. Unseen-regime control uses +6m with both amplitudes multiplied1.5, identical noise realization but changed signal. Drift control uses +6m and adds linear baseline0..drift_amount*mean(amp0,amp1). All four remain defined normal; none is relabeled to rescue alarms.

The generator does not hand hidden regime IDs, labels, true clean counterfactual values or parameters to scoring. Labels/parameters can enter reporting only after predictions are frozen. All880common points and all24episodes remain in the denominator; no unsupported/abstain path or normal-bank update is introduced.

## 5. Uncertainty and decision rules (P0-2)

Before confirm metrics, declare10 primary contrasts: (1)spike AP S-L with NI margin-.02, (2)spike top1% event hit S-L with margin-.05, (3–5)interval-macro AP S minus max/mean/hardgate, (6–10)each of five interval families S-F with NI margin-.02. All operators/margins are fixed; no best-baseline selection.

Use **paired, stratified episode bootstrap**: each draw resamples2 episodes with replacement within each of12 fixed confirm strata, maintaining24episodes and the same draw for all methods/contrasts. Fixed RNG20261025,10,000draws. Report ordinary two-sided95% percentile CIs and, for decisions, Bonferroni-adjusted per-contrast99.5% CIs (tails .0025/.9975 for10 contrasts). These are approximate bootstrap intervals, not exact familywise/error guarantees with only two episodes per stratum. Population is the average of this designed stratum mix, not all possible time series. Tiny sample/tied outcomes may yield discrete/degenerate intervals and must be disclosed.

For NI margin m (AP -.02, hit -.05): CI lower>=m =>NI_PASS; CI upper<m =>NI_FAIL; otherwise **NONINFERIORITY_INCONCLUSIVE**, including upper==m with lower<m. Undefined/reversed/nonfinite intervals are INCONCLUSIVE/CI_UNDEFINED, never PASS. Report every episode's AP, label point rank/midrank, stable-index top1% hit, ties and alarm event hit. A mean delta above-.02 alone cannot confirm retention.

- POINT_RETAIN requires the AP and top1% NI decisions both PASS and both mean deltas meet the margins. If a CI crosses the margin, overall confirmation is not GO; retain INCONCLUSIVE rather than claiming inferiority or retention.
- INTERVAL_GAIN requires means S-minus-each-simple-fusion>=.02 and their adjusted CI lower>0, plus S-F NI_PASS for every interval family. Macro S-F noninferiority is then implied by its five families; report macro and all individual values, do not average away a failure.
- IN_SUPPORT_ALARM: clean/regime individually<=.03 and every anomaly-family normal-point FPR<=.03; event recall for each interval family>=.50, spike event recall no lower than rawL. AP, point precision (null when no alarms), one-to-one alarm-event precision, coverage event recall and nearest-alarm distance all reported. Never use no-alarm output as success.
- POINT_MECHANISM_GO only if eligible/full24, POINT_RETAIN, INTERVAL_GAIN and IN_SUPPORT_ALARM pass. Definite gate violation =>POINT_MECHANISM_STOP; unresolved CI =>P07_INCONCLUSIVE (also NOT_GO); scale eligibility failure=>SCALE_NOT_ELIGIBLE. No rerun, weight change, extra episodes or post-hoc power expansion to rescue a decision.
- Independently, ALL_CONTROL_SAFETY requires **all four** original normal controls, including unsupported amplitude/drift, individually<=.03. If false, no overall safe/deployable/method-complete claim even if the narrower mechanism gate passes. P0.6 safety remains false.

## 6. Fixed diagnostics and normal-support boundary (P1)

No diagnostics execute now. If separately authorized later, fixed groups after frozen outputs: (i)true spike point, (ii)normal high-prominence points above normal scale-cal q95(D) and normal dwell boundaries within8points, (iii)short events length<=32, (iv)middle33..63, (v)long>=64. No event length discarded. Normal high peaks mean peaks from admitted normal seasonal/AR process, not a newly labelled normal-pulse task. Group labels/regime-boundary truth are evaluation-only, never gate inputs.

Report D/w distributions, tie fractions, alarms/normal FPR/point rank and group denominators for all episodes. Existing archived scores permit exposed-data score-only descriptions; absent raw features require a separately budgeted forward/feature plan. This analysis cannot choose confirm hyperparameters or normalization. No global-template thresholds learned from exposed anomaly labels.

Normal policy/support is a different question. Clean/regime are in-support by predeclared normal process construction; amplitude-shift/drift remain normal out-of-bank stress tests. No hidden ID or after-the-fact control exclusion. External operating-envelope evidence and quarantined/verified bank updates would need their own design. There is no abstain or admission-policy change in this protocol; out-of-support alarms and missed events remain in full reports.

## 7. Cost, artifacts and sealing checklist

Current authorized work: draft code, documentation and deterministic boundary/fixture tests only; fixture99500 is never included in validation/confirm. No old NPZ/test-label analysis, model load, inference or scientific score generation. This is not an execution request.

Prospective budgets after separate approval: source/artifact checks<=60CPU seconds; complete12validation+24confirm, including all normal-calibration eligibility checks, nine arms and10,000bootstrap draws, **one CPU attempt<=600seconds, <=4threads**. No GPU/new fit/downloads. If this cannot finish, TECH_INCOMPLETE not scientific FAIL; keep partial evidence, do not expand budget automatically. Archived-score diagnostic<=60seconds and additional raw-feature diagnostic<=120seconds are separately approved, not free additions to confirm.

Before activation: review generator/scaling/test code; exact package/runtime versions and all dependency SHA; verify immutable original model; implement an empty-directory runner with hard timeout and deliberate activation of the scientific generation guard; freeze source/config/seeds in Git and read back remote SHA. The future runner still needs implementing and reviewing: **execution is not ready or authorized merely because this draft is complete.**

After any future run: per-episode parameter/stream identities, m/r/ties/numerical eligibility for scale/alarm/query, score/model/source/protocol hashes, all individual metrics and bootstrap indices/method, exact runtime/failure status. Score arrays and labels freeze before metrics; labels cannot set formula/normalization/alarm thresholds. Independent verification must distinguish old archived evidence from new held-out realization results.

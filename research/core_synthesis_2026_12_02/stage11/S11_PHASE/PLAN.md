# S11_PHASE preregistration

**Status:** frozen before opening any `resolution_1212` score values.  
**Design source:** issue #117; this is a score-only, no-new-encode, no-training CPU probe.  
**Input gate:** use only the saved `R3` score arrays and their saved pool/window metadata. If either scores or the geometry needed to establish eligibility is unavailable or inconsistent, report `BLOCKED`; do not encode or synthesize replacements.

## Question and permitted inputs

Test whether the saved R3 point-score differences contain predictable information at the omitted 16-point-column transitions, without reading score levels, R0, labels, or cumulative differences in the predictor. P5 is already exposed, so results on it are exploratory clues, not an independent confirmation.

For a series with saved R3 vector `r`, the sole target at a legal transition `t` is the unnormalized column jump
`y[t] = 4 * (r[t] - r[t-1])`. Only eligible transition positions, their geometry, and the *other visible* `y` values may enter a phase predictor.

## Geometry and exact-position gate

- Reconstruct the exact S6 starts for length `T`: starts `0, 60, ...` through `T-240`, appending `T-240` only when the regular stride does not reach the end. This is the `starts_of(T, 240, 60)` rule used by the saved scoring pipeline.
- For each candidate boundary `t`, form the covering-window sets at `t-1` and `t`. Keep it only if the sets are identical and contain exactly four regular (60-stride) windows, with no appended tail window.
- Keep it only if exactly one of those four windows crosses a 16-column edge between `t-1` and `t`; that edge must be internal to the 240-point window. Verify `t % 4 == 0`.
- Require both `t-4` and `t+4` to also be legal. In phase `p`, hide every legal target with `t mod 16 == p`, for each `p ∈ {0,4,8,12}`. All such immediate neighbors are therefore visible.
- A candidate with changed coverage, a non-four-window set, an appended tail view, or zero/multiple crossing windows is excluded. No boundary extrapolation or replacement windows.

## Fixed predictor and baselines

Represent the latent field by one scalar `x[k]` per absolute four-point cell `[4k,4k+4)`. For assumed column width `w=4m`, the forward row at `t=4k` is

`A_w(t)x = mean(x[k:k+m]) - mean(x[k-m:k])`.

The preregistered phase reconstruction uses the true width `w=16` (`m=4`) and, separately, a wrong-width control `w=12` (`m=3`). Fit only rows at visible legal positions with the fixed ridge-regularized inverse

`argmin_x Σ_visible (A_w(t)x-y[t])² + 1.0 Σ_k (x[k+1]-2x[k]+x[k-1])² + 1e-8 Σ_k x[k]²`.

No hyperparameter selection, normalization, clipping, smoothing choice, or validation-based refit is permitted. Predict hidden `y[t]` by applying the fitted forward operator at its legal position. The identity/ridge term only makes the finite solution unique; it is fixed in advance.

Fixed baselines, evaluated on exactly the same held-out positions:

1. **Zero difference:** `ŷ[t]=0`.
2. **Nearest-neighbor linear interpolation:** `ŷ[t]=(y[t-4]+y[t+4])/2`.
3. **Wrong-width inverse:** the same fit, smoothness penalty, and ridge term as above, but `w=12`.

The main comparison is against both simple baselines (zero and interpolation); the lower-MAE simple baseline is the “strongest simple baseline.” The wrong-width result is a structural control, not a tuning opportunity.

## Toy geometry check (before score analysis)

Use synthetic columns with distinct values and verify all three cases:

1. **Accepted:** starts `[0,60,120,180]`, `t=236`; identical four-window coverage at `t-1,t`, exactly one 16-column edge, and `t mod 16=12`.
2. **Rejected—coverage changes:** regular starts `[0,60,120,180,240]`, `t=240`; the cover set changes across the candidate.
3. **Rejected—tail view:** `T=501`, starts `[0,60,120,180,240,261]`, `t=277`; the candidate uses an appended tail view / non-four regular coverage.

The checker must assert the expected accept/reject decisions and that the accepted synthetic target equals four times the R3 one-step difference. Run this check before loading real score arrays.

## Aggregation, uncertainty, and stop rules

- Report held-out MAE separately for all four phases and all methods.
- First compute one MAE per sequence and phase; average sequences within their source group, then give each source group equal weight.
- Use paired source-group bootstrap resampling (10,000 replicates, fixed seed `20261215`) for phase-wise 95% percentile CIs of MAE differences, using the same group draws for every method.
- Report eligible/held-out counts, sequence count, source-group count, and coverage exclusions per phase. No VUS is used for the prediction decision.
- Stop without event-level evaluation if scores/geometry are blocked, any phase has fewer than 10 paired source groups, or the width-16 model does not have lower group-weighted MAE than **both** simple baselines in all four phases with each paired 95% CI for `(model − baseline)` strictly below zero. Do not choose a different width or regularizer after seeing results.
- If and only if the prediction gate passes, use already-saved P5 labels solely for a secondary, explicitly exploratory event utility comparison. On the common reconstructable interior, make point scores by repeating each four-point latent `x` estimate four times. Compare width-16 phase reconstruction against the same-width reconstruction after filling held-out differences by nearest-neighbor linear interpolation. Report point AP, event recall, and absolute event-start error, with both methods constrained to the same per-sequence alert count (top 1% of common-interior points; deterministic index tie-break). Report missed events separately; do not use VUS or tune thresholds.

## Follow-up plan: adaptive resolution and local Zoom

Only a successful, replicated prediction result could motivate adaptation. A label-free controller could estimate transition predictability/confidence from visible differences, retain the normal 16-point columns when confidence is adequate, and allocate a denser read only to contiguous low-confidence regions. Local Zoom would re-render/encode only selected 240-point windows with smaller temporal columns (e.g. 8 then 4 points), overlap them with the coarse grid, and fuse scores with a fixed calibration learned on a separate training split. It must have an explicit per-series encode budget, a frozen trigger and fallback, and be evaluated on a future unexposed split against the same alert burden. This S11 probe itself performs no zoom, encoding, training, or threshold fitting.

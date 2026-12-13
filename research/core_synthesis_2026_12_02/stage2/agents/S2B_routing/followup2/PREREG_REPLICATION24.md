# Follow-up 2 Part B：24-base stitched-only replication preregistration

**Freeze status:** written and SHA-256 recorded before reading any score arrays or labels from the 24 replication bases. The six-base Part A results were available for candidate selection.  
**Part A manifest SHA-256:** `09e97aedc41e81274c7e2e59677920cbaf580c3add04fe2290a9a0ce4f9c7555`  
**Evaluator:** Sol R1-corrected `s2_harness.py`, with the frozen-gate outer-LOBO contract below.  
**Scope:** 0 encode, 0 ViT forward, 0 training; do not access CONFIRM. Remote source caches are read-only. Raw, NUM, scripts, and other intermediates stay under `~/core2612/S2_S2B_routing/`.

## 1. Dataset and freeze boundary

The replication set is the 24 Stage A DEV bases not used in Stage 2 routing-rule development:

`AR2_202612010003`–`AR2_202612010010`,  
`SEAS_202612010003`–`SEAS_202612010010`,  
`RWS_202612010003`–`RWS_202612010010`.

The six exposed Stage 2 DEV bases ending in `001` and `002` are a separate reference set, not part of the 24-base replication sample. Base/seed #97 has already been exposed and is not confirmation evidence; it is excluded from the preregistered 24-base set. No split or base will be changed after inspecting scores or labels.

This file and its adjacent `.sha256` sidecar freeze the candidates, controls, endpoint hierarchy, directions, and decision thresholds. Only after both are written and the file digest is recorded may the 24 bases' Stage A score archives, metadata/labels, raw hashes, or generated raw/NUM values be read.

## 2. Part A decomposition and candidate selection

Part A uses only the six previously exposed DEV bases and the corrected v2 outer-fold gate/tau flow. Its full outputs and hashes are in `part_a_manifest.json`, `metric_summary.csv`, and `paired_deltas.csv`.

The eight factorial cells are `{VIEWEX 0/1} × {SCALESAFE 0/1} × {PRESERVE 0/1}`. Every score is the equal-weight mean of a standardized LMP branch and full-series robust-z `NUM_knn1_m4`. `PRESERVE=1` clamps only points inside DET_TRIM to at least the full-series robust-z LMP value. `VIEWEX=1` uses the v2 ±16 query-view exclusion; `VIEWEX=0` uses only the stitched LMP. `SCALESAFE=1` estimates LMP median/scaled-MAD outside `mask ∪ context_reachable(expand(mask,16))`, falling back to full stitched LMP when fewer than 240 points are available; `SCALESAFE=0` uses ordinary full-series robust-z. The mask is the v2 `DET_TRIM` rule throughout.

Selected **stitched-only** candidates (none reads per-view LMP scores):

1. **Primary `STITCHED_PRESERVE_DET_TRIM_NUM`** = `VIEWEX_0_SCALESAFE_0_PRESERVE_1`. Compute v2 DET_TRIM from stitched LMP and NUM with other-five N0/N1 gates; score `0.5*(robust_z(LMP)+robust_z(NUM))`; inside mask replace each value by `max(current_score, robust_z(full_series_LMP))`; leave outside-mask scores unchanged.
2. **`SCALE_SAFE_ONLY`** = `VIEWEX_0_SCALESAFE_1_PRESERVE_0`. Same gate/mask; estimate LMP robust-z location/scale only from safe stitched points as defined above; equal-weight fuse with full-series robust-z NUM; do not alter score points inside or outside the mask. This is the normalization-only control.
3. **`SCALE_SAFE_PRESERVE_DET_TRIM_NUM`** = `VIEWEX_0_SCALESAFE_1_PRESERVE_1`. Same as candidate 2, plus the candidate-1 in-mask clamp. No per-view score or view exclusion is used.

`ZFUSE_NUM` is the principal comparator. The six required stitched-score controls are `BASE_LMP`, `ZFUSE`, `ZFUSE_NUM`, `TILE_P`, `NUM_knn1_m4`, and `JOINT_P`. Definitions: `ZFUSE=0.5*(robust_z(BASE_LMP)+robust_z(TILE_P))`; `ZFUSE_NUM=0.5*(robust_z(BASE_LMP)+robust_z(NUM_knn1_m4))`. Candidate selection is frozen here; no fourth candidate or post-hoc substitution is allowed.

Part A gives the selection rationale. On WS, ZFUSE_NUM was weak AP `.888`, strong coverage `.830`, SHIFT128 inner64 `.559`, point FAR `.0231`, episodes/1k `1.100`, VUS `.781`. Primary candidate 1 was `.891/.907/.740/.0252/1.080/.792`; paired changes were AP `+.0030` `[−.0028,+.0087]`, strong coverage `+.0771` `[+.0365,+.1173]`, inner64 `+.1810` `[+.0729,+.3016]`, FAR `+.0021` `[+.0005,+.0041]`, episodes `−.0193` `[−.0579,0]`, VUS `+.0114` `[−.0017,+.0232]`. S-only strong coverage and inner64 improved by `+.0744` `[+.0273,+.1252]` and `+.2101` `[+.0755,+.3524]`.

Scale-safe-only candidate 2 showed larger WS coverage/inner64 changes (`+.1443`/`+.3707`) but also FAR `+.0715` `[+.0530,+.0908]` and episodes `+.6944` `[+.4823,+.8295]`; candidate 3 showed the same false-alarm concern. Thus candidate 1 is the sole primary replication test; candidates 2–3 test the scale-only mechanism and cannot replace it if it fails.

## 3. Stage A conditions and strata

Use the complete 53-condition Stage A set on every included base. The primary analysis includes the condition families matching DEV144: N0, N1, BEN, W, S, and WS. BEN_LVL and BEN_AMP are kept separate; for W/S/WS, report SAME/NEAR/FAR where the condition metadata supports that breakdown. Separately report, without pooling into primary endpoints, the added weak BUMP16 and VAR64 strata and strong BUMP64_a3 stratum as scope checks.

Use metadata only to map condition keys to the above frozen strata. Report counts and any unavailable stratum explicitly. Do not omit conditions based on scores, labels, mask behavior, or result direction.

## 4. Outer-fold calibration and inference

For each held base `H` among the 24:

1. Calibrate one gate using only the other 23 bases' N0/N1. Use v2 DET_FAR `.001` quantiles for LMP, NUM, and local cutoffs, and the v2 raw-difference CP cutoff; use the v2 normal-only low cutoff definition.
2. Freeze that one gate and apply it identically to all 23 calibration bases' N0/N1 and every condition on H. Candidate masks and safe-scale samples use only stitched LMP, raw-derived NUM, raw differences, and this frozen gate.
3. Calibrate each method's final 1% threshold only from the other 23 bases' complete N0/N1 candidate outputs under that same gate. Evaluate only H for the outer-fold metric rows.

No held-base N0/N1 values may affect its gate or final tau. Repeat identically for the separate six-base reference analysis. Statistical unit is base: average conditions within base and stratum, then use 10,000 paired base bootstrap draws, seed `202612021003`, two-sided 95% percentile intervals. Report all per-base values and the complete metric/tau tables.

## 5. Endpoints, predictions, and success/failure rule

Report all evaluator metrics: weak/strong local AP, weak/strong recall at 1%, weak/strong coverage at 1%, SHIFT128 inner64 coverage at 1%, point FAR at 1%, false-alarm episodes per 1k at 1%, joint recall at 1%, and VUS-PR. The primary candidate's prespecified WS comparisons to ZFUSE_NUM are weak local AP, strong coverage, SHIFT128 inner64, point FAR, episodes/1k, and VUS-PR. Also report S-only strong coverage/inner64 and separate BEN_LVL, BEN_AMP, N0, N1 FAR/episodes. Show paired mean differences, 95% CI, positive/negative base counts, and absolute means.

**Directional predictions from Part A**

- Candidate 1: WS AP approximately unchanged to slightly higher; strong coverage and inner64 higher (expected changes about `+.03–+.10` and `+.10–+.25`); VUS modestly higher; FAR may rise slightly (expected no more than about `+.005`) while episodes stay near baseline. S-only coverage should improve. This candidate is expected to retain part, not all, of the full `SCALE_SAFE_VIEWEX_DET_TRIM_NUM` improvement.
- Candidates 2–3: WS/S coverage and inner64 higher than ZFUSE_NUM, but increased FAR/episodes are a material risk; scale-safe normalization is not predicted to pass operational guardrails merely by improving coverage.
- Controls have no assumed ranking. BUMP16/VAR64/BUMP64_a3 are scope-only; no direction is required for the primary success call.

**Binary primary reproduction criterion (candidate 1 only).** “Reproduced” requires all of:

1. WS benefit: inner64 mean difference `≥ +.10` and its 95% CI lower bound `> 0`; strong-coverage difference `≥ +.03` and CI lower bound `> 0`.
2. WS non-inferiority/operating guardrails: weak-AP CI lower bound `≥ −.02`; VUS CI lower bound `≥ −.02`; point-FAR CI upper bound `≤ +.01`; episodes/1k CI upper bound `≤ +.25`.
3. S-only coverage safety: the 95% CI lower bounds for strong coverage and inner64 differences are each `≥ −.05`.
4. Normal/benign safety: separately for N0 and N1, the full 95% CI for paired FAR difference lies in `[−.005,+.005]`, the full CI for paired episodes/1k lies in `[−.25,+.25]`, and candidate mean FAR is `≤ .02`. Separately for BEN_LVL and BEN_AMP, paired-difference CI upper bounds are `≤ +.01` FAR and `≤ +.50` episodes/1k; candidate mean FAR is `≤ .05` and episodes/1k `≤ 3.5`.

If any requirement fails, the preregistered result is **“not reproduced”**; report which benefit, precision, or guardrail failed. Do not rescue the claim by choosing candidate 2/3, a subgroup, a threshold, or an added condition family after seeing results. Apply the same component endpoints and guardrails to candidates 2–3 as secondary rows, but their outcomes do not alter the primary binary call. Added-type scope checks are reported separately and cannot rescue or overturn it.

## 6. Remote integrity and compute rules

On the remote host, use Python with NumPy `1.26.4`; regenerate raw series only for the frozen 30 DEV bases × 53 conditions, compare raw hashes with available Stage A metadata/run-summary hashes, and compute `NUM_knn1_m4` there using the established deterministic `k=1, m=4` pipeline. Record code, environment, input, raw, NUM, score, and output hashes. Do not modify Stage A score/meta caches, do not transfer raw/NUM arrays to the local worktree, and do not enumerate or read CONFIRM. Write only derived scripts, arrays/intermediates, logs, and summaries under `~/core2612/S2_S2B_routing/` remotely. No commit and no subagents.

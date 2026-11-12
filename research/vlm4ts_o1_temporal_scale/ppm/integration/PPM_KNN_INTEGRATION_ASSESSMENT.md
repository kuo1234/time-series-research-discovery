# PPM × window-kNN: is there genuine complementary information? (research assessment; docs-only)
> **Phase I outcome (2026-11-06, appended):** `PHASE_I_STOP_NO_UNIQUE_INTEGRATION_GAIN`. Stop rules (i) and (iii) fired (NABU −0.067, ELB_SMD −0.047, TELCO −0.052; sparse pool −0.012). Verdict per §0: `NO_UNIQUE_INTEGRATION_GAIN`; recommendation H0. See `phase1/PXE_PHASE1_RESULT.md`.

This responds to the Reviewer/owner question in PR #62 comment 6664975559.

Evidence used:
- committed per-series results (Stage A, 288 series; TELCO, 12 KPIs) and committed metadata;
- arithmetic geometry;
- re-scoring of the **existing** synthetic score caches (`synthetic_cache/`, labels synthetic by construction);
- literature.

Nothing new was run: 0 encodes, no new label access, no algorithm change, no fresh data.
Reproduce with `integration_analysis.py`, which writes `integration_results.json`, `integration_per_series.csv` and
`integration_synthetic.csv`.

## 0. Decision
**`MORE_MECHANISM_EVIDENCE_NEEDED`**, with one specific hypothesis judged worth testing (H2, "phase-excess evidence" PXE).
The default remains **pure window-kNN (H0)**.
- Hard PPM as the integration (H1) is **NO-GO**.
- H2 becomes `COMPLEMENTARITY_RESEARCHABLE` only if the zero-encode Phase I replay (§5) passes.
- If Phase I fails, the verdict becomes `NO_UNIQUE_INTEGRATION_GAIN`, and pure kNN is the recommendation.

## 1. Mechanism: my own explanation
Current PPM is not a second detector. It is kNN with a **hard admissibility mask**. Hard masking does two different things
at once:
1. **It adds phase evidence.** A patch must look normal *at the same cycle position*. "Right shape, wrong time"
   anomalies (phase flips, shifted peaks, day/night inversions) match some normal shape *somewhere* under unconstrained
   min-over-positions. They do not match when the match is restricted to the same phase.
2. **It removes candidates.** Every restricted minimum is larger than the unrestricted one. When the admissible set is
   small, normal patches also lose their good matches, so normal scores inflate unevenly. This is the
   sparsity-induced false positive.

The committed results let us split the net effect exactly as PPM − kNN = (PPM − RAND) + (RAND − kNN). RAND is the
cardinality-matched random restriction.

| Group (phase-valid) | n | phase gain PPM−RAND | restriction cost RAND−kNN | net PPM−kNN |
|---|---|---|---|---|
| A3 | 100 | **+0.029** [0.021, 0.039] | −0.005 [−0.019, 0.008] | +0.024 |
| A4 | 100 | **+0.023** [0.014, 0.033] | +0.002 [−0.011, 0.016] | +0.025 |
| NABDEV | 10 | **+0.171** [0.031, 0.342] | **−0.122** [−0.261, −0.009] | +0.048 |
| NABU | 15 | +0.034 [−0.014, 0.099] | **−0.078** [−0.151, −0.025] | −0.045 |
| ELB_SMD | 21 | +0.011 [−0.005, 0.038] | −0.017 [−0.050, 0.008] | −0.006 |
| TELCO | 12 | +0.015 [−0.019, 0.045] | −0.031 [−0.067, 0.011] | −0.016 |

The **phase-specific component has a positive point estimate in every group** (CI excludes 0 in 3 of 6). The **restriction
cost is what drives the losses**.

The cost is predictable **without labels** from geometry, computed from P and N only:
- Restriction cost vs admissible fraction: Spearman ρ = +0.38, p = 1.8e-10, n = 258.
- Phase gain is *largest* where references are *sparsest*: ρ = −0.24 to −0.34.

| Cycles per window | n | phase gain | restriction cost | net |
|---|---|---|---|---|
| ≤ 1 (P ≥ 240; TELCO 12, NABDEV 4, NABU 2, SMD 1) | 19 | +0.100 | −0.091 | +0.009 |
| 1–3 | 21 | +0.133 | −0.171 | −0.039 |
| > 3 (mostly Yahoo) | 218 | +0.015 | +0.009 | +0.023 |

On TELCO (P=288, N=438) PPM keeps only 1.4 % of candidates, and 79 % of window pairs have none (`telco/telco_p0b_gapfill.json`).

**My interpretation**: phase information is real and largest exactly where kNN is the strongest baseline (long-period,
contextual families). Hard masking delivers it through a lossy channel that destroys most of it. Complementarity, if it
exists, has to come from **keeping kNN's full candidate set and adding phase evidence separately**. Gating between
PPM and kNN, or blending them, cannot do this.

### Serious counterarguments
- **C1, family confound.** The regime split is almost a dataset split (Yahoo vs NAB/TELCO). "Cycles per window" may be
  a family indicator, not a mechanism.
- **C2, metric artefact.** RAND is one random draw (seed 123). Part of the "phase gain" vs RAND could be RAND's own noise,
  or VUS sensitivity to score sparsity.
- **C3, reused labels.** All real-data numbers are on labels that were already read. TELCO's labels were read in the
  sealed run, so the decomposition there is post hoc.
- **C4, phase-flip-friendly synthetic data.** The synthetic contextual families were designed by us and include pure phase
  flips, which favour phase evidence. Real NAB/TELCO anomalies may be mostly level or shape anomalies.
- **C5, no point benefit.** Point anomalies get no benefit: synthetic PXE − kNN point AP is −0.008 (A0) and −0.015 (B7),
  both n.s. Any complementarity is contextual only.

**Disconfirming observations** (any one would reject complementarity):
- the cardinality-only control (kNN + z(RAND − kNN)) reproduces most of the gain;
- PXE ≤ kNN in the sparse long-period groups;
- PXE gains vanish when RAND is replaced by its exact expectation (C2).

## 2. Candidate hypotheses
- **H0, pure window-kNN (credible NO-GO).** Retain APk3_ovl as the method. Report PPM as a negative/conditional result
  plus the decomposition above. Lowest risk; it already has the external TELCO signal (+0.287 vs A0).
- **H1, hard PPM or switching by a regime gate.** **NO-GO.**
  - ACF strength does not predict benefit: ρ = +0.06 on NABU; TELCO fails despite P=288.
  - A geometry gate would pick kNN exactly where phase information is largest, so it discards the complementary signal.
  - The Reviewer's earlier "soft phase / reliability gate" examples fall here: they choose *between* signals instead of
    adding them.
- **H2, phase-excess evidence (PXE). Preferred hypothesis.**
  - Score = kNN distance (full candidate set) + phase excess. The phase excess is the restricted-match distance minus its
    *expected value under a cardinality-matched random restriction*.
  - The subtraction removes the sparsity-induced inflation (mechanism 2) and keeps the phase-specific part (mechanism 1).
  - The expectation is available **exactly and deterministically**: with sorted unrestricted distances d(1) ≤ … ≤ d(M) and
    restricted set size m, E[min over a random m-subset] = Σ_i d(i)·C(M−i, m−1)/C(M, m), a hypergeometric null. This
    removes RAND's noise (C2), costs nothing beyond the distances kNN already computes, and needs no tuning.
  - Calibration weight: a fixed z-sum, the same as below; no learned weight.
- **H2′, simpler variant: kNN + z(PPM − kNN).** It has no null. On synthetic data it ties PXE overall but is worse in the
  sparse regime (see §3). If real data cannot tell them apart, **choose H2′ by parsimony**.

## 3. Zero-encode synthetic evidence (existing caches; A0 tokens; 2 seeds; 48 contextual and 48 point series)
Contextual AP, with P=24 (dense) and P=168 (sparse) shown separately:

| Arm | ctx AP | P=24 | P=168 | point AP |
|---|---|---|---|---|
| kNN (APk3_ovl) | 0.666 | 0.650 | 0.695 | 0.070 |
| hard PPM | 0.760 | 0.845 | 0.603 | 0.055 |
| **PXE = kNN + z(PPM − RAND)** | **0.847** | 0.913 | **0.725** | 0.062 |
| kNN + z(PPM − kNN) (H2′) | 0.839 | **0.957** | 0.623 | 0.055 |
| kNN + z(PPM) (plain fusion) | 0.738 | 0.754 | 0.708 | 0.064 |
| rank-average(kNN, PPM) | 0.723 | 0.724 | 0.720 | 0.066 |
| NEG: kNN + z(RAND − kNN) (cardinality only) | 0.556 | 0.634 | 0.415 | 0.053 |
| NEG: kNN + z(PHWIN − RAND) (window-level phase) | 0.653 | 0.639 | 0.678 | 0.061 |

Paired differences on contextual AP:

| Contrast | A0 | B7 |
|---|---|---|
| PXE − kNN | +0.181 [0.128, 0.238] | +0.138 |
| PXE − PPM | +0.087 [0.053, 0.119] | |
| PXE − plain fusion | +0.109 [0.068, 0.151] | |
| PXE − rank-average | +0.124 | |
| PXE − cardinality-only NEG | +0.290 | |
| PXE − H2′ | +0.008 [−0.026, 0.043] | −0.009 |

What this shows:
- Both negative controls fail as they should. The gain is **not** cardinality and **not** window-level phase.
- The *difference channel* matters, not plain fusion.
- The RAND null matters only in the sparse regime: P=168, PXE 0.725 vs H2′ 0.623 (B7: 0.925 vs 0.894).
- These are score-level approximations on stitched vectors, with C4 applying. They support **testing** H2; they are not
  evidence that it works on real data.

## 4. Novelty boundary (honest)
- **Phase-restricted nearest neighbours are prior art.** Hard PPM is the patch-level analogue of the Contextual Matrix Profile
  (De Paepe et al., 2020), which tracks nearest-neighbour distances between user-defined time contexts. More generally
  it is the CAD contextual/behavioural attribute setting (Song et al., TKDE 2007).
- **Combining a local contextual expectation with a global one, because contexts are sparse, is also prior art.**
  ROCOD (Liang & Parthasarathy, CIKM 2016) is titled "Where Context Meets Sparsity", and its ensemble of local and
  global expected behaviour targets exactly this sparsity problem.
- **kNN with exclusion zones is prior art** (Matrix Profile / DAMP; exclusion-zone kNN in MMPAD; MM study).
- **What could still be new is narrow.**
  - The candidate contribution is an estimator: contextual evidence measured as the *excess over a cardinality-matched
    (hypergeometric) null* of the same restricted search, added to an unrestricted frozen-ViT patch kNN.
  - It also makes a measurable decomposition claim: phase gain and restriction cost, with a label-free geometry
    predictor of the cost.
  - ROCOD weights local vs global by sparsity. PXE instead removes the sparsity bias analytically and keeps the
    contextual signal additive. Whether this is a meaningful step beyond ROCOD-style fallback is itself a question the
    experiment must answer. If PXE ≈ H2′, the novelty reduces to the decomposition analysis.

## 5. Minimal falsifiable design (needs separate owner + Reviewer authorisation)
### Phase I: zero-encode replay on saved scores (CPU, about 40 min on kuo)
- **Inputs**: stitched vectors already saved on kuo for 288 Stage A series and 12 TELCO KPIs (A0_APk3_ovl, A0_PPM,
  A0_RANDk3_ovl, A0_PHWINk3_ovl).
- **Labels**: requires **re-using already-read labels**, which is why it needs authorisation.
- **Fixed arms** (no weights, no tuning): kNN, PPM, PXE_score = kNN + z(PPM − RAND), H2′, plain fusion, rank-average,
  NEG-cardinality, NEG-window-phase.
- **Primary contrast**: PXE − kNN, per group, by VUS-PR.
- **Reporting**: TELCO is reported separately as *label-exposed, exploratory*, never as confirmation.
- **STOP (`NO_UNIQUE_INTEGRATION_GAIN`)** if any of:
  - (i) PXE − kNN ≤ 0 in the pooled sparse regime (≤ 3 cycles/window, n = 40);
  - (ii) the NEG-cardinality control recovers ≥ 50 % of PXE's gain in any group;
  - (iii) PXE − kNN < −0.02 in any group (the E-HYB non-inferiority rule).
- **Parsimony rule**: if PXE does not beat H2′ in the sparse regime, H2′ replaces PXE.

### Phase II: patch-level exact hypergeometric null (only if Phase I passes)
- Implement the exact E[min] per (patch, reference window).
- Tokens are cached for A3/NABDEV/NABU (`mmd_tokens_w240`, 0 encodes). A4, ELB and TELCO would need about 30 k
  re-encodes (about 1.5–2 h GPU).
- Check that the score-level result survives the exact null (C2).

### Phase III: confirmation (only if Phase II passes)
- One fresh, never-read, source-disjoint family. It must be periodic with contextual anomalies, since that is the regime
  the hypothesis targets. It is pre-registered before any label access.
- Primary contrast: PXE (or H2′) − kNN. Secondary: phase-valid vs all-eligible, NEG controls, raw-value kNN,
  per-series worst harm.
- TELCO and every read family are excluded from confirmation.

## 6. What would change my mind
- **Toward H0 (pure kNN)**: Phase I stop rule (i) or (ii) fires, or the exact null erases the synthetic sparse-regime advantage.
- **Toward `COMPLEMENTARITY_RESEARCHABLE`**: PXE − kNN > 0 in the sparse regime with both NEG controls near 0, and
  survival under the exact null.
- **Toward a stronger claim**: a fresh-source confirmation with a positive PXE − kNN CI.

# First-Round Candidate Adversarial Review

**Date:** 2026-11-23 · **Scope:** few-shot, causal/continuous-time, wavelet/frequency cards and the failure-mode map. This is an independent challenge of the written claims, not a code review, experiment, or novelty clearance.

## Findings and disposition

| Finding | Severity | Resolution / remaining limit |
|---|---|---|
| The causal/context card omitted *Context-aware Domain Adaptation for TSAD* (arXiv:2304.07453), which explicitly studies context alignment and negative transfer, and *Anlu* (arXiv:2610.06180), which uses reference-conditioned TSAD when operating regime cannot be inferred from the query alone. | High | Added both to the causal card, few-shot card, public prior-art index, and failure-mode matrix. Primary arXiv abstracts were independently checked. This further narrows the retained question to independently logged benign interventions under irregular/missing observation; novelty, identifiability, and data feasibility remain unestablished.
| The failure-mode map mixed few labeled anomaly examples with a normal-only support/query setting. | Medium | Split into distinct rows: (1) labeled-anomaly/open-set transfer, and (2) trusted normal references with unlabeled queries. The candidate card already separates these supervision contracts.
| RC-WMRAD (Sensors 2026) is a strong direct collision for raw prediction plus timestamp-aligned multi-scale Haar residuals and support gating, but it does not fuse wavelet coefficients with a frozen rendered-image detector. | Low | Added RC-WMRAD to the public source index and clarified the wavelet card: a win over image-only is an application/integration result; a method claim would need incremental gains over locked numeric controls and independent-source replication. The paper's publisher text was checked; no code was executed.
| The public-prior-art link in the map was stale while integration was underway. | Low | Updated the map to the now-present public prior-art index.

## Independent challenge summary

- The few-shot card correctly distinguishes few labeled anomalies, normal-only support/query matching, and unsupervised target adaptation. Its residual support/query mismatch signal remains a measurement-only question and is not shown to carry information beyond reference conditioning, distribution-distance scores, or support reduction.
- The causal card correctly says that conditional prediction error and Granger changes alone establish predictive association, not causal identification. Irregular-time causal discovery, causal-mechanism TSAD, context-aware transfer, reference-conditioned TSAD, and latent-SDE MTSAD already occupy broad versions of the proposed mechanisms.
- The wavelet card scopes local repository metrics to exploratory, exposed data and does not present paired clean waveforms as deployable anomaly scores. It identifies scale-1 Haar as a rescaled first difference and requires numeric controls, matched normal-change controls, and a fresh protocol. No method contribution is currently supported.

## Remaining gates

1. Full-text and reference-chain review of the direct context-aware and reference-conditioned TSAD papers before any novelty claim.
2. Evidence that a dataset or controlled source jointly provides irregular timestamps, observation masks, independently logged context/intervention labels, and mechanism-break events. No such source has been established in this round.
3. For the rendered-image detail question, a locked test in which the candidate adds value over both the image arm and the strongest simple numerical controls; otherwise stop or report application integration only.

**Review outcome:** no `METHOD_CANDIDATE_READY`. Few-shot generic methods remain `PRIOR_ART_SUBSUMED`; the causal/context idea remains `HYPOTHESIS_NEEDS_PRIOR_ART_AND_DATA_CHECK`; rendered-image detail remains `HYPOTHESIS_NEEDS_TEST` with generic wavelet mechanisms `PRIOR_ART_SUBSUMED` and strong `SIMPLE_BASELINE_SUBSUMED` risk.

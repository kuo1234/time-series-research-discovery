# Limitations and Required Follow-up

> Method paper (ViT4TS++). The whole chain is an adaptive exploration; no confidence interval in the paper is a jointly confirmatory test (`../../INFO_STATE_LEDGER.md`). Planned items below are written as plans, not results.

## Scope of evidence

The strongest mechanism evidence comes from controlled interventions on clean backgrounds, not naturally occurring event causes or deployment outcomes. W1a and P-REF use manually injected events and reference copies. P-REF renders reference slots independently; W1a's spike and target/copy construction are designed probes. These experiments establish score responses under their intervention contracts, not prevalence, patient-level risk, or a universal account of temporal anomalies.[^l1]

P-REF's fixed-query contrast also does not isolate copy content from every aspect of the reference layout. The adjacent-copy F5 condition contributed an average of 1.307778 copy slots to the C set, compared with 3.968889 for C5; F5 is therefore not a many-copy long-event test. The slot layouts and copy content were not fully crossed, and the comparison reflects the combined pairing information in those conditions rather than content direction alone.[^l1b]

## Probe validity and population limits

W1a has a specific render-saturation concern: the co-window spike was clipped in 38 of 40 groups. This remains a diagnostic and was not an exclusion. Consequently, the measured \(\Delta_Q\) should not be generalized to unclipped or naturally occurring contextual events without a clipping-controlled replication. W1a also uses a small number of source groups, a fixed target location and event shape, and a clean-background selection that does not estimate deployment prevalence.[^l1]

W1b′ repaired the direct pixel-support problem, but not semantic identification. Its primary subset was changed from the seven groups passing the seam-quality condition to 13 groups after the pre-score feasibility count; those groups are UCR-skewed (nine UCR, four MULTI). The retained negative \(P=37\) example must not be removed post hoc. The seam is outside the scored patch but remains visible to context, and the mean-fill mask changes the remote waveform, the seam/boundary evidence, and the reference-relative distribution simultaneously. Seam detectors retain substantial local signal. Accordingly, \(C_{\text{ctx}}'\) is evidence of splice-context sensitivity, not evidence that useful remote periodic context causes better anomaly judgment.[^l2]

The next discriminating experiment is a crossed control that holds the seam and near context fixed while varying remote phase/regularity, with matched mask boundaries and fill values. If that construction is infeasible, the interpretation should remain at splice-context sensitivity.

## E1 identifies a pipeline interaction, not a residual-only mechanism

The E1 pipeline contract refits PCW separately for every variant; the attribution contract applies standard CLIP's PCW state to all variants. The sign reversal in weak-target \(\Delta_R\)'s residual main effect across these contracts makes preprocessing geometry part of the result. Fixed standard PCW is not a neutral representation-only counterfactual, because a transform fitted to a different token distribution may distort cosine distances. Removing the final residual also leaves the first eleven blocks' global mixing intact. Nearest-reference identity records which reference *window* wins; they do not establish that the winning patch lies within the injected anomaly shape or that it supplies the P-only score contribution.[^l3]

The most useful low-cost follow-up is a crossed preprocessing analysis on the existing tokens: compare no PCW, centering-only, and self- versus standard-covariance whitening while separating mean and covariance sources. Record post-transform angles, effective rank, and copy-versus-clean distance gaps. In parallel, save the winning patch coordinates and readout weights. Until then, the causal statement should remain “representation × PCW geometry interaction,” not “residual removal makes tokens local” or “residual alone causes masking.”

## Attention intervention limits

The corrected key-block comparison uses eight random column sets matched for count, but not for distance from scored columns, left/right position, attention mass, or waveform energy. Bootstrap uncertainty resamples source groups conditional on those eight controls. Edge deletion re-normalizes softmax and changes downstream inputs, so the observed contrast is a total effect of a specific intervention, not a natural direct/indirect share. The random-ViT result is from one initialization and has wide intervals; a confidence interval containing zero does not establish absence of an effect. The weak-\(\Delta R\) result has no preregistered non-inferiority margin and cannot support “no material harm.”[^l4]

For stronger path claims, add distance- and side-matched controls, publish group-by-control scores, and repeat the same intervention on an additional random seed. If the goal is only the present bounded claim—an intervention effect in selected pretrained checkpoints—these experiments are useful but are not prerequisites for the narrower statement.

## Backbone and model utility

W3 comprises 30 source groups and is descriptive. The CLIP–DINOv1 AP and candidate-recall intervals include zero; that is not equivalence. The three primary comparisons and additional metrics were not multiplicity-adjusted. The findings support the tested pretrained pipelines relative to the tested random-ViT and raw pipelines, but they do not isolate language alignment, establish a general pretrained-model law, or establish a deployment benefit.

The P5 learned-readout route stopped under its preregistered decision rule. The development-pool EGR-RR gain over PCW-x30 cannot be attributed entirely to RR, and the incremental comparisons against EGR-old and RR-shuffle did not meet the specified selection threshold. P5 STOP is not evidence that all supervised heads fail; it is also not a successful practical repair for self-reference masking. External ECG evaluation was not performed for a selected candidate, and EDB remains without an authorized model-performance result.[^l5]

## Adaptive exploration and process disclosures

This work is an adaptive sequence of W1, E1, W3, E2, W2, GEO, HEADROOM and Stage 7 investigations. Preregistering a rule before a given round limits that round's discretion but does not make the sequence as a whole independent confirmation. W1b′ and E1 scoring began before cross-review was complete. W2-R began after a smoke test without the preregistered pre-run review; this was a documented deviation. The W1b′ 7-to-13 primary-subset change followed a feasibility count but preceded effect scoring and should still be described as a feasibility-adjusted exploratory choice. P5's later implementation corrections and their timing are documented in the Stage 5 log; “all corrections preceded every evaluation artifact” is not an accurate summary.[^l6]

These procedural facts do not by themselves invalidate the results, but they constrain confirmatory language. The paper should distinguish preregistered within-round decisions, post-hoc analyses, implementation fixes, and cross-round adaptation.

## Results that exist but are negative, and results still open

GEO and W2-Q now have results and are reported in `results_mechanism_draft.md` (negative: their preregistered primary criteria were not met; see `paper/CLAIMS_LEDGER.md` M01–M05). Limits that must accompany them: GEO's label `GEO_NO_GAIN_SINGLE_HARMFUL` was assigned after the results (GEO-R1) and G0 is the P5 pipeline, not S4_BENCH; the 32.7% figure is a per-series win rate (by group, G1 beat G0 in 134 of 381); W2-Q's long-event metric is the candidate hit rate in the long-event stratum, Q1−Q0 changes input dimension and parameters together (+45.2%), and the secondary AP gain is not a method pass. The wave-minus-fill value (.0137) in A12 is a marginal main effect, not a conditional effect difference; window identity (copy slot) is not footprint (patch inside the copy shape).

The following remain placeholders until stable, auditable reports exist:

- **HEADROOM (label-informed intervention headroom):** [PLACEHOLDER — in progress, no result.]
- **W2-R:** [PLACEHOLDER — C/C-shuffle fits in progress; C-xshuffle and C-scalar deferred, so a content-supported verdict could not be read as vector-content necessity.]
- **ALIGN:** [PLACEHOLDER — registered, not run.]
- **Stage 7 Phase 1 / 2 / 3:** [PLACEHOLDER — see `results_method_placeholders.md`.]
- **EDB:** [PLACEHOLDER — no model-performance/unseal result; prior format-audit exposure, same-identity custody and unclosed lineage must be disclosed if later reported.]

## Information state and process incidents

The event-level record (freeze time, execution start, first intermediate output, who could read it, UNKNOWN where unverifiable) is `../../INFO_STATE_LEDGER.md`. Incidents to disclose: W2-R sequence-index fix applied before its impact audit; S6-A10 item 6 written into the plan file by the implementer; the EDB label-converter SHA change (6f11505d → 4b85c4df) under custody; the Phase 2 encoder stopping the Phase 1 encode; cancelled review gates (Owner speed-up); the E1 A12 GPU-cap mismatch.

## Three weakest claims and priority experiments

1. **“Remote periodic context is useful.”** W1b′ currently establishes only splice-context sensitivity. Run the seam-fixed × remote-phase/regularity crossover. This is the highest-priority construct-validity experiment.
2. **“Residual removal causes masking.”** E1's contract-dependent sign reversal indicates representation–geometry interaction. Run the existing-token preprocessing factorial, then patch-level nearest-neighbor/readout tracing before making a residual-specific mediation claim.
3. **“The key-block effect isolates a direct attention route with little cost.”** The current quantity is intervention-specific, controls are not position-matched, and the random baseline has one seed. Add spatially matched controls, release group/control-level outputs, and replicate the random initialization. Continue to describe current evidence as a total pipeline effect.

Practical utility is a separate unanswered question, not a substitute for these attribution tests: W2-Q/W2-R, Stage 7, GEO, and EDB outcomes should be added only under their frozen contracts and disclosed validation status.

## References

[^l1]: `stage6/agents/S6_W1/S6_W1_REPORT.md:39-53,73-101`; JSON: `stage6/agents/S6_W1/results/S6_A4_render_audit.json`, `q1_spike_truncation`; `S6_W1_scores_analysis.json`, `results.pcw_k3.w1a`.
[^l1b]: `stage5/reviews/S5_REVIEW_R11.md:236-256`; JSON: `stage5/agents/S5_P5/results_final/p_ref_a_evaluation.json`, `H5a_E1F` and `common_anchor_slots`.
[^l2]: `stage5/reviews/S5_REVIEW_R11.md:23-65`; `stage6/STAGE6_LOG.md:119-124`; JSON: `stage6/agents/S6_E1/results/S6_E1_W1bp_precount.json`, `groups[*].primary`, `pixel_check_pass`, `material_class`; `S6_E1_scores_analysis.json`, `analysis.pipeline.a.w1bp.primary.groups`.
[^l3]: `stage5/reviews/S5_REVIEW_R11.md:67-133`; `stage6/STAGE6_LOG.md:125-129`; JSON: `stage6/agents/S6_E1/results/S6_E1_scores_analysis.json`, `paired_contrasts.{pipeline,attribution}.w1a.residual_main_effect` and `nearest_reference_identity_w1a`.
[^l4]: `stage5/reviews/S5_REVIEW_R11.md:135-180`; corrected JSON: `stage6/agents/S6_E1/results/S6_E1_keyblock_target_fixed.json`, `backbones.*.conditions.KB_TARGET.versions.query_only.report.specific_reduction`.
[^l5]: `stage5/STAGE5_LOG.md:66-83,94-108`; `stage6/STAGE6_LOG.md:14-30`; `stage5/agents/S5_P5/results_final/p5_dev_decision.json`, `decision`; `stage6/agents/S6_W3/results/S6_W3_scores_analysis.json`, `paired_primary_comparisons`.
[^l6]: `stage6/STAGE6_LOG.md:66-69,119-137`; `stage5/STAGE5_LOG.md:101-112`; `stage5/reviews/S5_REVIEW_R11.md:408-422`.

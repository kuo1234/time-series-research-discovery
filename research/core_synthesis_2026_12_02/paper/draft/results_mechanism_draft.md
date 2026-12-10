# Results: Controlled Evidence-Path Effects

## Summary

In the tested semi-synthetic settings, two score pathways were independently manipulable: co-window query context increased scores at normal target locations, while similar anomaly copies in the reference bank reduced scores for weak targets. A separate splice probe established sensitivity to context outside a pixel-identical scored patch, but did not isolate useful remote periodic context from seam-mediated effects. Last-block ablations showed that the apparent residual-related trade-off changed when the PCW geometry was fixed, and a corrected attention-edge intervention had backbone-dependent effects. These findings support a pipeline-level account of temporal evidence attribution, not a single identified natural mechanism.[^r1]

## Query-context inflation and reference-copy masking

In W1a, adding a co-window spike increased the normal-target score by \(\Delta_Q=1.358\) \([1.038,1.737]\) anchor-IQR units. For weak targets, the similar-copy reference intervention reduced scores by \(\Delta_R=-3.770\) \([-4.845,-2.803]\); the dissimilar-event control scored \(2.539\) \([1.665,3.538]\) units higher than the similar-copy condition. These results support query-side score inflation and similarity-specific masking under the tested intervention. They do not establish that these interventions describe naturally occurring events or their frequencies.[^r1]

P-REF independently held the query, legal-reference count, geometry, and PCW state fixed in a 16-group token-space intervention. On PCW-k3, the adjacent-copy contrast DF5−F5 was \(+7.67\) \([5.01,10.63]\), the distributed-copy contrast D5−C5 was \(+8.24\) \([5.47,11.26]\), and all 16 group-level values were in the expected direction. The similar-copy condition was also below the clean-reference condition (F5−A \(=-9.202822\), \([-12.892125,-5.949667]\)). This supports similarity-specific score masking for the tested injected shapes and reference layouts; it is not evidence that all long natural events arise through self-explanation by their copies.[^r2]

The preregistered distance-profile proxies did not jointly establish specificity against normal repetition. For PCW TDR, the F5-versus-E5 contrast was \(+1.27\) \([-1.23,3.32]\); the corresponding \(\Delta R3\) contrast was \(-0.86\) \([-1.73,-0.16]\), in the opposite direction to the intended specificity. These are failures to meet the tested proxy criterion, not evidence that distance profiles can never identify reference contamination.[^r3]

## Natural-event replay (descriptive)

In a separate W1c replay on 24 groups and 340 labeled events, replacing the five nearest PCW references with random-normal references changed scores by a mean of \(+0.004729\); replacing them with other-event references changed scores by \(-0.032992\) over the 334 available replays. These are descriptive, label-informed reference substitutions, not an independently randomized natural-mechanism confirmation. The related event-center comparison is view-level and composition-sensitive; pooled co-event differences are not interpreted as an independent halo estimate.[^r3b]

## Splice-context sensitivity

Under W1b′, paired scoring patches passed the bitwise pixel-equality check, and the selected 13-group primary set yielded \(C_{\text{ctx}}'=+2.529\) \([1.586,3.466]\) and \(C_{\text{ctx}}'-C_{\text{ctx,mask}}'=+2.158\) \([1.378,2.942]\) z units. The seven-group seam-quality subset had same-sign point estimates (\(+1.598\) and \(+1.444\), respectively). These intervals use the R11-reconciled `summary_w1bp` output; an alternate analyzer branch uses a different bootstrap ordering and is not treated as an independent replication. However, the mask left the two splice seams and nearby context in place while replacing other waveform content with each view's own mean. Seam-local raw-patch kNN AUC was approximately .90 in the primary set. The warranted conclusion is therefore: in the selected artificial splices, changing the arrangement outside a pixel-identical scoring patch changed its score, and the mean-filled mask substantially reduced that contrast. The experiment does not separate remote periodic structure, seam discontinuity, or their interaction, and does not show that this sensitivity improves natural anomaly judgments.[^r4]

## Residual ablations interact with PCW geometry

Under the pipeline contract, the standard model (a) had normal \(\Delta_Q=+1.358\) \([1.039,1.727]\), weak-target \(\Delta_R=-3.770\) \([-4.833,-2.798]\), and \(C_{\text{ctx}}'=+2.529\) \([1.586,3.466]\). Removing the last-block residual while retaining the FFN (b) yielded \(+0.841\) \([0.495,1.212]\), \(-8.804\) \([-11.547,-6.288]\), and \(+0.507\) \([0.334,0.661]\), respectively. Removing both residual and FFN (d) yielded \(+0.743\) \([0.525,0.985]\), \(-9.809\) \([-12.469,-7.349]\), and \(+0.523\) \([0.328,0.741]\). The FFN-only ablation (c) and q-q-only variant (f) remained closer to a on these pipeline-scale contrasts; the paper-faithful q-q variant (e) was intermediate. All estimates are descriptive and are expressed in each variant's own anchor-IQR scale.[^r5]

The key qualification is the residual main effect for weak-target \(\Delta_R\) on the raw score scale. With each variant's own PCW state, \(E_R=-0.04156698\) \([-0.05307528,-0.03008222]\); with the standard variant's PCW state fixed, \(E_R=+0.01566345\) \([0.01213497,0.01952172]\), with a positive paired effect in all 40 groups. Thus, the measured trade-off is an interaction between representation changes and downstream centering/whitening/neighbor geometry, not an effect attributable to residual removal alone. Neither contract is a neutral ground truth; both are needed to describe the result.[^r6]

## Corrected key-block results

For corrected query-only `KB_TARGET`, the spike-edge intervention had positive control-adjusted specific reduction for normal and weak \(\Delta_Q\) in the tested CLIP and DINOv1 checkpoints: CLIP \(0.387866\) \([0.289222,0.502083]\) and \(0.489050\) \([0.299302,0.665193]\); DINOv1 \(0.293342\) \([0.135744,0.437324]\) and \(0.419442\) \([0.200522,0.638529]\). For the single tested random-ViT initialization (seed 13), the corresponding values were \(-0.036814\) \([-0.717709,0.225294]\) and \(-0.460367\) \([-2.912572,0.117194]\), with intervals including zero. The supported statement is that deleting scored-query-to-spike-key edges reduced \(\Delta_Q\) more than the tested equal-column controls for the two pretrained checkpoints; the same intervention did not establish a specific reduction for the single random initialization.[^r7]

The surviving score difference after edge deletion is compatible with remaining paths, including paths through other tokens, but the intervention re-normalizes attention and changes downstream inputs. The reported specific reduction is consequently a total effect of a particular deletion intervention—not a direct share of natural attention, an additive direct/indirect decomposition, or evidence that the remainder is a fixed percentage mediated indirectly. The CLIP weak-target \(\Delta_R\) contrast also does not establish a no-harm or non-inferiority result.[^r7]

## Backbone comparison and practical model outcome

In W3's native-reference pipeline contract, the CLIP-minus-DINOv1 difference in AP was \(-0.0101159435\) \([-0.0645021748,0.0467664541]\) and in candidate recall at 1% was \(-0.0148481044\) \([-0.0671104019,0.0282201596]\); both intervals included zero. The VUS-PR difference was \(+0.0468265653\) \([0.0061833831,0.0950626007]\). CLIP exceeded the within-group random-ViT ensemble in AP (\(+0.3458385114\) \([0.2371898874,0.4480222436]\)), recall (\(+0.2750218312\) \([0.1766528992,0.3825484637]\)), and VUS-PR (\(+0.4259014700\) \([0.2985081399,0.5488328364]\)). This supports value for the tested pretrained visual pipelines relative to random ViT and raw baselines; it does not establish a CLIP-specific or language-alignment-specific advantage, or equivalence to DINOv1 on metrics whose intervals include zero.[^r8]

The Stage 5 learned-readout branch did not yield a selected model: despite an exposed development-pool EGR-RR versus PCW-x30 VUS-PR difference of \(+.0996\), the preregistered incremental comparisons did not pass and the decision was STOP. This does not show that supervised readouts are generally ineffective; it does mean that this result cannot be used as evidence of a validated practical repair for masking.[^r9]

## Results not yet available

- **W2-R:** [PLACEHOLDER — insert only after a stable, audited report and result JSON are available.]
- **W2-Q:** [PLACEHOLDER — insert only after a stable, audited report and result JSON are available.]
- **Stage 7 candidate evaluation:** [PLACEHOLDER — candidate ranking and locked metrics are not available at this draft cutoff.]
- **GEO:** [PLACEHOLDER — no stable result is available at this draft cutoff.]
- **EDB transfer:** [PLACEHOLDER — no model-performance result or authorized unseal result is available at this draft cutoff.]

## References

[^r1]: `stage6/agents/S6_W1/S6_W1_REPORT.md:73-92`; JSON: `stage6/agents/S6_W1/results/S6_W1_scores_analysis.json`, `results.pcw_k3.w1a.targets.normal.delta_q`, `results.pcw_k3.w1a.targets.weak.delta_r`, `results.pcw_k3.w1a.targets.weak.df_minus_r1`. Values are reported in the source as group-bootstrap estimates and 95% CIs.
[^r2]: `stage5/STAGE5_LOG.md:78-80`; JSON: `stage5/agents/S5_P5/results_final/p_ref_a_evaluation.json`, `H5a_E1F["PCW_k3/adjacent_long_event"]`, `H5a_E1F["PCW_k3/similarity_specific_distributed"]`, and `H5a_E1F["PCW_k3/adjacent_long_event"].F5_minus_A`. The 16/16 direction is the source's group-level summary.
[^r3]: `stage5/STAGE5_LOG.md:94-100`; JSON: `stage5/agents/S5_P5/results_final/p_ref_a_evaluation.json`, `H5b_standardized_proxies["TDR_PCW/F5_vs_E5_A0"]` and `H5b_standardized_proxies["delta_R3_PCW/F5_vs_E5_A0"]`.
[^r3b]: `stage6/agents/S6_W1/S6_W1_REPORT.md:182-216`; JSON: `stage6/agents/S6_W1/results/S6_W1c_scores_analysis.json`, `status`, `group_count`, `analysis.operation_ii.events[*].normal_delta`, and `analysis.operation_ii.events[*].other_event_delta`.
[^r4]: `stage6/STAGE6_LOG.md:119-124`; `stage5/reviews/S5_REVIEW_R11.md:31-65`; JSON: `stage6/agents/S6_E1/results/S6_E1_scores_analysis.json`, `analysis.pipeline.a.summary_w1bp` and `analysis.pipeline.a.w1bp.primary.groups`; seam AUCs: `stage6/agents/S6_E1/S6_E1_REPORT.md:249-254`.
[^r5]: `stage6/agents/S6_E1/S6_E1_REPORT.md:255-286`; JSON: `stage6/agents/S6_E1/results/S6_E1_scores_analysis.json`, `analysis.pipeline.{a,b,c,d,e,f}.w1a.targets.{normal,weak}` and `analysis.pipeline.{a,b,c,d,e,f}.summary_w1bp`.
[^r6]: `stage6/STAGE6_LOG.md:125-129`; `stage5/reviews/S5_REVIEW_R11.md:86-108`; JSON: `stage6/agents/S6_E1/results/S6_E1_scores_analysis.json`, `paired_contrasts.pipeline.w1a.residual_main_effect.weak_dr.raw` and `paired_contrasts.attribution.w1a.residual_main_effect.weak_dr.raw`.
[^r7]: `stage6/STAGE6_LOG.md:130-134`; `stage5/reviews/S5_REVIEW_R11.md:145-180`; corrected JSON: `stage6/agents/S6_E1/results/S6_E1_keyblock_target_fixed.json`, `backbones.{clip,dino_v1,random_vit_seed20261213}.conditions.KB_TARGET.versions.query_only.report.specific_reduction.{normal_dq,weak_dq}`. CLIP \(\Delta R\) limitation: `specific_reduction.weak_dr`.
[^r8]: `stage6/STAGE6_LOG.md:14-30`; `stage5/reviews/S5_REVIEW_R11.md:182-192`; JSON: `stage6/agents/S6_W3/results/S6_W3_scores_analysis.json`, `paired_primary_comparisons.native_reference_pipeline.{dino,random_vit}.{average_precision,candidate_recall_1pct,vus_pr}`. Intervals are group-bootstrap 95% CIs.
[^r9]: `stage5/STAGE5_LOG.md:66-83,101-108`; `stage5/agents/S5_P5/results_final/p5_development_report.md`, `G1.EGR-RR.overall.difference` and `RR_selection_DA`; JSON decision: `stage5/agents/S5_P5/results_final/p5_dev_decision.json`, `decision`.

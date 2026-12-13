# Methods: Controlled Temporal-Evidence Probes

## P-REF: fixed-query reference intervention

P-REF tests whether similar anomaly copies can depress a self-reference score when the query, query geometry, reference count, and rendering calibration are held fixed. The probe uses 16 source groups from the exposed DEV-A UCR-linked collection. Each group contributes a label-checked clean interval of 1,740 points. Twenty-two reference slots begin at 0, 60, …, 1,260; the query begins at 1,500, so all reference slots are non-overlapping with it. The PCW state and rendering parameters are estimated from clean material and held fixed across interventions.[^p1]

The query contains one of three injected shapes in points 90–150: a one-point \(+6\sigma\) spike, a 60-point \(+3\sigma\) level shift, or a 60-point local-frequency change. The reference conditions place either similar copies or dissimilar anomalies in fixed slots; adjacent-copy and distributed-copy contrasts are analyzed separately. Reference windows are rendered independently, so these are token-space/reference-bank interventions rather than physically continuous synthetic sequences. The primary reported scale is the preregistered E1-F fixed-A z scale.[^p1]

## W1a: query context × reference-copy factorial probe

W1a uses 40 clean-background source groups: the selected UCR groups and a source-family-stratified MULTI sample. Each source contributes a label-checked clean interval of 1,740 points. A query contains either a normal target or a weak target (a 30-point, \(1\sigma\) level shift) near its center. Query context \(Q\) adds or removes a \(+6\sigma\) co-window spike 40–80 points from the target. Reference condition \(R\) adds or removes similar target copies in adjacent slots 8–12; a dissimilar-event condition supplies the matched identity control. The two query-context conditions share the same reference token bank, and the two reference conditions share the same query construction.[^p2]

For each target class, we calculate \(\Delta_Q=C-A\), \(\Delta_R=B-A\), and \(I=D-C-B+A\). For the weak target, \(DF-R1\) contrasts the dissimilar-event and similar-copy reference conditions. The primary method is frozen CLIP with PCW-k3 and P-only readout. This design estimates effects of the specified manipulations in the chosen semi-synthetic setting; it does not estimate their natural prevalence.[^p2]

## W1b′: pixel-supported splice-context sensitivity

W1b′ was designed to make the scored patch's input pixels identical across two splice contexts. The donor interval is \([80,160)\), crossfades are placed at \([80,84)\) and \([156,160)\), and the scoring interval is \([104,136)\). The encoder's P-only interpolation over this interval uses only columns 6–8; their pixel support \([96,144)\) is checked bitwise for equality across paired inputs. Period eligibility requires an interior local ACF maximum \(P\) with \(30<P<240\), \(ACF(P)\geq.5\), and non-positive half-period ACF. The main subset also passes rendering checks. This was a feasibility-adjusted subset: after the pre-score count left only seven groups under the earlier seam-quality restriction, the primary subset was set to the 13 groups passing the period, pixel, and rendering conditions; seven seam-quality groups are retained as a sensitivity subset.[^p3]

The balanced contrast \(C_{\text{ctx}}'\) compares compatible and incompatible splice contexts for the same local donor. A mask comparison replaces content outside \([60,180)\) with each view's own mean; this retains the splice seams and nearby context. A local detector over the pixel-identical \([96,144)\) support serves as a construction sanity check, while separate seam detectors quantify seam cues. Because the mask changes distant waveform content, boundaries, and the view's relation to the reference distribution together, the contrast is named *splice-context sensitivity*, not a clean effect of useful remote periodic context.[^p3]

## E1: last-block component and preprocessing-contract comparison

E1 reuses W1a and W1b′ inputs and changes only the final encoder block. Variant a is standard CLIP. Variant b removes the residual while retaining the feed-forward network (FFN); c retains the residual and removes the FFN; d removes both and is called a *ClearCLIP-style partial last-block ablation*, not the full ClearCLIP method. Variant e implements the paper-faithful q-q affinity with residual and FFN removed; f changes only the affinity to q-q while retaining residual and FFN. An additional projected-output variant is sensitivity-only. The first eleven blocks remain unchanged.[^p4]

We report each variant under both PCW contracts defined in `methods_pipeline.md`. A residual main effect for an outcome \(Y\) is \(E_R=\frac{1}{2}\{(b-a)+(d-c)\}\), calculated on paired group-level contrasts. E1 is descriptive and does not select a “winning” variant or test a deployment method.[^p4]

## Key-block intervention

The corrected `KB_TARGET` intervention blocks attention edges from scored patch-query columns 6–8 to the co-window spike columns at all twelve blocks; it does not block CLS edges or other patch queries. The primary comparison is against eight reproducible random column sets matched for column count and excluding the spike and scored columns. “Specific reduction” is the spike-block reduction minus the mean control-block reduction. Query-only scoring masks queries but leaves references unmasked; a symmetric query-and-reference version is reported descriptively. `KB_S2_ALL`, where scored-column tokens are unchanged by construction, is only a sanity check. These diagnostics are read from the corrected `S6_E1_keyblock_target_fixed.json`, not the older same-named result in the main analysis JSON.[^p5]

Because attention masking changes the softmax normalization and downstream representations, the difference is the total effect of this particular edge-deletion intervention on the scoring pipeline. It is not a natural direct/indirect decomposition of the unmodified network.

## W3: representation comparison

W3 evaluates 30 additional source groups with both positive and negative labels under two frozen zero-shot contracts. Visual methods use the same window/reference support and independently fitted PCW states; the primary comparisons are CLIP minus DINOv1, CLIP minus a within-group average of random-ViT seeds, and CLIP minus raw features. In the native-reference contract the visual score uses PCW-x30; in the common contract it uses PCW-k3. Candidate recall at a fixed 1% candidate budget is the primary candidate-retrieval summary; AP and VUS-PR are complementary descriptive metrics. Random seed scores are averaged within group before metric calculation, not treated as additional source groups.[^p6]

## References

[^p1]: `stage5/PREREG_S5_P5.md:151-175`; result/scale details: `stage5/agents/S5_P5/results_final/p_ref_a_evaluation.json`, `H5a_E1F`, `H5b_standardized_proxies`, and `primary_scale`.
[^p2]: `stage6/STAGE6_PLAN_DRAFT.md:85-101`; sample details and score estimates: `stage6/agents/S6_W1/S6_W1_REPORT.md:73-101`; JSON fields `results.pcw_k3.w1a.targets.{normal,weak}.{delta_q,delta_r,df_minus_r1}` in `stage6/agents/S6_W1/results/S6_W1_scores_analysis.json`.
[^p3]: `stage6/STAGE6_PLAN_DRAFT.md:377-389,431-437,452`; `stage6/agents/S6_E1/S6_E1_REPORT.md:91-111,230-254`; R11 interpretation: `stage6/STAGE6_LOG.md:119-124`; JSON `analysis.pipeline.a.summary_w1bp`, `analysis.pipeline.a.w1bp.primary.groups`, and `analysis.pipeline.a.w1bp.seam_sensitivity.primary.groups` in `stage6/agents/S6_E1/results/S6_E1_scores_analysis.json`.
[^p4]: `stage6/agents/S6_E1/S6_E1_REPORT.md:136-163,255-286`; exact results: `stage6/agents/S6_E1/results/S6_E1_result_tables.md:253-353`; JSON `analysis.{pipeline,attribution}.{a…f}` and `paired_contrasts.{pipeline,attribution}.w1a.residual_main_effect` in `stage6/agents/S6_E1/results/S6_E1_scores_analysis.json`.
[^p5]: `stage6/agents/S6_E1/S6_E1_REPORT.md:10-16,326-351`; corrected values: `stage6/agents/S6_E1/results/S6_E1_keyblock_target_fixed.json`, `backbones.{clip,dino_v1,random_vit_seed20261213}.conditions.KB_TARGET.versions.query_only.report.specific_reduction`.
[^p6]: `stage6/agents/S6_W0/S6_ANALYSIS_CONTRACT.md:89-123`; `stage6/agents/S6_W3/results/S6_W3_scores_analysis.json`, `contract` and `paired_primary_comparisons`.

# Methods: ViT4TS Scoring Pipeline and Evaluation Contracts

## Scope and terminology

This draft studies how temporal evidence can enter a frozen ViT4TS-style anomaly score through (i) context within a query window and (ii) the self-reference bank used to score that query. The experiments below are controlled attribution probes that motivate and analyze the method; the proposed method (ViT4TS++) is described in `methods_vit4ts_pp.md`. We distinguish a *pipeline effect*—the total change in the scored output after an intervention—from a claim about a natural, additive share of the model's internal computation.

Unless noted otherwise, “group” refers to the source-group unit used for sampling and uncertainty estimation. It is not proof of patient-, device-, or signal-lineage independence. Results from already inspected development collections are exploratory rather than independent external confirmation.[^m1]

## Frozen visual scoring pipeline

Each univariate series is rendered as overlapping line-plot windows and encoded by the frozen CLIP ViT-B/16-plus-240 visual encoder. A window has 240 temporal points; the renderer produces a 15 × 15 patch grid, and the primary representation is the layer-12, 896-dimensional patch token. The primary point readout is the Stage 4 P-only readout followed by temporal stitching. No encoder or readout is trained for these zero-shot comparisons.[^m2]

We compare raw token geometry with position-centered, whitened token geometry (PCW). For a sequence with window tokens \(z_{w,p}\), where \(w\) indexes windows and \(p\) patch position, PCW subtracts a per-position mean and applies a shrinkage ZCA transform:

\[
\tilde z_{w,p}=z_{w,p}-\bar z_p,\qquad
\Sigma_s=0.9\Sigma+0.1\,\mathrm{tr}(\Sigma)/896\,I,\qquad
u_{w,p}=\Sigma_s^{-1/2}(\tilde z_{w,p}-\mu).
\]

For each query patch, the reference-window distance is the minimum cosine distance over patch positions in that reference window; query and reference windows with temporal start points less than 240 points apart are excluded from one another. PCW-k3 uses the third-smallest legal reference-window distance. PCW-x30 instead averages the smallest \(\lceil .30m\rceil\) legal reference distances, where \(m\) is the number of legal references. Patch scores are mapped through the existing readout and stitched to point scores. These operators are reported as complete pipelines: whitening, L2 normalization, neighbor selection, readout, and stitching are not independently identified by a change in the final score.[^m2]

Metric names and evaluation contracts are kept separate. The controlled probes use the probe-specific P-only scoring pipeline and source-group bootstrap. In the W3 whole-series comparison, the native-reference contract uses representation-specific PCW-x30 and P-only readout for visual backbones; the common zero-shot contract uses shared window and legal-reference rules with PCW-k3 and P-only readout for visual representations. Raw baselines differ by contract: the common contract uses a fixed 1 × 15 set of 24-value-per-column features with PCW-k3, while the native contract uses a z-normalized Matrix Profile. VUS-PR uses the fixed Stage 4 window setting. These estimates should not be interchanged with lab-window evaluations or sklearn average precision (AP).[^m3]

## Scale, estimation, and inference

For the W1 and E1 probes, effects are reported both on the raw score scale and, where specified, in units of the clean A-arm anchor IQR with a method-specific \(\epsilon_M\) floor. This standardized quantity is denoted \(z\); it is not a conventional standard-deviation effect size. Group-level bootstrap intervals use 10,000 resamples. W1's preregistered “established” rule requires the confidence interval to exclude zero, the point estimate to have the expected sign, and \(|z|\geq0.25\); this is an operational pilot threshold, not a general minimum important effect. The W1 routing tests use intersection tests and Holm adjustment as specified in the frozen plan. W3 comparisons are descriptive and do not receive multiplicity adjustment.[^m4]

## Evidence path decomposition

We use \(Q\) for query-side context and \(R\) for reference-bank composition. For W1a, \(\Delta_Q=C-A\) compares a query with versus without a co-window spike while holding its reference bank fixed. \(\Delta_R=B-A\) compares a similar-copy reference bank with a clean bank at fixed query; \(DF-R1\) compares a dissimilar-event reference bank with the similar-copy bank. The factorial interaction is \(I=D-C-B+A\). These are score contrasts under the tested intervention and geometry, not natural indirect/direct effects.

In E1, we also separate two PCW contracts. Under the *pipeline contract*, each encoder variant refits PCW from its own clean reference tokens. Under the *attribution contract*, all variants use the standard CLIP (variant a) PCW state. The latter is a fixed-preprocessing comparison, not an unbiased “representation-only” truth: applying a transform fitted to a different representation can itself distort distances. Both contracts are therefore reported side by side.[^m5]

## References

[^m1]: `paper/CLAIMS_LEDGER.md:12,31,44-50`; adaptive-process qualification: `stage6/STAGE6_LOG.md:66-69,119-137`.
[^m2]: `stage4/STAGE4_REPORT.md:103-107,117`; PCW definition and reference rule: `stage4/STAGE4_REPORT.md:105-107`; probe pipeline details and token shape: `stage6/agents/S6_E1/S6_E1_REPORT.md:34-43,156-181`.
[^m3]: `stage6/agents/S6_W0/S6_ANALYSIS_CONTRACT.md:89-123`; W3 result contract and bootstrap fields: `stage6/agents/S6_W3/results/S6_W3_scores_analysis.json`, `contract` and `paired_primary_comparisons`.
[^m4]: `stage6/STAGE6_PLAN_DRAFT.md:48-53,133-148`; W1 group bootstrap values: `stage6/agents/S6_W1/S6_W1_REPORT.md:73-92`; E1 bootstrap and scales: `stage6/agents/S6_E1/S6_E1_REPORT.md:213-228`.
[^m5]: `stage6/agents/S6_E1/S6_E1_REPORT.md:156-181`; `stage6/agents/S6_E1/results/S6_E1_scores_analysis.json`, `contract`, `paired_contrasts.pipeline`, and `paired_contrasts.attribution`.

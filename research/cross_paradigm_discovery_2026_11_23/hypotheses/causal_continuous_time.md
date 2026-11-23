# Causal structure under irregular sampling: bounded candidate card

- **Date:** 2026-11-23
- **Status:** `HYPOTHESIS_NEEDS_PRIOR_ART_AND_DATA_CHECK` · **not method-ready**
- **Scope:** causal / continuous-time TSAD; no experiment or training run performed.

## Failure mode and candidate question

**Proposed failure mode (hypothesis):** in a multivariate stream, a detector may flag a *known, routine exogenous context change* as anomalous when the sensor timestamps are asynchronous or observations are missing. A context change can shift a channel's marginal distribution while leaving its response mechanism invariant; irregular gaps or a context-dependent observation mask can also make ordinary predictive residuals and learned Granger edges appear to change. The target failure is therefore a false alarm on a logged benign context/intervention, while retaining sensitivity to a genuine conditional-mechanism break under the same observation regime.

**Narrow question:** when (if ever) do *available-at-inference* intervention/context metadata plus the recorded timestamp and observation mask let a context-conditioned detector distinguish a benign shift from a mechanism-breaking anomaly better than a time-aware predictive baseline? This is a question about discrimination under a controlled information set, not a proposal to add “causal” and “continuous-time” model names.

**Information source:** sensor values, elapsed time / timestamps, observed-versus-missing mask, and independently logged exogenous context or intervention labels. The labels must be available at scoring time and must describe context, not be derived from anomaly labels. If missingness may depend on unobserved values (unmeasured MNAR), or intervention metadata is absent, this distinction is generally not identifiable from the observed series alone; stop or restrict the claim to prediction.

## Causal claim boundary

Anomaly scoring from conditional prediction error, a Granger graph, or a learned dependence change establishes at most a **predictive association** under its data and model assumptions. It does not by itself identify an intervention effect or causal mechanism. A causal interpretation here would require a justified structural model and assumptions about context assignment, confounding, observation/missingness, and mechanism stability; preferably controlled or independently logged interventions. Otherwise report “context-conditioned predictive residual” and avoid causal/root-cause wording.

## Direct prior-art collisions

The broad mechanism is already occupied. **Do not claim novelty** for detecting anomalies as causal-structure/conditional-mechanism changes, for discovering a graph and scoring local conditional residuals, or for using a continuous-time model on irregular data:

| Collision | Relevant prior art and what it already covers | Boundary for this card |
|---|---|---|
| Causal-mechanism anomaly scoring | Yang, Zhang & Hoi, [*A Causal Approach to Detecting Multivariate Time-series Anomalies and Root Causes*](https://arxiv.org/abs/2206.15033), arXiv:2206.15033 v2 (2022 preprint): defines anomalies relative to regular causal mechanisms, learns structure, and scores instances against local conditional distributions. | Direct collision with generic “causal residual / mechanism-break detector.” The arXiv abstract was checked; full text was not reviewed in this pass. |
| Granger pattern-shift TSAD | Liu et al., [*GCAD: Anomaly Detection in Multivariate Time Series from the Perspective of Granger Causality*](https://doi.org/10.1609/aaai.v39i18.34096), AAAI 2025, 39(18):19041–19049: dynamically estimates Granger relationships and detects anomalies from causal-pattern changes. | Direct collision with a generic learned-graph or Granger-change score. Do not equate Granger prediction with intervention causality. |
| When causal scoring helps | Zhang et al., [*When Does Causality Help in Multivariate Time-Series Anomaly Detection?*](https://arxiv.org/abs/2611.15073), arXiv:2611.15073 v2 (revised 2026-11-19), accepted IEEE-RICAI 2026 (proceedings not yet published on the arXiv record): holds a causality-guided detector fixed while varying graph quality, anomaly type, and evaluation protocol; reports gains when anomalies break conditional structure and sensitivity to graph quality/protocol. | Subsumes a broad “causal scoring helps on structural anomalies” motivation. Abstract/metadata inspected; full text not reviewed here. |
| Context-aware domain adaptation | Lai et al., [*Context-aware Domain Adaptation for Time Series Anomaly Detection*](https://arxiv.org/abs/2304.07453), arXiv preprint (2023): jointly samples/alines context information across domains for TSAD and explicitly motivates negative transfer on diverse/sparse anomalies. | Direct collision for generic context alignment or context-driven reduction of negative transfer; primary arXiv abstract checked. It uses domain-adaptation/context sampling, not the proposed logged-intervention plus irregular-mask mechanism-break test. |
| Reference-conditioned operating regimes | Lan et al., [*Anlu: Enabling In-Context Time Series Anomaly Detection in Foundation Models via Counterfactual Supervision*](https://arxiv.org/abs/2610.06180), arXiv preprint (2026-10-05): makes query scoring depend on reference records representing different normal rules, with counterfactual supervision because a query alone may not reveal the active regime. | Strong direct collision for generic context/reference-conditioned TSAD and benign regime-shift motivation. Abstract/metadata checked; it does not establish the exact logged-intervention, irregular/missing-observation, causal-identification scope proposed here. |
| Sparse / irregular MTSAD | Uray et al., [*Anomaly Detection for Sparse and Irregular Multivariate Time Series with Latent SDEs*](https://arxiv.org/abs/2606.18898), arXiv:2606.18898 v1 (2026-06-17 preprint): directly targets sparse, irregular, partially observed MTSAD with continuous-time Latent SDEs. | Direct collision with “continuous-time modeling fixes irregular TSAD.” The abstract claims six benchmark comparisons; those results were not independently checked. |
| Irregular-time causal discovery | Cheng et al., [*CUTS: Neural Causal Discovery from Irregular Time-Series Data*](https://arxiv.org/abs/2302.07458), ICLR 2023; and Li et al., [*Causal Discovery for Irregularly Time Series with Consistency Guarantees*](https://proceedings.mlr.press/v306/li26cj.html), ICML 2026, PMLR 306:67973–67999. CUTS jointly imputes and fits a Granger graph; ReTimeCausal alternates imputation and graph recovery under irregular sampling / missingness. | Subsumes generic “jointly handle irregularity and causal graph discovery.” Neither citation alone establishes an anomaly-detection contribution. |
| Context / intervention effects in temporal data | Zinat et al., [*Uncovering Causal Relation Shifts in Event Sequences under Out-of-Domain Interventions*](https://arxiv.org/abs/2507.10809), accepted ICANN 2025: models exogenous out-of-domain intervention information and estimates causal relation shifts in event sequences. | Strong collision for bringing exogenous intervention metadata into temporal causal modeling. It is not presented as irregular sensor MTS anomaly detection; the combination is only a possible scope boundary, not established novelty. |

The local shelf also contains relevant causal-discovery work on nonstationarity and temporal structure; its presence is not evidence that a candidate is novel. Context-aware domain adaptation and reference-conditioned TSAD further narrow the regime-shift question. This bounded search is not a systematic review, and the candidate must be checked against the full texts and references of the direct collisions before any novelty claim.

## Candidate prediction and minimum fair comparison

If the target failure is real, then on a **predeclared, known-SCM** test with logged benign context changes, an observed irregular sampling schedule, and fixed structural equations, context-conditioned scoring should lower false alarms on benign changes at a fixed recall for structural-break anomalies versus a context-blind time-aware predictor. On mechanism-break anomalies, it should retain an advantage over marginal-only scores. Gains must survive matched timestamps/masks and a held-out context regime; otherwise the signal may just be the observation process or context label.

Before any learned graph, compare:

1. A marginal / last-value or interpolation baseline and a simple time-aware linear or seasonal predictor (where cadence permits).
2. The same predictor with elapsed time and observation mask, but no context labels.
3. The same predictor with known context labels, still without a causal graph. This is the strongest cheap control for whether the extra information alone explains a gain.
4. A parent-conditioned predictor using a **known** synthetic graph, then a learned-graph version only if that upper-bound comparison is informative.
5. Timestamp/mask-only and context-only scores as nuisance controls.

Primary comparison should report false-alarm rate on benign context changes at a fixed mechanism-break event recall, plus raw point/event precision-recall. Report range-aware VUS as a secondary view; do not rely on point-adjusted F1 alone. Use the same information access, masks, splits, and compute budget across models.

**Falsifiers / stop conditions:** stop the graph/causal branch if the context-conditioned non-graph predictor ties it; the effect disappears after matching/control for timestamps and masks; learned edges are not reproducible across normal-data subsamples; the gain does not transfer to a held-out context; the benign-vs-mechanism distinction is not identifiable under the actual missingness process; or context logs are unavailable at inference. Without a real dataset that jointly exposes timestamps, masks, context/intervention metadata, and anomaly events, a synthetic SCM can test the implementation logic but cannot establish real-world TSAD value or causal validity.

## Existing repository evidence: bounded negative result

PR #81’s CfC/LNN `NO_GO` is **local to its tested representation**: 15 visual-token columns from fixed/equally spaced windows, with no missing observations. The record says that setting does not invoke CfC’s irregular-time rationale, token masking leaks through the ViT encoder, and point information already diluted inside a patch cannot be restored by a column-level sequence model. See [`03_CROSS_LAYER_CANDIDATES.md`, section D](../../crosslayer_transform_review_2026_11_21/03_CROSS_LAYER_CANDIDATES.md#L132-L146) and [`04_ADVERSARIAL_REVIEW.md`, Q3](../../crosslayer_transform_review_2026_11_21/04_ADVERSARIAL_REVIEW.md#L17-L20), from commit `a4b0bd68ad60357913aaf2897db7fa9f42037382`.

This rules out recycling CfC/LNN over those 15 equally spaced ViT tokens as a motivated continuous-time method. It does **not** test nor falsify continuous-time models on genuinely irregular observations, and does not override the Latent SDE / irregular-causal-discovery prior art above. Numeric kNN winning the tested within-window order cases in PR #78 is another bounded warning, not evidence about async streams.

## Local reference folder and reading depth

Local source root supplied by the owner; paths below are relative to it and can be matched to `../literature/local_library_manifest.csv`. Only the listed first-page/abstract-level material was inspected; no full local PDF was reviewed or copied into Git.

| Local-relative path | Reading depth / use |
|---|---|
| `时间序列因果推断/CUTS：从不规则时间序列数据中发现神经因果.pdf` | Cover + abstract / first 2 pages only; identifies ICLR 2023 and joint imputation / neural Granger discovery. |
| `时间序列因果推断/揭示域外干预下事件序列的因果关系变化.pdf` | Cover + abstract / first 2 pages only; intervention metadata and event-sequence causal-relation shifts. |
| `时间序列因果推断/因果先驱：用于时间因果发现的可解释变换器.pdf` | Cover + abstract / first 2 pages only; temporal causal discovery, not anomaly detection. |
| `时间序列因果推断/半平稳时间序列中的因果发现.pdf` | Cover + abstract / first 2 pages only; recurring / alternating mechanisms and nonstationary causal discovery. |

**UNREAD (filename inventory only):** `时间序列因果推断/Kolmogorov-Arnold 时间序列 Granger 因果推断网络.pdf`; `时间序列因果推断/UnCLe：迈向非线性时间系统中可扩展的动态因果发现.pdf`; `时间序列因果推断/从时间序列健康数据中估算个体化治疗效果的视角.pdf`; `时间序列因果推断/从条件平稳时间序列中进行因果发现.pdf`; `时间序列因果推断/利用代理变量从子抽样时间序列中进行因果发现.pdf`; `时间序列因果推断/可扩展时间序列因果发现及近似因果排序.pdf`; `时间序列因果推断/在潜在混杂因素存在下，从时间到同时的迭代因果发现.pdf`; `时间序列因果推断/摊销因果发现：学习从时间序列数据推断因果图.pdf`; `时间序列因果推断/时间序列结构学习的因果排序.pdf`; `时间序列因果推断/检测一对独立时间序列之间隐藏的中介子.pdf`; `时间序列因果推断/用于从短多变量时间序列数据推断定向依赖的大规模非线性Granger因果关系.pdf`; `时间序列因果推断/识别具有潜在混杂因素的总结因果图中的宏观条件独立性和宏观总效应.pdf`; `时间序列因果推断/转化因果关系：基于Transformer的时间因果发现与先验知识整合.pdf`.

## Data and evidence limits / disposition

This pass found no repository evidence confirming an accessible dataset that jointly has irregular timestamps, observation masks, context/intervention logs, and labeled mechanism-break versus benign-context events. Existing evenly sampled benchmarks cannot establish the proposed distinction without a suitable protocol. No data search, experiment, or training was performed for this card.

**Disposition:** retain only as a narrow **test question** about benign logged context changes under irregular/missing observation. Generic causal-mechanism scoring, context-aware domain adaptation, reference-conditioned regime scoring, and continuous-time irregular MTSAD are prior-art occupied. The proposed intersection is not yet shown novel, identifiable, or data-testable. Revisit only after reading full direct-collision papers and confirming a usable labeled or controlled-data source.

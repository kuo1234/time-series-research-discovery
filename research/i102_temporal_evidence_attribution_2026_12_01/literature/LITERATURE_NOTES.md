# Issue #102 — Temporal Evidence Attribution: literature and official-code novelty check

Date: 2026-12-01. Scope: ViT4TS / VLM4TS halo (cross-window interference), overlap aggregation, counterfactual attribution, and image-AD analogues.

How much of each source was read:
- **fulltext**: the method section and the relevant parts were read.
- **code**: the official repository was cloned and inspected.
- **abstract**: only the abstract and/or search-engine excerpts of the text were seen.
- **unavailable**: not verified.

Local working copies (not part of the repository) are in this directory: `VLM4TS/` (commit 8ab8c16), `Time-RCD/`, `VETime/`, `patchcore.txt`, `mma.txt`, `vlm4ts.txt`, `tiling.html`.

---

## 0. TL;DR

1. **Official ViT4TS does not apply per-window min-max rendering.** `preprocess_time_series` runs `scipy.signal.detrend` and then a **global** series min-max. Every window is then drawn with fixed `ylim=(0,1)`. The paper says the same: "same y-axis limits set to [min_t x_t, max_t x_t] for every image".
   - If our Issue #102 pipeline uses per-window min-max, it differs from upstream.
   - Under upstream, the renderer's effect from a strong event is **series-wide** (the global range expands), not ±1 window.
   - A linear detrend fitted across a long level shift also adds a ramp to the whole series.
2. **Official overlap aggregation is a plain mean.** For each window, the code takes the mean of the top 25% of rows in every pixel column (`agg_percent=0.25`). It then takes the **arithmetic mean over all windows covering t**.
   - Defaults in `run_experiment.py`: window 240, stride = 240/4 = 60, so ≤4 windows cover each t.
   - This is followed by linear interpolation to length T and EWMA smoothing (span = 1% of T). The EWMA is causal, so it adds a right-sided tail.
   - Thresholding uses a global `mean + z(1−α)·std` with α = 0.01.
   - A **sliding local threshold already exists in the code**: `sliding=True` (window T/3, step T/10, mean/std or median/MAD). It is off by default.
3. **Context-mixing sources inside a window in upstream ViT4TS:**
   - global self-attention in the CLIP ViT-B/16;
   - multi-scale **2×2 / 3×3 average pooling** of patch tokens, folded back with harmonic aggregation (WinCLIP-style);
   - bilinear upsampling of the 14×14 map.
   - In addition, the memory is the **per-position median over all test windows of the same series**, contaminated windows included, and each patch is matched against **all positions** (cross-patch min).
   - The paper ablates position-aligned matching and reports it is **worse** (−18.8% F1 on YAHOO).
4. **Already covered by prior work (not new):**
   - mean, median, max, min and harmonic (soft-min) overlap aggregation;
   - Gaussian, centre-weighted aggregation by position in the window;
   - local and sliding thresholds;
   - score smoothing and fusion;
   - mask/occlude-and-rescore in general;
   - deleting an event to remove its influence on neighbours (classical "swamping"; MMA's Dynamic Anomaly Filtering);
   - min over left and right context placements;
   - cross-tile consistency of predictions for the same location as a diagnostic of context dependence (tile mismatch).
5. **Gap: nothing found that does this.** No paper found does the following for window/patch-based TSAD without labels: split each timestep's covering-window scores into (a) a component that stays the same in every window covering t, whatever else the window contains, and (b) a component that changes with *which* neighbouring high-score region shares the window. None measures (b) with leave-event-out re-rendering or re-encoding either. The individual building blocks are not new, so novelty risk is **medium**: the novelty has to come from the decomposition and identification design and the halo analysis, not from any single operator.

---

## 1. Per-source findings

### 1.1 VLM4TS / ViT4TS — He, Alnegheimish, Reimherr. AAAI 2026 (Oral); arXiv 2506.06836 v2. Access: fulltext + code

**Paper method (ViT4TS)**
- The series is rendered as clean line plots. Windows have length L_w equal to the image width, stride ⌊L_w/4⌋, and one time tick per pixel column.
- The y-limits are the same for every image: the global [min x, max x].
- Encoder: frozen OpenCLIP ViT-B/16 (LAION-400M).
- Multi-scale embeddings: average pooling of the patch feature map with k ∈ {2, 3}, stride 1.
- Cross-patch comparison: each window's patch embeddings are matched against those of **all other windows**, at every scale. Code: a per-position median memory, then min cosine dissimilarity over all N memory positions.
- Patch scores are mapped back to time and overlapping contributions are averaged into M ∈ R^{P×T}. The score is s(t) = quantile_q(M[:, t]) with q = 0.25.
- Threshold: (1−α) Gaussian quantile of s.
- Evaluation: EWMA, then μ + kσ swept over k for F1-max.
- Ablations: w/o patch-level; w/o cross-patch (position-aligned comparison); w/o column-wise (row-wise comparison); w/o multi-scale.

**Official code (github.com/ZLHe0/VLM4TS, `src/models/vit4ts.py`, `model_utils.py`, `preprocessing/preprocess.py`)**
- `preprocess_time_series`: `detrend`, then **global** min-max to [0, 1]. `plot_params` y_scale = (0, 1) when `standardize=True`. With `standardize=False`, matplotlib autoscaling would effectively give per-window min-max.
- `draw_windowed_images`: windows from `range(0, T−W+1, step)`. A tail shorter than one stride is not covered and is filled by linear extrapolation in `align_anomaly_vector`.
- `build_memory`: tokens of **all test windows** (zero-shot, no clean reference).
- `compute_patch_dissimilarity`: median over windows per patch position, then 0.5·min over all positions of (1 − cos). `row_wise=False` by default.
- `harmonic_aggregation`: folds pooled-window scores back to patches with a harmonic mean (soft-min) over the pooled windows that contain each patch.
- Final map = mean of the three scales; bilinear upsampling to 224×224.
- `stitch_anomaly_maps` (a code/paper discrepancy):
  1. For each window, each column gets the mean of its top `agg_percent` = 25% of rows.
  2. The vectors are **summed and divided by count** across overlapping windows, so the mean is taken *after* the column reduction.
  3. The paper describes the reverse order: average first, then quantile.
- `compute_detection_intervals`: EWMA (span = max(1, 0.01·T)), then global μ + z(1−α)σ (or median/MAD). `sliding=True` gives local thresholds; padding/merge is optional.
- **Coverage of (i)–(iv):** (i) mean only (no median, min, max over windows; harmonic only across pooling scales); (ii) no; (iii) no (memory is per position, but matching is cross-position, and the paper shows position-aligned matching is worse); (iv) sliding threshold present in code (default off).

### 1.2 "Disjoint or Overlapping? Inference Windowing for Reconstruction-Based TSAD" — Coulaud, Akbarinia, Masseglia. arXiv 2606.09874 (Jun 2026). Access: fulltext (HTML v1); code at github.com/GuillaumeCld/DeepTSAD_eval (not inspected)

- An empirical protocol paper. Its only aggregation rule is **mean of per-window squared reconstruction errors over all windows covering t**: s_t = (1/|I_t|) Σ_j e_t^(j).
- The paper compares disjoint (s = w) with overlapping (s = 1) windows and runs a stride sweep. The gain is up to +28% relative AUC-PR on TSB-AD-U-350 for PCA, DLinear, AE, TimesNet and Transformer variants.
- The paper motivates averaging as "reduces sensitivity to the position of the observation within a window". It does **not** analyse what each window position contributes.
- On UCR it adds "semi-strict" and "strict" localization criteria.
- The conclusion asks future work to report "window length, stride, aggregation" and to study aggregation further.
- **Does not** propose min/median/max aggregation, any counterfactual, context exclusion or window-placement attribution, or position-conditioned scoring. It does not discuss halo, false positives near events, or masking. **Coverage:** (i) mean only; (ii) no; (iii) no; (iv) no.

### 1.3 VETime — Yang, Lan, … Zhang. arXiv 2602.16681 (v4 Nov 2026), NeurIPS 2026. Access: abstract + method excerpts (HTML) + code (`Test_TSB.py`, `model/VETime.py`)

- Mechanism: Reversible/Traceable Image Conversion. The image is **not a line plot**: an RGB encoding of raw, trend and residual, folded by period and scaled to 224×224. A frozen MAE ViT feeds Patch-level Temporal Alignment (features re-mapped to the 1D timeline, then self-attention), then Anomaly Window Contrastive Learning and Task-Adaptive Multi-modal Fusion.
- Pre-trained on synthetic data and applied zero-shot with an anomaly head.
- Inference: long series are split into **non-overlapping chunks** of length ≤ `MAX_L` (`split_data`) and the logits are concatenated, so there is **no overlap aggregation**.
- Reports VLM4TS as having "weak timestamp-to-patch mapping".
- **Coverage:** (i) no; (ii) no; (iii) only learned positional embeddings, not position-conditioned calibration; (iv) no. Its relevance is that it is a supervised-pretraining alternative which sidesteps window stitching. It does not address halo.

### 1.4 Time-RCD — Lan et al. ICML 2026 (PMLR 306); arXiv 2509.21190. Access: abstract + HTML excerpts + code

- "**Relative Context Discrepancy**": a Transformer foundation model (patch tokens, any-variate attention) is pre-trained with supervision on synthetic series whose labels depend on context. An anomaly head scores each timestep *relative to the context inside the input window*. Reconstruction serves only as an auxiliary training objective.
- Inference (`time_rcd/_inference.py`): z-normalise, then **non-overlapping padded windows**, default `win_size` = 5000. No overlap aggregation.
- Stated limitation: "the context-relative design can fail when a large inference window contains many anomalous points … may be partially absorbed into the local reference pattern". This is **context contamination causing masking**, the mirror image of our halo.
- **Coverage:** (i) no; (ii) no; (iii) no; (iv) no. Relevant as evidence that context-relative scoring has a known in-window contamination failure.

### 1.5 TimeEval benchmark — Schmidl, Wenig, Papenbrock. PVLDB 15 (2022). Access: abstract (excerpt of the evaluation section)

- When subsequence scores overlap, "we assign the **average** … (**maximum aggregation performed worse**)."
- This is direct prior art that mean vs max overlap aggregation is standard and not new.

### 1.6 UCR evaluation guidelines (ScienceDirect 2026, S2667305326000918). Access: abstract (excerpt)

- Each window score is assigned to the **window centre**, with boundary padding. That is another fixed window-to-point readout convention.

### 1.7 VUS — Paparrizos/Boniol et al. (VLDB J 2025) and TSB-UAD. Access: abstract (excerpt)

- Notes that after sliding-window conversion "every dimension … is equally important. … one abnormal value at the beginning or the end of sliding windows is enough to make the converted point an outlier". That is a statement of the position-in-window smearing effect.
- Their fix is on the **metric side**: a label buffer and a volume over buffer sizes. Affiliation-F1 (Huet et al. KDD 2022) and range-based metrics (Tatbul 2018) likewise tolerate temporal offset. None changes or decomposes the score. Affiliation was **not** re-read here (secondary source only).

### 1.8 Image-AD analogues

**WinCLIP (Jeong et al. CVPR 2023). Access: fulltext (method section)**
- Window features are computed as f(x ⊙ w_ij). Patches outside the window are **masked and dropped**, so the encoder sees only local content: **context exclusion at encoding time**.
- Overlapping window scores at each pixel are combined with a **harmonic mean**, "weighting more on scores towards normality". That is a **soft-min across overlapping windows**.
- ViT4TS borrows the harmonic aggregation, but applies it to average-pooled tokens of the full-image forward pass, not to masked windows. So ViT4TS **lost** WinCLIP's context exclusion.
- **Coverage:** (i) yes (harmonic, soft-min); (ii) partly (masking-based context exclusion, but not attribution); (iii) no; (iv) no.

**PatchCore (Roth et al. CVPR 2022, arXiv 2106.08265). Access: fulltext (pdf)**
- "Locally aware" patch features: 3×3 neighbourhood aggregation (p = 3) of mid-level CNN features. Scores come from kNN to a coreset memory with reweighting.
- The anomaly map is bilinearly upscaled and **Gaussian-smoothed (σ = 4)**.
- This is a deliberate receptive-field "halo" that trades localization for robustness. There is no leave-out attribution.

**AnomalyCLIP (Zhou et al. ICLR 2024). Access: fulltext excerpts; also AnoVL, GlocalCLIP, AF-CLIP**
- CLIP Q-K attention makes patch tokens attend to a few global tokens, which "disrupt the local visual semantics".
- DPAM replaces Q-K with **V-V (or Q-Q / K-K) attention** to make the attention map diagonally prominent and **suppress context mixing**. It improves segmentation.
- AnoVL reports QKV-attention patch tokens at pixel AUROC 19.5 vs V-V multi-layer 86.6 on MVTec.
- This is the closest image analogue to "self-attention context mixing" (our mechanism b2). Their remedy is an architectural change, not attribution.

**ViT registers (Darcet et al. ICLR 2024) and test-time registers (Jiang et al. NeurIPS 2025). Access: abstract + sections**
- High-norm artifact tokens appear in low-information **background** patches of large ViTs, including OpenCLIP. They hold global, not local, information.
- In line plots most patches are blank background, so global information may leak into background patch tokens. This is a plausible amplifier of the halo, **not verified for ViT-B/16**: the paper reports the artifacts mainly for ViT-L and larger.

**Tiling artifacts & feature normalization (Buglakova et al. ICCV 2025, arXiv 2503.19545). Access: fulltext (HTML)**
- Shows that **tile-wise normalization** (input or InstanceNorm) and attention make the theoretical receptive field equal to the **whole tile**, which causes tile-dependent predictions and background "hallucinations".
- Proposes a **tile-mismatch metric**: compare the predictions for the same pixels from two overlapping tiles over the valid overlap (max-dist, median 1 − Dice).
- This is the **closest prior art to the "position/placement consistency" diagnostic**: the same location seen in different tiles should agree, and disagreement measures context dependence. It is applied to segmentation, not anomaly scoring. It is a diagnostic only, with no per-pixel decomposition or leave-event-out.

**nnU-Net / MONAI sliding-window inference. Access: code**
- A **Gaussian importance map** (σ = tile/8) down-weights tile borders when averaging overlapping tiles. That is position-in-window-conditioned aggregation weighting. Not new.

### 1.9 TSAD: neighbour contamination and leave-event-out

**MMA (MLP-Mixer Masked AE; VLDB 2025, pvldb vol 18 p798). Access: fulltext**
- States the problem explicitly: "subsequence anomalies disrupt the reconstruction of neighboring normal regions, resulting in false alarms in these areas."
- **Dynamic Anomaly Filtering (DAF)** at inference:
  1. Flag a window by 3σ on its summed score.
  2. Estimate a single anomalous region from flagged patches (median position, summed length).
  3. **Replace it with reconstructed normal values and re-reconstruct.**
  4. Final scores come from the second pass.
- This is **leave-event-out re-scoring used as a mitigation** (assumes one anomaly per window). It is not presented as attribution or decomposition, and not for vision encoders.
- **Strongest TSAD prior art for (ii).**

**Cao, Ma, Zhu, Ting, "Revisiting streaming AD" (AI Review 2025; SCAR). Access: fulltext**
- Each point is scored against a model built on the preceding w and on the succeeding w points. The final score is **min(S_left, S_right)** "to reduce the false positive cases within a drift period".
- That is a **min over two context placements**: prior art for "evidence must survive under different contexts".

**TimeVQVAE-AD (Lee et al. 2023/24). Access: abstract + excerpts**
- "Explainable sampling" masks segments flagged as anomalous and resamples them with a generative prior (mask rate ≤ 90%). It produces counterfactual normal versions, used for explanation.

**Conditional Attribution for RCA in TSAD (Mishra et al., arXiv 2604.17616, 2026). Access: fulltext (sections)**
- Time-localized counterfactuals: replace segment τ inside the window W_t with kNN-retrieved normal values and set Φ_t(τ) = mean[f(W_t) − f(W_t with segment τ replaced)].
- This **attributes a window score to input time positions** by mask-and-rescore, the same operator as our counterfactual, but aimed at root cause and onset. It does not separate local from context components of an output timestep's score, and does not address overlap.

**Diverse counterfactual explanations for TSAD (Sulem et al., arXiv 2203.11103). Access: abstract + excerpts**
- Perturbs only a suspect sub-window while keeping a context window fixed, to flip the detector.
- Notes that "the context of the anomaly is also key to its detection".

**JoCE (Pattern Recognition 2026). Access: abstract**
- Joint time-feature masking counterfactuals.

**Repair-and-rescore (Applied Sciences 2026, 16(11):5450). Access: abstract + excerpt**
- Marginal counterfactual effect of repairing one variable. Its "faithfulness" is explicitly framework-internal.

**Anomaly attribution with Likelihood Compensation (Idé et al. AAAI 2021) and Black-box anomaly attribution (2305.18440). Access: abstract**
- Input-variable responsibility for regression deviations. Not temporal-context specific.

**Matrix Profile "twin freak" (Keogh et al. tutorials; Yeh et al. 2024 multidim MP). Access: fulltext (slides) / abstract**
- A repeated anomaly masks itself, because each copy is the other's nearest neighbour. The fix is the k-th NN discord, or the left-MP.
- Analogous to ViT4TS's memory being built from contaminated test windows (median), and to our "weak anomaly masked" symptom.

**Masking and swamping (Hadi & Simonoff 1993; Ben-Gal 2005; Rousseeuw & Hubert 2018; NIST handbook). Access: abstract/secondary**
- *Swamping*: "an outlier swamps another observation if the latter can be considered an outlier only under the presence of the first".
- *Masking*: the converse.
- Deletion diagnostics (leave-one-out residuals, forward search) are the classical remedy.
- Our halo is exactly temporal swamping, and the leave-event-out counterfactual is a deletion diagnostic. **The conceptual framing is classical and must be cited.**

**Cross-Range Modeling (Liu et al., Data Sci. Eng. 2026). Access: abstract + excerpt**
- Notes that overlapping windows "introduce the difficulty of score fusion". Proposes architectural cross-window attention, not attribution.

**Anomaly Transformer, TFMAE, DCdetector, and similar.** Not re-read. Their association-discrepancy ideas are context-based scoring, not post-hoc decomposition.

---

## 2. Coverage matrix

Columns: (i) mean/median/min/max/harmonic overlap aggregation; (ii) counterfactual leave-event-out or mask-and-rescore attribution of a score to local vs context evidence; (iii) scoring conditioned on position in the window; (iv) sliding/local threshold.

| Work | (i) | (ii) | (iii) | (iv) |
|---|---|---|---|---|
| ViT4TS paper/code | mean (code); quantile over rows; harmonic only across pooling scales | no | no (position-aligned matching tested and rejected) | code option `sliding=True` |
| Coulaud 2026 | mean only | no | no ("averaging reduces position sensitivity") | no |
| VETime | none (non-overlap chunks) | no | learned positional embedding only | no |
| Time-RCD | none (non-overlap 5k windows) | no | no | no |
| TimeEval 2022 | mean; max worse | no | no | n/a |
| WinCLIP | harmonic = soft-min | context exclusion by masking (not attribution) | no | no |
| PatchCore | Gaussian smoothing | no | no | no |
| AnomalyCLIP / AnoVL | – | architectural suppression of context (V-V) | no | no |
| Buglakova ICCV'25 | Gaussian/centre weighting discussed | tile-consistency diagnostic (no decomposition) | border cropping ("halo") / receptive-field | no |
| nnU-Net/MONAI | Gaussian position-weighted mean | no | **yes (weighting)** | no |
| MMA (DAF) | concat | **leave-event-out re-score as mitigation** | no | no |
| SCAR streaming | **min over left/right context** | implicit (context placement) | no | n/a |
| Cond. Attribution RCA | – | **mask-and-rescore → input time positions** | no | no |
| Masking/swamping lit. | – | **deletion diagnostics (conceptual)** | – | – |
| AE-FAR (TIME 2024) etc. | – | – | – | **sliding μ±kσ threshold** |

**Explicitly NOT new**, and not to be claimed:
- mean, median, min, max, harmonic, quantile or trimmed overlap aggregation;
- Gaussian, centre-weighted or border-cropped stitching;
- EWMA or other smoothing;
- score fusion across scales or views;
- sliding, local or segment-wise thresholds;
- k-NN with k > 1 or robust memory against self-similar anomalies;
- masking or occlusion re-scoring as an operator;
- "replace the detected anomaly and re-score its neighbours" as a mitigation (MMA DAF);
- min over context placements (SCAR);
- cross-tile consistency as an artifact diagnostic (Buglakova);
- V-V attention for patch locality (AnomalyCLIP and others).

---

## 3. Closest prior art to the proposed decomposition, and novelty risk

**The proposal.** Work label-free, from the window-level scores of all windows W_j that cover t. Split the score at t into:
- **(a) position-consistent local evidence**: score mass present in every covering window, regardless of what else the window contains;
- **(b) a context-induced component**: changes systematically with which neighbouring high-score region shares the window.

Component (b) can be identified by (1) natural variation across overlapping placements, and/or (2) counterfactual leave-event-out re-rendering or re-encoding.

Closest prior art, from nearest to farthest:
1. **Buglakova et al. ICCV 2025.** Same-location predictions across overlapping tiles disagree because of tile-wise normalization and attention, and the disagreement is measured as tile mismatch. This shares the core insight: placement-dependent context changes a location's output, and cross-placement comparison exposes it. *Differences:* segmentation; global diagnostic metric only; no per-location decomposition; no event-conditioned attribution; no anomaly-score semantics (halo, masking).
2. **MMA's Dynamic Anomaly Filtering (VLDB 2025).** Detect an event, replace it, re-score the neighbours to remove false alarms. *Differences:* reconstruction models; one event per window assumed; used as a fix and not reported as a decomposed quantity; no cross-placement consistency; nothing about vision rendering or attention.
3. **WinCLIP harmonic aggregation + masked windows; SCAR min(left, right).** Soft-min or min over overlapping or contextual placements, i.e. "keep evidence only if it survives other contexts". *Differences:* fixed aggregators, not an attribution; they do not say *which* context region caused the excess.
4. **Masking/swamping deletion diagnostics.** Classical statistics already defines "outlier only in presence of another" (swamping = halo) and deletion as the test. The concept is old; the temporal, window-encoder instantiation is not covered in what was found.
5. **Conditional-attribution RCA / TimeVQVAE-AD / diverse counterfactuals.** The mask-and-rescore operator applied to window scores. They attribute *to input positions*, not split an *output-timestep* score into local vs context.

**Novelty risk:** medium, and higher if the contribution is framed as an aggregation rule.
- **High risk** if presented as min or soft-min overlap aggregation, leave-out re-scoring, or Gaussian position weighting. These exist.
- **Lower risk** if the contribution is all of the following together:
  - a formal, label-free decomposition s(t) = local(t) + context(t | event set) + readout(t), with identification from overlapping placements, e.g. a per-t model of window scores on "which detected high-score region is co-resident in window j" covariates;
  - a counterfactual protocol that separates the renderer-normalization, attention-mixing and memory-matching pathways in vision TSAD. Examples: replace the event with a normal surrogate and keep the global y-range fixed, vs re-render; V-V vs Q-K attention; memory with vs without event windows;
  - a demonstration that halo false positives and masked weak anomalies are *temporal swamping/masking* caused by these pathways in ViT4TS-style detectors.
- No paper was found that formalizes "halo" for vision TSAD or reports leave-event-out deltas per timestep.
- **Caveat:** web search is not exhaustive, especially for 2026 workshop papers and non-arXiv venues. Re-run targeted searches (e.g. "context-induced anomaly score", "anomaly swamping time series", "cross-window interference") before writing.

**Implications for the Issue #102 design, from the code reading:**
- Fix the renderer to the upstream **global** y-range before attributing to "renderer normalization". Under upstream the renderer effect is series-wide, so a ±240 halo must come from attention/pooling, column aggregation, overlap mean, memory contamination or EWMA.
- Separate the **EWMA span (1% of T)** and **bilinear/top-25% column aggregation** as readout effects (c) before attributing to (b).
- Because memory = median over all windows of the same series, removing the event windows from the memory is itself a counterfactual. It is cheap and should be one arm.
- The V-V attention swap (AnomalyCLIP DPAM) is a ready-made intervention to isolate attention mixing (b2).

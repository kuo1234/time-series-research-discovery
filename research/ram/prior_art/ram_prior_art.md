# RAM (Reliability-aware Memory) — docs-only prior-art audit

Scope: literature/code reading only; no experiments, datasets or GPU. Date of audit: 2026-11-04.
Companion table: `ram_prior_art.csv` (23 rows; column `verified_from` says what was actually read).

**Declared limits.** (1) ReMem, InReaCh, MuSc, MuSc-V2, SoftPatch/SoftPatch+, AnomalyDINO, PatchCore, MMPAD, CleanCon, MeDS and ViT4TS were parsed from PDF text, but several were read only in the sections named in the CSV (abstract/intro/method), not end to end. (2) DAMP, MERLIN/MERLIN++, Series2Graph, NormA/SAND, Sub-KNN, WIRACAD, Online-InReaCh, FUN-AD, VETime and ITF-TAD rest on search snippets or abstracts only — treat their rows as provisional. (3) "No prior work found" statements below are the result of ~8 targeted searches plus reference-list reading and are **not exhaustive**. (4) The MeDS venue (ICML 2026) comes from a citation in another preprint (arXiv 2608.23295), not from MeDS itself. (5) The "twin freak" label for MERLIN comes from a third-party summary.

---

## (i) MuSc Mutual Scoring Mechanism — exact definition

Source: Li et al., ICLR 2024, arXiv 2401.16753, Sec. 3.2 (main text) and App. A.1.1; code `xrli-U/MuSc` (main branch).

For test image I_i, patch m, ViT stage l, aggregation degree r, and every *other* image I_j:

* **Eq. (1)** `a^{m,r}_{i,l}(I_j) = min_n || p^{m,r}_{i,l} − p^{n,r}_{j,l} ||_2` — min over the patches n of I_j of the **L2** distance (not cosine). Scoring vector A = [a(I_1) … a(I_{N−1})].
* **Eq. (2), Interval Average (IA):** `a^{m,r}_{i,l} = (1/K) Σ_{k∈[1,K]} a^{m,r}_{i,l}(I^k)`, where I^k are the images in the **minimum X% value interval** of A and K their number — i.e. the **mean of the smallest X% of the N−1 per-reference scores**. Default **X = 30%** ("we use the minimum 30% anomaly scores", Sec. 4 Implementation Details).
* **Eq. (3):** `a^m_i = (1/L) Σ_l (1/3) Σ_{r∈{1,3,5}} a^{m,r}_{i,l}`; the image classification score is `c_i = max_m a^m_i`.
* **LNAMD (Sec. 3.1):** patch tokens are mean-pooled in r×r neighbourhoods, r ∈ {1,3,5}; the ViT (ViT-L/14-336, 24 layers) is split into L = 4 stages (code `feature_layers: [5,11,17,23]`, `r_list: [1,3,5]`, input 518×518, `configs/musc.yaml`). In the code LNAMD follows PatchCore's unfold-based local aggregation with layer norm (`models/modules/_LNAMD.py`; I read the file but did not line-number it).
* **RsCIN (Sec. 3.3, Eq. 4–6):** graph on last-layer class tokens, W_ij = F_i·F_j; Multi-window Mask Operation keeps the k nearest neighbours; Ĉ = (Σ_k D⁻¹(M_k ⊙ W)C + C)/(K+1). Default window sets {2,3} on MVTec AD and {8,9} on VisA.

Code lines (`models/modules/_MSM.py`, default path `compute_scores_fast`, called from `MSM()` line 57):
* lines 15–17: `Z_ref` = all images except i; `torch.cdist` patch-vs-all-reference-patches, reshaped (patch, N−1, patch), then `min` over the last axis = Eq. (1);
* lines 19–24: `k_max = int((N−1)*topmin_max)` (topmin_max = 0.3), `k_min = int((N−1)*topmin_min)` (0);
* lines 27–30: `topk(..., k_max, largest=False)` (smallest k_max values) then `mean` over references = Eq. (2). The `slow` variant (lines 32–51) is the same computation.
* `models/musc.py` line 211: `MSM(Z=Z, device=..., topmin_min=0, topmin_max=0.3)`; layer mean at line 214, r mean at line 218.

Ablation facts relevant to us (Table 4, MuSc): "30% + min" equals "min" (trivially); **30% + mean** beats plain min on image-AUROC (MVTec AD 97.8 vs 96.8; VisA 92.8 vs 91.0) and on pixel-AUROC (97.3 vs 94.1; 98.7 vs 98.4); plain mean over all references 95.0/89.6; 30% + max 96.0/91.2. So on industrial images a *lower-tail mean* is preferred over both 1-NN and the all-reference mean, while on UCR our k=1 beats k=3 — the sign differs, which supports "best aggregator is regime-dependent" as an honest finding rather than a bug.

Structural differences from our OEWK (k-th order statistic, |i−j|≤3 excluded): MuSc (a) averages the lowest ⌊0.3(N−1)⌋ scores instead of picking the k-th; (b) has no temporal exclusion zone because test images are assumed independent; (c) uses L2 on layer-normed features, ours uses cosine; (d) takes the max over patches for the image score, ours is per-patch/time. MuSc itself says abnormal images unavoidably take part in scoring and addresses this only through IA, not through reference reliability.

Two further MuSc-family facts: **MuSc-V2** (TPAMI 2026 per repo; arXiv 2511.10047) keeps the same MSM/IA (Eq. 7–8) and adds a cross-modal enhancement that multiplies by λ = 1 − std(score list), called a per-patch confidence weight (Eq. 11) — the closest in-family "dispersion = reliability" device, used only for 2D/3D fusion. **ReMem** (below) reports that MuSc suffers "severe contamination by anomalous noise" on VisA (ReMem's claim, not independently checked).

---

## (ii) RAM variants — closest prior art and collision verdicts

Variant labels used throughout (my own, to keep the CSV unambiguous):

* **A-hard:** first pass produces a leave-one-out suspicion score per reference window; suspicious windows are dropped from the reference set; second pass scores queries against the purified references.
* **A-soft:** same first pass, but reference windows get continuous weights in a weighted order statistic / weighted quantile.
* **B:** per-query (or per-series) adaptive order statistic / soft aggregation over references.
* **C:** patch-level reliability, e.g. foreground (ink) occupancy weighting of query and/or reference patches.

| Variant | Closest prior art (read how) | Verdict |
|---|---|---|
| **A-hard** | **ReMem** (CVPR 2026 Findings; fulltext): Top-K lowest-score images form a purified bank, then iterative re-scoring and bank growth until τ% of images are added. **CleanCon** (arXiv 2608.23295; abstract+intro): out-of-bag cross-image support gate admits only low-scoring images. **InReaCh** (ICCV 2023): span/spread filter. MeDS, FUN-AD: training-based variants. | **DIRECT.** The idea "score the pool by mutual scoring, keep the cleanest, rescore" is ReMem's contribution. A window-level version on rendered time series is a transfer, not a new method. No hit found for rendered TS (non-exhaustive). |
| **A-soft** | **SoftPatch / SoftPatch+** (NeurIPS 2022 / Pattern Recognition 2025; fulltext): LOF-based outlier factors stored as soft weights in memory and multiplied into the matched distance (Eq. 8). **NormA/SAND** (TS; snippet): frequency/coverage/centrality weights on reference subsequences. **WIRACAD** (TS, abstract): iterative sample reweighting, trained. | **DIRECT at concept level (SoftPatch), PARTIAL at mechanism level.** Not found: weights from a *transductive leave-one-out first pass on the same unlabeled pool* entering a *weighted order statistic across reference windows*. This gap is real but thin; a reviewer would call it a recombination of SoftPatch weights and MuSc scoring. |
| **B** | **MMPAD / ICDM 2024 MP** (fulltext of 2604.02445): fixed k-th valid NN with exclusion zone ⌊0.5m⌋, k = 5 or 10 (univariate) / 15 (multivariate) tuned on a tuning split, explicitly motivated by recurrent anomalies defeating 1-NN. **MuSc IA** (fixed 30%). **AnomalyDINO batched** (fixed α = 0.1% lowest-quantile mean, motivated by anomalous nearest neighbours). **MuSc-V2 CAE** (λ = 1 − std confidence, fusion only). | **PARTIAL.** Fixed-parameter order statistics with trivial-match exclusion are prior art (our OEWK is attributable to MP/MMPAD + MuSc). Not found: a *label-free per-series or per-query rule that selects k (or X)*, which is exactly the observed regime dependence (UCR k=1, WSD median-type). The gap is real, but the selection rule must work without labels and must beat the best fixed k in a fair protocol; otherwise there is nothing to claim. |
| **C** | **ReMem DPFE** (K-means + PCA foreground mask, object path keeps foreground patches only; fulltext). **AnomalyDINO** zero-shot masking (few-shot pipeline; main text). **InReaCh** patch-level support. | **PARTIAL-to-DIRECT for the concept** (foreground masking of memory is established in image AD). What the rendered-TS setting adds is that foreground occupancy is *exactly computable from the renderer* (ink fraction per patch, no mask estimation). This is a small, cheap, attributable engineering increment; its value is empirical (blank patches have trivial near-zero min-distances that dilute pooled scores). |
| **A + B combined, with exclusion zone** | No single paper found. | **Combination of attributed components.** Acceptable under the owner's stated standard (principled, attributed combinations count) but not a novelty claim. |

Specific cautions drawn from what I read:

1. **Contamination purity ≠ accuracy.** CleanCon reports that the lowest-contamination memory is not the best-performing one and that accuracy keeps improving while contamination rises (abstract-level claim). Dropping references can remove normal-but-rare modes (hurting WSD-type regimes where the best aggregator is median-like). RAM-A-hard must therefore be evaluated against the identity (no-drop) baseline in every regime, not only on synthetic recurrent anomalies.
2. **Masking in the first pass.** For recurrent anomalies, a k=1 first-pass score makes two anomalous windows vouch for each other, so the suspicion score must use a robust statistic (k≥3 or a lower-tail mean) and the temporal exclusion zone; otherwise the first pass fails in exactly the case RAM is meant to fix. This matches the twin-freak literature (MMPAD text; Series2Graph intro; MERLIN secondary summary).
3. **Causal alternative.** DAMP-style left-only references avoid twin-freak masking but cannot flag the first occurrence; stated only from snippets.
4. **Transductive memory with 75%-overlapping windows** (stride < window): neither MuSc, AnomalyDINO nor ReMem has an exclusion zone because their images are independent. This is a genuine domain difference to document, but it is also what Matrix Profile already does (MMPAD exclusion zone ⌊0.5m⌋).

---

## (iii) Which variant has a defensible increment for a master's thesis

Standard: *measurable, reproducible improvement over original ViT4TS; attributed known methods acceptable; novelty not required; scientific validity still blocks.*

Recommendation (ranked), all to be reported with explicit attribution:

1. **B + exclusion zone, as a regime-adaptive order statistic (label-free selection of k/X per series), with MMPAD and MuSc as named baselines.** Defensible because (a) both fixed-k baselines are attributable prior art, (b) your own data already show the best fixed aggregator flips between regimes, so a label-free selector has an observable, falsifiable target, and (c) no prior work I found does this selection for rendered time series. Risk: the selector can fail to beat the best fixed k; the honest outcome would then be "no label-free selector beats median/k=3 on average", which is itself reportable.
2. **A-hard / A-soft as a *transfer* of ReMem/SoftPatch/CleanCon onto window-level mutual scoring, strictly attributed.** Acceptable under the owner's standard only if framed as "known contamination-robust memory applied to ViT4TS Stage 1" and tested against the no-drop baseline. Do not claim the two-pass idea (ReMem DIRECT collision). The one piece that is not in the literature I found is the combination with a temporal exclusion zone and a weighted lower-tail statistic across overlapping windows.
3. **C (ink-occupancy weighting) as a cheap add-on arm**, attributed to ReMem DPFE / AnomalyDINO masking, with the renderer-exact occupancy as the only twist. Low risk, low novelty, likely measurable.

Do **not** frame as novel: two-pass/iterative reference purification (ReMem), LOF-style soft memory weights (SoftPatch), cross-image support filtering (InReaCh/CleanCon), fixed-k NN with exclusion zone (MP/MMPAD), lowest-X% interval average (MuSc), lowest-quantile batched zero-shot statistic (AnomalyDINO).

Full-VLM4TS caveat from project memory: any gain here is Stage 1 only and must not be described as full VLM4TS improvement.

## Verification notes (facts quoted above and their basis)

* MuSc formula, X = 30%, r and stage settings, Table 4 numbers, RsCIN windows: read from the arXiv PDF text; code line numbers from the raw GitHub files (`_MSM.py`, `musc.py`, `musc.yaml`) fetched 2026-11-04.
* ReMem: Eq. 2–3 and K=3, γ=10%, τ-stopping, DPFE routing read from the CVPR Findings PDF; code URL taken from the paper header.
* AnomalyDINO Appendix D: Eq. 5–7, α = 0.1%, read from the arXiv PDF; WACV 2025 acceptance noted in the PDF itself.
* MMPAD: k values, exclusion length and "recurrent anomalies can defeat one-nearest-neighbor" read from arXiv 2604.02445 text.
* Not read in full / snippet-only: see the "Declared limits" paragraph and the `verified_from` column.

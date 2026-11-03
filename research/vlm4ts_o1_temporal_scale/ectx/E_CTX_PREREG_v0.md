# E-CTX — Context leakage in ViT4TS patch tokens (design pre-registration v0)

Status: **DESIGN ONLY — nothing run, no script sealed, 0 encodes, 0 label reads.**
Requested gate: Reviewer design review → sealed protocol + scripts (pushed SHA) → explicit owner authorization → kuo run.
Base: `main` @ 04b9d86 (after PR #51 merge). Upstream code reference: ZLHe0/VLM4TS @ 0be0fc5.

## 0. Why this study (decision record, 2026-11-03)

The owner asked for a direction decision after two external proposals (2026 literature survey with directions
A/B/C, and a LoRA-trained "Context-Disentangled ViT4TS"). Decision recorded here:

| Candidate | Decision | Reason (evidence in repo) |
|---|---|---|
| B. Normality-evidence consistency (another memory scorer) | not pursued | Same family as MuSc MSM / ProCon soft projection; P3 k1/k3 flip is explained by event count (UCR 1 event/series, WSD median 4); no label-free k rule exists. |
| C. Regime-conditioned memory routing | not pursued | No multi-regime read data to test it; precedents COMET (2602.01635) and memory-pollution routing (MAKE 8(7):219), both as cited in the owner's survey and not re-verified here. |
| LoRA / adapter training of the ViT | not pursued now | Removes ViT4TS's training-free premise; adapter/LoRA AD is prior art (AnomalyCLIP, AA-CLIP, AF-CLIP, MoECLIP); synthetic-anomaly artefact risk; no clean real holdout left (data ledger: CONFIRM_BLOCKED). |
| **A. Context-conditional normality — stage-1 diagnostic only** | **this study** | Different mechanism layer (encoder contextualisation) from the layers already closed (decision/merge, memory, Stage 2); falsifiable on synthetic data; links to the paper's own "resolution–context dilemma". |

Research question (re-framed): **How much of ViT4TS's resolution–context dilemma is attention-induced context
leakage rather than resolution?** E-CTX-0 answers only the first, necessary part: *does a normal patch's token and
score change when only distant, pixel-disjoint parts of the same window change?*

## 1. Mechanism facts (code-verified)

1. Renderer (`preprocess.py` L38–49, L179–183; `draw_image.py` L116–120): whole-series detrend + Min-Max, fixed
   `ylim=(0,1)` per window. No per-window rescaling, so a repeated waveform is pixel-identical across windows.
2. Encoder: `open_clip` ViT-B-16-plus-240 (laion400m_e31), 240×240 input, 16-px patches → 15×15 = 225 tokens.
   At w240 one patch column = 16 time steps.
3. `clip_vision.py` L127–132: the image is encoded **once** (`self.model.encode_image(image)`), and the L/M scales
   (kernel 48 px = 3×3 patches, 32 px = 2×2 patches; L33–34) are obtained by **averaging already-contextualised patch
   tokens** ("Obtain multi-scale embeddings via post-processing"). This differs from WinCLIP (arXiv 2303.14814),
   whose window features drop the masked patches *before* the transformer, so each window is encoded without the
   rest of the image. In ViT4TS every token (and every L/M window) has attended to the whole 240-step window.
4. Consequence: ViT4TS has two context paths — the explicit, designed one (L/M pooling radius ≤ 2 patch columns)
   and an implicit, uncontrolled one (12 blocks of global self-attention). E-CTX isolates the implicit one.

## 2. Design (synthetic only)

### 2.1 Data
- Generator: reuse `mm/mm1/mm_gen.py` backgrounds (SEAS P∈{30,40,60,80,100,120}, AR) with a **new base seed
  20261103**; 2 seeds × 7 backgrounds → 14 clean series (T = 1680). Two base windows per series (window
  indices 6 and 18 at w240/s60) → **28 base windows** (cluster unit for all CIs).
- Normalisation: one fixed affine map per series computed from the *clean* series (min/max with a 30 % range margin)
  and applied identically to every counterfactual, so injected values never rescale the window. (Declared deviation
  from upstream whole-series Min-Max; upstream rescaling would change query pixels and is a renderer effect,
  out of scope.)
- Counterfactuals per base window: for each patch column c ∈ {0,…,14}, edit time steps 4–11 of that column only
  (interior, so strokes stay inside c ± 1):
  - SPIKE: 1 point +4 SD; LEVEL: 8 points +2 SD; NOISE: 8 points, iid N(0, 1.5 SD) added;
    PHASE: 8 points replaced by the half-period-shifted seasonal copy (AR: sign flip of de-meaned segment).
  - BENIGN: 8 points replaced by the same positions of an independent clean draw of the same background
    (normal-to-normal context change; defines the noise floor).
  → 15 columns × 5 types = 75 images + 1 clean image per base window → **2,128 images**.
- Memory: median-reference (upstream M0 form) from the 25 clean windows of the same series, per arm.

### 2.2 Pixel-identity gate (hard)
For every counterfactual, compute the set T of patch columns with any pixel difference from the clean image.
A query column q is admissible iff column q is pixel-identical (its 16-px input tokens are bit-identical, since the
patch embedding is a stride-16 convolution). Distance d(q) = min |q − t| over t ∈ T (d ≥ 1 by construction).
Gate fails (stop, amend) if > 1 % of counterfactuals have |T| > 3 or T ⊄ {c−1, c, c+1}.
Determinism check: re-encoding the clean image twice must give max |Δtoken| ≤ 1e-6.

### 2.3 Arms (all frozen, training-free)
| Arm | Token source | Role |
|---|---|---|
| A0 ORIG | upstream `encode_image` tokens (as ViT4TS) | reference; parity-gated vs saved E-ALIGN FIXED on A3 TS2/TS4 (no labels) as in `mm_score.py` |
| A1 MID | residual stream after blocks 6 and 9 (ln_post applied), scored separately | how leakage grows with depth |
| A2a VV | last block uses V–V self-attention (CLIP-Surgery / AnomalyCLIP DPAM form) | standard AD locality fix |
| A2b NA | last block uses K–K attention + 2-D Gaussian neighbourhood bias (NACLIP form; σ fixed from the NACLIP reference implementation at seal time) | locality with neighbourhood |
| A3 WIN | WinCLIP-faithful re-encoding: each query column encoded with only the tokens of the 3-column strip (45 tokens) centred on it | restores the locality ViT4TS's WinCLIP-style windows were meant to have |
| C0 PIX | stride-16 patch-embedding output (no transformer) | sanity: leakage must be exactly 0 |

### 2.4 Metrics (per arm; unit = base window; 95 % cluster bootstrap, 2,000 resamples, seed 20261103)
- P-scale query score s = 0.5·min_r(1 − cos(z_q, m_r)) against the arm's clean memory, averaged over the 15 rows
  of column q. Δs(q) = s(counterfactual) − s(clean).
- Self-signal G(type) = median Δs at the edited column c itself.
- Leakage ratio LR(type, d) = median Δs(d) / G(type) (computed within arm).
- Benign floor B(d) = 95th percentile of |Δs| under BENIGN at distance d.
- Scale-free rates using each arm's own threshold τ = 99th percentile of s over all columns of the 28 clean base
  windows: FAR_ctx(type, d) = fraction of admissible normal query columns with s > τ;
  DET(type) = fraction of edited columns with s > τ.
- Secondary (descriptive): the same Δ on the full upstream pipeline (L/M/P harmonic fusion → time-level score),
  which adds the designed pooling context.

### 2.5 Pre-registered decision rules (A0 ORIG only)
- **H1 leakage exists**: for ≥ 1 anomaly type, median Δs(d ∈ {1,2}) > B(d) *and* LR(d ∈ {1,2}) ≥ 0.10,
  with the bootstrap 95 % CI lower bound of LR > 0.
- **H2 long range** (descriptive): LR(d ≥ 4) ≥ 0.05 for ≥ 1 type.
- **H3 false-alarm relevance**: FAR_ctx(d ≥ 1) − FAR_ctx under BENIGN ≥ 0.05 for ≥ 1 type (CI lower bound > 0).
- Verdicts: **CTX_LEAK_GO** = H1 ∧ H3. **CTX_LEAK_NO_GO** = LR(d ∈ {1,2}) < 0.05 for every type
  (stop E-CTX; the dilemma is then treated as a resolution problem). Otherwise **CTX_LEAK_INCONCLUSIVE**
  (report only; no follow-up without review).
- Locality arms (descriptive labels, no PASS tree): LEAK_REDUCED if FAR_ctx(arm) ≤ 0.5·FAR_ctx(A0) for the types
  where H3 holds *and* DET(arm) ≥ DET(A0) − 0.05; report DET separately for PHASE, the context-dependent type,
  where a locality arm is expected to lose sensitivity (the point-vs-contextual trade-off).
- C0 PIX must give Δs = 0 exactly on admissible columns; otherwise the run is invalid.

### 2.6 Cost estimate (not a budget)
A0/A1 2,128 + 350 memory forwards (one pass with hooks); A2a/A2b re-run only the last block from cached block-11
inputs; A3 ≈ 2,478 × 15 = 37,170 strip forwards of ≤ 45 tokens (edge strips shorter). Roughly 10 k full-forward equivalents, the same order as
MM-D (6,917 encodes, ~8 GPU min). CPU-only smoke first (1 base window, shapes/counts only).

## 3. What E-CTX-0 does not do
- No real-data metric, no label access, no use of the 520 TSB-AD-U non-eval files.
- No claim about w28 vs w240. A contingent stage E-CTX-1 (fixed w240, best locality arm vs A0, with w28 as
  reference) would need its own review and a data decision, because the read-data ledger blocks confirmation.
- No training of any parameter.

## 4. Prior art and novelty boundary
Locality fixes are **not** novel: WinCLIP (input-masked windows), MaskCLIP, CLIP-Surgery, SCLIP (Q–Q + K–K),
ClearCLIP (drop last-block residual + FFN), NACLIP (neighbourhood bias), ResCLIP, AnomalyCLIP DPAM (V–V),
AF-CLIP (notes V–V limits distant attention). On the time-series side, ViTST uses Swin local windows and PaAno
(2602.01359) argues global attention dilutes local dependencies; "What Remains Normal?" (2608.23299) shows context
alteration changes patch features in image AD. Four searches found no measurement of attention-induced context
leakage in rendered-time-series ViT anomaly scoring (not exhaustive). The defensible contribution, if GO, is the
**distance-resolved counterfactual measurement on rendered time series and its link to the point-vs-contextual
trade-off** — not a new operator.

## 5. Backlog note (not part of E-CTX)
Owner question 2026-11-03: feed VLM-deleted FP regions back into ViT memory. Recorded evidence: non-point deletes
are almost always FPs (Mistral 17/17, NIM 12/14, GPT-4o 14/14) but A3 deletes often remove true events (14/17,
16/40), on 12 read series only. A training-free "verified-normal exemplar memory" is the only feasible form
(too few deletes to train). First zero-cost check if ever pursued: how many Stage 1 FPs recur with shapes similar
to deleted ones. Precedents: memory-bank correction (2608.17775), LLM candidate filtering (2503.21833).

# E-CTX — Context effect of self-attention on ViT4TS patch tokens (design pre-registration **v1**)

Status: **DESIGN ONLY — no script sealed, 0 model encodes, 0 label reads, no GPU.** The only thing run was a
model-free CPU render-geometry check (§2.2), which the Reviewer allowed as "無模型的設計算術／圖像幾何推導".
Supersedes v0 (`8c6d2fd`, preserved verbatim as `E_CTX_PREREG_v0.md`). Responds to Reviewer review 5753987198
(PR #53) and Issue #52 comment 6606557248, read together with the owner scope clarification (Issue #52 comment
6606644128). Requested gate: Reviewer re-review. If cleared: seal scripts, then run the CPU structural preflight on
kuo. The capped GPU run needs a separate owner authorisation.

## Change log v0 → v1
| # | Reviewer item | v1 change | Section |
|---|---|---|---|
| 1 | P0-1 direct token metric; row dilution | The primary metric is now direct feature drift D = 1 − cos(z_q, z′_q) per admissible patch. Feature, fixed-memory score and harm are three separate levels. The foreground patch mask is fixed from the clean image before any counterfactual; all-rows is reported as a secondary. | §2.4 |
| 2 | P0-2 cluster unit | The design is now 7 backgrounds × 4 seeds × **1** base window = 28 independent source series = 28 clusters, with a background-stratified series bootstrap. There are only 7 background families, so this is synthetic-design evidence only. | §2.1, §2.6 |
| 3 | P0-3 full frozen preprocessing; model-input gate | Per series, the clean-derived linear detrend coefficients and the clean MinMax-with-margin are frozen. The upstream renderer is unchanged. Pixel identity is checked on the exact model-input tensor, distance comes from the measured diff footprint, and invalid/drop rules plus stop thresholds are defined. | §2.2, §2.7 |
| 4 | P0-4 G≈0, BENIGN, multiplicity, τ | Added: a G > ε evaluability rule, a SHAM no-op control, a phase-preserving BENIGN_RESAMPLE control, one primary estimand (E1) with a gatekept secondary (E2), and a per-series τ from about 2,400 clean FG scores. The v0 thresholds are kept only as descriptive relevance screens. | §2.5, §2.6 |
| 5 | P0-5 effect ≠ harm; no resolution attribution | Separate labels: CONTEXT_EFFECT_OBSERVED, HARMFUL_SPILLOVER_OBSERVED and NO_MATERIAL_CONTEXT_EFFECT_IN_TESTED_SETTING. Beneficial context is reported descriptively (A0 vs C0 detection). Resolution claims are removed. | §2.6, §3 |
| 6 | P1-1 arms | Stage 1 arms are reduced to A0 ORIG, C0 PIX and A1 MID (same forward, descriptive). V–V, NACLIP and the strip arm move to a later, separately reviewed E-CTX-1. | §2.3, §3 |
| 7 | P1-2 A3 naming | The strip arm is renamed `STRIP_APPROX` (not WinCLIP-faithful) and deferred. | §3 |
| 8 | P1-3 cost | Exact encode count, proposed hard caps and a CPU preflight first. This document authorises no GPU. | §2.8 |
| 9 | Precedents / wording | BoundarySupport (2608.23299) is added as the nearest study, with a comparison table. The k1/k3 and LoRA sentences are corrected, and the owner scope clarification is incorporated. | §0, §4 |
| 10 | Factual errors in v0 | Erratum for three v0 statements. | §7 |

## 0. Decision record (revised wording)

Owner scope clarification (2026-11-03):
- A new operator is not a prerequisite. The objective is a measurable, reproducible improvement over the original
  ViT4TS/VLM4TS.
- Attributed known methods and principled combinations of them are acceptable.
- Bounded training (LoRA/adapters) is allowed with proper baselines.
- Scientific-validity problems still block; lack of novelty alone does not.

| Candidate | Status | Reason |
|---|---|---|
| B. another memory scorer | not first | Same family as MuSc MSM / ProCon. The UCR k1>k3 vs WSD k3>k1 pattern is *consistent with an event-count hypothesis (UCR 1 event/series, WSD median 4); not causally isolated*. |
| C. regime-conditioned routing | not first | There is no multi-regime read data to test it on. |
| LoRA / adapter training | **deferred, not excluded** | This is a route decision, not a technical judgement: training needs a target failure mode first. Under the owner clarification, bounded training is a legitimate later candidate. |
| **A. context effect — stage-1 diagnostic** | **this study** | It tests whether a target failure mode (harmful context spillover) exists before any fix is piloted, whether a known locality operator or training. |

Question for E-CTX-0: *In the ViT4TS pipeline at w240, if only a distant, pixel-disjoint part of a window changes,
does a pixel-identical normal patch change in its token (feature effect), its fixed-memory score, or its
false-alarm probability (harm)?* E-CTX-0 does **not** manipulate resolution and makes no claim about the
resolution–context dilemma.

## 1. Mechanism facts (code-verified, upstream ZLHe0/VLM4TS @ 0be0fc5)
1. `preprocess.py` L38–49 applies a whole-series `scipy.signal.detrend` (linear), then Min-Max. L179–183 set
   `y_scale=(0,1)`.
2. `draw_image.py` L111–153 renders a 240×240 px figure at dpi 100: line `'-'` width 1, marker `'*'` size 2,
   black, ticks removed, `subplots_adjust(0..1)`, `margins(0,0)`. The PNG goes to RGB, then `ToTensor` ([0,1], no
   CLIP mean/std). The x-axis maps the 240 window samples onto 240 px (≈1.004 px per step). "16 steps per patch
   column" is therefore an approximation, and distances are taken from measured footprints (§2.2).
3. In `clip_vision.py` L127–132, ViT-B-16-plus-240 (15×15 = 225 tokens) encodes each window image **once**. The
   L/M scales (L33–34: 48/32 px kernels) average tokens that are already contextualised. WinCLIP instead drops
   masked patches before the transformer. Every ViT4TS token has therefore attended to the whole window.

## 2. Design v1 (synthetic only)

### 2.1 Data and clustering
- Backgrounds come from the `mm/mm1/mm_gen.py` generator: SEAS P∈{30,60,40,120,80,100} (sin + 0.3·AR1(0.8)) and
  AR (AR1(0.97)). T = 1680, new base seed 20261103, rng key `[20261103, bg_index, seed]`.
- **7 backgrounds × 4 seeds = 28 source series, with one base window per series (window index 6 at w240/s60).**
  Cluster = source series (28 clusters); strata = background (7). Each series' own 25 clean windows form its memory.
- Edits: for each k ∈ {0,…,14}, the centre is c = a0 + 8 + 16k and the segment is [c−4, c+3] (8 samples). SD is
  the SD of the clean detrended series.
  - SPIKE: +4 SD at c.
  - LEVEL: +2 SD.
  - NOISE: iid N(0, 1.5 SD), clipped to ±3 SD.
  - PHASE: seasonal part sign-flipped (= half-period shift); for AR, reflection about the segment mean.
  - Controls: see §2.5.
- Images per series: 1 clean + 1 SHAM + 15 × (4 anomaly + 1 BENIGN) = 77, so **2,156 rendered images** in total.

### 2.2 Frozen preprocessing contract and model-free geometry check (already run, CPU)
- Per series, the linear trend coefficients (a, b) are fitted on the clean series; they match
  `scipy.signal.detrend` to |Δ| ≤ 1e-9. On the clean detrended series, lo = min − 3.5 SD and hi = max + 4.5 SD.
  Every counterfactual uses y = (x′ − (a + b t) − lo)/(hi − lo), then the upstream `draw_image` with
  `y_scale=(0,1)`, unchanged. This is a controlled intervention, not the production path, which would re-estimate
  detrend and MinMax.
- Geometry check: `preflight_geom/geom_check.py` imports the upstream `draw_image` unchanged. Only ToTensor is
  replaced, by its exact uint8/255 equivalent. It ran with local matplotlib 3.11.2 on 7 backgrounds × seeds 0–1,
  window 6, giving 1,050 counterfactuals. Result file: `preflight_geom/geom_check_result.json`.

| Quantity | Result |
|---|---|
| counterfactuals whose model-input footprint is exactly 1 patch column (= edited column k) | 1,050 / 1,050 (all 5 types) |
| empty footprints / footprints outside k | 0 / 0 |
| values outside [0,1] after the frozen affine map (clipping) | 0 |
| re-render determinism (max abs. diff of model-input tensor) | 0.0 |
| changed patches per counterfactual (median) | SPIKE 6, LEVEL 5, NOISE 6, PHASE 4, BENIGN 3 |
| clean foreground patches per window (median, range) | 96 (91–117) of 225 |

Implication: averaging all 15 rows, as v0 did, would mix about 57 % background patches into every column metric.
The check must be repeated on kuo with the run environment's matplotlib/Pillow, as a hard gate (§2.7).

### 2.3 Arms (stage 1)
| Arm | Tokens | Role |
|---|---|---|
| A0 ORIG | upstream `encode_image` patch tokens, as in ViT4TS | primary; parity gate vs the saved E-ALIGN FIXED maps on A3 TS2/TS4 (no labels), as in `mm_score.py` |
| C0 PIX | stride-16 patch-embedding (`conv1`) output, before any attention | negative control: drift must be 0 on admissible patches |
| A1 MID | residual stream after blocks 6 and 9 (same forward, hooks); memory rebuilt per layer | descriptive depth profile only; no ranking, no decision |

### 2.4 Metrics (three levels, kept separate)
A patch is **admissible** if its 16×16×3 model-input block is bit-identical to the clean image (§2.7). Distance
d = |col − k|, using the measured footprint column. Patch sets: **FG** = patches whose *clean* block has any pixel
< 1.0 (line or marker present), fixed before any counterfactual; ALL = all 225 patches (secondary).
- L1, feature: D = 1 − cos(z_q, z′_q) (L2 ‖z_q − z′_q‖ also reported), for the same patch index in the clean image
  and the CF.
- L2, fixed-memory score: Δs = s(z′_q) − s(z_q), where s = 0.5·min_r(1 − cos(z, m_r)) against the series' clean
  median memory (upstream M0 form, P scale).
- L3, harm:
  - Per-series threshold τ_s = 99th percentile of A0 s over the FG patches of the series' 25 clean windows. As in
    upstream M0, the query window is included. This gives about 2,400 values (about 24 tail points); CF images
    are excluded.
  - FAR = fraction of admissible FG patches with s > τ_s. A pooled-τ variant is reported as a sensitivity check.
- Self-signal G = mean D over the FG patches of the edited column (d = 0), per series, pooled over anomaly types.
- Secondary (descriptive): the same contrasts on the full upstream L/M/P harmonic-fused time-level score.

### 2.5 Controls
- SHAM: the clean series re-rendered through the identical path. Its model input must be bit-identical (gate), and
  its D distribution gives the numerical floor.
- BENIGN_RESAMPLE: same generating process and **same phase**. Only the AR component of the 8 samples is redrawn
  from its own recursion (start state = the preceding sample), with a quadratic-weight rejoin so that the last
  edited sample equals the original; the seasonal component is untouched. It is normal by construction. Its footprint is smaller, though
  (median 3 vs 4–6 changed patches). The contrast therefore measures "anomalous edit beyond natural same-phase
  variation", not an energy-matched change. To show dose dependence, a descriptive regression of D on the
  changed-pixel L1 mass is reported.

### 2.6 Estimands and decision rules (A0 only; everything not listed here is exploratory)
Bootstrap: 10,000 resamples of series within background strata, percentile 95 % CI, seed 20261103. ANOM is the
equal-weight average over the 4 anomaly types at matched (series, k).
- Evaluability: ε = max(1e-4, 10 × the 99th percentile of SHAM D). If G ≤ ε for more than 25 % of series →
  `NOT_EVALUABLE`.
- **E1 (primary, feature).** Δ_feat = mean of [D(ANOM) − D(BENIGN_RESAMPLE)] over k and over admissible FG patches
  with d ∈ {1,2}, computed per series.
  - `CONTEXT_EFFECT_OBSERVED` iff the CI lower bound is > 0 **and** Δ_feat ≥ 0.10 · Ḡ (relevance screen).
  - `NO_MATERIAL_CONTEXT_EFFECT_IN_TESTED_SETTING` iff the CI upper bound is < 0.05 · Ḡ.
  - Otherwise `CONTEXT_EFFECT_INCONCLUSIVE`.
- **E2 (secondary, harm).** Evaluated only if E1 = OBSERVED (fixed-sequence gatekeeping). ΔFAR = mean of
  [FAR(ANOM) − FAR(BENIGN_RESAMPLE)] over k and over admissible FG patches with d ≥ 1, computed per series.
  - `HARMFUL_SPILLOVER_OBSERVED` iff the CI lower bound is > 0 **and** ΔFAR ≥ 0.05 (relevance screen).
  - `NO_HARMFUL_SPILLOVER_DETECTED` iff the CI upper bound is < 0.05.
  - Otherwise `HARM_INCONCLUSIVE`.
- The relevance screens (0.10, 0.05, 0.05) are engineering magnitudes stated in advance; they are not derived
  statistically.
- Descriptive only:
  - per type × d profiles (including d ≥ 4), L2 Δs, ALL rows, A1 depths and the fused time-level score;
  - localisation: the argmax of the time score falls inside the edited column;
  - **beneficial context**: detection rate at the edited column, A0 vs C0, each with its own τ, per type. PHASE is
    the context-dependent type.
- Not claimable from E-CTX-0: any statement about resolution vs attention, a "leakage defect" without E2, or
  generalisation beyond the 7 synthetic background families.

### 2.7 Validity gates and drop rules (sealed with the scripts)
- G-A0: A0 parity on A3 TS2/TS4 vs the saved FIXED maps, max abs. diff ≤ 1e-6 (no labels).
- G-REND: re-run of the §2.2 geometry check on kuo, reproducing the same result table; SHAM must be bit-identical.
- A CF is invalid if it is NULL_EDIT (empty footprint), WIDE_FOOTPRINT (> 1 column, or a column ≠ k) or CLIPPED.
  Invalid CFs are dropped and counted per (background, type). STOP and amend if invalid CFs exceed 5 % overall or
  20 % in any (background, type) cell.
- G-C0: C0 token max abs. diff ≤ 1e-6 on every admissible patch; otherwise `RUN_INVALID`.
- Reported counts: valid pairs per background × type × d, and admissible FG patches per series.

### 2.8 Cost and proposed caps (not an authorisation)
Encodes: 2,100 CF + 28 SHAM + 700 memory windows (28 series × 25; the clean base window is one of them) =
**2,828 image forwards**, covering A0, A1 and C0 together via hooks.
- Proposed hard caps: 3,000 forwards, 30 min wall, 8 GB VRAM, fail-fast on any gate.
- Order: seal → CPU structural preflight on kuo (render, gates, counts; no model metrics) → Reviewer → owner
  authorisation for the GPU run.

## 3. Later stages (not part of E-CTX-0; each needs its own review)
- **E-CTX-1 operator pilot**, only if `HARMFUL_SPILLOVER_OBSERVED`. These known operators are allowed as attributed
  prior-art adaptations under the owner clarification:
  - V–V (CLIP-Surgery / AnomalyCLIP DPAM);
  - NACLIP (WACV 2025), with source-accurate operator parity and a memory rebuild per arm;
  - `STRIP_APPROX` (input-restricted strips). It is not WinCLIP-faithful, because the position-embedding and
    sequence contract change.
- **E-CTX-2 measurable-improvement test** vs the original ViT4TS on real data, with matched simple alternatives.
  It needs a data decision, because the read-data ledger blocks strict confirmation. Bounded LoRA/adapters may be
  considered here.
- If E1 = `NO_MATERIAL_CONTEXT_EFFECT_IN_TESTED_SETTING`, E-CTX stops. The result is not attributed to any other
  mechanism.

## 4. Nearest prior work and claim boundary
| | BoundarySupport / "What Remains Normal?" (arXiv 2608.23299) | E-CTX-0 |
|---|---|---|
| Domain | industrial image AD; frozen DINOv2 + ProCon readout | rendered univariate time series; frozen CLIP ViT-B-16+/240; ViT4TS M0 memory |
| Intervention | pixel-preserved normal patches under altered context | pixel-identical patches; one edited patch column at a measured distance |
| Question | are near-defect / altered-context normal features useful memory candidates? | the distance profile of feature change, and whether it raises false alarms |
| Implication | context alteration moves patch features, so E1 positive is the expected outcome | the informative parts are E2 (harm) and the distance profile |

Locality operators are prior art: WinCLIP, MaskCLIP, CLIP-Surgery, SCLIP, ClearCLIP, NACLIP, ResCLIP, AnomalyCLIP
DPAM and AF-CLIP. On the time-series side, related work is ViTST (Swin local windows) and PaAno (2602.01359). If the
result is positive, the claim type is a time-series-specific diagnostic of a known mechanism (an application
finding), not a new algorithm.

## 5. Backlog (not part of E-CTX)
Unchanged from v0 §5: using VLM-deleted FP regions as verified-normal memory (owner question, 2026-11-03).

## 6. Self-review against the Reviewer's items
| Item | Acceptance answer |
|---|---|
| P0-1 | The primary metric is D = 1−cos (+L2) per matched admissible patch. Score shift and FAR are separate levels. The FG mask comes from the clean image only and is fixed before CFs; ALL rows is secondary. |
| P0-2 | 28 independent source series (1 window each) are the clusters, with 7 background strata. Counts are reported per background × type × d, and the evidence is labelled synthetic-design only. |
| P0-3 | Clean detrend coefficients and the MinMax margin are frozen, and the upstream renderer is unchanged. Bit-identity is checked on the model-input tensor, and distance comes from the measured footprint; drop/stop rules are defined. The local geometry check found 0 invalid CFs out of 1,050; this is re-gated on kuo. |
| P0-4 | ε rule with NOT_EVALUABLE; SHAM plus the phase-preserving BENIGN_RESAMPLE; a single primary E1 plus a gatekept E2; per-series τ from about 2,400 clean FG scores (query included, CFs excluded). The v0 numbers are demoted to relevance screens. |
| P0-5 | Feature, score and harm labels are separate, and harm is required before any "spillover" claim. Beneficial context is reported descriptively. Resolution claims are removed, and the NO-GO label is renamed. |
| P1-1 | Arms are A0 + C0 + A1 only. |
| P1-2 | The strip arm is renamed STRIP_APPROX and deferred. |
| P1-3 | 2,828 forwards, proposed caps and a CPU preflight first; nothing is authorised here. |
| Precedent / wording | BoundarySupport comparison table added; k1/k3 and LoRA wording corrected. |

## 7. Erratum (v0)
- v0 §1.1 said a repeated waveform is pixel-identical across windows. This is incorrect: only the vertical scale is
  shared, while phase, x-position and the surrounding background still differ.
- v0 §1.2 / §2.1 treated "one patch column = 16 time steps" as exact. It is an approximation (≈1.004 px per step);
  v1 uses measured footprints.
- v0 §2.1 counted 28 base windows as independent clusters, but they came from only 14 series. The v1 design fixes
  this.

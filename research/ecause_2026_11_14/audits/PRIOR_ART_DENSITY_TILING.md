# PRIOR_ART_DENSITY_TILING — resolution / tiling / multi-view prior art (2019 – Nov 2026)

Track: prior art only. Date: 2026-11-14. Read-only; no remote compute, no GPU, no dataset/label download, seeds 7201–7220 untouched.

## 0. Scope, method, deviations (read first)
- Read first (exported from the three branches into a private `tree/`): AUDIT_D_PRIOR_ART_READOUT.md, LITERATURE_REVIEW.md, COUNTERFACTUAL_NOVELTY.md (grep-level only for the latter two), LIT_A / LIT_B (grep-level). Items already in those files are cited as "[repo]" and NOT re-verified here.
- New evidence: ~14 `web_search` calls (result snippets only; **no full-text reading**, arXiv API not used). Verification tags: **[V]** = title + arXiv id/venue seen in a result of this session; **[V-ID]** = id seen only inside another paper's reference list; **[U]** = not opened this session (memory only; treat as unverified); **[repo]** = taken from earlier repo reports.
- Every "NO_DIRECT_PRIOR_FOUND" is bounded by the queries listed in §4 and is not an absence proof.
- Repo-side facts about T60 / DX-2 / DX-3 were read only by `grep` of `research/discovery_2026-11-10/subagent_reports/*.md` (no recomputation, no line numbers); they are used only to say which mechanisms are confounded, not as results.
- Not searched / not opened: PatchCore-on-tiles, EfficientAD tiling, SPADE (beyond [repo]), "patch size matters" ViT studies, ImagenTime, AnomalyLLM, MSD-Mixer, Scaleformer (id only seen in a snippet), Crane. These are UNVERIFIED gaps.

## 1. Image-domain precedents
| Work | What it does | Relevance to the "second dense/short view + fusion" idea | Tag |
|---|---|---|---|
| SAHI — Akyon, Altinuc, Temizel, "Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection", ICIP 2022, arXiv 2202.06934, code github.com/obss/sahi | Slice a high-res image into overlapping crops, resize each, run the detector per crop, optionally add full-image inference (FI), merge. Training-free at inference; reported AP gains on VisDrone/xView 6.8/5.1/5.3 % for FCOS/VFNet/TOOD. | Structurally identical to "standard view + extra view(s) of a sub-window at higher effective density, then fuse". SAHI uses NMS rather than robust-z averaging, but the *mechanism* (small things get too few pixels → slice + upscale + keep FI view) is the same. Its own ablation separates SI-only, FI-only and SI+FI. | [V] |
| Tiled Ensemble — Rolih et al., "Divide and Conquer: High-Resolution Industrial Anomaly Detection via Memory Efficient Tiled Ensemble", CVPR-W (VAND) 2024, arXiv 2403.04932, code in anomalib | Tiles of a 512² image (4 non-overlapping / 9 overlapping 256² tiles), one model per tile position, overlapping scores averaged. Compares SM256 (downsampled single model), SM512 (full-res single model), ENS4, ENS9 on PaDiM/FastFlow/RD (and PatchCore per a secondary summary). | Closest precedent for a **controlled attribution of resolution vs. ensemble/view count vs. context (tile size)** in anomaly detection, and for "gain beyond resolution alone from overlapping tiles". Defect-size analysis (their Fig. 7) is the image analogue of event-length matching. Companion GSoC write-up (Medium, OpenVINO) shows cases where SM512 matches ENS and cases where it does not. | [V] |
| WinCLIP (Jeong et al., CVPR 2023, arXiv 2303.14814) | multi-scale windows, harmonic-mean fusion | multi-scale window pyramid with a single scoring rule | [repo] |
| AdaptCLIP (arXiv 2505.09926) | compares WinCLIP ViT-B-16+240 at 240² vs 512²: inference 201 ms → 3913 ms (0-shot) | shows the **cost** side of "more pixels" for the same backbone family used by ViT4TS; no accuracy-vs-resolution attribution in the snippet | [V] |
| AnomalyCLIP (2310.18961), AdaCLIP (2407.15795), AA-CLIP | all resize to 518²; no input-resolution ablation seen in snippets | I found **no** resolution-effect study for these in this session | [V] (absence bounded) |
| "Exploring Intrinsic Normal Prototypes within a Single Image for Universal AD" (arXiv 2503.02424) | input-resolution ablation: smaller input → smaller ViT-14 feature map → worse pixel-level localisation; not all models improve with larger inputs | generic evidence that token grid size, not just "context", drives localisation | [V] (authors not seen) |
| PatchCore (2106.08265), PaDiM (2011.08785), SPADE (2005.02357), MuSc (2401.16753; r∈{1,3,5} aggregation) | locally-aware / multi-resolution patch features, single memory rule | multi-scale pyramid + single memory rule is standard | [repo] |
| FlexiViT — Beyer et al. (10 authors), CVPR 2023, arXiv 2212.08013 | patch size is a lever for compute/accuracy; standard ViTs only work at their trained patch size | background for "token span" as an independent knob (note: CLIP ViT-B/16+ is *not* patch-flexible, so changing px/pt changes tokens' time span only through rendering, not patch size) | [V] |
| FeatUp — Fu, Hamilton, Brandt, Feldman, Zhang, Freeman, ICLR 2024, arXiv 2403.10516; JAFAR (2506.11136) [V-ID]; AnyUp (2510.12764) [V] | learned feature up-sampling from jittered low-res views | learned analogue of "denser view"; a rendered-TS dense view is a *cheaper, non-learned* substitute | [V] |

## 2. Time-series precedents
### 2a. Rendered-TS vision models
- ViT4TS / VLM4TS — He, Alnegheimish, Reimherr; AAAI 2026 (Oral); arXiv 2506.06836; code github.com/ZLHe0/VLM4TS **[V]**. Paper text: one pixel column per time tick, L_w×L_w canvas, stride L_w/4; names a "resolution-context dilemma" in choosing the window size; ablations on backbone/patch resolution (their Fig. 4), multi-scale and cross-patch matching. So **window length, px/pt (fixed 1), patch size and pooled scales are all already first-class design variables of the base method**; the claim "shorter window / higher density helps point anomalies" is a re-tuning of its own knobs.
- VETime — Yang et al., arXiv 2602.16681 **[V]**: trained (contrastive) vision+temporal model; Traceable Image Conversion and Patch-level Temporal Alignment; its Anomaly-Window Contrastive Learning sets the window L_w = 2·L_a (anomaly length) from source labels, with synthetic L_a "from a few steps to hundreds". → an **event-length-matched window already exists (trained, not zero-shot)** [repo notes VETime; the L_w = 2L_a line was seen in this session's snippet].
- TAMA — "See it, Think it, Sorted", arXiv 2411.02465 **[V]**: window-size ablation in multiples of the period; performance rises with window size, final ≈3 periods (LMM prompting, not ViT patch memory).
- VisAnomReasoner — arXiv 2605.30344 **[V]**: rendering-robustness ablation (lower resolution, x-axis context, y range); concludes effective visual resolution *around the anomalous pattern* matters more than image resolution alone (VLM, fine-tuned).
- TimeOmni-VL — arXiv 2602.17149 (ICML 2026 poster) **[V]**: enforces ≥1 pixel per time step and uses 896² images; Table 12 reports the effect of TS-image resolution (generation/understanding, not AD).
- VisionTS++ 2508.04379 [V], Time-VLM 2502.04395 [V] (64×64 images), "Time Series as Images: ViT for Irregularly Sampled TS" 2303.12799 [V] (image-size ablation: smaller images hurt), MLLM4TS 2510.07513 [V]: forecasting/classification, image-size ablations at best. Not AD-density studies.
- 2408.14756 "Training-Free TSAD: Leveraging Image Foundation Models" (PatchCore on rendered TS; max over images covering t) [repo/AUDIT_D]; TiViT 2506.08641, PRISM, 2502.17812 [repo].
- Not found: any rendered-TS ViT-AD paper reporting a *controlled* pixels-per-point × window-length × view-count study (queries in §4).

### 2b. Numeric TS transformers (patch length / multi-scale)
- PatchTST — Nie, Nguyen, Sinthong, Kalagnanam; arXiv 2211.14730; code github.com/yuqinie98/PatchTST; has a "varying patch length" ablation (appendix A.4.1) **[V]** (ICLR 2023 venue [U]).
- MTST — "Multi-resolution Time-Series Transformer for Long-term Forecasting", arXiv 2311.04147 **[V]**: multiple patch-based tokenizations with different patch sizes in parallel branches; ablation on resolutions.
- MultiResFormer — Du et al., arXiv 2311.18780 **[V]**: patch length chosen per sample from FFT-detected periodicity → "match unit length to the signal's period".
- Pathformer — arXiv 2402.05956 **[V]** (venue [U]): multiple patch sizes per layer with adaptive routing; explicitly contrasts with single-patch-size PatchTST.
- Medformer — arXiv 2405.19363 **[V]**: "patch length study": {8} vs {8,8,8,8,8} (repeated identical lengths) vs mixed lengths — a numeric precedent for separating *number of views* from *diversity of scales*; finding: repetition helps, mixing does not guarantee gains.
- RAMED (AAAI 2021) / RAE-MEPC (arXiv 2202.10001) **[V]**: multi-resolution *ensemble* encoders/decoders for TS anomaly detection (authors not seen).
- Scaleformer, MSD-Mixer: not opened → UNVERIFIED.

### 2c. Multi-length subsequence anomaly detectors (numeric analogue of "unit length ≈ event length")
- MERLIN — Nakamura, Imamura, Mercer, Keogh, ICDM 2020 (no arXiv) **[V]**; MERLIN++ (DMKD 2023) [V snippet]: discords of every length in [minL, maxL]; motivation: a fixed length "must be specified in advance".
- MADRID — Lu, Srinivas, Nakamura, Imamura, Keogh, "Matrix Profile XXX", ICDM 2023 **[V]** (aeon PR text): DAMP over a set of lengths, length-normalised profiles combined into one per-point score. A GPU follow-up uses range [m/3, 3m] [V].
- DAMP — "Matrix Profile XXIV", KDD 2022 **[V]** (authors not seen); fixed length m.
- Pan Matrix Profile / SKIMP — "Matrix Profile XX", ICDM 2019 **[V]** (authors not seen); VALMOD (Linardi, Zhu, Palpanas, Keogh, SIGMOD 2018) and "Matrix profile goes MAD" (DMKD 2020) seen in a reference list [V-ID].
- These implement **exactly the "choose/scan unit length ∈ event length" logic with a single detection rule** in the numeric domain, 2018–2023.

## 3. Mechanism-by-mechanism: what would a method be?
| Attributed cause | A method "built on it" is… | Closest prior art | Reviewer's likely view |
|---|---|---|---|
| (a) shorter encoder context | choose a smaller window | ViT4TS window_size knob + "resolution-context dilemma"; TAMA window ablation; MultiRes/lookback tuning | hyper-parameter retuning; not a method |
| (b) more pixels per time point | render at k px/pt (equivalently up-sample) | SAHI (up-scale slices), tiled ensemble SM512 vs SM256, TimeOmni-VL ≥1 px/step; ViT4TS 1 px/col is a default not a principle | ordinary resolution increase |
| (c) smaller effective time span per patch token | choose px/pt so patch ≈ event length | PatchTST patch-length ablation, MTST, MultiResFormer (period-matched), Pathformer, MADRID/MERLIN/pan-MP (length scan), VETime L_w=2L_a, SAHI/tiled-ensemble defect-size analysis | numeric analogue exists; only the *zero-shot frozen-CLIP rendered-TS rule* is open |
| (d) more views per time point | ensemble of shifted/dense/short views | SAHI+FI, tiled ensemble ENS9 ("beyond resolution alone"), upstream ViT4TS already averages ~4 overlapping windows per column; Medformer repeated-patch study | textbook ensembling |
| (e) dropping coarse pooling scales | readout with P (1×1) only | ViT4TS own multi-scale ablation, WinCLIP/MuSc pyramids | ablation, not method |

## 4. Verdicts on the candidate claims
Queries used for NO_DIRECT_PRIOR_FOUND calls (web_search, this session): "time series anomaly detection rendered images multi-scale multi-resolution plots pretrained vision encoder ensemble different window lengths"; "time series anomaly detection vision-language model zoom-in coarse-to-fine plot image window size ablation"; "VisionTS++ OR TimeVLM OR ImagenTime time series image rendering resolution ablation"; "TimeOmni-VL impact of TS-image resolution appendix"; plus AUDIT_D's queries [repo].

| # | Claim | Verdict | Basis | Ordinary multi-view ensemble in a reviewer's eyes? |
|---|---|---|---|---|
| (i) | dual-density two-view fusion for rendered-TS AD | **DONE_IN_IMAGE_AD_NOT_IN_TS** (numeric analogue also: RAMED/RAE-MEPC, MTST) | SAHI (slice+upscale + full-image view), tiled ensemble (overlapping tiles averaged), MuSc/WinCLIP multi-scale. No rendered-TS paper found that does exactly two densities. | **Yes.** Per-series robust-z averaging is standard score ensembling. Only the transfer is new. |
| (ii) | event-length-matched token time span | **DONE_IN_NUMERIC_TS** (with image analogue and a trained rendered-TS analogue) | MERLIN/MADRID/pan-MP; MultiResFormer period-matched patches; VETime L_w=2L_a; SAHI slice size vs object size. Zero-shot, frozen-CLIP, px/pt-selection rule: NO_DIRECT_PRIOR_FOUND. | Partly: "pick the scale to match the event" is a known principle; a *validated selection rule* would be the only new part. |
| (iii) | multi-density pyramid of rendered views, single memory rule | **DONE_IN_IMAGE_AD_NOT_IN_TS** | WinCLIP, MuSc (r∈{1,3,5}), PatchCore/SPADE/PaDiM pyramids, SAHI multi-slice; numeric: MTST, Pathformer, MADRID. ViT4TS's own pyramid varies pooling, not density (so density-pyramid is a small variation, not a new concept). | **Yes**; a pyramid with one rule is the default multi-scale AD design. |
| (iv) | controlled factorial attribution of context vs density vs token span vs view count (analysis) | **NO_DIRECT_PRIOR_FOUND** for rendered-TS detectors (design pattern exists in image AD: tiled ensemble SM256/SM512/ENS4/ENS9; numeric: Medformer repeated-vs-mixed patch lengths) | Only indirect rendered-TS evidence: ViT4TS backbone/patch ablation, TAMA window, VisAnomReasoner rendering, TimeOmni-VL resolution. Bounded search. | **No** — this is the only candidate that is not an ensemble claim; it is an analysis contribution and is defensible only as such. |

## 5. What a thesis can honestly claim — and what to avoid
Claim (supportable if the factorial is clean):
1. "A controlled, factorial measurement, on a frozen CLIP ViT-B/16+240 patch-memory detector over rendered line plots, of how much of the point-anomaly gain of a short, dense second view is attributable to encoder context, pixels per time point, patch time span, number of views and scale readout; with the explicit finding of which single factor (or combination) carries it." Frame it as transfer of an image-AD evaluation design (tiled-ensemble paper) to rendered TS.
2. If one factor dominates (e.g. token time span), say "consistent with the image-AD small-object literature (SAHI, tiled ensemble) and with numeric length-matching (MADRID, MultiResFormer)", i.e. position the result as *confirming a known principle in a new regime*, with the Yahoo A3/A4 vs guard-set trade-off as the new empirical content.
3. A selection rule for px/pt (claim ii) may be offered only as a pre-registered, out-of-sample-validated heuristic, with MADRID/VETime cited as precedents.
Avoid: "novel/first multi-view (or multi-resolution, or tiling) method for rendered TS"; "we introduce dual-density fusion"; "we propose event-length-matched tokenisation" as a new principle; "resolution-aware" or "scale-aware" as a contribution name; "outperforms ViT4TS" unless the comparison uses the same number of views per time point (the standard pipeline already averages ~4 windows/column [repo]); any attribution sentence while T60 changes context, density and L/M token span simultaneously [repo, ADVERSARIAL_REVIEW/EVIDENCE_AUDIT]; and presenting a post-hoc-picked fusion arm as a designed method (the best tile arm was chosen after seeing labels, among 8 variants [repo]).
Also avoid asserting "no prior work" beyond "not found in the bounded searches listed here".

## 6. What I could not fault
- Earlier conclusions that locality/readout and density ideas are prior art or measurement-only are consistent with the sources above; nothing here upgrades any candidate to a novel method.
- I found no paper reporting the controlled rendered-TS factorial (iv) within the bounded queries; I cannot rule one out.

## 7. Open items
- Open full texts for SAHI ablation tables, 2403.04932 (Fig. 7/15/19 content), VETime AWCL, MADRID, Medformer; run a systematic arXiv scan; check PatchCore-on-tiles, EfficientAD, SPADE, Scaleformer, MSD-Mixer, ImagenTime, AnomalyLLM.

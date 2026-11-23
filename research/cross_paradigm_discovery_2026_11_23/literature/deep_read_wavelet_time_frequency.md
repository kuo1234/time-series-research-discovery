# Deep read: wavelets, local frequency, and ViT4TS integration

**Scope and decision.** Issue #89 literature synthesis. This note reviews primary-source wavelet/frequency methods and static repository evidence for integrating timestamp-aligned temporal details into ViT4TS's frozen representation, memory comparison, or local score map. It does not propose a new TSAD family. No experiment, test, model, result vector, score file, holdout/reserved label, or benchmark label was opened or run for this note. Existing hypothesis cards were not edited.

**Status:** DESIGN_ONLY / NO_EXPERIMENT / GENERAL_WAVELET_TSAD_NOVELTY_SUBSUMED. Two narrow ViT4TS integration hypotheses remain falsifiable, but the ingredients are covered by direct TSAD prior art. Treat them as application-level experiments, not novelty claims. Any gain must pass a clean, unseen real-source comparison against numeric methods.

**Version boundary.** Evidence checked through 2026-11-24. Local reference paths below are relative to the user-provided 论文创新点干货 folder; absolute machine paths are intentionally omitted. “Full text” means the methods, protocol, ablations and limitations were inspected, not merely the abstract.

## 1. Repository evidence and the specific ViT4TS question

The Issue #89 files below were inspected statically. These facts describe implementation, not performance.

| Source | Verified implementation evidence | What it supports |
|---|---|---|
| [E-CAUSE renderer](../../../ecause_2026_11_14/ecause/cf_render.py) and [geometry](../../../ecause_2026_11_14/ecause/cf_common.py) | The A view renders 240 samples into a 240-pixel-wide plot. Other source-defined views include 60-sample windows, tiled/zoomed views, wider canvases, offsets and phase views. | For the A view, 240 pixels / patch width 16 gives 15 nominal temporal columns, about 16 samples per column. Rasterization, line/marker width, plot limits and ViT attention mean this is not a hard 16-sample receptive field. |
| [E-CAUSE scorer](../../../ecause_2026_11_14/ecause/cf_score.py) | Frozen ViT-B/16-plus-240; FINAL and B6 features; P=1x1, M=2x2, L=3x3 and horizontal H2/H4 pooling; FIXED median-map and OEWK memory choices. LMP is the mean of harmonic L, harmonic M and P scores. Maps are bilinearly expanded, top 60 of 240 rows are averaged per column, then scores are mapped to samples and overlap-stitched. | Multiple pooling/readout options are already in the code. A wavelet proposal cannot claim “first multiscale patch pooling” or “first local score map.” Pilots below hold FINAL and LMP fixed. |
| [E-CAUSE numeric controls](../../../ecause_2026_11_14/ecause/cf_baselines.py) | Defines DIFF and raw/z-normalized subsequence kNN against the same reference stream at lengths 4, 16 and 60; subsequence distances are projected over covered points. | These are mandatory controls for any feature claimed to help local events. This file alone says nothing about which detector performs better. |
| [Q-B controls](../../../qbf_numeric_fusion_2026_11_22/code/qb_common.py) and [Q-BF definition](../../../qbf_numeric_fusion_2026_11_22/code/qbf_common.py) | Source defines protocol-matched raw/z-normalized numeric subsequence kNN and native raw/z-normalized Matrix Profile at lengths 16, 60 and 240, plus an overlap-excluded raw matcher. Q-BF aligns and rank-averages length-16 and length-240 scores. | Q-B/Q-BF are direct numeric comparators. Only source definitions were inspected; no result, metric, score or label is cited. |
| [Waveform probe generator](../../../next_round_2026_11_13/waveform_probe/generator.py) and [probe source](../../../next_round_2026_11_13/waveform_probe/run.py) | Constructs paired clean and perturbed 240-sample synthetic periodic signals with local perturbation widths 1, 4, 16 and 64; captures token response against changed-pixel support. Its source labels this an oracle paired-information diagnosis, not a deployable detector. | Motivates asking whether short morphology is represented and localized. Probe results were not opened or used; a pristine paired counterpart is not a deployable anomaly score. |

**Repository-grounded failure hypothesis, not an observed failure:** a brief spike, edge or oscillatory burst may occupy only part of a nominal 16-pixel time patch; attention can spread its response, and the existing column reducer and overlap averaging can dilute it further. Broad pooling may also blur phase-local structure. The geometry makes this testable, but no local result is used to claim ViT4TS misses such events.

### Granularity decisions

| Choice | What evidence says | First-pilot decision |
|---|---|---|
| Timestamp-aligned native-scale features | Dual-TF aligns frequency-window scores to points with nested windows. RC-WMRAD uses undecimated, left-padded Haar coefficients at every timestamp. | Use non-decimated Haar details and the renderer's verified sample-to-column map. Freeze reference-only normalization. Do not infer support from nominal patch width alone. |
| Row/patch granularity | The plot's horizontal axis carries time; vertical position carries value. E-CAUSE already implements P/M/L and horizontal H2/H4. | Keep FINAL/LMP and the existing row reducer fixed; do not co-vary patch pooling and wavelet input. |
| Token/layer | Source exposes FINAL/B6; the waveform probe captures multiple layers but its code is not evidence that one is better. | Freeze FINAL; no layer sweep or B6 substitution. |
| Local feature pooling | ViT4TS already fuses pooled scales into LMP and reduces local row scores. Dual-TF, TFCdetector and GLTF-FEDformer already study time/frequency and local/global fusion. | Keep LMP, projection, reducer, stitch and threshold unchanged. Add one interaction only and include a phase-shuffle control. |

## 2. Direct TSAD prior art

The full reads below make generic “wavelet + multiscale + memory/fusion + local frequency” novelty untenable. Dual-TF, RC-WMRAD and TFCdetector were read in full for methods, protocols, ablations and limitations; FreFilterTST's official article was inspected in full. TFC-FSL and GLTF-FEDformer are explicitly abstract/metadata-only here.

### Dual-TF — time/frequency timestamp alignment already has a TSAD precedent

[Nam et al., “Breaking the Time-Frequency Granularity Discrepancy in Time-Series Anomaly Detection,” WWW ’24, pp. 4204–4215, DOI 10.1145/3589334.3645556](https://doi.org/10.1145/3589334.3645556). Inspected the author-hosted camera-ready PDF, methods, data table, ablations and appendices: [full PDF](https://bslee.w3.uvm.edu/papers/Dual-TF_camera_ready_WWW2024.pdf).

- Two Anomaly Transformer reconstructors produce temporal and frequency evidence. Outer sliding windows define point-time context; nested inner windows yield FFT-frequency windows. Inner length is selected from the dominant frequency, approximately ceil(1/nu_major), outer length is rho times inner length (rho=2 in the reported default). Nested sliding maps window-granularity frequency scores back to individual timestamps; an exponential aggregation emphasizes strong local contributions.
- Protocol: synthetic TODS point and pattern anomalies, ASD, ECG, PSM and proprietary CompanyA server traces. The paper reports point and range/category measures; its threshold and point-adjustment conventions must not be confused with a normal-calibrated deployment result.
- Ablations remove the time or frequency reconstructor, remove nested-window alignment, and replace exponential aggregation. The no-alignment variant spreads window evidence into neighboring normal points and hurts detection. It is a trained dual-reconstructor, not a frozen vision encoder.
- **Collision:** time/frequency fusion and timestamp alignment are direct TSAD prior art; a ViT4TS transfer is not the first localization mechanism.

### RC-WMRAD — causal undecimated Haar residuals are direct TSAD prior art

[Teng & Gao, “Causal Wavelet Residual Learning with Observation-Support Gating for Industrial Sensor Anomaly Detection,” Sensors 26(18), 5751 (10 Sep 2026), DOI 10.3390/s26185751](https://doi.org/10.3390/s26185751). Read the full official open article, including protocol, scale sensitivity, ablations, limitations and efficiency discussion.

- A causal raw one-step predictor runs beside a wavelet-residual path. Left-padded, undecimated Haar low/high coefficients use dilations 1, 2, 4 for J=3, or 1, 2 for J=2. Every coefficient remains aligned to its timestamp. Separate standardized residual branches are combined by an observation-support gate. Training is normal-only; calibration is independent and thresholds are locked before test labels.
- Evaluated on SKAB, SMD, PSM, MSL, SMAP and MetroPT-3, with point ranking, event coverage and false alarms/hour reported separately; no pooled global gain is claimed.
- Ablation effects depend on data and metric. The SKAB wavelet ablation does not support a universal ranking/event-recall advantage; the effect is more clearly on alarm burden, with event recall saturated and ranking uncertainty. A five-seed PSM depth sweep found no wavelet depth that jointly dominated ranking and event recall.
- **Failure conditions:** Haar may be a poor basis for smooth oscillatory structure; a wavelet path can reduce alarms without improving event ranking. This is a particularly close precedent for adding aligned Haar details or residuals to a temporal detector.

### TFCdetector — DWT, multigranularity, frequency attention, constraints and memory are subsumed

[Fan et al., “TFCdetector: Multivariable time series anomaly detection with time-frequency constraints,” PLOS ONE 21(10), e0361145 (28 Oct 2026), DOI 10.1371/journal.pone.0361145](https://doi.org/10.1371/journal.pone.0361145). Read the official full article: methods, experiments, ablations and limitations.

- **Mechanism:** recursive DWT creates non-overlapping low/high subbands (three levels in the reported setup); adaptive multi-granularity convolution/pooling filters the bands; segment-energy and sequence-autocorrelation constraints suppress anomaly learning; twin frequency attention compares sliding local FFT slices with global spectral attention and adaptively selects them; Transformer plus adaptively updated normal memory feed an MLP reconstruction path. The score combines latent and input deviations.
- **Protocol:** seven real multivariate datasets (including SMD, SMAP, MSL, SWaT, PSM, NIPS-TS-Water and NIPS-TS-SWAN) plus synthetic data. Fixed-length windows; threshold based on dataset anomaly rate on train/validation; point adjustment; three runs. These differ from a fresh normal-calibrated, no-point-adjustment claim.
- Ablations cover filtering, attention, memory and time-frequency constraints. The paper reports slight SMD degradation, attributed to fixed thresholding under severe imbalance. Its overall results therefore do not establish robustness for every anomaly rate or operating point.
- **Collision:** DWT subbands, local/global frequency, multigranularity filtering, anomaly-suppression constraints and normal memory already coexist in direct TSAD. Transplanting these ingredients into a frozen ViT map does not make them new.

### Other direct TSAD frequency papers

| Source and depth | Method / task | Limits and collision |
|---|---|---|
| [FreFilterTST, Scientific Reports 16, 3289 (online 23 Dec 2025; volume 2026), DOI 10.1038/s41598-025-33186-1](https://doi.org/10.1038/s41598-025-33186-1) — full official article | FFT over time, real/imaginary spectral patches, dynamic amplitude/frequency experts and sparse channel graphs, channel Transformer, time/frequency reconstruction and a frequency-magnitude score term; six public datasets. | Ablates expert/graph parts and tests patch-size sensitivity. Authors note global FFT stationarity may miss transient local events; a long near-zero traffic interval can be easy to reconstruct, causing a false negative. Direct collision for frequency reconstruction and spectral fusion. |
| [GLTF-FEDformer, Scientific Reports (30 Oct 2026), DOI 10.1038/s41598-026-75213-9](https://doi.org/10.1038/s41598-026-75213-9) — **abstract/indexed metadata only** | Accessible abstract describes unsupervised multivariate TSAD with global temporal and local STFT/time-frequency branches, 2-D convolution/spectral gating, adaptive fusion and prediction-error embedding. | Full text was unavailable. No exact scales, datasets, ablations or numerical claims are made. Abstract alone already narrows generic local/global fusion novelty. |
| [TFC-FSL, IEEE Sensors Journal 26(11), 17884–17893; online 21 Apr 2026 / issue 1 Jun 2026, DOI 10.1109/JSEN.2026.3684334](https://doi.org/10.1109/JSEN.2026.3684334) — **IEEE abstract/metadata only** | Abstract describes time/frequency correlation graphs, an autoencoder representation and an estimation network using few labeled anomalies. | Full text unavailable. Do not infer a wavelet, Haar, scale, alignment, dataset or ablation. Broad representation-fusion collision only; not evidence about normal-only frozen-ViT memory. |
| [MEGA, IEEE Transactions on Instrumentation and Measurement 72 (2023), DOI 10.1109/TIM.2022.3223142](https://doi.org/10.1109/TIM.2022.3223142) — abstract/metadata only | Abstract describes a multiscale wavelet graph autoencoder for multivariate TSAD, with wavelet bands and cross-variable graph structure. | Full text not inspected here; no detailed scale/split/ablation claims. Another direct wavelet-TSAD precedent, not a ViT recipe. |

## 3. Cross-domain full reads: transfers only, not TSAD precedents

Speech and ECG classification/denoising are not anomaly-detection evidence. Image axes are spatial, not temporal; diffusion-frequency tokens are not a temporal spectrum.

| Local PDF / bibliographic source and depth | Method, data and ablation | Transfer boundary |
|---|---|---|
| 小波变换+CNN/SigWavNet：用于语音情感识别的学习多分辨率信号小波网络.pdf — full local PDF; local copy arXiv:2502.00310v1; final IEEE Transactions on Affective Computing 16(3), 2025, DOI 10.1109/TAFFC.2025.3537991. [arXiv](https://arxiv.org/abs/2502.00310), [IEEE](https://doi.org/10.1109/TAFFC.2025.3537991). | Fast DWT cascade; learnable Db-10-initialized low/high filters constrained as quadrature mirror pairs; decimation; learned asymmetric hard threshold; dilated 1-D CNN, spatial attention, BiGRU and temporal attention. Supervised IEMOCAP and EMO-DB emotion classification. Ablations compare fixed and learned filters, thresholding and recurrent/attention blocks. | Task-trained filters and utterance classification do not imply frozen normal-memory gain. Decimation loses one-to-one timestamp alignment; bidirectional/full-window context is not causal. Transfer only band-specific feature enrichment; use undecimated filters if timestamp identity matters. |
| 小波变换+CNN/利用基于小波变换的CNN模型从心电图信号检测心律失常心跳.pdf — full local PDF; Pandey et al., International Journal of Computational Intelligence Systems 16, 80 (2023), DOI 10.1007/s44196-023-00256-z. | Symlet adaptive thresholding of high-frequency coefficients, inverse WT, moving-average baseline correction, z-score, Pan-Tompkins R-peak segmentation to 360 samples, oversampling, CNN; MIT-BIH heartbeat classes. 80/20 split described; subject/record disjointness unclear. | No ablation isolates wavelet from CNN; a table's SVM comparator can exceed CNN/softmax. Classification/denoising pipeline, not unsupervised TSAD. |
| 小波变换+CNN/利用深层卷积神经网络改进小波变换的心电图分类.pdf — full local PDF; Zhao et al., Computers, Materials & Continua 64(3) (2020), 1615–1628. | Daubechies multistage transform/reconstruction followed by deep 1-D CNN; 2017 PhysioNet/CinC ECG, 8,528 single-lead records at 300Hz, described 90/10 split. | No wavelet-vs-no-wavelet ablation or explicit patient split. Transform naming is internally ambiguous (continuous WT vs stationary-transform description). No timestamp-aligned anomaly evidence. |
| 小波变换+CNN/用于心电图信号去噪的小波集成卷积神经网络.pdf — full local PDF; Terada & Toyoura, local arXiv:2501.06724v1 (12 Jan 2025), final MMM 2025 / LNCS 15523, pp. 311–324, DOI 10.1007/978-981-96-2071-5_23. | db6 DWT/IDWT layers in an encoder-decoder denoiser, learned band filters and residual CNN; MIT-BIH and MIT-BIH Noise Stress Test, three-second windows, varied input SNR. | Ablation finds one backward DWT layer best; all-wavelet and shallow forward-DWT variants are worse. Useful negative result: more wavelet layers/scales need not help. Denoising is not anomaly scoring. |
| 小波变换+CNN/大感受野的小波卷积.pdf — full local PDF; WTConv, Finder et al., arXiv:2407.05848v2 (15 Jul 2024), venue not independently verified. [arXiv](https://arxiv.org/abs/2407.05848). | Multilevel 2-D Haar depthwise DWT, bandwise depthwise convolutions and inverse DWT replace depthwise convolution; image classification and COCO transfer. Ablates levels and low/high bands. | Large spatial receptive field is not temporal evidence; serial transform/convolution/inverse transform can cost more wall time than FLOP counts suggest. |
| 小波变换+CNN/SFFNet：基于小波的空间和频域融合网络，用于遥感分割.pdf — full local PDF; arXiv:2405.01992v1 (3 May 2024). [arXiv](https://arxiv.org/abs/2405.01992). | Two-stage remote-sensing segmentation; two Haar decompositions create low and horizontal/vertical/diagonal high bands, aligned with global/local branches by multiscale dual cross-attention; Vaihingen and Potsdam. | Component ablations support cross-branch selection in image segmentation. Spatial axes and segmentation labels differ from temporal anomaly alignment. |
| 小波变换+CNN/高效的多尺度网络，采用可学习的离散小波变换实现盲运动去模糊.pdf — full local PDF; MLWNet, arXiv:2401.00027v2 (13 Mar 2024). [arXiv](https://arxiv.org/abs/2401.00027). | Learned DWT with perfect-reconstruction/alias-cancellation losses in a multiscale image-restoration network; RealBlur, RSBlur and GoPro deblurring. | Constrained learned filters are a transfer idea, but supervised image restoration and synthetic-to-real blur shift limit sensor-TSAD inference. |
| TGRS/TGRS 2025 WDFN_Wavelet-Based_Decomp.pdf — full local PDF; WDFN, IEEE TGRS 63 (2025), article 4207917, DOI 10.1109/TGRS.2025.3578662. [DOI](https://doi.org/10.1109/TGRS.2025.3578662). | Low-light underwater image enhancement. Reverse-luminance guidance, adaptive grouped low-frequency structure branch, directional HH/VH/DH detail branch with strip pooling/attention and Fourier amplitude/phase operations, learned structure/detail/color fusion; paired LUIE training data and real LU100 evaluation. Major modules ablated. | Transfer idea: preserve subband identity and gate detail against existing structure. It has no 1-D timestamp alignment, normal-memory scoring or anomaly labels. |
| 频率感知+扩散模型/FreqTS：用于加速扩散模型的频率感知令牌选择.pdf — full relevant sections of local PDF; AAAI-25 (2025), official [AAAI PDF](https://ojs.aaai.org/index.php/AAAI/article/download/33008/35163). | Measures frequency over token-feature coordinates (DFT/DCT-style), then Bayesian per-step selection retains all high-frequency tokens plus selected low-frequency tokens to speed image diffusion. | Feature-coordinate importance in iterative image generation is not a time-domain spectrum or anomaly score. It cannot justify dropping ViT4TS temporal patch columns. |
| 频率感知+扩散模型/FreSca：频率空间尺度增强扩散模型.pdf — full relevant sections inspected; local arXiv:2504.02154v2 (23 May 2025), current arXiv record v3 (29 May 2025). [arXiv](https://arxiv.org/abs/2504.02154). | Splits classifier-free-guidance noise difference into low/high bands and separately rescales them using spatial/energy cutoffs, without retraining; image generation, editing, depth and video tasks. | Possible inspiration for different gains by frequency band only. It modifies a generative noise-difference signal; it is not a TSAD precedent. |

### Local code modules, abstract-only reads and unread paths

These local code samples were inspected as text only and **not executed**; the venue labels in filenames were not independently verified. They are image-spatial modules, not TSAD papers:

- 精选50模块/06_频域与小波/1 TFFA (AAAI 2026).py — difference-of-Gaussian/Mexican-hat-like filtering plus FFT/spatial branches and gating.
- 精选50模块/06_频域与小波/2 PFESA (MICCAI 2026).py — FFT low/high masks and structure/edge attention.
- 精选50模块/06_频域与小波/3 DFGF (AAAI 2026).py — Fourier units, not wavelet.
- 精选50模块/06_频域与小波/4 WDA (CVPR 2026).py — Haar bands, high-band convolution, low-band window attention and inverse DWT.
- 精选50模块/06_频域与小波/5 uPCAD (CVPR 2026).py — Haar bands, max/average pooling and cross-source attention.
- 精选50模块/06_频域与小波/6 REM (CVPR 2026).py — Haar DWT/IDWT refinement.

Local Mamba-area PDFs were only skimmed at abstract/architecture level:

- 12.1Mamba+小波变换/2405.09873v2.pdf — IRSRMamba, abstract/architecture glance only.
- 12.1Mamba+小波变换/2408.01276v1.pdf — Wave-Mamba, abstract/architecture glance only.
- 12.1Mamba+小波变换/2411.15941v1.pdf — MobileMamba, abstract-only.
- 12.1Mamba+小波变换/2505.04369v1.pdf — WDMamba, image dehazing, abstract-only.

These are not TSAD papers. Wave-Mamba/WDMamba transfer low-frequency/global and high-frequency/detail ideas for image restoration/enhancement only.

The following topical PDFs remain **UNREAD**, by exact folder-relative path:

- 小波变换+CNN/FE-UNet：频域增强U-Net，具备分段任意功能，实现多功能图像分割.pdf
- 小波变换+CNN/WaveDH：用于高效图像去雾的小波子带引导ConvNet.pdf
- TGRS/Bounding_Box_Regression_Network_for_Infrared_Small_Target_Detection_With_Adaptive_Receptive_Field_and_Cross-Scale_Fusion.pdf
- TGRS/CFENet_Contextual_Feature_Enhancement_Network_for_Tiny_Object_Detection_in_Aerial_Images.pdf
- TGRS/Exploring_Lightweight_Structures_for_Tiny_Object_Detection_in_Remote_Sensing_Images.pdf
- TGRS/MDSF_A_Plug-and-Play_Block_for_Boosting_Infrared_Small_Target_Detection_in_YOLO-Based_Networks.pdf
- TGRS/TGRS 2025 CADDN_A_Content-Aware_Dow.pdf
- TGRS/TGRS 2025 Confusion-Aware_Contrasti.pdf
- TGRS/TGRS 2025 Cross-Domain_Difference_R.pdf
- TGRS/TGRS 2025 Cross-Level_Interaction_a.pdf
- TGRS/TGRS 2025 Dual-Branch_ConvolutionTr.pdf
- TGRS/TGRS 2025 Dual-Conditionally_Guided.pdf
- TGRS/TGRS 2025 Dual-Perspective_Alignmen.pdf
- TGRS/TGRS 2025 Dynamic_Adaptive_Region_T.pdf
- TGRS/TGRS 2025 Efficient_Mamba-Attention.pdf
- TGRS/TGRS 2025 Efficient_Mamba-Attention_20250916_155254.pdf
- TGRS/TGRS 2025 EMTrack_Event-Guide_Multi.pdf
- TGRS/TGRS 2025 Few-Shot_Oriented_Object_.pdf
- TGRS/TGRS 2025 GlobalLocal_Feature_Colla.pdf
- TGRS/TGRS 2025 HPS-DETR_Enhancing_Small_.pdf
- TGRS/TGRS 2025 Hyperspectral_Image_Denoi.pdf
- TGRS/TGRS 2025 IOVarNet_InnerOuter_Varia.pdf
- TGRS/TGRS 2025 LGCANet_LocalGlobal_and_C.pdf
- TGRS/TGRS 2025 LSCF_Long-Term_Semantic-G.pdf
- TGRS/TGRS 2025 MambaHSI_Multidirectional.pdf
- TGRS/TGRS 2025 MFAE-YOLO_Multifeature_At.pdf
- TGRS/TGRS 2025 MHNet_A_Masked_Hybrid_Net.pdf
- TGRS/TGRS 2025 Multimodal_Remote_Sensing.pdf
- TGRS/TGRS 2025 Multiscale_Adaptive_Decod.pdf
- TGRS/TGRS 2025 OCA_Object-Based_Change_A.pdf
- TGRS/TGRS 2025 OCA_Object-Based_Change_A_20250916_155309.pdf
- TGRS/TGRS 2025 ORSIDiff_Diffusion_Model_.pdf
- TGRS/TGRS 2025 Prototype-Guided_Class-Ba.pdf
- TGRS/TGRS 2025 Pseudo-Label_Guided_Objec.pdf
- TGRS/TGRS 2025 RemoteDPL_A_Semi-Supervis.pdf
- TGRS/TGRS 2025 Robust_Multimodal_Remote_.pdf
- TGRS/TGRS 2025 Shape_Activated_CAM_Learn.pdf
- TGRS/TGRS 2025 Slender_Object_Scene_Segm.pdf
- TGRS/TGRS 2025 SpatialSpectral_Feature-E.pdf
- TGRS/TGRS 2025 ST-Mamba_Spatio-Temporal_.pdf
- TGRS/TGRS 2025 State-Space-Model-Guided_.pdf
- TGRS/TGRS 2025 UADiff_A_Deep_Underwater_.pdf
- TGRS/TGRS 2025 UMCTN_Real-World_Underwat.pdf
- TGRS/TGRS 2025 Unsupervised_and_Unpaired.pdf
- TGRS/TGRS 2025 Weakly_Supervised_Cross_M.pdf

Archives were not extracted: 小波变换+CNN/KALDN-main.zip; 小波变换+CNN/MLWNet-master.zip; 小波变换+CNN/SFFNet-main.zip; 小波变换+CNN/SigWavNet-Learning-Multiresolution-Signal-Wavelet-Network-for-Speech-Emotion-Recognition-main.zip; 小波变换+CNN/WTConv-main.zip; 12.1Mamba+小波变换/IRSRMamba-main.zip; 12.1Mamba+小波变换/MobileMamba-main.zip; 12.1Mamba+小波变换/Wave-Mamba-main.zip; 12.1Mamba+小波变换/WDMamba-main.zip.

The repository's local manifest/reading log predates this deep-read pass and still labels some above PDFs as front-matter-only. This note records the updated depth for the files explicitly marked full-text; the manifest and historical cards were left unchanged.

## 4. Two ViT4TS integration hypotheses

Both candidates preserve the frozen checkpoint, renderer, 240/60 window geometry, FINAL layer, LMP readout, map projection, top-row reducer, timestamp mapping and alarm protocol. Neither trains ViT4TS or creates a separate wavelet detector.

### Candidate A — timestamp-aligned Haar detail as a small token feature block

**Mechanism.** For each 240-sample renderer window, compute fixed, non-decimated Haar detail on the same reference-normalized input seen by the renderer. Use dilations d∈{1,2,4}; hᵈ_t=(x_t−x_{t−d})/√2 with declared left padding. Map coefficients into horizontal patch columns using the verified renderer geometry. For each column c, form a three-element robust summary φ_c from the absolute detail coefficients inside that column's actual sample support. Estimate robust center/scale from normal reference data only and freeze it.

For existing FINAL patch tokens z_{r,c}, separately L2-normalize the visual vector and wavelet summary, then form u_{r,c}=L2Norm([z_{r,c}/√2 ; φ_c/√2]). Apply the unchanged FIXED or OEWK cosine-memory comparison to joint tokens, followed by existing LMP and timestamp readout. The wavelet block changes the representation being matched; it does not add an independent wavelet score. If the renderer cannot establish exact sample support for a patch column, stop before feature scoring.

- **Information source:** visual tokens encode plot shape/context; the aligned native-scale block preserves a local temporal difference signature before rasterization and transformer mixing. It may help when event shape is shorter than one patch column.
- **One-factor paired arms:** exact original FIXED/FINAL|LMP; joint Haar-token FIXED; phase-shuffled Haar-token FIXED (permute column summaries within each window while preserving values); DIFF-feature FIXED with matching dimension/normalization; and OEWK with/without the block as a separate memory-rule comparison.
- **Numeric controls:** DIFF; robust median/MAD local residual; raw and z-normalized kNN at m=4,16,60; Matrix Profile at m=16,60,240; and Q-B/Q-BF where reference visibility and protocol match.
- **Falsifiable prediction:** on a fresh source with trustworthy timestamps and short local morphology events (about 1–16 samples), aligned joint tokens improve event localization/recall over the matched visual anchor at the same normal false-alarm budget; phase shuffle erases most of the increment. DIFF and numeric controls test whether the gain is specific to the visual integration and how useful it is; matching a numeric baseline does not by itself erase a paired ViT4TS increment.
- **Cost:** one linear-time Haar pass and three small summary channels per temporal patch; no extra encoder call or training. Only three feature dimensions are added to each token comparison. Runtime is unmeasured.
- **Kill:** renderer-support parity fails; phase shuffle matches aligned; the paired increment over the visual anchor disappears at the fixed false-alarm budget; noisy-normal regimes materially regress; or only query-label-tuned weights/thresholds help. If DIFF/robust residual/kNN/Matrix Profile match the result, narrow the mechanism and utility claim accordingly rather than treating that alone as a failed ViT4TS integration.

### Candidate B — aligned wavelet novelty gates the existing LMP local map

**Mechanism.** Keep each original FINAL|LMP column score s_c. From the same aligned Haar details, compute per-column native-detail novelty q_c against normal calibration descriptors using fixed reference-only robust scaling. Transform q_c to a bounded gate g_c=1+α·clip(q_c,0,q_max), with α and q_max fixed using calibration before query labels. Estimate a per-column visual activity baseline τ_c on clean normal calibration and freeze it. Let e_c=max(s_c−τ_c,0). If sum_c(e_c)=0, bypass the gate and retain s′=s. Otherwise redistribute only active visual excess with mass-preserving weights: e′_c=e_c g_c × sum_j(e_j)/sum_j(e_j g_j), then s′_c=s_c−e_c+e′_c. This preserves the total visual score mass and prevents the frequency gate from creating an alert in a window with no visual excess above its frozen normal baseline. Keep the existing overlap stitch and final alert threshold. Report the wavelet-only score as a control so a numeric detector cannot be hidden inside the gate.

- **Information source:** the visual map already flags some morphology but may spread it across adjacent columns; native-scale detail may identify which columns in that flagged window should retain more local weight. It cannot rescue an event with no visual response.
- **One-factor paired arms:** original FIXED|FINAL|LMP; same visual arm plus aligned Haar gate; phase-shuffled Haar gate; DIFF-derived gate under identical calibration; Haar-only and DIFF-only; robust residual; raw/zn kNN at m=4,16,60; Matrix Profile at m=16,60,240; Q-B/Q-BF where protocol-compatible. Compare OEWK separately as an existing visual control.
- **Falsifiable prediction:** aligned gating sharpens brief spike/edge localization without increasing normal false alarms, and beats shuffled and DIFF gating. It is not predicted to recover a wholly missed event.
- **Cost:** three rolling detail channels and short normal-reference distance per column; no extra ViT forward or learned module. Direct reference scan is O(T·R) for T query columns and R calibration descriptors; a fixed small calibration bank bounds this. Runtime must be measured before any speed claim.
- **Kill:** Haar-only performs as well; DIFF gate is indistinguishable; shuffle preserves localization; label-selected gate strength is required; high-frequency normal modes trigger alarms; or long/context guardrails regress. Dual-TF and TFCdetector already cover generic time/frequency score interaction, so a pass supports only a scoped ViT4TS transfer finding.

### Smallest safe paired evaluation design

This is a design only, not authorization to execute.

1. **Parity gate:** reproduce the selected original FIXED/OEWK FINAL|LMP arm and a timestamp-impulse fixture using the exact renderer, patch map and stitch. Any unexplained offset, incomplete coverage or checkpoint/source mismatch is a technical stop.
2. **Synthetic mechanism screen:** only after separate authorization, fresh synthetic seeds can check the defined local widths/phase behavior. This cannot support an improvement claim or substitute for real-source confirmation.
3. **Clean unseen real-source gate:** before an improvement claim require an unexposed source/device/run, event-complete labels, label-independent normal calibration, verified timestamp/sample-rate integrity and independent run/device units. Freeze source IDs, split, renderer, reference normalization, support, constants, metric and threshold before query labels are opened. If no eligible source exists, stop at design.
4. **Target regime:** brief spike/edge/oscillatory morphology below or near one 16-sample patch is primary. Long periodic/seasonal shifts, low-frequency trends, noisy normal bursts, clipping, missingness and phase shifts are guardrails. Use event recall/localization at a threshold frozen from normal calibration; point AP only with complete labels. No test-label F1-max or point-adjustment improvement claim.
5. **Paired units/controls:** pair whole independent run/device, not overlapping windows. Match reference visibility across visual and numeric arms. Report normal false alarms and event coverage separately against FIXED, OEWK, DIFF, robust residual, raw/zn kNN, Matrix Profile and Q-B/Q-BF where compatible.
6. **One-factor discipline:** test A and B separately. Do not co-change renderer, FINAL/B6, LMP/P/H2/H4, memory rule, threshold, smoothing or stitch. Include phase-shuffle for both.

## 5. Novelty and practical verdict

**Prior-art decision:** direct TSAD literature already covers generic multiscale DWT, local/global frequency attention, time/frequency timestamp alignment, causal undecimated Haar residuals, adaptive normal memory and frequency-gated local scores. Cross-domain wavelet papers add transfer inspiration only; diffusion papers are not TSAD precedents. TFC-FSL and GLTF-FEDformer remain abstract-only here.

**Candidate status:** A and B are HYPOTHESIS_NEEDS_PAIRED_TEST / NOVELTY_UNVERIFIED / HIGH_NOVELTY_RISK. A alters the frozen patch representation before the existing memory matcher; B uses aligned native detail to redistribute an existing LMP visual map. If either reduces to DIFF, robust residual, kNN/Matrix Profile, or a generic time-frequency gate already in prior art, close the method-novelty line and record only the empirical boundary.

**Scoped practical finding requires all gates:** after source parity and a clean unseen real-source test, one candidate improves paired short-event localization at a shared normal false-alarm budget over the matched ViT4TS anchor; aligned beats phase-shuffle; noisy-normal and long/context guardrails do not materially regress; and the effect repeats across independent runs/devices. DIFF, residual, kNN, Matrix Profile and prior methods must be reported to qualify mechanism attribution, utility and novelty, but numeric-baseline dominance is not a separate acceptance gate for a credible ViT4TS increment. Otherwise report a mechanism screen or null result, not “improved ViT4TS.”

## References

- Dual-TF, WWW 2024 full paper: https://bslee.w3.uvm.edu/papers/Dual-TF_camera_ready_WWW2024.pdf ; https://doi.org/10.1145/3589334.3645556
- TFCdetector, PLOS ONE 2026 full article: https://doi.org/10.1371/journal.pone.0361145
- RC-WMRAD, Sensors 2026 full article: https://doi.org/10.3390/s26185751
- FreFilterTST, Scientific Reports full article: https://doi.org/10.1038/s41598-025-33186-1
- GLTF-FEDformer, Scientific Reports abstract/article record: https://doi.org/10.1038/s41598-026-75213-9
- TFC-FSL, IEEE Xplore DOI/abstract metadata: https://doi.org/10.1109/JSEN.2026.3684334
- MEGA, IEEE DOI/abstract metadata: https://doi.org/10.1109/TIM.2022.3223142


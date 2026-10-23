# 2024-10-22—2026-10-22 多變量 time-series anomaly detection 文獻與可做題目

本檔只做文獻研究，不改模型、不跑實驗。範圍是 2024-10-22 至 2026-10-22；優先使用 NeurIPS、ICLR、ICML、UAI/PMLR、IEEE、OpenReview、arXiv 的論文或作者程式碼。讀取深度以官方摘要、全文 PDF/HTML、作者 repository 或公開 review 為主。文中把「作者明示限制」與「由方法機制推得的研究假說」分開，後者不能當成作者已證明的缺陷。

## 六篇主候選

| 論文（日期/venue） | 方法機制與已核實 code | 作者明示限制或邊界 | 可延伸的研究問題（推論） |
|---|---|---|---|
| **Multivariate Time Series Anomaly Detection with Idempotent Reconstruction (IGAD)** — NeurIPS 2025，會期 2025-12-02—12-07。 [官方頁](https://proceedings.neurips.cc/paper_files/paper/2025/hash/ebba26f4dbcfe7318e4a263c54e9cf42-Abstract-Conference.html)；[官方 MIT repository/README 整合 snippet](https://github.com/ProEcho1/Idempotent-Generation-for-Anomaly-Detection-IGAD) | 以 idempotent 與 tightness loss 收緊 reconstruction manifold；無新增可訓練參數。README 的 `get_freq_means_and_stds` 對每個 channel/frequency 的 FFT real/imag 各取 marginal mean/std，再在 `get_noise` 對每個元素呼叫獨立 `torch.normal`，最後 IFFT 取 real（README lines 262–307）。Git tree/README 顯示完整 examples 仍在 uploading，因此可重用機制 snippet，但不能把 repository 當成完整主表重現包。 | 摘要只明示 reconstruction over-generalization 與 robustness/sensitivity trade-off；公開附錄的限制主要是少數模型性能下降、方差與訓練/記憶體成本，未把 cross-channel covariance 缺失列為作者 limitation。 | **首選候選：IGAD-Cov / Joint Cross-Spectral IGAD。** 現有 pseudo-normal 生成是 diagonal spectral Gaussian；它可能無法生成保持正常跨 channel phase/covariance 的樣本。MVP 只替換一次 cross-channel covariance；robust/shrinkage 與 low-rank 是後續選項，conjugate symmetry 另做消融。這是待查重的研究假說，需實驗證明，不應直接宣稱現行 IGAD 失效。 |
| **CATCH: Channel-Aware Multivariate Time Series Anomaly Detection via Frequency Patching** — ICLR 2025，會期 2025-04-24—04-28。 [官方頁/PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/2b25c39788e5cf11d3541de433ebf4c0-Paper-Conference.pdf)；[作者 code](https://github.com/decisionintelligence/CATCH) | FFT real/imag 頻率 patch、patch-wise mask generator、masked attention 與 bi-level channel-correlation discovery；同時做 time/frequency reconstruction。全文指出先前頻域方法容易忽略高頻且未充分利用 channel correlation（PDF pp. 3–4）。 | 作者明示的是對 TFAD/Dual-TF 的 prior limitation；未宣稱 CATCH 解決污染 training、irregular/missing data 或 cross-channel-only benchmark validity。作者的敏感度分析顯示 window/training patch/testing patch 仍是資料相依超參數，較小 patch 會增加 memory（PDF pp. 8–9）。 | 用 CATCH 作 IGAD-Cov 的 architecture/backbone 對照，而非再造一個 channel-mask 模組。研究問題是「頻率 patch attention」與「joint spectral pseudo-normal generation」是否互補；需把 channel-independent、CATCH、CATCH+IGAD、CATCH+IGAD-Cov 分開。 |
| **SARAD: Spatial Association-Aware Anomaly Detection and Diagnosis for Multivariate Time Series** — NeurIPS 2024，論文資料標示 2024-12-10。 [官方頁](https://proceedings.neurips.cc/paper_files/paper/2024/hash/56ad264ac7448239145606cf4106042f-Abstract-Conference.html)；[全文](https://papers.nips.cc/paper_files/paper/2024/file/56ad264ac7448239145606cf4106042f-Paper-Conference.pdf)；[作者 code](https://github.com/daidahao/SARAD) | Transposed-window Transformer 學 pairwise spatial association；用 subseries division 與 progression autoencoding 偵測 association descending，聯合 data/association reconstruction。 | 作者在 Appendix B 明示兩項限制：model size 對 feature 數線性但時間複雜度對 feature 數為 quadratic，並且缺乏 forensic diagnosis labels；未來要研究 hierarchical clustering（全文 pp. 15–16）。 | **SARAD-Hier/Window-Adaptive** 是可行備案：hierarchical sparse attention + variable/subseries windows，針對短 SMD/PSM 與長 SWaT/HAI 事件自適應 aggregation；以 latency/memory、短長事件分層與 per-channel diagnosis labels 驗證。這與 IGAD-Cov 的 pseudo-sample 機制不同，可作第二條路線。 |
| **ScatterAD: Temporal-Topological Scattering Mechanism for Time Series Anomaly Detection** — NeurIPS 2025。 [全文](https://proceedings.neurips.cc/paper_files/paper/2025/file/4b52b3c50110fc10f6a1a86055682ea2-Paper-Conference.pdf)；[作者 code](https://github.com/jk-sounds/ScatterAD) | 以 temporal encoder、graph/topological encoder、scattering loss 與 contrastive fusion 表示正常聚集/異常散射；以條件 mutual-information 理論支持兩 view 的互補。 | Appendix K 明示依賴 graph construction quality、假設 static topology、缺乏 explicit causality；未來工作是 streaming adaptive graph、causal discovery、semi-supervised/active learning（全文 p. 32；checklist pp. 13–14）。 | 可研究 dynamic topology + causal gate，但與 CAROTS/AERCA/GCAD 題線重疊較大；若採用，應把 contribution 限定在 streaming graph drift、不是再宣稱「causality-aware contrastive」新方法。 |
| **Contaminated Multivariate Time-Series Anomaly Detection with Spatio-Temporal Graph Conditional Diffusion Models (TSAD-C)** — UAI 2025，PMLR 286，會期 2025-07-21—07-25。 [PMLR 官方頁](https://proceedings.mlr.press/v286/ho25a.html)；[作者 code](https://github.com/Armanfard-Lab/TSADC)；[全文/arXiv](https://arxiv.org/abs/2308.12563) | Decontaminator 用 masking + S4 conditional diffusion；再以 time-then-graph 建模 long-range intra/inter-variable dependencies，最後融合兩個 anomaly scores。 | 方法明示假設正常 samples 明顯多於異常（全文 lines 50–56）；training 的 decontamination 可在 reverse process 單步近似，test 做完整 reverse（lines 91–95）。PMLR 摘要只保證四個資料集；沒有已證明的 arbitrary contamination、MNAR missingness 或 calibrated threshold 保證。 | 可做 contamination-aware uncertainty/threshold 與 missingness-aware decontamination，但要避開 CLEANet 的 adaptive reconstruction weighting + clustering contrastive；較適合作為污染資料 baseline，而非首選新題。 |
| **Unsupervised Anomaly Detection in the Presence of Missing Values (ImAD)** — NeurIPS 2024，會期 2024-12。 [官方頁](https://proceedings.neurips.cc/paper_files/paper/2024/hash/f99f7b22ad47fa6ce151730cf8d17911-Abstract-Conference.html)；[全文](https://proceedings.neurips.cc/paper_files/paper/2024/file/f99f7b22ad47fa6ce151730cf8d17911-Paper-Conference.pdf)；[作者 code](https://github.com/jicongfan/ImAD-Anomaly-Detection-With-Missing-Data) | 把 imputation 與 unsupervised AD 放進同一 objective，學習 pseudo-abnormal samples 以減少 normal-only imputer 對異常的 imputation bias，並給出理論保證。 | 作者在正文結論明示只做 incomplete tabular data，尚未研究 incomplete image/time series（全文 lines 802–808；Appendix L lines 2287–2290）。 | **ImAD-Time / ImAD-MTS**：把 pseudo-abnormal + joint imputation/detection 延伸到 windowed MTS，顯式輸入 timestamp、missing mask、channel identity，覆蓋 MCAR/MAR/MNAR、block dropout 與 asynchronous sampling；這是作者自己留下的明確 gap。 |

## 首選候選：IGAD-Cov（研究假說；貢獻與新穎性仍待 prior-art check）

### 基底與缺口

IGAD 的官方摘要聲稱它以 manifold idempotency/tightness 改善 reconstruction over-generalization，並可 plug into 多種 reconstruction backbones；目前可核實的官方 repository 主要是 README integration snippet，完整 examples 仍在 uploading，因此 MVP 應先接到自建小型 reconstruction AE，不得把它寫成完整 IGAD 主表重現。README 的實作把每一個 FFT channel/frequency 的 real/imag 當成獨立 scalar Gaussian：

```text
real_mean = freq.real.mean(dim=0)
real_std  = freq.real.std(dim=0)
imag_mean = freq.imag.mean(dim=0)
imag_std  = freq.imag.std(dim=0)
freq_real = torch.normal(real_mean, real_std)
freq_imag = torch.normal(imag_mean, imag_std)
```

這段程式是「目前只保留 marginal mean/std、沒有 cross-channel covariance」的直接證據；它不是作者承認的 failure。另須注意，`f(f(z))≈f(z)` 是 idempotent consistency constraint，不等於 `f(z)=z` 或 `z` 已在正常 manifold 上；因此不能把 IGAD 的 pseudo-normal `z` 解讀成必然正常。研究假說是：若 pseudo-normal 需要讓模型學會「合理 noise 下的正常 manifold」，完全獨立的頻域抽樣可能破壞正常 channel coupling/phase structure，使 augmentation 不像真實正常樣本，或無法為 cross-channel-only anomaly 提供有效 margin。此假說須以 synthetic cross-channel-only data 驗證，不能由程式碼單獨推出性能下降。

此外，IGAD 原文已有 time-domain PCA（k=5/10）與 signal-diversity/noise 對照；這些是既有 baseline，不應在新工作中重新包裝成貢獻。更根本地，multivariate surrogate generation、shared-phase/phase-randomization 與保留 cross-spectrum 已由 Prichard & Theiler (1994) 提出（[Physical Review Letters](https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.73.951)）。所以「joint cross-spectral sampling」只能先列為待查重的候選機制；單純把既有 surrogate algorithm 搬進 IGAD 不構成方法新意，必須證明它和 IGAD manifold objective 的特定耦合、或提出可檢驗且非標準的改善。

### 建議改良

1. **MVP 只改一件事**：對每個頻率 bin 形成 channel vector 的 complex representation，以一次 per-frequency cross-channel sample covariance 取代獨立 scalar sampling；保留原 idempotent loss、tightness loss、frozen-copy、threshold 與 inference path。不要在 MVP 同時換 loss、threshold、backbone 或 missingness protocol。
2. 將 joint covariance 與 FFT real-valued constraint 分開做 2×2 ablation：`independent × no exact conjugate symmetry`、`independent × exact conjugate symmetry`、`joint covariance × no exact conjugate symmetry`、`joint covariance × exact conjugate symmetry`。這樣才能區分跨 channel 效果與 IFFT conjugate-symmetry artifact。
3. 以 shared-phase surrogate、Prichard–Theiler multivariate phase-randomized surrogate、原始 independent spectral Gaussian、作者已有 time-domain PCA k=5/10 作 controls；shared-phase surrogate 是必要基線，不能只比較自己提出的 sampler。
4. robust covariance、diagonal-plus-low-rank/block-diagonal、STFT/local-window 與 contamination-aware covariance fit 都列為後續選項；不要在首個實驗同時引入，否則無法歸因。

### 必做 ablation / protocol

- **Augmentation ablation**：原始 independent spectral Gaussian；per-frequency cross-channel covariance；shared-phase surrogate；Prichard–Theiler multivariate phase-randomized surrogate；作者已有 time-domain PCA k=5/10。cross-frequency low-rank、robust covariance、STFT 是後續實驗，不放進 MVP。
- **Loss ablation**：reconstruction only、+idempotent、+tightness、+兩者；掃 `lambda_idem`、`lambda_tight`、clamp ratio，報 5 seeds 的 mean/std 與 Wilcoxon/paired bootstrap。
- **資料協定**：SMD/PSM/SWaT/HAI、TSB-AD-M/TSB-AD 作一般性比較；另加 Pinet et al. 2026 的 cross-channel-only NOISEFLIP/NPROLL（per-channel marginal 不變但跨 channel dependence 被破壞）、純 univariate corruption、與 normal-correlated noise control。標準 SMD/SMAP/PSM 等 benchmark 不能單獨支撐 cross-channel claim。
- **評估**：VUS-PR/VUS-ROC、AUC-PR/ROC、event-level precision/recall、cross-channel-only subset 的 AUROC/AUPRC；若能產生 per-channel ground truth，另報 channel localization/diagnosis。加上 train-time、peak memory、pseudo-sample throughput。
- **對照**：小型 AE + README IGAD snippet、同一 AE + IGAD-Cov、CATCH/SARAD（只有在各自完整官方 code 可重現時才作外部 backbone）、CARMA（若可重現）、channel-independent control；避免只報 aggregate metric，必須列出哪些 event 是新恢復的。

### 風險與緩解

- cross-spectral covariance 的估計在 K 大、window 少或污染高時病態：MVP 先固定簡單 covariance/ridge 並報 condition number；shrinkage/low-rank、PSD projection、robust fit 留到後續單獨研究。
- FFT finite-window leakage、nonstationarity、aliasing 會讓 covariance 偽裝成 coupling：使用 STFT/local windows，報 window-size sensitivity 與 Nyquist/phase controls。
- covariance-preserving pseudo-normal 可能把真正 anomaly 的 coupling 也「修回正常」：以 cross-channel-only、univariate-only、mixed anomaly 分層，不能只依賴總體 VUS。
- 計算量雖在 training only，仍可能高於 IGAD；報和原 IGAD 的額外時間/記憶體，並提供 diagonal/low-rank fallback。

## 第二候選：ImAD-Time

這條線的優點是作者明確留下「尚未研究 incomplete time series」的 limitation，研究問題清楚且容易做 controlled missingness。建議把 ImAD pseudo-abnormal generator 改成 temporal/channel-aware generator，而不是單純把 tabular MLP 換成 LSTM；需要 timestamp、mask、observed-value constraints 與 cross-channel consistency。評估須把「missingness 本身是 nuisance」與「sensor dropout 是 anomaly」分開，並比較 impute-then-detect、GST-Pro/conditional diffusion imputation、joint ImAD-Time。

主要風險是 pseudo-abnormal samples 可能把人工 missing pattern 當成 anomaly label，或在 MNAR 下造成不識別；需在 MCAR/MAR/MNAR/block/irregular sampling 各自報結果與 calibration。2026 的 ImConDM（IEEE TIFS）與其他 conditional-diffusion imputation 工作已使「只做 diffusion imputation」容易撞題，因此 contribution 應鎖定 joint detection objective 與 missingness-aware anomaly score。

## 撞題與資料適用性檢查（2025–2026）

| 工作 | 已核實內容 | 對本題的影響 |
|---|---|---|
| **CAROTS, ICML 2025** — [PMLR](https://proceedings.mlr.press/v267/kim25aa.html), [code](https://github.com/kimanki/CAROTS) | causality-preserving/disturbing augmentors + similarity-filtered one-class contrastive loss。 | 不要把「causal augmentation + contrastive」當 IGAD-Cov 新意；IGAD-Cov 應維持 reconstruction/manifold objective，改的是 joint spectral sampling。 |
| **CLEANet, arXiv:2510.22619** — [arXiv](https://arxiv.org/abs/2510.22619) | contaminated MTS 的 adaptive reconstruction weighting + clustering-guided contrastive learning + lightweight conjugate MLP。 | 排除「adaptive weighting/contrastive contamination training」作為主 claim；TSAD-C/CLEANet 應作 contamination baseline。 |
| **Anomalies in Multivariate Time Series Benchmarks Are Mostly Univariate, arXiv:2606.02670** — [arXiv](https://arxiv.org/abs/2606.02670) | 8 個常用 benchmark 沒有純 cross-channel labeled segment；作者以 NOISEFLIP/NPROLL 驗證診斷，並指出 CD 變體在 real benchmarks 沒有 gain。 | 這是 IGAD-Cov 最重要的 protocol guardrail：必須加入 cross-channel-only synthetic set，不能用標準 benchmark 的總分宣稱 covariance 改良有效。 |
| **CARMA, arXiv:2610.15250（2026-10-11）** — [arXiv](https://arxiv.org/abs/2610.15250), [匿名 code](https://anonymous.4open.science/r/CARMA-AE8F) | VAE 分 temporal latent 與 correlation latent，明確重建 pairwise Pearson correlations；在 TSB-AD-M 17 datasets/180 series 比較 29 baselines。 | 與「顯式 correlation branch」高度接近但機制不同。IGAD-Cov 必須明確寫成 training-time joint spectral pseudo-normal generation、零新增 latent branch，並直接與 CARMA 對照；若實驗只做 Pearson correlation reconstruction，則容易撞題。 |
| **PhysDiff, NeurIPS 2025** — [官方頁](https://proceedings.neurips.cc/paper_files/paper/2025/hash/980ea04d23d1f6908964eba2a74afe45-Abstract-Conference.html) | physics-guided high/low-frequency decomposition + conditional diffusion + time-frequency energy routing；OpenReview review 明示 diffusion training/resource cost，作者計畫 distillation。 | 可作 frequency/diffusion baseline；不要把「time-frequency diffusion」本身作新意。官方 NeurIPS/OpenReview 頁未核實到作者 code URL。 |
| **DSAC, 2026 KBS** — [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S0950705126004569) | diffusion-step attention prototypes、Mahalanobis consistency、top-p channel aggregation。 | 若只做 diffusion intermediate/attention score 會撞題；IGAD-Cov 聚焦 input pseudo-normal covariance，路徑不同。 |

## 研究結論與排序

1. **IGAD-Cov（推薦候選）**：MVP 機制改動最小，但官方 IGAD 目前只能核實 README snippet，不能宣稱完整 code/reproduction。先在小型 AE 上替換一次 cross-channel covariance，並把 shared-phase/Prichard–Theiler surrogate 與作者已有 PCA controls 放進同一 protocol；CATCH/SARAD 只能在各自完整官方 code 可用時，作為後續外部 backbone。joint cross-spectral pseudo-normal geometry 是待查重的候選貢獻，不可直接稱為真正新意，且必須接受 CARMA 與 Pinet 2026 的嚴格對照。
2. **ImAD-Time（推薦備案）**：作者明示 gap 最乾淨，適合做 missing/irregular MTS；但要避免退化成一般 imputation paper。
3. **SARAD-Hier/Window-Adaptive**：作者已明示 quadratic feature cost 與 forensic label scarcity，工程/部署題清楚；理論新意較弱，且會與 ScatterAD/dynamic graph 線重疊。

若只能選一題，建議先做 IGAD-Cov 的小型 feasibility：以官方 README 的 IGAD module snippet 接到一個小型 reconstruction AE（不要宣稱重現作者主表），先比較 diagonal-vs-cross-channel covariance sampler，在 Pinet 的 NOISEFLIP/NPROLL 與一個標準 benchmark 上完成 per-segment/compute ablation；若 cross-channel-only 沒有穩定增益，再轉向 ImAD-Time。

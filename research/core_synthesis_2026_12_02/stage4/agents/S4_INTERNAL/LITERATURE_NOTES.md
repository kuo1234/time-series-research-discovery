# S4_INTERNAL 先例判斷

## OOD：中間層與層間轉換已是已知方向

- **BLOOD** — Jelenić et al., *Out-of-Distribution Detection by Leveraging Between-Layer Transformation Smoothness*, ICLR 2024, [arXiv:2310.02832](https://arxiv.org/abs/2310.02832). 直接把 Transformer 不同層間的表示轉換平滑度當 OOD 訊號，且不需原訓練資料；主要實驗為文字分類 Transformer。這已覆蓋「層間處理方式不同」的一般概念，但不同於此處的影像 ViT patch 曲率、TSAD 與同序列典型值校準。
- **Mysteries of the Deep** — Meza De la Jara et al., *Role of Intermediate Representations in Out of Distribution Detection*, 2025, [arXiv:2510.05782](https://arxiv.org/abs/2510.05782). 多個 frozen vision/VLM backbone 的逐層 OOD 評估；CLIP 中間層可提供互補訊號，並以 ID score 分布 entropy 選層，再融合 MCM/class-text matching 分數。training-free，但需要 ID 類別/提示與 unlabeled ID 資料做選層；不是同一輸入 patch 的層軌跡，也不是 TSAD。
- **X-Mahalanobis** — Wei et al., NeurIPS 2025, [論文](https://proceedings.neurips.cc/paper_files/paper/2025/hash/d033407a1a4b7a75cd5f9e4575ad9fb5-Abstract-Conference.html). 把預訓練 Transformer 多層表徵按計算出的權重融合，對融合特徵做 Mahalanobis OOD；摘要報告 zero-shot 與 fine-tuning 兩種設定，並指出有 ID 資料時可用 parameter-efficient fine-tuning。摘要沒有詳述 zero-shot 設定估計 Mahalanobis 分布所需資料，因此不把它一概稱為 training-free。不同於用單視窗內的 layer-to-layer trajectory 作局部 score。
- **OODformer** — Koner et al., BMVC 2021, [arXiv:2107.08976](https://arxiv.org/abs/2107.08976). 以 ViT 的 contextualized representation、latent similarity 與分類信心做影像 OOD，attention 是模型上下文機制，不是單獨的 attention entropy 異常分數。

## Attention 與影像異常先例

- **Leveraging Visual Attention for OOD** — Cultrera, Seidenari & Del Bimbo, ICCV Workshops 2023, [CVF Open Access](https://openaccess.thecvf.com/content/ICCV2023W/OODCV/html/Cultrera_Leveraging_Visual_Attention_for_out-of-Distribution_Detection_ICCVW_2023_paper.html), DOI [10.1109/ICCVW60793.2023.00479](https://doi.org/10.1109/ICCVW60793.2023.00479). 將 ViT attention heatmap 作為輸入，訓練 convolutional autoencoder 重建，重建誤差用於 OOD。它不是直接用凍結模型的 attention entropy。
- **AttEntropy** — Lis et al., BMVC 2024, [arXiv:2212.14397](https://arxiv.org/abs/2212.14397). 以 segmentation Transformer 的 patch-wise outgoing attention Shannon entropy 協助對新物件／新域分割，屬 open-set/unknown-object segmentation，不是 time-series anomaly detection 或 image-level OOD ranker。這是 attention entropy 訊號的先例。
- **DADF** — Yao et al., *Visual Anomaly Detection via Dual-Attention Transformer and Discriminative Flow*, [arXiv:2303.17882](https://arxiv.org/abs/2303.17882). 用預訓練多尺度特徵、self/memory attention Transformer 重建與 normalizing-flow likelihood；以正常資料訓練，和 no-fit frozen encoder 不同。
- **ADTR** — You et al., *Anomaly Detection Transformer with Feature Reconstruction*, [arXiv:2209.01816](https://arxiv.org/abs/2209.01816). 訓練 Transformer 重建預訓練特徵，透過重建差異辨識影像異常；不是原 ViT 自己的單窗內部 trajectory score。
- **Learning to Be a Transformer to Pinpoint Anomalies** — Costanzino et al., IEEE Access 2025, [arXiv:2407.04092](https://arxiv.org/abs/2407.04092). 凍結 ViT 作 teacher，另訓練 shallow MLP students，以正常影像模仿 teacher self-attention 所誘導的 patch mapping；異常用 student/teacher discrepancy 定位。概念上近於內部轉換差異，但需 normal-only student fitting，且是工業影像。
- **DVT-AD** — Wong et al., ICASSP 2026, [DOI:10.1109/ICASSP55912.2026.11464870](https://doi.org/10.1109/icassp55912.2026.11464870). Crossref verifies the title, authors, venue, and page range; the title identifies it as unsupervised anomaly detection via simple self-distillation. The full text/abstract was not independently retrieved in this review, so no finer method claims or numerical comparisons are made here. It is a confirmed visual-UAD/self-distillation precedent, but whether it has closer frozen-feature mechanics requires full-text inspection.
- **VisualAD** — Hou et al., 2026, [arXiv:2603.07952](https://arxiv.org/abs/2603.07952). frozen ViT 上插入 learnable normal/anomaly tokens，使用 multi-layer patch maps、空間 cross-attention 與 learned alignment；於輔助工業資料訓練。已覆蓋多層 patch anomaly map 的概念，但不是不訓練的內部處理軌跡。

## 最直接比較：ViT4TS

- **ViT4TS** 是 He, Alnegheimish & Reimherr, *Harnessing Vision-Language Models for Time Series Anomaly Detection*, [arXiv:2506.06836](https://arxiv.org/abs/2506.06836) 的視覺篩選階段。每個時間視窗繪成線圖，使用 frozen CLIP 的最後一層 patch tokens，跨窗多尺度 cross-patch nearest matching，將 patch map 回投到 point score。作者主表使用其 own benchmark protocol / F1-max，不能與本 pilot 的 lab VUS-PR 數字直接對照。
- 本候選訊號仍需序列視窗做 typical-value rank 校準；因此不是完全不看序列內其他窗。差異是窗內 raw 指標先由 layer trajectory/attention/norm 給出，校準不查相似副本、不做 kNN，也沒有 cross-window embedding retrieval。由於 calibration 對重複比例仍敏感，不能僅憑機制宣稱 repeat-robust，必須看 toy。

## 先例判決

**不支持**「首個用 ViT 中間層／attention／層間變化做 OOD 或異常偵測」；已有 BLOOD、X-Mahalanobis、Mysteries of the Deep、AttEntropy、teacher-student feature-transfer anomaly detection 等。DVT-AD 確認是 2026 視覺 UAD/self-distillation 先例，但本輪未取得全文，不對其更具體的 feature-transfer 機制下結論。**可能的狹義差異**僅是 frozen OpenCLIP ViT 對時序線圖的同 patch layer-trajectory curvature，再用同序列 scalar typical-rank（無 kNN）形成點分數。即使 pilot 有效果，仍是具體組合／應用差異，不是通用 layerwise novelty。

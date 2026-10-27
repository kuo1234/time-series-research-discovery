# O1 Prior-art：label-free 時間尺度（window / subsequence length）選擇與融合

**日期**：2026-10-24　**範圍**：只讀文獻、CPU、無模型推論、無付費 API、無資料下載。　**狀態**：O1 novelty = *to be verified*（本檔不裁決 STOP/GO，裁決屬 Reviewer）。

## 1. 結論（先答四題）

**(1) 有沒有人已做「training-free、對繪圖影像做多時間尺度打分、用 frozen ViT」（= O1 本身）？** 在本次檢索範圍內（OpenAlex、alphaXiv discover_papers、arXiv API、web search；見 §6）**沒有找到**。最近的五個都缺至少兩個條件：
- [ITF-TAD](https://arxiv.org/abs/2408.14756)：training-free image-foundation-model TSAD，但影像是 CWT scalogram（尺度在頻率軸、以 PCA 早期融合），window 固定 256，PatchCore 記憶由正常訓練資料建立。
- [VETime](https://arxiv.org/abs/2602.16681)：用 ACF 估 fold period 決定影像幾何，但只有單一尺度，且在 0.5B 合成點上 pre-train、1D/2D 由學習到的 router 融合。
- [KALEIDO](https://arxiv.org/abs/2610.04786)：同一序列渲染多個 fold geometry、單一凍結 MAE、再融合——結構上最像 (a)，但是 forecasting，fold geometry 而非時間跨度，且融合 gate 以驗證集目標擬合。
- [TAMA](https://arxiv.org/abs/2411.02465)：繪圖影像 + 固定滑窗；「multi-scaled self-reflection」只是對已偵測區域放大重問 LMM（付費 API）。
- [ViTs](https://arxiv.org/abs/2510.04710)：以 image rescaling 吸收不同 window 長度，但 window/resize factor 人工設定（KPI/WSD 200/1、Yahoo 100/0.5），且為 trained VLM。

另外，ViT4TS 原文自己把 adaptive patch/window sizing 列為 future work（[arXiv 2506.06836](https://arxiv.org/abs/2506.06836) 後段 window-size 分析處），其「multi-scale」指 ViT 特徵的空間鄰域池化，不是多時間窗。**這是「在我的檢索中不存在」，不是「已證明不存在」。**

**(2) 除 ACF 外最強的 label-free must-beat 是什麼？** 在唯一把 window-size selection 放到異常偵測上評比的研究中（[Ermshaus et al.](https://doi.org/10.1007/978-3-031-24378-3_6)，HUAB 250 條 UCR 異常序列 + MP-discord），F1 排名為 AutoPeriod > ACF > MWF > FFT > 人工 > SuSS > RobustPeriod；前兩名顯著優於後兩名，第 3–6 名無顯著差。因此建議的 must-beat 集合：
1. TSB-AD `find_length`（ACF；含 fallback=125、上限 300）——Phase 1 的必備基線，另含 `find_length_rank` rank 2/3 當作現成的三尺度 ACF 集合；
2. [AutoPeriod](https://doi.org/10.1137/1.9781611972757.40)（FFT+ACF hybrid；在上述 AD 基準排名第一，差異不顯著）；
3. SuSS（最便宜：expected linear；claspy 有實作）；
4. MWF（天然輸出至多 3 個候選 window，可直接當 pyramid 的 label-free 尺度來源）；
5. 對 (a)：「跑全部尺度後 uniform / rank-mean 融合」——[TSB-AutoAD](https://doi.org/10.14778/3749646.3749699) 指出 naive ensembling 很準但運算成本高，且超過半數自動化方案不顯著優於隨機選，所以「隨機選一個尺度」也要放進比較；
6. 偵測器家族的對照：MERLIN / MADRID / GDFlex 式 all-length 打分（非視覺，供概念對照，不一定要重跑）。

**(3) 有沒有證據顯示便宜的 selector 可以「不跑全部尺度」就選出尺度？** 有，但只在「window 長度 ≈ 週期」的意義上：
- ACF / FFT / AutoPeriod / RobustPeriod 只用原始序列；SuSS 用 summary statistics 做 exponential + binary search（[ClaSS](https://arxiv.org/abs/2310.20431) 稱 expected linear、worst-case log-linear）；MWF 掃移動平均變異數的局部極小值。Ermshaus 的結論是這些方法找的是**週期**，在週期能代表異常尺度時與人工標註相當，motif 任務則失敗。
- 視覺側：VETime 用 ACF 決定 fold period、KALEIDO 用 FFT+ACF 產生 arms、[SPIRAL](https://doi.org/10.1007/s10994-026-07134-7) 用 ACF 選 window 再做 TS2I——但三者都沒有拿「選出的尺度」對「oracle 尺度」做評比。
- detector 層級（不是 scale）：[RAMSAD](https://arxiv.org/abs/2610.20243) 以相似序列檢索選 detector，延遲 20 ms，在選少數 detector 時追平跑全池的 ensemble；代價是依賴離線知識庫、OOD 會掉（TSB-AutoAD 亦指出）。
- 反面：MERLIN / MADRID 並沒有「免跑全部」——它們跑全部長度，靠重用前一長度結果與 anytime 排序降低成本（MADRID 機制僅讀到摘要，細節為第二來源，見 §5）。
- **我沒有找到**「用便宜的線上代理（例如分數峰度、事件密度）為 plot-image/ViT 偵測器挑尺度」的工作。

**(4) 保守地說，O1 還剩什麼是獨特的？**
- 原理層級**不是**新的：label-free per-series window 選擇（A01–A07）、多長度打分與跨長度正規化/融合（MERLIN、MADRID、GDFlex、MAD）、ACF 選 window 餵視覺 AD（SPIRAL、VETime）、多幾何渲染 + 單一凍結視覺骨幹（KALEIDO）都已存在。沒有任何一筆在 O1 的完整設定（training-free + plot image + frozen ViT + cross-patch 記憶）上 SUBSUMES O1；PARTIAL 共 (a) 6 筆、(b) 11 筆（見 CSV）。
- 尚未見前案、但**只能寫成「未找到」**的三處：(i) 把時間跨度/像素比當作 frozen-ViT cross-patch transductive memory 的控制軸，並量測其效應；(ii) 以「事件尺度（密度）」而非「週期」為依據的 label-free selector（Ermshaus 明言現有 WSS 在找週期；A3/A4 的事件 99.6%/99.8% 為單點，這類事件尺度與週期的關係未被任何前案檢驗）；(iii) 在同一個凍結 ViT 內做「粗窗篩選 → 細窗複核」的尺度 cascade（最近：TAMA 放大複核用 LMM、CARE 為 trained 的 point-wise cascade、MADRID 為 anytime discord）。
- 因此 novelty 敘述應限縮為「把已知的 label-free 選擇/融合移植到 ViT4TS 的時間-像素尺度並檢驗其在 Yahoo A3/A4 的效應」，且必須先通過 §1(2) 的 must-beat；若 ACF/SuSS/AutoPeriod 或 uniform 融合已達到 oracle 窗的大部分增益，則依 #20 的規則 O1 的機制主張就不成立。
- 一個要在 Phase R/G1 前先釐清的風險：TSB-AD 的 ACF 在 `final_period>300` 或找不到峰時回傳 125；SuSS/ACF 選到的長度與 A3/A4 的 oracle（28 點）是否接近，**本次沒有資料、未檢驗**。

## 2. 關鍵證據細節

**TSB-AD `find_length`（程式碼已讀）**：取前 ≤20000 點，`acf(nlags=400, fft=True)`，略過前 3 個 lag，取 ACF 局部極大值中最高者的 lag 作為 window；>300 或失敗回傳 125；`find_length_rank(rank=1/2/3)` 依序給第 1/2/3 候選峰；多變量輸入回傳 0。MMPAD 技術報告（[arXiv 2604.02445](https://arxiv.org/abs/2604.02445)）說明其 MP 提交的 m 也直接取自同一個 ACF 估計器、未調參。

**MERLIN（[ICDM 2020](https://doi.org/10.1109/ICDM50108.2020.00147)，長版已讀）**：需要 MinL/MaxL；對每個長度跑 DRAG，threshold r 由前一長度的 discord 距離設定（起始 r = 2√MinL，之後 0.99×前一距離，再之後用前 5 個距離的 mean−2std）；輸出每個長度一個 discord。長版以 Yahoo 某個子集為動機：長度 8 的 discord 在該例完全正確（抽出的文字未指明 A1–A4）。→ 對 Yahoo 類短事件，「短尺度 discord 有效」已有先例。

**VETime**：fold period 由 ACF 估計（非週期樣本預設 √L）、調成 ViT patch 的倍數、縮放到 224×224；長序列用固定 5000 的滑窗；訓練在 0.5B 合成點。→ ACF 在視覺 TSAD 中已是「決定時間-像素幾何」的標準做法，但只決定一個尺度。

**KALEIDO**：週期偵測（FFT+ACF）→ K 個 fold geometry → 單一預訓練 MAE 逐一 inpaint → convex per-position gate（驗證集擬合）+ 固定 λ=0.75 的 zero-shot anchor。文中直言沒有單一幾何處處最佳。

**SPIRAL（Machine Learning 2026）**：「ACF 驅動的 window 選擇」+ spiral TS2I + autoencoder 重建（三種視覺骨幹、frozen/progressive-unfreezing/differential-LR 三種遷移策略），在 23 個 TSB-AD 資料集上評比；PRISM（同組）則固定 L=20，並明說逐序列 ACF 選窗是「未做的潛在增益」。

**GDFlex（[KDD 2025](https://doi.org/10.1145/3711896.3736977)）**：以 length-normalized Euclidean distance 跨多個時間尺度偵測，並做 Euclidean/z-norm 偏差校正（僅讀摘要與引言片段；引言片段另稱 DAMP 內含 length-selection 工具）。

## 3. 紀錄總表（完整欄位見 CSV）

欄位 O1(a) = 多尺度 pyramid + label-free 融合；O1(b) = 每序列 label-free 選單一尺度；D = budgeted/coarse-to-fine/cascade/anytime。判定尺度：SUBSUMES（同設定同機制）> PARTIAL（機制相同、設定不同）> ADJACENT（相關但機制不同）> NONE。

### A. Window / subsequence-length selection

| ID | 標題 | 年/狀態 | 指標 | O1(a) | O1(b) | D | 閱讀深度 |
|---|---|---|---|---|---|---|---|
| A01 | Window Size Selection in Unsupervised Time Series Analytics: A Review and Benchmark (Er… | 2023 · AALTD 2022 workshop paper, LNAI 13812 pp.83-1… | doi:10.1007/978-3-031-24378-3_6 | ADJACENT | PARTIAL | NONE | full text read (algorithms Sec.3 + AD results Sec.4… |
| A02 | The Elephant in the Room: Towards A Reliable Time-Series Anomaly Detection Benchmark (T… | 2024 · NeurIPS 2024 (OpenAlex: neural information pr… | doi:10.52202/079017-3437 | ADJACENT | PARTIAL | NONE | code read (slidingWindows.py); paper abstract not r… |
| A03 | Matrix Profile for Time-Series Anomaly Detection: A Reproducible Open-Source Benchmark … | 2026 · arXiv technical report (cs.*; 2026-04-02) | arXiv:2604.02445 | NONE | PARTIAL | NONE | abstract + experiment-setup sections read |
| A04 | ClaSP: parameter-free time series segmentation (SuSS origin) / Raising the ClaSS of Str… | 2023 · DMKD 2023 (ClaSP); PVLDB 17(8) 2024 (ClaSS) | doi:10.1007/s10618-023-00923-x ; doi:10.14778/3… | NONE | ADJACENT | NONE | ClaSP abstract (OpenAlex) + ClaSS passage via searc… |
| A05 | On Periodicity Detection and Structural Periodic Similarity (Autoperiod; Vlachos, Yu, C… | 2005 · SDM 2005 | doi:10.1137/1.9781611972757.40 | NONE | ADJACENT | NONE | abstract (OpenAlex) + description in A01 |
| A06 | RobustPeriod: Robust Time-Frequency Mining for Multiple Periodicity Detection (Wen et a… | 2021 · SIGMOD 2021 | doi:10.1145/3448016.3452779 | ADJACENT | ADJACENT | NONE | abstract (OpenAlex) |
| A07 | Multi-Window-Finder: Domain Agnostic Window Size for Time Series Data (MWF; Imani & Keo… ⚠UNVERIFIED | 2021 · MileTS workshop 2021 (per A01 reference list) | UNVERIFIED primary (no DOI found); described in… | ADJACENT | PARTIAL | NONE | secondary description only (A01 full text); primary… |
| A08 | AutoTSAD: Unsupervised Holistic Anomaly Detection for Time Series Data (Schmidl, Nauman… | 2024 · PVLDB 17(11):2987-3002 | doi:10.14778/3681954.3681978 | ADJACENT | ADJACENT | NONE | abstract + two PDF snippets via search |
| A09 | Unsupervised Model Selection for Time-series Anomaly Detection (Goswami et al.) | 2022 · arXiv preprint 2022-10-14 (venue not confirme… | arXiv:2210.01078 | NONE | ADJACENT | NONE | abstract + experimental setup read |
| A10 | Choose Wisely: An Extensive Evaluation of Model Selection for Anomaly Detection in Time… | 2023 · PVLDB 2023 | doi:10.14778/3611479.3611536 | NONE | ADJACENT | ADJACENT | abstract (first ~900 chars via OpenAlex) |
| A11 | TSB-AutoAD: Towards Automated Solutions for Time-Series Anomaly Detection (Liu, Lee, Pa… | 2025 · PVLDB 18 | doi:10.14778/3749646.3749699 | ADJACENT | ADJACENT | PARTIAL | full abstract read (OpenAlex) |
| A12 | Retrieval Over Training: Similarity search-based Model Selection for Time Series Anomal… | 2026 · arXiv preprint 2026-10-14 | arXiv:2610.20243 | NONE | ADJACENT | ADJACENT | abstract + intro + selection-latency section read |
| A13 | Generalist Representation, Specialist Detection: TS-Router for Time-Series Anomaly Dete… | 2026 · arXiv preprint 2026-10-01 | arXiv:2610.00978 | NONE | ADJACENT | ADJACENT | abstract read |

### B. Multi-length / multi-scale anomaly detection

| ID | 標題 | 年/狀態 | 指標 | O1(a) | O1(b) | D | 閱讀深度 |
|---|---|---|---|---|---|---|---|
| B01 | MERLIN: Parameter-Free Discovery of Arbitrary Length Anomalies in Massive Time Series A… | 2020 · ICDM 2020 (pp.1190-1195) | doi:10.1109/ICDM50108.2020.00147 | PARTIAL | PARTIAL | ADJACENT | long version PDF read (abstract, intro, MERLIN algo… |
| B02 | MERLIN++: parameter-free discovery of time series anomalies (Nakamura, Mercer, Imamura,… | 2023 · DMKD 37(3), online 2023-01-16 | doi:10.1007/s10618-022-00876-7 | PARTIAL | PARTIAL | ADJACENT | abstract (via ResearchGate snippet) |
| B03 | Matrix Profile XXX: MADRID: A Hyper-Anytime and Parameter-Free Algorithm to Find Time S… | 2023 · ICDM 2023 (pp.1199-1204) | doi:10.1109/ICDM58522.2023.00148 | PARTIAL | PARTIAL | PARTIAL | abstract only (PDF host blocked: Dropbox CDN subdom… |
| B04 | Generalized Discords for Time Series Anomaly Detection with Flexible Subsequence Length… | 2025 · KDD 2025 (V.2), pp.1013-1024, published 2025-… | doi:10.1145/3711896.3736977 | PARTIAL | PARTIAL | NONE | abstract + intro snippet |
| B05 | Matrix Profile Goes MAD: Variable-Length Motif And Discord Discovery in Data Series (Li… | 2020 · DMKD 34(4):1022-1071 (2020) | doi:10.1007/s10618-020-00685-w ; arXiv:2008.134… | PARTIAL | ADJACENT | ADJACENT | abstract + introduction read |
| B06 | Matrix Profile XX: Finding and Visualizing Time Series Motifs of All Lengths using the … | 2019 · IEEE ICBK 2019 | doi:10.1109/icbk.2019.00031 | ADJACENT | ADJACENT | ADJACENT | abstract (partial) |
| B07 | Matrix Profile XI: SCRIMP++: Time Series Motif Discovery at Interactive Speeds | 2018 · ICDM 2018 | doi:10.1109/icdm.2018.00099 | NONE | NONE | ADJACENT | abstract (partial, ~900 chars) |
| B08 | Matrix Profile XXIV: Scaling Time Series Anomaly Detection to Trillions of Datapoints a… | 2022 · KDD 2022 pp.1173-1182; journal version DMKD 3… | doi:10.1145/3534678.3539271 | NONE | ADJACENT | ADJACENT | long version PDF partially read (intro, definitions… |
| B09 | Panache: One-Pass Motif Discovery at Every Window Length (Ranade) | 2026 · arXiv preprint 2026-07-20 (independent resear… | arXiv:2607.17481 | NONE | NONE | ADJACENT | abstract + related work |
| B10 | TimesNet: Temporal 2D-Variation Modeling for General Time Series Analysis (Wu et al.) | 2023 · ICLR 2023 | arXiv:2210.02186 ; doi:10.48550/arxiv.2210.02186 | ADJACENT | ADJACENT | NONE | method section grep-read |
| B11 | MSCRED: A Deep Neural Network for Unsupervised Anomaly Detection and Diagnosis in Multi… | 2019 · AAAI 2019 | doi:10.1609/aaai.v33i01.33011409 | ADJACENT | NONE | NONE | abstract (partial) |
| B12 | CrossAD: Time Series Anomaly Detection with Cross-scale Associations and Cross-window M… | 2025 · NeurIPS 2025 | arXiv:2510.12489 ; doi:10.52202/085713-4605 | ADJACENT | NONE | NONE | abstract + intro |
| B13 | No Scale Left Behind: Multi-Scale Autoencoder with Bi-directional Attention for TSAD (M… | 2026 · arXiv preprint 2026-09-29 | arXiv:2609.38004 | ADJACENT | NONE | NONE | abstract + intro |
| B14 | COMET: Codebook-based Online-adaptive Multi-scale Embedding for Time-series Anomaly Det… | 2026 · arXiv v2 2026-02-03 (venue not stated in text… | arXiv:2602.01635 | ADJACENT | NONE | NONE | abstract + intro |
| B15 | PaAno+: Multiscale Encoding and Cross-Variable Attention for Time Series Anomaly Detect… | 2026 · arXiv preprint 2026-06-18 | arXiv:2606.20055 | ADJACENT | NONE | NONE | abstract + experiment setup |
| B16 | SCAN: Enhance Time Series Anomaly Detection via Multi-Scale Neighborhood-Centered Clust… | 2026 · arXiv preprint 2026-06-17 | arXiv:2606.19255 | ADJACENT | NONE | NONE | abstract only |
| B17 | Lightweight Multi-Scale Anomaly Detection for Resource-Constrained Edge Devices (LMSAE) | 2026 · arXiv preprint 2026-07-14 | arXiv:2607.12599 | ADJACENT | NONE | ADJACENT | abstract + method grep |
| B18 | Fast and Accurate Anomaly Detection in Time Series (Haar DWT + t-test; Mele, Cafaro, Co… | 2026 · arXiv preprint 2026-07-02 | arXiv:2607.02046 | ADJACENT | NONE | NONE | abstract + method grep |
| B19 | Disjoint or Overlapping? Inference Windowing for Reconstruction-Based Time Series Anoma… | 2026 · arXiv preprint 2026-06-02 | arXiv:2606.09874 | NONE | NONE | NONE | abstract |

### C. Vision / image-rendered time series (+ adjacent image-AD)

| ID | 標題 | 年/狀態 | 指標 | O1(a) | O1(b) | D | 閱讀深度 |
|---|---|---|---|---|---|---|---|
| C01 | VETime: Vision Enhanced Zero-Shot Time Series Anomaly Detection | 2026 · NeurIPS 2026 (per earlier landscape; arXiv v2) | arXiv:2602.16681 | ADJACENT | PARTIAL | NONE | method sections grep-read (Traceable Image Conversi… |
| C02 | VisionTS: Visual Masked Autoencoders Are Free-Lunch Zero-Shot Time Series Forecasters | 2024 · ICML 2025 | arXiv:2408.17253 | NONE | ADJACENT | NONE | method + appendix A.2 read |
| C03 | VisionTS++: Cross-Modal Time Series Foundation Model with Continual Pre-trained Vision … | 2025 · arXiv preprint | arXiv:2508.04379 | NONE | ADJACENT | NONE | abstract + method grep |
| C04 | KALEIDO: Input-Space Adaptation of a Vision Model for Time-Series Forecasting Through G… | 2026 · NeurIPS 2026 FMTS workshop (accepted, per arX… | arXiv:2610.04786 | PARTIAL | PARTIAL | NONE | abstract + method overview read |
| C05 | Training-Free Time-Series Anomaly Detection: Leveraging Image Foundation Models (ITF-TA… | 2024 · arXiv preprint 2024-08-27 (venue not confirme… | arXiv:2408.14756 | ADJACENT | NONE | NONE | abstract + method grep |
| C06 | See it, Think it, Sorted: Large Multimodal Models are Few-shot Time Series Anomaly Anal… | 2024 · arXiv preprint 2024-11-04 (venue not confirme… | arXiv:2411.02465 | ADJACENT | NONE | PARTIAL | method section read (Multi-scaled Self-reflection p… |
| C07 | ViTs: Teaching Machines to See Time Series Anomalies Like Human Experts | 2025 · The Web Conference (venue string from Semanti… | arXiv:2510.04710 | ADJACENT | ADJACENT | NONE | abstract + intro + experiment setup |
| C08 | PRISM: Powerful Time Series to Image (TS2I) Representations for Multivariate Anomaly De… | 2026 · arXiv preprint 2026-08-04 (venue UNVERIFIED) | arXiv:2608.03926 | NONE | ADJACENT | NONE | abstract + setup |
| C09 | SPIRAL: A Novel Time Series to Image (TS2I) Transformation Method for Vision-Based Anom… | 2026 · Machine Learning (Springer), doi 10.1007/s109… | doi:10.1007/s10994-026-07134-7 | NONE | PARTIAL | NONE | full text PDF located; abstract + contributions/wor… |
| C10 | Harnessing Vision-Language Models for Time Series Anomaly Detection (ViT4TS/VLM4TS; anc… | 2025 · AAAI 2026 Oral | arXiv:2506.06836 ; doi:10.1609/aaai.v40i26.39319 | NONE | NONE | NONE | relevant sections re-read (window/multi-scale/appen… |
| C11 | VAN-AD: Visual Masked Autoencoder with Normalizing Flow for Time Series Anomaly Detecti… | 2026 · IEEE TDSC (per Semantic Scholar, earlier sess… | arXiv:2603.26842 | NONE | NONE | NONE | abstract + sensitivity section |
| C12 | MuSc: Zero-Shot Industrial Anomaly Classification and Segmentation with Mutual Scoring … | 2024 · ICLR 2024 (per earlier project notes; not re-… | arXiv:2401.16753 | ADJACENT | NONE | NONE | abstract |
| C13 | Keep the Needle, Prune the Haystack: Defect-Preserving Token Pruning for Efficient Zero… | 2026 · arXiv preprint 2026-08-04 | arXiv:2608.03681 | NONE | NONE | ADJACENT | abstract |

### D. Budgeted coarse-to-fine / cascade / anytime

| ID | 標題 | 年/狀態 | 指標 | O1(a) | O1(b) | D | 閱讀深度 |
|---|---|---|---|---|---|---|---|
| D01 | CARE: A Cascaded Framework for Efficient and Reliable Time Series Anomaly Detection | 2026 · arXiv preprint 2026-08-03 | arXiv:2608.01885 | NONE | NONE | PARTIAL | abstract + method overview |
| D02 | Hierarchical coarse-to-fine anomaly detection for high-dimensional time series (Lu & Zh… | 2026 · Scientific Reports (accepted 2026-08-10, arti… | doi:10.1038/s41598-026-66814-5 | NONE | NONE | ADJACENT | abstract (OpenAlex) + earlier-session correction |
| D03 | TimeRLM: Recursive Language Models Enable Precise Anomaly Localization in Long-Context … | 2026 · arXiv v2 2026-09-06 | arXiv:2608.03391 | NONE | NONE | ADJACENT | abstract + intro + setup grep |
| D04 | AnomaMind: Agentic Time Series Anomaly Detection with Tool-Augmented Reasoning | 2026 · arXiv v2 2026-02-14 | arXiv:2602.13807 | NONE | NONE | ADJACENT | abstract + intro |
| D05 | TSRouter: graph-based dynamic routing of modality and model for time-series reasoning | 2026 · COLM 2026 (PDF footer) | arXiv:2607.08940 | NONE | NONE | ADJACENT | abstract |
| D06 | GPU-Accelerated Time Series Anomaly Detection using Matrix Profile ⚠UNVERIFIED | 2026 · ACM (DOI from search result; year/venue UNVER… | doi:10.1145/3799830.3799839 (UNVERIFIED) | ADJACENT | NONE | ADJACENT | search snippet only |

## 4. 與先前紀錄的差異 / 更正
- Lu & Zhang（Sci Rep 2026）：非視覺（PCA coarse gate + fine detector，合成資料），只作 budgeted screening 的形式前案（D02）。
- MLLM4TS 不在本次範圍（先前已排除：未引用 VLM4TS、為 trained、TSB-AD-M）。
- MADRID/GDFlex 的方法段未能取得原文（見 §5），其機制描述不得當作已驗證事實引用。

## 5. 限制與未驗證
- **MADRID 方法段未讀**：論文 PDF 只掛在作者頁的 Dropbox 連結；Dropbox 下載會導向隨機子網域，allowlist 無法涵蓋，已停止重試。B03 只讀到摘要；「三個錨點長度 minL/midL/maxL、MASS 初始化剪枝門檻、length-normalised 融合」來自第二來源（GPU-MP 論文片段、aeon PR），**UNVERIFIED**。
- **GDFlex 方法段未讀**（ACM 付費牆），只讀摘要與引言片段。
- **MWF 原論文**（Imani & Keogh, MileTS 2021）沒有 DOI 也未取得，僅由 Ermshaus §3.4 描述（A07，UNVERIFIED primary）。
- **D06**（GPU-accelerated MP, ACM DOI 來自搜尋結果）只讀到搜尋片段，未讀摘要，UNVERIFIED。
- 多筆 2026 預印本（B13–B18、C08、D01、D03、D04）僅讀摘要/引言/部分方法段，venue 未確認；MSCRED（B11）的多尺度細節未讀。
- 「沒找到」≠「不存在」：OpenAlex 對近期論文引用/索引不全（先前已觀察到）；alphaXiv discover_papers 為語意檢索、有召回上限；arXiv API 的布林查詢多半無結果。
- 所有數字（排名、準確率、延遲、加速倍數、程式碼 star/license）均取自上述已讀來源或 GitHub API 回傳；O1 專案自身的 A3/A4 數字（99.6%/99.8% 單點事件等）取自先前 session 的記憶，本次未重算。

## 6. 檢索方式（涵蓋）
alphaXiv `discover_papers` 8 次（window selection / vision-rendered / cascade / multi-scale training-free / ViT4TS 後續 / 2024+ 視窗自動化 / 多窗融合）、arXiv API 12 次（多數布林查詢無結果）、OpenAlex（含 abstract_inverted_index）逾 40 次、web search 6 次（Ermshaus、MERLIN、DAMP、GDFlex、MADRID、AutoTSAD），並直接讀取：Ermshaus PDF、MERLIN 與 DAMP 長版 PDF、TSB-AD `slidingWindows.py`、SPIRAL 全文 PDF、30 餘份 arXiv 全文（經 alphaXiv）。程式碼是否存在以 GitHub API 或 alphaXiv 讀取確認；未開啟者已標註。

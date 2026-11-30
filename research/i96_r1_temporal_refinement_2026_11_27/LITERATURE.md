# i96 R1：時間軸 guided feature refinement 文獻調查（2026-11-27）

範圍：R1 用高解析度的原始時間序列當 guide，在 memory matching 之前，把凍結 CLIP ViT-B/16 的 patch token 沿時間軸細化（例如 15→60 個時間位置）。R2 是 wavelet／多尺度原始 guide。R5 是讓預訓練 patch kernel 以 stride 8/4 做重疊 patch embedding。

查證方式：主要資料來自 arXiv abs/HTML 全文（以關鍵字擷取段落）、GitHub API 與 LICENSE 原檔。標成 **[unverified]** 的項目沒有在一手來源中確認，可能只是依記憶或二手摘要寫下。

---

## 0. 基線：ViT4TS / VLM4TS（R1 要改的對象）

| 項目 | 內容 |
|---|---|
| 引用 | He, Z., Alnegheimish, S., Reimherr, M. *Harnessing Vision-Language Models for Time Series Anomaly Detection*. arXiv:2506.06836（2025-06-07），AAAI 2026 Oral（依 arXiv comment）。 |
| URL | https://arxiv.org/abs/2506.06836 ；code：https://github.com/ZLHe0/VLM4TS（GitHub API 未偵測到 license → **未授權，預設保留所有權利**） |
| 機制 | 用滑動窗把序列畫成 `L_w×L_w` 的線圖，每個時間點對應一個像素欄，y 軸範圍取全序列的 min/max。接著用 OpenCLIP ViT-B/16（LAION-400M）取 patch map，以 kernel 2×2、3×3、stride 1 做 avg-pool 得到多尺度特徵。打分時做跨 patch 的 cos 距離 min 匹配：主實驗用 median-reference，appendix 另有 min-reference。各尺度 map 上採樣回 base patch 解析度後，以 harmonic mean 融合。 |
| 訓練 | 不訓練（zero-shot、label-free）；第二階段 VLM4TS 用 GPT-4o 驗證。 |
| 解析度 | 論文預設 window = 224，對應 14×14 token，每個 token 約 16 個時間點。本專案設定為 240 點 → 15×15。**論文自己的 ablation**：把 window 縮到 28（每個時間點約 8 px），Yahoo A3/A4 的 Max-F1 從 0.614/0.565 升到 0.906/0.844；但這需要渲染多得多的圖。 |
| 與 R1 的關係 | 論文已經點出「預設 patch size 會把多個點異常合併成寬峰」這個時間解析度問題，解法是用更短的窗（成本更高），沒有做 feature 細化。 |

---

## 1. 特徵上採樣（feature upsampling）主線

### 1.1 FeatUp（Fu et al., ICLR 2024）
- 引用：Fu, S., Hamilton, M., Brandt, L., Feldman, A., Zhang, Z., Freeman, W. T. *FeatUp: A Model-Agnostic Framework for Features at Any Resolution*. ICLR 2024. arXiv:2403.10516.
- URL：https://arxiv.org/abs/2403.10516 ；code：https://github.com/mhamilton723/FeatUp（**MIT**）
- 核心機制：分兩種變體。(a) **JBU 變體**：多層參數化的 Joint Bilateral Upsampler 疊起來，每層 2×，用 RGB 當 range guide。(b) **Implicit 變體**：每張圖各自擬合一個 implicit network。兩者都用 multi-view consistency loss：上採樣後的特徵再降採樣，要與不同 jitter 視角下的低解析特徵一致，概念類似 NeRF。
- 訓練需求：JBU 是**每個 backbone 做一次 dataset-level 自監督訓練**（CAM 實驗在 ImageNet train 訓練 2,000 steps）。Implicit 是 **per-image 最佳化**；Upsample Anything 論文報告每張 224 圖平均約 49 s。
- Guide：原始 RGB 影像。
- 解析度倍率：主要實驗 14×14→224×224（16×）；官方首頁宣稱 16–32×。
- 是否評估 AD／dense matching：**否**。評估的是 CAM、linear-probe 語意分割與深度、end-to-end 分割。
- 對 R5 的直接意義：FeatUp 把「更大輸入」和「更小 transformer stride」當 baseline，結論是兩者會引入雜訊或模糊，而且受記憶體限制，該設定下只算得到 8×。論文另指出 stride 至少為 1，所以 ViT-S/16 最多 16×。

### 1.2 FeatSharp（Ranzinger et al., NVIDIA, ICML 2025）
- 引用：Ranzinger, M., Heinrich, G., Molchanov, P., Kautz, J., Catanzaro, B., Tao, A. *FeatSharp: Your Vision Model Features, Sharper*. ICML 2025. arXiv:2502.16025.
- URL：https://arxiv.org/abs/2502.16025 ；code：https://github.com/NVlabs/FeatSharp（**NVIDIA Source Code License**，非 OSI 授權，通常限非商業／研究用途；細部條款 **[unverified]**）
- 核心機制：以 FeatUp 的 JBU 為底，加入 (1) de-bias 模組，在上採樣前去掉 ViT 的固定位置偏差；(2) tile mosaic：把圖切成 2×2 tiles，每塊 resize 回 encoder 輸入尺寸後各自 encode 再拼回去，作為高解析 guide；(3) 最後用一個 local attention block 融合。倍率以質因數分解成多個 JBU_k，可用任意整數倍。
- 訓練需求：每個 backbone 做 dataset-level 訓練，沿用 multi-view consistency。
- Guide：RGB 加上 tile 特徵。tile 特徵本身就是**額外的 encoder 前向計算**，不是純影像訊號。
- 倍率：整數倍；論文主要展示 2×/3×/4× 等級 **[實驗中確切倍率組合 unverified]**。
- AD／dense matching：**否**，評估分割、深度、RADIO agglomerative 蒸餾。
- 對 R1 的意義：tiling 等於「放大局部後重新 encode」，對應到 TS 就是把子窗放大重繪後再 encode。這是 R1 必須比較的高成本對照（見 §6）。

### 1.3 LoftUp（Huang et al., ICCV 2025 Oral）
- 引用：Huang, H., Chen, A., Havrylov, V., Geiger, A., Zhang, D. *LoftUp: Learning a Coordinate-Based Feature Upsampler for Vision Foundation Models*. ICCV 2025. arXiv:2504.14032.
- URL：https://arxiv.org/abs/2504.14032 ；CVF：https://openaccess.thecvf.com/content/ICCV2025/papers/Huang_LoftUp_Learning_a_Coordinate-Based_Feature_Upsampler_for_Vision_Foundation_Models_ICCV_2025_paper.pdf ；code：https://github.com/andrehuang/loftup（**MIT**）
- 核心機制：coordinate-based cross-attention transformer，以像素座標＋RGB 為 query，對低解析 VFM 特徵做 cross-attention，直接輸出每個像素的特徵。訓練分兩階段：先用 SAM 的 class-agnostic mask 精修出高解析 pseudo-GT，再做 self-distillation。
- 訓練需求：**每個 backbone 做 dataset-level 訓練**（SA-1B 的 1M 子集），且依賴 SAM。
- Guide：RGB 與座標。
- 倍率：上採樣到輸入解析度（DINOv2-S/14 為 14×），可任意解析度。
- AD／dense matching：**否**，評估分割、深度、影片物件分割等 **[完整任務列表未逐一核對]**。

### 1.4 JAFAR（Couairon et al., NeurIPS 2025）
- 引用：Couairon, P., Chambon, L., Serrano, L., Haugeard, J.-E., Cord, M., Thome, N. *JAFAR: Jack up Any Feature at Any Resolution*. NeurIPS 2025. arXiv:2506.11136.
- URL：https://arxiv.org/abs/2506.11136 ；NeurIPS PDF：https://papers.nips.cc/paper_files/paper/2025/file/8eed150084dc3534f01ba63f9b7d32d2-Paper-Conference.pdf ；code：https://github.com/PaulCouairon/JAFAR（GitHub API 顯示 NOASSERTION，但 LICENSE 檔內容為 **Apache-2.0**）
- 核心機制：attention 式上採樣。高解析 query 取自影像的低階特徵，低解析 key 是語意特徵；兩者經 Spatial Feature Transform（SFT）調變以促進語意對齊，再做全域 attention 插值。
- 訓練需求：每個 backbone 做 dataset-level 訓練，**不需要高解析監督**。只在低倍率、低解析度下訓練（例如 8×8→32×32），就能泛化到 32×32→448×448。
- Guide：RGB。
- AD／dense matching：**否**，評估分割、深度、CAM、BEV 等。
- 對 R1 的啟示：「低倍率訓練可外推到高倍率」這一點，可用於只在少量正常窗上擬合 1D 上採樣器的設計。不過這已經不是 training-free。

### 1.5 AnyUp（Wimmer et al., ICLR 2026 Oral）
- 引用：Wimmer, T., Truong, P., Rakotosaona, M.-J., Oechsle, M., Tombari, F., Schiele, B., Lenssen, J. E. *AnyUp: Universal Feature Upsampling*. ICLR 2026 Oral. arXiv:2510.12764.
- URL：https://arxiv.org/abs/2510.12764 ；project：https://wimmerth.github.io/anyup ；code／權重：https://github.com/wimmerth/anyup（**CC-BY-4.0**）
- 核心機制：用一個 feature-agnostic layer 處理任意維度與類型的特徵，搭配 window attention 上採樣、crop-based 訓練，並以 consistency regularization 維持原特徵空間。
- 訓練需求：**只訓練一次（ImageNet，用 DINOv2 ViT-S 特徵）**。推論時不需要針對 encoder 再訓練，可直接用在 SigLIP 2、DINOv3 等未見過的特徵，屬於 encoder-agnostic 且 task-agnostic。
- Guide：RGB。
- 倍率：任意解析度到任意解析度。
- AD／dense matching：**否**。
- 對 R1 的意義：這是最容易「現成套用」到 CLIP 時序圖的方法，可當 off-the-shelf 2D-guide 對照（輸入渲染圖本身）。

### 1.6 補充：其他 training-free／encoder-agnostic 上採樣器
- **NAF**：Chambon, L. et al. *NAF: Zero-Shot Feature Upsampling via Neighborhood Attention Filtering*. arXiv:2511.18452（2025-11）。Cross-Scale Neighborhood Attention 加 RoPE，只用高解析影像當 guide，可對任何 VFM zero-shot 上採樣。code：https://github.com/valeoai/NAF（**Apache-2.0**）。「訓練一次後跨 VFM 使用」的細節 **[unverified]**。未評估 AD。
- **Upsample Anything**：Seo, M., Hamilton, M., Kim, C. *Upsample Anything: A Simple and Hard to Beat Baseline for Feature Upsampling*. arXiv:2511.16301（2025-11）。對每張圖做 test-time optimization，學一個 anisotropic Gaussian kernel（空間 × range），作者稱之為 Gaussian Splatting 與 JBU 的橋接。每張 224 圖約 0.419 s，也能上採樣深度圖或機率圖。code：https://github.com/seominseok0429/Upsample-Anything_Pytorch（GitHub API 未偵測到 license；**是否為官方 repo 屬 [unverified]**）。未評估 AD。
- **LiFT**：Suri, S. et al. *LiFT: A Surprisingly Simple Lightweight Feature Transform for Dense ViT Descriptors*. ECCV 2024. arXiv:2403.14625。每個 backbone 自監督訓練一個小型後處理網路，提升 ViT 特徵密度，評估 keypoint correspondence 等 dense matching。code／license **[unverified]**。
- **From Tokens to Pixels（CARL）**：Fromme, D. et al. *From Tokens to Pixels: Training-Free Guided Upsampling of Frozen CARL Features for Hyperspectral Imaging*. arXiv:2611.27541（2026-11-20）。對凍結特徵（1/8 解析度）比較 **JBU、guided filter、預訓練 AnyUp**，guide 有兩種：**原始高光譜影像**，或其 RGB 渲染。結果是 JBU 加高光譜 guide 讓 Boundary IoU 從 13% 升到 67%。code：https://gitlab.fb10.fh-dortmund.de/fb10-opensource/CARL-tokens-to-pixels（license 未查）。**這是與 R1「用原始感測訊號而非渲染圖當 guide、training-free」最接近的方法論先例**，只是場景是 2D 空間、非 AD。
- **Upsampling DINOv2 features for unsupervised tasks**：Docherty, R. et al. arXiv:2410.19836。用 FeatUp 的 JBU 上採樣 DINOv2 做材料分割與聚類，未評估 AD。

### 1.7 經典 guided filtering
- **Joint Bilateral Upsampling**：Kopf, J., Cohen, M. F., Lischinski, D., Uyttendaele, M. *Joint Bilateral Upsampling*. ACM TOG 26(3), SIGGRAPH 2007。以低解析解和高解析 guide 做「空間 Gaussian × guide 值差 Gaussian」的加權插值。training-free。FeatUp 有引用並參數化此方法（http://dx.doi.org/10.1145/1276377.1276497 **[DOI 依記憶，unverified]**）。
- **Guided Filter**：He, K., Sun, J., Tang, X. *Guided Image Filtering*. ECCV 2010；TPAMI 2013。在局部視窗內做線性回歸 `q = a·I + b`，O(N)，可用於 1D 訊號。PDF：https://people.csail.mit.edu/kaiming/publications/eccv10guidedfilter.pdf 。training-free。
- **Deep Guided Filter**：Wu, H. et al. CVPR 2018（arXiv:1803.05619）**[依記憶，未重新查證]**。
- 對 R1 的意義：1D JBU 或 1D guided filter 加上原始序列 guide，**就是 R1 最簡單的實作**。R1 的新意不能建立在「guided upsampling」本身。

---

## 2. Stride 縮減／重疊 patch（R5）

### 2.1 Amir et al.：Deep ViT Features as Dense Visual Descriptors
- 引用：Amir, S., Gandelsman, Y., Bagon, S., Dekel, T. arXiv:2112.05814（2021-12）。正式發表於 ECCV 2022 Workshops **[unverified]**。
- URL：https://arxiv.org/abs/2112.05814 ；code：https://github.com/ShirAmir/dino-vit-features（**MIT**），README 提供 `--stride` 參數。
- 機制：**推論時改用重疊 patch 抽取**，也就是把 patch-embedding conv 的 stride 調小，並同步插值 positional encoding。不需任何額外訓練就能得到更細的空間解析度；作者表示在其所有實驗都有效。
- 訓練：training-free。Guide：無，影像本身重新 encode。
- AD：否。但有評估 dense matching，包括 semantic correspondence 與 co-segmentation。
- 注意：FeatUp 指出 stride 縮減的 token 數與 attention 成本會暴增，還可能帶來雜訊。以 240×240、patch 16 為例：stride 8 是 29×29＝841 token，stride 4 是 57×57＝3,249 token（原本 225），self-attention 成本約平方成長。如果只沿時間軸縮小 stride（非對稱 stride，例如 (16,4)），token 數是 15×57＝855，比較可行。**非對稱 stride 在 CLIP 上是否有文獻驗證：未找到 [unverified absence]**。

### 2.2 TiViT（時間序列 → 影像的「重疊」是在渲染端）
- 引用：Roschmann, S., Bouniot, Q., Feofanov, V., Redko, I., Akata, Z. *Unlocking Pretrained Vision Transformers for Time Series Classification*. arXiv:2506.08641，GCPR 2026 Oral（依 arXiv comment）。
- URL：https://arxiv.org/abs/2506.08641 ；code：https://github.com/ExplainableML/TiViT（**MIT**）
- 機制：把序列切成長度 P＝√T、stride S＝P/10 的**重疊片段**，堆成 2D 灰階圖後送入凍結的 OpenCLIP ViT，取中間層特徵做 linear probe。重疊越多準確率越高，也讓最佳 P 的影響消失。
- 訓練：凍結 backbone 加 linear head（監督式分類）。不是 AD 主方法；搜尋摘要顯示文中有提到 anomaly detection 設定 **[內容 unverified]**。
- 對 R5 的意義：它的重疊發生在「序列 → 影像」的佈局，不是 patch-embedding stride。這屬於另一條路（渲染端增加時間冗餘），應列為對照。

---

## 3. Patch memory 型影像 AD（R1 的打分端前例）

| 方法 | 引用／URL | 機制 | 訓練 | 解析度處理 | code／license |
|---|---|---|---|---|---|
| PatchCore | Roth, K. et al. *Towards Total Recall in Industrial Anomaly Detection*. CVPR 2022. arXiv:2106.08265 https://arxiv.org/abs/2106.08265 | 取 WRN-50 中層特徵，做 3×3 局部鄰域聚合，用 greedy coreset 建 normal memory bank，以最近鄰距離打分 | 不訓練 backbone，每個類別用正常樣本建 memory（label-free） | patch 分數用 bilinear 上採樣加 Gaussian 平滑（σ＝4）**[σ 值是 AnomalyDINO 引述沿用]** | https://github.com/amazon-science/patchcore-inspection（**Apache-2.0**） |
| AnomalyDINO | Damm, S. et al. WACV 2025 Oral. arXiv:2405.14529 https://arxiv.org/abs/2405.14529 | DINOv2 ViT-S/14 patch 特徵，與少量正常參考做 cos 最近鄰，加零樣本前景遮罩 | training-free，few-shot normal | 輸入 448/672 px 以提高 token 密度；分數 bilinear 上採樣加 Gaussian σ＝4 | https://github.com/dammsi/AnomalyDINO（**Apache-2.0**） |
| WinCLIP / WinCLIP+ | Jeong, J. et al. CVPR 2023. arXiv:2303.14814 https://arxiv.org/abs/2303.14814 | 以 2×2、3×3 patch 窗（32/48 px）做 CLIP 窗特徵，與文字 prompt 比對；WinCLIP+ 另加正常參考 memory；用 harmonic averaging 聚合 | training-free | 多尺度窗＋harmonic mean，ViT4TS 沿用此設計 | 官方 code **[unverified／未發現]**；非官方 https://github.com/caoyunkang/WinClip（MIT） |

重點：這三個方法**都沒有做 feature upsampling**，而是在分數層上採樣，或改用較大的輸入解析度。所以「把 guided feature upsampling 放在 kNN 之前」在影像 AD 也缺乏直接前例 **[據本次搜尋，unverified absence]**。不過「在分數層 bilinear 上採樣」是 R1 必須比較的標準作法。

---

## 4. 時間序列轉影像的 TSAD／分析

### 4.1 VETime（最直接的時間對齊前例）
- 引用：Yang, Y., Lan, T., Gao, Y., Lu, Y., An, X., He, W., Wang, M., Liu, C., Zhang, C. *VETime: Vision Enhanced Zero-Shot Time Series Anomaly Detection*. arXiv:2602.16681（v1 2026-02-18；v4 2026-11-09）。README 標示 NeurIPS 2026，NeurIPS 虛擬頁面 https://neurips.cc/virtual/2026/poster/149823 存在。
- URL：https://arxiv.org/abs/2602.16681 ；code：https://github.com/yyyangcoder/VETime（LICENSE 為 **Apache-2.0**）
- 機制：
  1. **Traceable／Reversible Image Conversion**：用自相關估出週期 `T_fold`（非週期序列預設為 √L，並調成 ViT patch size 的倍數），把序列折成 2D。時間軸以線性插值縮放到 224，週期軸用 copy-padding，避免插值造出假圖樣。
  2. **Patch-level Temporal Alignment**：凍結 MAE ViT-B 的特徵 reshape 回 2D grid，**沿時間軸線性插值**到時序 patch 數（patch＝16 點），再沿週期軸 avg-pool 後攤平，加上 learnable positional encoding、projection 與 self-attention。
  3. Anomaly Window Contrastive Learning 加 Task-Adaptive Multi-Modal Fusion，與 Time-RCD 時序 encoder 的特徵融合。
- 訓練：**dataset-level 監督式訓練**，用 0.5B 點的合成語料（Time-RCD）與合成異常標籤，之後在 TSB-AD 上 zero-shot 評估。依本專案先前的 code audit（`research/clip_adaptation_necessity_2026_11_21/02_PRIOR_ART_AND_NOVELTY.md`），視覺端 LayerNorm 實際上可訓練（`finetune_type="ln"`）。
- Guide：沒有 guided upsampling。時序資訊來自另一個 encoder，在 feature 層融合。對齊靠「線性插值＋學習的 PE 與 attention」。
- 解析度：視覺 token 先被插值到時序 patch 粒度（16 點／patch），最後由 token projection 映射回逐點。
- AD：是，有評估點異常／脈絡異常分層與定位指標（Affiliation、VUS-PR）。
- 對 R1 的衝擊：「把視覺 token 對回 1D 時間軸」和「用原始序列資訊補細粒度定位」的動機已被 VETime 佔走。R1 只能主張 **training-free、單一 encoder、memory-kNN 相容**的細化。

### 4.2 PAI（任務中的「PAI」：判定為下列論文）
- 主要候選（高信心）：Zhang, K., Lau, W. J., Ren, S., Lin, D., Chung, J. S., Sun, C. *PAI: Preserving Amplitude Information in Representation-Based Time-Series Anomaly Detection*. arXiv:2606.08935（2026-06-08），論文授權 CC BY-NC-SA 4.0。
- URL：https://arxiv.org/abs/2606.08935 ；code：https://github.com/pantheon5100/PAI（GitHub API 未偵測到 license）
- 機制：表徵式 TSAD（memory bank 加 cosine 打分）的 embedding 常常不帶振幅資訊。PAI 用 (1) **診斷模組**比較同一個 representation bank 下 cosine 與 Euclidean 的打分；(2) **分數增強**：加入 train-calibrated 的**逐點 median/MAD 偏差分數（magG）**與**局部 mean-shift 分數（T2）**，在分數層與表徵分數融合。不改架構，也不需重新訓練。
- 評估：TSB-AD-U-Eva、TAB UV；用在 DCdetector、TS2Vec、TSPulse、PaAno，平均 VUS-PR 分別提升 98.4% 與 36.8%。
- 對 R1 的衝擊：R1 的 guide 就是原始序列，而 JBU 的 range kernel 依原始值差加權，本身會引入振幅資訊。**R1 的增益可能只是 PAI 式「原始振幅證據」換個入口**。因此必須用 guide-only／PAI-style 分數融合當對照（§6）。
- 其他候選：沒有找到名為「PAI」、意思是 patch-level anomaly inference 的時序或視覺 AD 方法。搜尋到的其他「PAI」是 Surrey Institute for People-Centred AI 這類機構名，或作者姓 Pai，與本題無關。**[absence unverified，但檢索兩輪未見]**

### 4.3 其他 TS-as-image 相關作品
| 作品 | 引用／URL | 要點 | 訓練 | code |
|---|---|---|---|---|
| ViTST | Li, Z., Li, S., Yan, X. *Time Series as Images: Vision Transformer for Irregularly Sampled Time Series*. NeurIPS 2023. arXiv:2303.12799 | 把不規則時序畫成多變量線圖網格，再微調 Swin/ViT 做分類 | 監督微調 | https://github.com/Leezekun/ViTST（未偵測到 license） |
| ITF-TAD | Namura, N., Ichikawa, Y. *Training-Free Time-Series Anomaly Detection: Leveraging Image Foundation Models*. arXiv:2408.14756 | **CWT（wavelet）影像**，以 PCA 壓成少通道後送入 PatchCore（WRN-50-2，256 解析度）。作者明說「可達的時間解析度等於分類器輸入解析度」，因此把影像切塊處理 | training-free | **[unverified]** |
| VisionTS | Chen, M. et al. ICML 2025. arXiv:2408.17253 | 依週期折疊成 2D，用凍結 MAE 做重建式預測；VETime 的折疊沿用此法 | zero-shot／可微調 | **[unverified]** |
| PaAno | Park, J., Kang, S. ICLR 2026. arXiv:2602.01359 | 1D CNN 對短時間 patch 做 embedding，建正常 patch memory 後以 kNN 打分（原始序列端的 patch-memory 對照） | dataset-level（triplet＋pretext） | https://github.com/jinnnju/PaAno（MIT；**是否官方 repo [unverified]**） |
| Awesome list | https://github.com/d2i-group/awesome-vision-time-series | vision-for-TS 綜述的 repo，可用來補查 | — | — |

### 4.4 時間／頻率 adapter（R2 相關）
- **直接以 wavelet adapter 接凍結視覺模型處理時序的一手文獻：本次沒有找到** **[absence unverified]**。最接近的有：
  - ITF-TAD（§4.3）：wavelet 用在**輸入渲染**端，不是 adapter。
  - **Frame2Freq**：Ponbagavathi, T. T., Seibold, C., Roitberg, A. *Frame2Freq: Spectral Adapters for Fine-Grained Video Understanding*. CVPR 2026. arXiv:2602.18977。對凍結 VFM 的時間軸 embedding 做 FFT，學 frequency-band embedding。需要訓練，場景是 image→video，不是 TS。
  - VLM4TS 的 appendix 有 spectrogram 視覺化 baseline **[數值未擷取]**。
- 結論：R2 若只是「wavelet 或多尺度 guide」，新意有限，因為 ITF-TAD 已用 CWT、ViT4TS 已有多尺度 pooling。比較合理的定位是：把 R2 當成 R1 guide 的 ablation（raw vs multi-band raw），而不是獨立貢獻。

---

## 5. 方法總表

| 方法 | 年 | 訓練需求 | Guide | 倍率 | AD 評估 | Dense matching | code／license |
|---|---|---|---|---|---|---|---|
| FeatUp-JBU | 2024 | dataset-level，每個 backbone | RGB | 16× | 否 | 否（probe） | MIT |
| FeatUp-Implicit | 2024 | per-image（約 49 s/張） | RGB＋多視角 | 任意 | 否 | 否 | MIT |
| FeatSharp | 2025 | dataset-level，每個 backbone | RGB＋tile 特徵 | 整數倍 | 否 | 否 | NVIDIA SCL |
| LoftUp | 2025 | dataset-level，每個 backbone（需 SAM） | RGB＋座標 | 至輸入解析度 | 否 | 否 | MIT |
| JAFAR | 2025 | dataset-level，每個 backbone | RGB | 任意（低倍率訓練可外推） | 否 | 否 | Apache-2.0 |
| AnyUp | 2025/26 | 訓練一次後跨 encoder 使用（task-agnostic） | RGB | 任意 | 否 | 否 | CC-BY-4.0 |
| NAF | 2025 | 跨 VFM zero-shot **[訓練細節 unverified]** | RGB | 任意 | 否 | 否 | Apache-2.0 |
| Upsample Anything | 2025 | per-image TTO（約 0.42 s） | RGB（range＋spatial） | 任意 | 否 | 否 | 未偵測 |
| CARL tokens→pixels | 2026 | training-free（JBU／GF）或預訓練 AnyUp | **原始高光譜**或 RGB 渲染 | 8× | 否 | 否 | GitLab（未查） |
| JBU／Guided Filter | 2007/2010 | training-free | 任意 guide | 任意 | 否 | — | — |
| Amir et al.（stride↓） | 2021 | training-free | 無（重新 encode） | 最多到 patch size 倍 | 否 | **是** | MIT |
| PatchCore／AnomalyDINO | 2022/2025 | 正常樣本 memory，不訓練 | — | 分數層 bilinear | **是** | 是（kNN） | Apache-2.0 |
| ViT4TS | 2025 | training-free | — | 分數層上採樣 | **是（TS）** | 是（kNN） | 無 license |
| VETime | 2026 | dataset-level 監督（合成） | 時序 encoder 融合（非 guide） | 插值到 16 點／patch | **是（TS）** | 否 | Apache-2.0 |
| PAI | 2026 | 不改架構，score-level | 原始振幅分數 | 逐點 | **是（TS）** | memory bank | 未偵測 |

---

## 6. R1 必須建立的差異（Differences that a novel R1 must establish）

### 6.1 時間對齊（1D 時間 vs 2D 影像）
- 既有上採樣器都是 **2D 等向**（x、y 同倍率），guide 也是 2D 影像。在 ViT4TS 中只有 x 軸是時間，y 軸是數值，而列（row）最後會被聚合掉。
- R1 必須證明自己做的是**非等向、只沿時間軸**的細化（15×15 → 15×60，或欄向量 15 → 60），而且 token 的第 j 欄與時間區間 `[16j, 16j+16)` 的對應在細化後仍然精確（無相位偏移）。必須呈現：(a) 合成脈衝在已知時間點時，細化後峰值位置的誤差分布；(b) 與 VETime「線性插值對齊」的差別。VETime 沒有 guide，只做線性插值加學習的 attention。
- 必須說清楚：線圖上每個像素欄本來就對應一個時間點，所以**輸入影像早已具有完整時間解析度**。瓶頸在 patch embedding 與 token 化，不在渲染。

### 6.2 Guide 的資訊來源（原始序列，不是渲染圖）
- FeatUp、FeatSharp、LoftUp、JAFAR、AnyUp、NAF、Upsample Anything 的 guide 都是「送進 encoder 的同一張 RGB 影像」。CARL tokens→pixels 已示範「原始感測訊號當 guide 優於其 RGB 渲染」，只是在 2D 高光譜空間上。
- R1 的主張必須是：**原始序列中有渲染圖沒有的資訊**，例如數值精度、y 軸量化以下的微小變化、跨窗一致的絕對振幅；或者原始序列是更乾淨、低維、可對齊的 guide。必要對照：用「渲染圖的欄向量或欄內曲線像素的 y 重心」當 guide，與原始序列 guide 在相同 JBU 參數下比較。如果兩者打平，R1 就只是「在 TS 圖上套用 FeatUp/JBU」。
- 必須排除**振幅洩漏**：JBU 的 range kernel 用原始值差，等於把 PAI 已主張的「原始振幅證據」帶進 token。需要以 window-normalized guide、或只用一階差分／形狀的 guide 做 ablation，並和 PAI 式分數融合比較。

### 6.3 Memory 與特徵的相容性（refined query 與 reference 必須共用表徵）
- ViT4TS 的打分是 query patch 對 reference patch 的 cos 最小距離（或 median reference）。如果 query 經過細化而 reference 沒有，距離會因為分布偏移而系統性變大，產生假陽性。
- R1 必須：(a) 對 reference 與 query 使用**完全相同**的細化算子與相同類型的 guide（各自的原始序列）；(b) 證明細化後仍保留原特徵空間：細化特徵降採樣回 15 欄，與原 token 的 cos 相似度應接近 1，即 FeatUp／AnyUp 的 consistency 概念；(c) 報告正常資料上的距離分布偏移（例如 null 分布的分位數），並說明 median-reference 在細化後怎麼計算（逐細化欄取 median）。
- 多尺度 pooling（2×2、3×3）若在細化後的 15×60 grid 上進行，時間感受野會改變（3 欄從 48 點變成 12 點）。必須說明是改 kernel 以維持等效時間跨度，還是刻意縮小；否則增益可能來自「多尺度窗變小」，不是來自 guide。

### 6.4 不使用標籤的 reference
- PatchCore、AnomalyDINO、ViT4TS 的 reference 都是 label-free，但 VETime 和 LoftUp、JAFAR 這類上採樣器都需要 dataset-level 訓練（VETime 還用合成異常標籤）。
- R1 必須維持：不使用目標資料的異常標籤；guide 參數（σ_s、σ_r、guided filter 的 ε）**不用測試標籤調參**，只用正常段的自監督準則（例如 down-up 一致性重建誤差）或預先固定。需交代 reference 窗是否可能受污染（本專案已有 contamination 研究可引用）。

### 6.5 異常定位
- 主張必須是「短、弱異常的定位與偵測變好」，不是整體 F1 提升。需要依事件長度（≤4、5–16、>16 點）與幅度分層，並用點級／範圍級指標（Affiliation、range-F1、VUS-PR、事件 recall@固定 false-alarm）。
- 必須證明增益不只來自「分數變尖」。分數層 bilinear 加 Gaussian 平滑（PatchCore、AnomalyDINO 的作法）本身就會改變定位指標，必須當作對照。

---

## 7. 最簡單可實作的對照組（每個接近方法各一）

| 接近方法 | 最簡對照 | 實作要點 | 用來回答 |
|---|---|---|---|
| 無資訊插值（FeatUp／VETime 的 baseline） | **C1：token 沿時間軸做 linear／bicubic 插值（15→60）**，以及 nearest（＝原始） | `F.interpolate(tokens, size=(15,60), mode='bilinear'/'bicubic')`，query 與 reference 同處理 | 增益是不是單純因為 grid 變密 |
| 分數層上採樣（PatchCore／AnomalyDINO／ViT4TS） | **C2：不細化特徵，只把 15 欄分數做 linear 上採樣，再加 1D Gaussian 平滑** | σ 掃描以正常資料固定 | feature 層細化是否勝過分數層 |
| JBU（Kopf 2007／FeatUp 的核心） | **C3a：1D JBU 加原始序列 guide**（R1 最小版）；**C3b：1D JBU 加渲染圖欄 guide**（欄 y 重心或欄像素向量）；**C3c：shuffled／constant guide** | 權重 `exp(-Δt²/2σ_s²)·exp(-(g_t-g_t')²/2σ_r²)`；constant guide 會退化成 C1 | 原始 vs 渲染資訊來源；guide 是否真的有用 |
| Guided Filter（He 2010） | **C4：1D guided filter 加原始 guide**（逐 feature 通道做局部線性回歸） | O(N) box filter；ε 預先固定 | JBU 以外的 training-free guided 變體 |
| Stride 縮減（Amir et al.） | **C5a：patch-embedding stride (16,8)／(16,4)，只在時間軸縮小**；**C5b：等向 stride 8** | conv stride 改小，positional embedding 依新 grid 插值；記錄 token 數與時間 | R5；用 encoder 重新算 vs 用 guide 細化，相同 60 欄下比較成本與品質 |
| 平移集成（stride 縮減的低成本替代） | **C6：把渲染圖水平平移 0/4/8/12 px 各 encode 一次後交錯拼接成 60 欄** | 等價於「shift-and-stitch」，成本 4× | 不改 ViT 也能得到 4 倍時間取樣的上限參考 |
| 局部放大重繪（FeatSharp tiling／ViT4TS window 28） | **C7：把 240 點切成 4 段，每段 60 點放大重繪成 240×240 後各自 encode，拼成 60 欄** | 成本 4×；reference 同處理 | 「重新 encode 細節」的上限；R1 需在成本上勝出 |
| 現成 2D 上採樣器（AnyUp／NAF） | **C8：AnyUp（或 NAF）以渲染 RGB 當 guide，把 CLIP 15×15 上採樣到 15×60 或 60×60 再取欄** | 直接載入預訓練權重，不訓練 | 2D 影像 guide 的 SOTA 是否已足夠 |
| 原始序列端 detector（PAI／PaAno） | **C9a：guide-only detector**：只用原始序列（PAI 的 median/MAD＋mean-shift，或 1D 原始 patch kNN）；**C9b：ViT4TS 原分數＋C9a 分數做 late fusion** | 融合規則與權重預先固定 | R1 是否只是把原始資訊換個入口；R1 必須勝過 C9b |
| VETime（訓練式對齊） | **C10（選配）：VETime 官方 checkpoint 在相同資料與相同指標下評估** | 用 Apache-2.0 code | 定位 training-free R1 相對於訓練式方法的位置 |
| R2 multi-scale guide | **C11：guide 換成 raw vs DWT 多頻帶（各頻帶各算一個 range kernel 後相乘）vs 一階差分** | 只改 guide，其他相同 | R2 是否只是 R1 的 guide ablation |

最低限度的「R1 成立」條件：C3a > C1、C2、C3c，並且 C3a ≥ C3b（原始 guide 不劣於渲染 guide）。C3a 必須優於 C9b（不只是振幅融合）。C3a 的成本必須明顯低於 C5、C6、C7，或在相同成本下勝出。以上都要在短事件分層與固定 false-alarm 條件下成立。

---

## 8. 未查證或限制清單
- FeatSharp 實驗中的確切倍率組合、NVIDIA SCL 條款細節。
- NAF 的訓練細節；Upsample Anything 與 PaAno GitHub repo 是否為官方。
- Amir et al. 的正式發表場域（ECCVW 2022）；JBU 的 DOI；Deep Guided Filter 的細節（依記憶）。
- WinCLIP 官方 code；TiViT 文中 AD 設定的內容；VLM4TS appendix 的 spectrogram 數值。
- 「沒有 wavelet adapter 接凍結 VLM 處理 TS 的文獻」、「沒有 guided feature upsampling 用於 patch-kNN AD 的文獻」、「沒有其他意義的 PAI」：三項都是本次檢索的 absence 結論，不代表確定不存在。
- 搜尋日期：2026-11-27；arXiv 版本以當日可取得的最新版為準（VETime v4、PAI v1、AnyUp v1 HTML）。

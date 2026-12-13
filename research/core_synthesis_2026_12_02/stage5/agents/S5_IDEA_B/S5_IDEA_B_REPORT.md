# Stage 5 盲測構想代理 S5_IDEA_B

## 結論摘要

我建議優先試 **事件證據讀出器（Event-Readout Meta-Head, ERMH）**。目前最醒目的矛盾不是單一距離或近鄰統計選錯，而是局部 patch 證據轉成時間分數時，固定規則無法同時處理尖峰、細微形態改變與長事件。ERMH 直接從 ViT4TS 的局部視覺證據學習「什麼證據在什麼時間尺度構成事件」，使用真實跨來源異常標註訓練，不做人工合成異常；參數和試驗成本最低，也最容易用來源組外測否證。

以下全是研究設計，未執行模型、資料或 GPU 計算。文中不採用任何核心合成目錄內材料。

## 共同實驗原則與資料防洩漏

- **任務邊界：** 保留折線圖 → CLIP ViT-B/16-plus-240 → 局部 token 證據 → 時間點分數。OpenCLIP 的 B/16-plus-240 為 12 層、寬度 896、16×16 patch、240×240 輸入；OpenCLIP 記載模型總量約 208.4M，其中視覺塔約 117.2M。下列參數量均指新增可訓練部分，CLIP 原權重另列。[OpenCLIP 模型設定與 profile](https://github.com/mlfoundations/open_clip/blob/main/src/open_clip/model_configs/ViT-B-16-plus-240.json)、[預訓練模型規格](https://github.com/mlfoundations/open_clip/blob/main/docs/PRETRAINED.md)
- **來源組切分：** pilot 預先挑至多 40 個「來源組」，以原始資料集／設備或原始記錄為組，而非以重疊視窗、檔案副本或個別片段為組。用 5-fold Group CV（每折約 32 組訓練、8 組外測）；任何外測組的標註、視窗、近重複、同設備資料均不得進訓練、挑超參數或早停。內層驗證也按來源組切分。UCR 的來源按原始 UCR 資料集族群分組；不能以同一源資料切出的多檔同時出現在 train/test。
- **標註監督限制：** ERMH 和 E-MEM 的主結果，只使用來源組訓練折中具真實人工／作業標註的異常事件；不使用 UCR 人工植入異常或任何合成異常當正例。若 TSB-AD-U 的某個來源組本身含人工合成事件，該組不納入 primary training。目標外測組的標籤只供最後算分。
- **重疊與資料來源稽核：** 在分折前建立來源、原始檔雜湊、裁切／重採樣衍生關係清單；可確認的跨資料集重複只留在同一組。公開預訓練模型的已知訓練來源需揭露，目標資料若可能被基礎模型看過，另外報告此限制；不以外測分數選模型。
- **指標：** 主要指標為來源組等權的 VUS-PR，並分報 UCR 單事件形態異常、TSB-AD-U 多事件／長事件和點尖峰。TSB-AD 提出以 VUS-PR 作為主要可靠指標，且指出資料來源、標註與切分均會影響比較；VUS 的原始定義同時掃描閾值和時間容忍區間。[TSB-AD（NeurIPS 2024）](https://proceedings.neurips.cc/paper_files/paper/2024/hash/c3f3c690b7a99fba16d0efd35cb83b2c-Abstract-Datasets_and_Benchmarks_Track.html)、[VUS（PVLDB 2022）](https://doi.org/10.14778/3551793.3551830)
- **成本估計假設：** 單張 A100 40GB、最多約 10 萬張 240×240 視窗／折，特徵快取後訓練；以下為規劃級 GPU-hours，實際隨視窗量線性變動，不是已測結果。

## 方法一：ERMH——以真實事件監督學習 patch-to-event 的讀出

### 機制假說

目前每個 patch 的近鄰距離主要描述「局部看起來多新」，不描述證據跨時間持續多久、是否由多個相鄰 token 支持、或是否只是單點尖峰。固定第 k 近鄰與近鄰分位數自然會在短尖峰和長形態事件間拉扯；事件數無關、事件長度相關的觀察，較像是**固定讀出規則缺少事件尺度辨別能力**，而非需要再搜尋另一種距離。

### 架構與參數

- CLIP 全凍結；輸入各視窗最後層 15×15 token、現行 ViT4TS patch novelty map，並取每個時間欄（x 軸）的局部多尺度證據。
- 對垂直 patch 列做小型 attention pooling，得到每個時間位置的 128 維 token；接 2 層、4-head temporal Transformer／dilated depthwise Conv 殘差模組，輸出 point score、事件起訖 logits、以及局部事件持續時間分佈。
- 可訓練參數約 **0.6–0.9M**；不更新 208.4M CLIP。

### 訓練資料、目標與推論

- **資料／監督：** 外層訓練來源組的真實 point/event labels；以完整來源序列切出與推論一致的 240 點視窗及重疊方式。對 UCR 的人工植入案例不訓練。跨來源訓練以來源組等權，防止長序列淹沒短序列。
- **目標：** 點級 focal/BCE（正常／異常）；同一序列正負時間位置 pairwise ranking；事件起訖距離損失及事件存在的 MIL loss。另以真實標註的事件長度分桶作輔助任務，不需合成持續時間／合成形態。權重只在內層來源組驗證選定。
- **推論：** 凍結 ViT4TS 產生 patch 證據，經事件讀出器得到每點連續分數；重疊視窗依時間座標聚合。主要 VUS-PR 使用連續分數，不用測試標籤挑閾值。

### 最近先例與差異

- ViT4TS 已把局部 patch 差異投影成逐點分數，並依 patch 證據的分位數調整尖峰／細小 distortion 敏感度；ERMH 不改變圖像或 CLIP，而把該固定投影升級為跨時間事件讀出器。[He、Alnegheimish、Reimherr，ViT4TS/VLM4TS，AAAI 2026](https://doi.org/10.1609/aaai.v40i26.39319)
- WETAS 由弱標註學時間異常區段，但依 instance-level 標籤和 DTW 對齊生成分段；ERMH 使用 point/event 真實標註，輸入則是視覺 token 證據，目標是可直接泛化的連續 anomaly score。[Lee et al., ICCV 2021](https://openaccess.thecvf.com/content/ICCV2021/html/Lee_Weakly_Supervised_Temporal_Anomaly_Segmentation_With_Dynamic_Time_Warping_ICCV_2021_paper.html)
- DADA 是多領域 TS 模型，使用正常資料和注入異常訓練雙解碼器；ERMH 不合成異常、不取代視覺 backbone，也不靠重建誤差。[Shentu et al., ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/ca7998666c2e53cc1e882b7268414d8a-Abstract-Conference.html)

### 可否證預測、pilot、判準

- **預測：** 相對原始 ViT4TS，ERMH 的主要收益應集中在長事件及多事件來源；短尖峰來源不得大幅退步。若不同來源組的事件長度分桶無任何一致改善，或只在隨機切視窗而非來源組外測有效，事件讀出假說不成立。
- **最小 pilot：** 上述 40 組、5-fold group CV。每折只訓練讀出器；凍結圖像特徵共用快取。對照 frozen baseline 與簡單兩層 1D head，並固定同一前處理、重疊聚合。預估 **4–8 A100 GPU-hours** 總量。
- **成功：** 外測來源組 macro VUS-PR 平均提升至少 **+0.03**，且至少 60% 外測來源組勝過 baseline；長事件／多事件分層提升至少 +0.04，單點尖峰層不低於 −0.02。
- **停止：** 三折後 paired source-group delta 中位數 ≤0，或收益只出現在含相同來源記錄的非分組切分；不以單一最佳來源組挽救。

## 方法二：E-MEM——少量正常 shot + 可學習的污染辨識參考集合

### 機制假說

把整條待測序列所有 patch 都當正常記憶，會使長／重複異常反過來彼此提供近鄰支持；全序列白化雖能強化細微週期形態差異，卻可能丟掉代表尖峰與跨狀態差異的方向。關鍵改動不是再換 KNN，而是允許少量**已知正常參考視窗**當錨點，並訓練模型判別全序列記憶中哪些支援真正可信，再以情境相符的支援集合評估 query patch。

### 架構與參數

- 凍結 ViT，抽 4/8/12 層 patch token，投影到 256 維；兩層 Set Transformer 對參考視窗作集合編碼，輸出每個參考 patch 的信任權重及 query-conditioned 正常原型。另有 1 個 query-to-support cross-attention 層。
- 訓練新增約 **2.0–2.5M** 參數；底層 CLIP 全凍結。
- 每序列取 K=1 或 4 個使用者／部署端已確認的正常視窗；其餘同序列非重疊視窗作候選記憶，透過 learned gate 降權。無 shot 模式仍可跑，但屬次要設定，不把它等同少樣本正常參考。

### 訓練資料、目標與推論

- **資料／監督：** 跨來源真實異常標註的訓練組做 episodic training。Episode 的正常支援來自真實正常區段；候選池保留該來源序列自然存在的異常區段（不人工注入），用標註監督 gate 的支援可信度及 query 分數。訓練時模擬 K=1/4 shot，但不把外測序列標籤或特徵用於訓練。
- **目標：** (1) 支援可信度 BCE；(2) query 正常／異常的 pairwise ranking；(3) query score 的正常類條件校準。來源等權；不以生成式異常、合成波形、合成標籤或高斯白化作核心監督。
- **推論：** 對每個 query patch，Set Transformer 從同序列非重疊候選記憶與 K 個乾淨 shot 輸出可信正常原型；異常分數為 query 對可信原型的條件距離／不確定性分數，對應投影至時間點。shot 由外部標註為 normal，不由演算法看測試標籤挑選。

### 最近先例與差異

- PatchCore 用正常圖片 patch 建記憶庫，WinCLIP+ 將少量正常影像 patch 做 reference association；兩者提供視覺 few-shot 記憶先例。[PatchCore，CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.html)、[WinCLIP，CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/html/Jeong_WinCLIP_Zero-Few-Shot_Anomaly_Classification_and_Segmentation_CVPR_2023_paper.html)
- 差異在於時間序列的參考集合有時間情境且可能包含未知污染；E-MEM 在跨來源真實事件 episode 中學習支援可信度，而不只是把最近 patch 當正常。這不是無 shot KNN 統計變體。代價是部署需 K 個可置信 normal windows，不能再聲稱完全零 shot。

### 可否證預測、pilot、判準

- **預測：** 加入正常 shot 後，UCR 細微週期形態異常應優於 ERMH／frozen baseline；污染 gate 應特別改善長事件記憶互相支持造成的漏報。若 K=4 不比 K=1 或 gate 不能降低被標註異常支援的權重，污染辨識假說不成立。
- **最小 pilot：** 同 40 組／5-fold；對每個外測序列依預先固定規則取其最早一個已知正常區段作 1-shot，最多四個不重疊正常區段作 4-shot；該區段只可作 inference support，不回傳外測標籤。比較 0/1/4-shot 與只用已知正常 shot 的 PatchCore-style nearest-neighbor。預估 **8–16 A100 GPU-hours**。
- **成功：** 4-shot 相對 frozen baseline 的 macro VUS-PR 至少 +0.04，UCR 形態組至少 +0.05；且多事件／尖峰組不低於 −0.02。支援 gate 對異常支援的平均權重需低於正常支援（另以外測標籤作純分析，不用來更新模型）。
- **停止：** 4-shot 不勝 1-shot，或 gains 僅因「最早窗口保證正常」的人為先驗、而在隨機抽取但同樣乾淨的 shot 消失；若無法取得可信正常 shot，應停止此部署分支而非把未知窗口冒充 shot。

## 方法三：Axis-CLIP——依折線圖時間軸拆分 ViT attention

### 機制假說

ViT4TS 把一維信號畫成 2D 折線圖，但普通 ViT 的空間 attention 將 x 軸（時間）和 y 軸（幅度／線條所在高度）視為一般影像座標。時間相鄰與幅度相鄰代表不同關係；跨 y 軸注意力還可能把線條附近空白、刻度／線寬上下文混入局部波形 token。這可能解釋為何全序列白化會幫忙週期形態、卻損害尖峰：同一 embedding 同時扛局部斜率、週期形狀和幅度語義。

### 架構與參數

- 在最後 4 個 CLIP 視覺 block 加入 **y-then-x factorized attention**：先只在每個時間欄內沿 y 軸整合線條／幅度上下文，再只沿 x 軸對時間位置作 attention；保留原始 2D attention 的 residual 支路，避免抹去既有視覺知識。
- 每軸加入可學習相對位置 bias，並將分數證據保留為逐欄／逐點輸出。凍結 patch embedding、前 8 個 block、原始 text tower；最後 4 層只訓練 rank-8 LoRA 與軸向 bias/gate。
- 可訓練約 **0.5–0.8M**；CLIP 全模型仍約 208.4M，絕大部分凍結。

### 訓練資料、目標與推論

- **資料／監督：** 來源組訓練折中有可靠 normal labels 的真實折線圖視窗，僅取標註正常片段。UCR synthetic event 不用；也可納入其他公開正常-only真實資料，但需先做來源稽核。跨來源 train/test 依上述 40 組切分。
- **目標：** 在原圖與已知座標轉換（水平平移／單調 time-warp、垂直 affine）的真實正常圖之間，做 patch token 座標對齊後的 teacher-feature distillation；再對連續時間欄遮罩做 masked-token feature regression。座標映射是幾何自監督，不是異常合成或異常標籤；不使用合成異常樣本，也不將轉換後資料算作新來源。
- **推論：** 仍由同一 15×15 token grid 取局部跨窗證據和回投時間點；比較原始 ViT 與 Axis-CLIP 產生的局部異常分數。主對照固定原 ViT4TS 的分數聚合以便隔離架構效應；另將已預註冊的短／長事件 aggregator 作敏感度分析，不以外測標籤挑選。

### 最近先例與差異

- TimeSformer 證明將視訊的空間與時間 attention 分拆能比單一 joint attention 更有效率；本構想借其因子化思想，但把折線圖的 y 軸解釋為數值幅度，而不是視訊影格空間，並在既有 CLIP 局部 token 上用 LoRA 保留預訓練知識。[Bertasius et al., ICML 2021](https://proceedings.mlr.press/v139/bertasius21a.html)
- AnomalyCLIP 用跨工業影像資料學 object-agnostic normal/anomaly prompt；此處不學文字提示，也不把自然影像異常語意當時間序列監督。[Zhou et al., ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/d7b50b8ac2c781a12f26155f48310d8d-Abstract-Conference.html)
- ViT4TS 已抽取局部 patch token；Axis-CLIP 的新貢獻是把 attention 歸納偏置對準圖表的時間／幅度軸，並用真實 normal chart 的座標等變性訓練，而非只重算距離、白化或注入異常。

### 可否證預測、pilot、判準

- **預測：** 週期形態改變的 UCR 層，Axis-CLIP 對原 ViT 的增益最大；點尖峰至少與原 ViT 持平，因為原始 attention 支路保留。若軸向分拆不改變跨層 token 的時間局部性，或只改善同源資料，機制不成立。
- **最小 pilot：** 同 40 組、5-fold；每組最多抽固定上限正常視窗，訓練 3 個 seed 僅供穩定性檢查；每折訓練 LoRA adapter，固定讀出器與 ViT4TS 基線。預估 **20–35 A100 GPU-hours**（視窗快取與 LoRA epoch 數）。
- **成功：** 外測組 macro VUS-PR 至少 +0.03，且 UCR 形態組至少 +0.05；尖峰與多事件兩組均不低於 −0.02。以 layer/軸 attention ablation 確認增益來自 x/y factorization，而非單純多參數。
- **停止：** 兩個 fold 的形態組都無正向趨勢，或只有整段序列隨機拆分有效、來源組外測無效；若尖峰下降超過 −0.03，即使平均有小幅上升亦先停止此版本。

## 排序與建議執行順序

| 順序 | 方法 | 突破潛力 | 機制清楚度 | 成本 | 理由 |
|---|---|---:|---:|---:|---|
| 1 | ERMH 事件讀出 | 高 | 高 | 低 | 直接吻合異常長度改變最佳聚合方式的觀察；標註為真實且可用來源外測，工程面最小。 |
| 2 | E-MEM 正常參考與污染辨識 | 高 | 中高 | 中 | 直接治記憶污染、適合少量 normal shot；但改變部署假設，而且可用乾淨 shot 是前提。 |
| 3 | Axis-CLIP 軸向 attention | 中高 | 中高 | 中高 | 有架構創新且針對圖表表示的根因；但自監督目標能否轉成 anomaly 分離較不確定。 |

**推薦先做 ERMH**：先以 frozen CLIP 特徵和真實來源組標註，檢驗「局部 patch 距離 → 事件型態讀出」是否真是瓶頸。若只在長事件提升，再做 E-MEM 的污染機制；若細微週期形態依舊落後，才投入 Axis-CLIP。這個順序可避免先微調整個視覺主幹，卻把提升誤歸因於不透明的表示改變。

## 文獻（查證來源）

1. He, Z., Alnegheimish, S., & Reimherr, M. (2026). *Harnessing Vision-Language Models for Time Series Anomaly Detection*. AAAI-26. [DOI](https://doi.org/10.1609/aaai.v40i26.39319)；[arXiv](https://arxiv.org/abs/2506.06836)
2. Liu, Q. & Paparrizos, J. (2024). *The Elephant in the Room: Towards A Reliable Time-Series Anomaly Detection Benchmark*. NeurIPS 2024 Datasets & Benchmarks. [論文](https://proceedings.neurips.cc/paper_files/paper/2024/hash/c3f3c690b7a99fba16d0efd35cb83b2c-Abstract-Datasets_and_Benchmarks_Track.html)
3. Paparrizos, J. et al. (2022). *Volume Under the Surface: A New Accuracy Evaluation Measure for Time-Series Anomaly Detection*. PVLDB 15(11), 2774–2787. [DOI](https://doi.org/10.14778/3551793.3551830)
4. Roth, K. et al. (2022). *Towards Total Recall in Industrial Anomaly Detection*. CVPR 2022. [論文](https://openaccess.thecvf.com/content/CVPR2022/html/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.html)
5. Jeong, J. et al. (2023). *WinCLIP: Zero-/Few-Shot Anomaly Classification and Segmentation*. CVPR 2023. [論文](https://openaccess.thecvf.com/content/CVPR2023/html/Jeong_WinCLIP_Zero-Few-Shot_Anomaly_Classification_and_Segmentation_CVPR_2023_paper.html)
6. Lee, D. et al. (2021). *Weakly Supervised Temporal Anomaly Segmentation with Dynamic Time Warping*. ICCV 2021. [論文](https://openaccess.thecvf.com/content/ICCV2021/html/Lee_Weakly_Supervised_Temporal_Anomaly_Segmentation_With_Dynamic_Time_Warping_ICCV_2021_paper.html)
7. Shentu, Q. et al. (2025). *Towards a General Time Series Anomaly Detector with Adaptive Bottlenecks and Dual Adversarial Decoders*. ICLR 2025. [論文](https://proceedings.iclr.cc/paper_files/paper/2025/hash/ca7998666c2e53cc1e882b7268414d8a-Abstract-Conference.html)
8. Bertasius, G., Wang, H., & Torresani, L. (2021). *Is Space-Time Attention All You Need for Video Understanding?* ICML 2021. [論文](https://proceedings.mlr.press/v139/bertasius21a.html)
9. Zhou, Q. et al. (2024). *AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection*. ICLR 2024. [論文](https://proceedings.iclr.cc/paper_files/paper/2024/hash/d7b50b8ac2c781a12f26155f48310d8d-Abstract-Conference.html)
10. OpenCLIP. *ViT-B-16-plus-240 model configuration and pretrained model details*. [設定](https://github.com/mlfoundations/open_clip/blob/main/src/open_clip/model_configs/ViT-B-16-plus-240.json)；[profile](https://github.com/mlfoundations/open_clip/blob/main/docs/model_profile.csv)

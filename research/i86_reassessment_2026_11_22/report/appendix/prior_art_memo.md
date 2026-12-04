# 2024–2026 先前研究與外部錨點盤點（Issue #86 子任務：prior art）

> 範圍：只讀外部文獻／官方程式碼／基準表。**未讀取、未引用目標 repo 的任何 PR／commit**；專案記憶傾印（496 筆）只當作線索，每一個被我採用的線索都已另行在外部來源重新打開驗證，未能驗證者在文中標「UNVERIFIED」。未計算任何以標籤為基礎的新指標、未跑模型、未下載資料集；「外部錨點」只是把 TSB-AD 公開發布的逐序列 VUS-PR 表（commit `303dffb`）按資料族取平均。
> 產出：`prior_art_matrix.csv`（86 列）、`external_anchors.csv`（422 列）、本備忘錄。

## 0. 最重要的結論（先看這裡）

1. **「TSFM 嵌入上的 kNN／記憶庫打分」已有多篇直接先例，且 TSB-AD 排行榜上最高分的條目正是這一類。** TimeRep（arXiv:2509.12650，MOMENT 中間層 patch token + coreset 記憶庫 + 最近鄰距離，UCR 250 條 top-1 77.6 vs DAMP 63.2）、THEMIS（arXiv:2510.03911，Chronos 編碼器嵌入 + LOF／譜殘差，MSL/SMAP/SWaT，affiliation-F1）、CHARM_ZS／CHARM_kNN（TSB-AD repo `Run_CHARM_README.md`，零樣本 0.606／半監督 0.678 的 TSB-AD-U 平均 VUS-PR）、`vilhess/fmano`（TSFM 記憶庫 + raw-window kNN 融合，僅 README，論文未找到）。因此「OEWK 式 kNN 記憶庫 + TSFM patch 嵌入」作為**方法主張**屬 COLLIDES；剩下的空間只在「受控消融／分析」層級（見 §4）。
2. **TSB-AD-U 上最強的「簡單」成分是振幅／範圍型視窗統計 kNN，而不是形狀嵌入。** Syntropic（`TSB_AD/models/Syntropic.py` 檔頭已讀）= 對 train prefix 做 [std, range, max, min, mean] 多尺度 kNN（逐尺度 robust-z 後取 max）+ |一階差分| + Time-RCD 零樣本，加權 2:1:0.5，TSB-AD-U 平均 VUS-PR 0.669；CHARM README 也寫「逐尺度 z-score 再取 max」值約 6pp。PAI（arXiv:2606.08935）另外證明：表徵記憶庫的 cosine 打分對振幅不敏感，加上原始振幅分數可使 VUS-PR 大幅上升（TS2Vec 0.193 → +0.280；PaAno 0.509 → +0.075）。這與 ViT4TS（CLIP + cosine，繪圖前 min-max 正規化）直接相關。
3. **視覺 TSAD 對數值基線的優勢強烈依賴協定（評分指標 + 序列子集）。**
   - VLM4TS 論文（arXiv:2506.06836 Table 1，contextual F1-max，3 個門檻，overlap 即 TP）：NAB-Art ViT4TS 0.545／VLM4TS 0.714，對 TimesFM 0.234；11 資料集平均 ViT4TS 0.612／VLM4TS 0.659，對 LSTM-DT 0.529、TimesFM 0.388。
   - VETime（arXiv:2602.16681v4 Table 2，TSB-AD 單變量，VUS-PR×100）：ViT4TS NAB 25.78／YAHOO 31.63／SMAP 46.44／MSL 26.52；VLM4TS 27.89／33.09／52.28／33.57；同一論文 Table 1 的數值基線 NAB：TimesFM 24.01、Chronos 23.76、TimeRCD 24.32。即 NAB 上 ViT4TS 的 VUS-PR 與零樣本預測殘差打平；YAHOO 上 TimesFM 86.78、Chronos 83.54，視覺法掉到約 1/3，Standard-F1 在 YAHOO 為 ViT4TS 7.74 vs TimesFM 84.44。
   - VisAnomReasoner（arXiv:2605.30344v3 Table 3，TSB-AD-U 彙總，Standard-F1 %）：VLM4TS 19.84 < Chronos 47.23；但 TimesFM 32.19 > VLM4TS，Matrix Profile 9.91、IForest 13.05、Sub-PCA 12.28 < VLM4TS。
   - **注意**：以上三者序列集、閾值與 F1 定義各不相同（VETime 自行重跑視覺基線；VisAnomReasoner 的 TSB-AD-U 子集未列舉）。我只把它們當成「排序會隨協定翻轉」的跨論文旁證，**不是**受控比較。
4. **沒有任何論文以相同序列同時對「視覺 vs 數值」做「指標家族分解 + NAB 寬窗標籤慣例」的拆解**（以 alphaXiv、Exa、arXiv、OpenAlex 搜尋；非窮盡）。最接近：VisualTimeAnomaly（arXiv:2502.17812，WWW'26，依異常粒度 point/range/variate 分解，合成資料）、AnomLLM（ICLR'25，因點式 F1 易誤導改用 affiliation）、VETime Table 2（同一表給 4 種指標，但只比方法）。
5. **TSB-AD 排行榜沒有任何 ViT4TS／VLM4TS 條目**（我列出 `benchmark_exp/leaderboard_results/` 全部檔案：AxonAD、CHARM、MMPAD、StreamVAE、TSPulse、Time-RCD、TimeRCD_MAFT、Syntropic、VERITY、xLSTMAD）。因此「ViT4TS 在 TSB-AD-U 同序列、同 VUS-PR 下對上述強基線的位置」目前只有 VETime 的作者自跑數字（YAHOO 31.63 等）可供參考。
6. **任何新主張最難打敗的對手**見 §5；其中零樣本且能在自序列上建參照的 CHARM_ZS（SMAP 0.914、NAB 0.585）與開源的 Syntropic（YAHOO 0.915、MSL 0.805）最關鍵，MMPAD（自連接 kNN + exclusion zone）則是 OEWK 的數值孿生。

## 1. 外部錨點：TSB-AD 結果表（commit `303dffb`，2026-10-20）

來源檔案（皆經 GitHub API 讀取）：`benchmark_exp/benchmark_eval_results/uni_mergedTable_VUS-PR.csv`（350 條 × 31 方法）與 `benchmark_exp/leaderboard_results/*`。README 註明結果表以最新 VUS 實作重算。**驗證**：我由逐序列表重算 MMPAD 的 350 條平均為 0.4399，與 arXiv:2604.02445 Table 2 一致。

各資料族平均 VUS-PR（TSB-AD-U **eval** 子集；SE 見 `external_anchors.csv`，MSL n=7 的 SE 約 0.09–0.17，**不可過度解讀**）：

| 方法（設定） | NAB (n=23) | YAHOO (n=30) | MSL (n=7) | SMAP (n=17) | 全 350 |
|---|---|---|---|---|---|
| CHARM_kNN（半監督：乾淨 train prefix 參照） | 0.727 | 0.736 | 0.580 | 0.866 | 0.678 |
| Syntropic（混合：train prefix 視窗統計 kNN + Time-RCD ZS） | 0.588 | 0.915 | 0.805 | 0.886 | 0.669 |
| CHARM_ZS（零樣本：自序列挑偽乾淨參照） | 0.585 | 0.663 | 0.552 | 0.914 | 0.606 |
| VERITY（閉源 .so，機制未驗證） | 0.461 | 0.748 | 0.508 | 0.616 | 0.606 |
| TimeRCD_MAFT（微調 TSFM） | 0.430 | 0.870 | 0.508 | 0.513 | 0.586 |
| TSPulse (FT)（微調 TSFM） | 0.560 | 0.827 | 0.676 | 0.792 | 0.552 |
| Time_RCD（零樣本 TSFM） | 0.446 | 0.876 | 0.445 | 0.453 | 0.522 |
| TSPulse (ZS)（零樣本 TSFM） | 0.510 | 0.827 | 0.628 | 0.708 | 0.480 |
| MOMENT (ZS)（零樣本 TSFM） | 0.387 | 0.227 | 0.527 | 0.621 | 0.379 |
| TimesFM（零樣本預測殘差） | 0.183 | 0.813 | 0.321 | 0.297 | 0.300 |
| Chronos（零樣本預測殘差） | 0.175 | 0.795 | 0.182 | 0.186 | 0.272 |
| MMPAD（無監督自連接 kNN（k=5, exclusion zone）） | 0.390 | 0.618 | 0.313 | 0.596 | 0.440 |
| Sub-PCA（無監督） | 0.436 | 0.137 | 0.507 | 0.518 | 0.423 |
| POLY（無監督） | 0.484 | 0.247 | 0.542 | 0.644 | 0.390 |
| Series2Graph（無監督） | 0.436 | 0.276 | 0.254 | 0.548 | 0.388 |
| SAND（串流/無監督） | 0.380 | 0.409 | 0.300 | 0.558 | 0.344 |
| MatrixProfile（無監督 1-NN） | 0.317 | 0.435 | 0.482 | 0.472 | 0.350 |
| Sub-KNN（無監督/prefix kNN） | 0.292 | 0.310 | 0.326 | 0.515 | 0.350 |

方法設定欄為我依 TSB-AD 論文分類／原始碼檔頭標注；VERITY 為編譯後 `.so`，機制無法檢視。TSPulse ZS 與 FT 在 YAHOO 的 CSV 值完全相同（0.8267），原因未查。**CHARM 的嵌入模型是專有 API（`c3-charm`，`CHARM_BASE_URL`），不可重現，只能當上限參考；CHARM_kNN 與 Syntropic 使用無異常的 train prefix（半監督），與 VLM4TS 的整段自連接協定資訊量不同。**

### 與 VLM4TS 11 個基準的差異（子集不同，數字不可直接互比）

| 項目 | VLM4TS（arXiv:2506.06836） | TSB-AD-U（NeurIPS'24 Table 2 + repo CSV） |
|---|---|---|
| NAB | Art/AWS/AdEx/Traf/Tweets 5 組（序列數於論文正文未找到，UNVERIFIED） | 58 條收集 → 28 條策展（平均異常長 370.1、異常占比 10.6%、1.6 個異常）；eval 23 條：Facility 8、Traffic 5、Synthetic 5、WebService 4、Environment 1，異常長中位數 260 |
| YAHOO | A1–A4（A3/A4 幾乎全為單點異常） | 367 條 → 259 條策展（平均異常長 2.5、占比 0.6%）；eval 30 條（WebService 17、Synthetic 13），其中 26 條為純點異常 |
| MSL/SMAP | 單變量（逐通道）設定 | TSB-AD-U 的 MSL(U) 9 條（eval 7）、SMAP(U) 19 條（eval 17），由多變量資料衍生；TSB-AD-M 的 MSL 16／SMAP 27 為多變量，另列於 `external_anchors.csv` 作參考 |
| 指標 | 未加權 contextual F1-max（z∈{0.1, 0.01, 0.001}、EWMA、與任一標籤區間重疊即 TP） | VUS-PR（主）、AUC-PR、Standard-F1 等 9 種 |
| 基線執行 | 多數經 Orion；TAMA 只跑 20% 序列 | TSB-AD 統一超參調校（48 條 tuning）與 eval 分割 |

VETime 的 Table 5 使用 TSB-AD-U **全部策展序列**（NAB 28、YAHOO 259），且 Table 2 的 VETime 數值（NAB 32.98、YAHOO 88.61）與 Table 1 相同，我據此**推論**其視覺基線比較也在 TSB-AD 序列上而非 VLM4TS 的 11 組（論文只說 "following the protocol of VLM4TS"，此點為推論）。

### 異常型態分群（我重算；n：point-only 28、seq-only 301、mixed 21）

| 方法 | point-only | seq-only |
|---|---|---|
| TimesFM／Chronos（預測殘差） | 0.822／0.819 | 0.215／0.183 |
| Time-RCD ZS／TSPulse ZS | 0.840／0.786 | 0.472／0.431 |
| MMPAD／Sub-KNN／MatrixProfile | 0.546／0.263／0.441 | 0.415／0.334／0.319 |
| Sub-PCA／MOMENT ZS／POLY | 0.074／0.181／0.197 | 0.434／0.375／0.387 |
| CHARM_ZS／CHARM_kNN／Syntropic | 0.593／0.639／0.848 | 0.598／0.678／0.646 |

此結果與 TSB-AD 論文的敘述一致（foundation models 擅長點異常、受限於預測機制而難以處理序列異常；統計法在序列異常上較穩）。同一張表也說明：**YAHOO ≈ 點異常 regime、NAB/MSL/SMAP ≈ 序列異常 regime**，任何跨資料族的「平均增益」都混合了兩種 regime。

### 標籤慣例（已打開原文）

- **NAB**（arXiv:1510.03336）：窗口以每個人工標註點為中心；窗長 = 檔案長度的 10% ÷ 異常個數；sigmoid 計分偏好早期偵測；58 個檔案由人手標註並以演算法合併標註者意見。因此 NAB 的「異常區間」依構造就是寬窗，TSB-AD NAB 的平均異常長 370 / 序列長 5100 與占比 10.6% 吻合此慣例。
- **NASA SMAP/MSL**（arXiv:1802.04431）：專家標註的遙測異常序列；Wu & Keogh（arXiv:2009.13807）指出 NASA D-2、M-1、M-2 的測試資料超過一半被標為異常（「不實際的異常密度」），並提出三項共同缺陷：triviality、mislabeling、run-to-failure bias。TSB-AD 論文再指出 Yahoo 有 run-to-failure bias。
- **點調整（PA）**：Kim et al.（arXiv:2109.05257）與 TSB-AD 均指出隨機分數經 PA 可成為 SOTA；affiliation 指標有高底板（THEMIS Table 2：OCSVM 在 MSL 的 affiliation-F1 為 66.87，P≈50、R≈99.9）。PATE（arXiv:2405.12096）與 VUS（arXiv:2502.13318，TSB-AD 結果所用的實作）都引入緩衝／鄰近帶，等於把「標籤寬度容忍度」變成指標參數。

## 2. 逐類文獻重點（完整列表見 `prior_art_matrix.csv`；`verified` 欄註明我實際打開了什麼）

### 2.1 視覺／VLM TSAD
- **VLM4TS/ViT4TS**（arXiv:2506.06836，AAAI'26 Oral，程式碼 github.com/ZLHe0/VLM4TS）：論文原文確認 ViT4TS 已是**轉導式**：每個視窗的 patch 與「所有其他視窗 j≠i」比較，預設以跨視窗中位數為參照，全配對（min-reference）變體 F1-max 更高但記憶體更大；視窗 224、stride 56（相鄰視窗重疊 75%），且**沒有排除時間重疊鄰居**。A3/A4 以視窗 28 重跑可由 0.614→0.906、0.565→0.844。
- **VETime**（arXiv:2602.16681v4，NeurIPS 2026）：在合成資料上訓練的視覺＋時間融合零樣本模型；與 ViT4TS/VLM4TS 的比較見 §0(3)。
- **VisAnomReasoner**（arXiv:2605.30344v3，NeurIPS 2026）：SFT 的 VLM；VisAnomBench 與 TSB-AD-U；訓練式設定。
- **ITF-TAD**（arXiv:2408.14756，無會議資訊）：小波圖像 + PatchCore（ResNet、k=9、coreset 0.01），參照 = 正常 train split；指標為 PA + score partitioning。
- **TAMA**（arXiv:2411.02465，VLM4TS 所引用的「TAMA」）與 **VisualTimeAnomaly**（arXiv:2502.17812，WWW'26）是**兩篇不同論文**，後者的洞見：MLLM 擅長粗粒度（range／variate）、傳統法擅長細粒度（point）。
- **AnomLLM**（arXiv:2410.05440，ICLR'25）：影像優於文字，但無證據能理解細微真實異常。
- 其他：ViTs（arXiv:2510.04710，KPI）、MLLM4TS（arXiv:2510.07513；記憶傾印提到的 0.349 vs 0.296 數字我**未**驗證）、PRISM（arXiv:2608.03926，TS2I 多變量，14 資料集 10 項最佳 VUS-PR；影像通道化是關鍵設計）、VEIL（arXiv:2607.05641：圖表編碼可能產生非時間性捷徑，分類任務）、Plots Unlock（arXiv:2410.02637）、ViTST／VisionTS。**我未找到任何 2025–2026 論文在 Yahoo／NAB／NASA 同序列上對 ViT4TS 做 Matrix Profile／kNN／Sub-PCA 的對照**（VisAnomReasoner 以 TSB-AD-U 彙總含 MP/IForest/Sub-PCA，但不分資料族）。

### 2.2 轉導式 kNN／記憶庫（數值與影像類比）
- **MMPAD**（arXiv:2604.02445，github.com/mcyeh/mmpad_tsb）：exclusion-zone-aware 第 k 近鄰（單變量 k=5，於 tuning split 以 VUS-PR 選出，tuning 平均 0.4256）+ 移動平均；TSB-AD-U eval 0.4399（Sub-PCA 0.4234、KShapeAD 0.4008、POLY 0.3898、Series2Graph 0.3881、MOMENT ZS 0.3790）。與 OEWK 的結構相同（自連接、排除近鄰、取第 k 小），差別只在特徵空間。Yeh et al.（arXiv:2409.09298，ICDM'24）是其多變量前身。
- **Matrix Profile 家族**：MP I（ICDM'16）、MERLIN（ICDM'20，任意長度 discord）、DAMP（KDD'22／DMKD'23，左矩陣輪廓 = 只看過去的最近非自身匹配，作者主張離線也應使用）、MPdist、Contrast Profile、AAMP（arXiv:1901.05708，非正規化距離）、NormA／SAND／Series2Graph（VLDB）。除 DAMP 打開全文、AAMP 打開摘要外，其餘僅以 OpenAlex 驗證題名／年份／場館／DOI，**未讀內文**。
- **影像 AD 類比**：PatchCore（arXiv:2106.08265，記憶庫 + NN）、SPADE（arXiv:2005.02357，全域 kNN 檢索再做局部對應）、AnomalyDINO（arXiv:2405.14529，DINOv2 patch kNN，encoder 選擇影響大）、WinCLIP（arXiv:2303.14814）、**MuSc**（arXiv:2401.16753，ICLR'24，零樣本互評分；Interval Average 取最低 30% 分數，較全平均在 MVTec 上 image-AUROC +2.8、pixel-AUROC +0.5）。MuSc 是 ViT4TS 全配對（跨視窗中位數）與 OEWK（第 3 小）的最直接影像類比：兩者皆為「對其他未標註樣本的順序統計量」，MuSc 用下 30% 平均而非單一最小值。

### 2.3 時序基礎模型（TSFM）零樣本
- 預測殘差型（Chronos arXiv:2403.07815、TimesFM arXiv:2310.10688、Moirai arXiv:2402.02592、Toto arXiv:2407.07874）：TSB-AD-U 上 Chronos 0.272、TimesFM 0.300；YAHOO 0.795／0.813 但 NAB 0.175／0.183（見 §1）。
- 專為 AD 預訓練：Time-RCD（arXiv:2509.21190，ICML'26，PDF 檔頭確認；以「查詢 vs 周邊上下文」的相對上下文差異訓練）0.522；DADA（ICLR'25）；TSPulse（ICLR'26）ZS 0.480／FT 0.552；MOMENT（ICML'24）ZS 0.379。
- 適配研究：2601.00446（PEFT 與全微調相當）、NCL（arXiv:2610.06453，指出 TSFM 能把異常也重建好使殘差分數失效）、ChronosAD（arXiv:2606.01300，Chronos 嵌入 + 訓練的 BiLSTM 頭）。
- **嵌入上的 kNN／記憶庫**：見 §0(1)；另有 Anlu（arXiv:2610.06180：凍結的 AD-TSFM + 參照記憶 + 反事實監督，TSB-AD-U 0.542→0.607，參照歸零後降到 0.499，350 條中 248 條原參照較佳）證明「參照內容」本身造成增益，但屬訓練式；2611.07720（LM 特徵 + Isolation Forest，多變量零樣本，僅讀摘要與方法圖）。

### 2.4 評估與標籤慣例
見 §1「標籤慣例」。另外 arXiv:2606.09874 顯示推論視窗重疊（stride）本身即可使重建式方法平均相對增益最高 +28% 並改變排名——**視窗重疊／排除是未被控制的混淆因子**，對 OEWK 的「排除 |i−j|≤3」設計尤其相關。其餘：TSB-UAD（VLDB'22）、TAB（VLDB'25）、Navigating the Metric Maze（DMKD'23）、arXiv:2511.18739（把 20 多種指標歸入 6 個問題維度，可作為指標家族分解的分類框架）、arXiv:2510.17562（指標的可驗證性質）。

### 2.5 影像表徵何時有幫助
- 有利證據：Plots Unlock（影像優於文字、API 成本降到約 1/10）；AnomLLM 與 VisualTimeAnomaly（影像降低幻覺、擅長粗粒度）；PRISM（凍結 ImageNet 編碼器保有 92% 微調表現，但多變量且影像通道化設計是關鍵）；VisionTS（凍結 MAE 的預測遷移）。
- 保留證據：VEIL（編碼捷徑風險）、arXiv:2602.19367（獨立預訓練的 TS／視覺／語言編碼器近乎正交）、本報告 §0(3) 的協定依賴性。
- **我未找到**專門比較「凍結影像編碼器 vs 同容量數值嵌入（例如 MOMENT／Chronos patch token）在同一 kNN 頭下」的論文。

## 3. 對 §0 的限制說明
- 數值基線欄中來自 TSB-AD 的平均值為我對公開逐序列表的重新彙總，不是新跑模型。
- 與 VLM4TS 的 11 基準做比較時，必須承認序列子集與指標都不同（§1），上表任何一格都不能直接當作 ViT4TS 的分數。

## 4. 新穎性碰撞表

| 候選方向 | 最近先例（已打開者） | 判定 | 理由 |
|---|---|---|---|
| (i) OEWK 式轉導 kNN 記憶庫 + TSFM patch 嵌入 | TimeRep（2509.12650，MOMENT 中間層 patch + NN，train split，UCR 250）；THEMIS（2510.03911，Chronos 嵌入 + LOF，零樣本轉導）；CHARM_ZS（TSB-AD，自序列偽乾淨參照 kNN，0.606）；fmano README（TSFM 記憶庫 + raw-window kNN 融合）；MuSc（影像側轉導互評分） | **COLLIDES**（方法主張）；**PARTIAL/OPEN**（僅限受控消融） | 通用想法已被至少 4 條獨立路線覆蓋，且 CHARM_ZS 已佔據排行榜零樣本最高位。尚未見：把「時間重疊排除 + 第 k 小」在**同一凍結特徵空間**內做隔離消融（TimeRep 用 train split、CHARM_ZS 用 IForest 選參照、THEMIS 用 LOF/譜），以及 CLIP 繪圖 token 與 TSFM token 在**相同 OEWK 頭**下的對照。這只適合分析型貢獻，不是新方法。 |
| (ii) 上下文條件（局部+視窗聯合距離）的數值子序列 kNN | Semantic Discord（2001.11842，SDM'20，以較大子序列脈絡定義 discord）；contextual MP（EAAI 2020，僅 OpenAlex）；Time-RCD（2509.21190，訓練式相對上下文差異）；Anlu（2610.06180，參照條件訓練式）；Syntropic／CHARM_kNN（多尺度 z-score 後取 max）；fmano（raw-window kNN 與嵌入記憶庫分數融合） | **COLLIDES**（概念）；**PARTIAL**（精確的聯合距離公式） | 「用較大視窗脈絡判斷局部候選」在 2020 年已有定義；多尺度融合與數值+嵌入融合在 2026 排行榜上已是主力。新主張必須勝過 Syntropic 的 WSK 多尺度成分、MMPAD 與 Sub-PCA；否則只是重新發現。 |
| (iii) 依指標家族（範圍覆蓋／事件排序／定位）與標籤慣例（NAB 寬窗）拆解視覺 TSAD 增益 | VisualTimeAnomaly（粒度分解，合成）；AnomLLM（改用 affiliation）；VETime Table 2（四指標但只比方法）；TSB-AD（PA 與點/序列異常論述）；NAB 構造（窗長 10%/異常數）；PATE／VUS（緩衝帶） | **PARTIAL（偏 OPEN）** | 搜尋範圍內無人用**同序列、同方法**對視覺 vs 數值做「指標家族 × 標籤寬度」雙向拆解。先例顯示指標效應存在（§0(3) 排序翻轉），但皆為跨論文旁證。技術新穎度低，價值在於可證偽的分析：把 NAB 窗縮回點標註後，視覺 vs 數值的差距是否改變。 |
| (iv) 無標籤 regime 路由：預測殘差型 vs 記憶型打分器 | TS-Router（2610.00978，TimeRCD 表徵估計 11 個輕量專家的勝任度，Top-3，訓練只用模擬任務，16 基準平均排名最佳）；RAMSAD（2610.20243，需有已知偵測器表現的知識庫）；MSAD／AutoTSAD；label-free model selection（2106.07473）；OneShot（需一個確認異常）；Syntropic／CHARM 的固定融合 | **PARTIAL** | 通用的「每序列選偵測器」已被 TS-Router 與多篇選擇論文覆蓋。TSB-AD 論文與我的重算都顯示 point-only vs seq-only 的強烈 regime 分裂（TimesFM 0.822 vs 0.215；Sub-PCA 0.074 vs 0.434），但**以簡單無標籤統計量（如異常長度代理、局部變化量）在「預測殘差 vs kNN 記憶」兩族之間路由**尚未見直接檢驗。對手是 TS-Router 與固定分數融合，而非單一偵測器。 |
| (v) OEWK 的因果／線上版本 | DAMP（左 MP，只看過去的最近非自身匹配，作者主張離線也使用）；STAMPI／LAMP（僅 Exa 連結，未打開）；SAND（串流）；TimeRep（測試時只加入非冗餘表徵的自適應記憶庫） | **COLLIDES**（數值）；**PARTIAL**（嵌入／CLIP token 記憶庫） | 因果排除近鄰的 NN 打分在數值子序列上是 2022 年既有定義。嵌入／繪圖 token 的左向記憶庫未見 NAB/Yahoo 上的研究，但可預期為低風險的小步擴充；可證偽問題是「左向限制是否讓 VUS-PR／事件排序下降」。 |
| (vi-a) 表徵記憶庫的振幅盲區（cosine vs 原始振幅） | PAI（2606.08935）；fmano 的 `AmplitudeOnly` 診斷與 PAI 校正；AAMP（非正規化距離，arXiv:1901.05708，僅讀摘要）；Syntropic 的 range/max/min/mean 特徵 | **PARTIAL** | PAI 已在 TSFM／訓練式表徵上證明並修復；對**凍結 CLIP + 繪圖（min-max 正規化後渲染）**是否同樣盲，我未找到研究。可證偽：Euclid vs cosine、amplitude-only 基線能否追平 ViT4TS 在 YAHOO／NAB 的 VUS-PR。 |
| (vi-b) 同序列、同指標的「視覺 vs TSB-AD 強基線」協定對齊評估 | 無（排行榜無 ViT4TS 條目；VETime 為作者自跑；VisAnomReasoner 只彙總） | **OPEN** | 這是證據缺口而非方法創新；對 Issue #86「哪些結論只是實驗條件下的表象」最直接。需先決定 train-prefix（半監督）與自連接（轉導）兩種資訊資格並分開報告。 |
| (vi-c) 重疊／stride／排除區對記憶打分的受控影響 | arXiv:2606.09874（僅重建式模型：重疊 +28%、可改排名） | **OPEN**（記憶打分器） | 該論文未涵蓋 kNN／記憶型；與 OEWK 設計的核心（排除 |i−j|≤3）直接相關，可作為 exclusion 寬度的敏感度研究。 |

## 5. 任何新主張必須擊敗的最強基線（TSB-AD-U eval 350；表見 §1）

1. **CHARM_ZS**（零樣本、自序列偽乾淨參照）：整體 0.606；NAB 0.585、YAHOO 0.663、MSL 0.552、SMAP 0.914。專有嵌入 API，不可重現，只能當上限。
2. **Syntropic**（開源，Apache-2.0；使用 train prefix）：整體 0.669；NAB 0.588、YAHOO 0.915、MSL 0.805、SMAP 0.886。其 WSK 視窗統計 kNN 是廉價但很強的元件，任何「記憶庫」主張都應與 WSK 做同預算比較。
3. **Time-RCD 零樣本**（整體 0.522；YAHOO 0.876、NAB 0.446）與 **TSPulse ZS**（0.480；NAB 0.510、MSL 0.628、SMAP 0.708）：最強的零樣本單一 TSFM。
4. **MMPAD**（0.4399；NAB 0.390、YAHOO 0.618、MSL 0.313、SMAP 0.596）與 **Sub-PCA**（0.4234；NAB 0.436、MSL 0.507、SMAP 0.518）：最強的簡單轉導／統計基線；POLY 在 NAB 0.484。
5. **TimesFM／Chronos 預測殘差**在 YAHOO（0.813／0.795）：點異常 regime 的對手；視覺法在此 regime 的報告值遠低（VETime 31.63／33.09）。
6. **TSFM 嵌入 kNN 的內部基線**（TimeRep／THEMIS 式，MOMENT 或 Chronos token，相同 OEWK 頭）：不在排行榜上，需自行建立，才能把「CLIP 繪圖 token」與「凍結數值 token」的貢獻分開。
7. 視覺側參考：VETime（NAB 32.98、YAHOO 88.61，合成資料訓練的零樣本）。

## 6. 尚未驗證／限制
- 只以 OpenAlex 元資料驗證（內文未讀）：MP I、MERLIN、MPdist、Contrast Profile、NormA、SAND、Series2Graph、kNN MP、MAD、contextual MP（EAAI'20）、TSB-UAD、VUS（VLDB'22）、Navigating the Metric Maze、TAB、MSAD、AutoTSAD。
- 只讀摘要（未讀內文／表格）：ViTs、PRISM、VEIL、Plots Unlock 之外的多數 2026 預印本（2610.06453、2607.12454、2606.01300、2604.16428、2611.07720、2610.16219、2610.29063 等）。
- UNVERIFIED：MLLM4TS 的 TMLR 版本與 0.349/0.296 數字；`fmano` 對應論文（只有 GitHub README，repo 建立於 2026-08-27）；VERITY-AD 機制；VLM4TS 各 NAB／Yahoo 子集的序列數；VETime 是否有官方程式碼；AxonAD／StreamVAE 檔案欄位是否即 VUS-PR。
- TSB-AD 資料族平均的 n 很小（MSL 7、NAB 23），差距小於約 2 個 SE 者不應視為有序。
- 本報告中未引用目標 repo 的 PR／commit；記憶傾印中與 repo 內部實驗相關的數字（如 E-EXPAND、E-CONFIRM、OEWK）不屬本子任務範圍，亦未用於任何結論。

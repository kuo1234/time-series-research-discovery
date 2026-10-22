# Round 3（二）：候選方向

先講問題，再講技術。

本輪的共同出發點來自 G0 的方法教訓，以及對 DUET 程式的重讀：
- 許多跨變量機制**宣稱**利用「特定變量之間的依賴」，但沒有驗證效益真的來自這些依賴。
- 例如 DUET 的 CCM：官方實作是水準主導、注意力有洩漏的軟偏置（見 g0_lessons_and_duet_reassessment.md 的 D1–D2）。
- 所以本輪優先挑選這類方法：**可以用便宜的介入實驗，判斷宣稱的機制是否就是效益來源**。

證據標記：
- `DOCUMENTED-CODE` / `DOCUMENTED-PAPER`：已確認的設計事實。
- `PLAUSIBLE`：合理推論，但尚未實測。
- `SPECULATIVE`：改良效果，尚未檢驗。

---

## 選項 A（建議，附條件）：CvLoss 的跨變量結構先驗——它真的用了「哪些變量相依」嗎？

### 1. 原始論文與官方程式碼
- Kuiye Ding, Yifan Hu, Hanchen Wang, Hao Xue，*Multivariate Time Series Forecasting needs Cross Variable Loss*（CvLoss）。
  - arXiv 2608.05742v3；arXiv 註記為 NeurIPS 2026 接受。
- 程式碼：https://github.com/Day333/CvLoss
  - 本輪讀的是 commit `c38083116370a4243b16a77f2430edeac2444aee`，repo 中**沒有 LICENSE 檔**。
  - 內含 iTransformer、TimeFilter、TQNet、TimeBridge 與 TSLib（DLinear 等）的整合腳本。

### 2. 主要機制
- 它是一個外掛式損失：`loss = α·MSE + β·L_cv`。
- `L_cv` 的計算：
  1. 把預測區間切成 patch，每個「變量 × patch」是一個節點。
  2. 對每條邊 (a, b) 懲罰 `|(ŷ_a − ŷ_b) − (y_a − y_b)| = |e_a − e_b|`，也就是殘差場上的 ℓ1 graph total variation（論文式 9–12）。`DOCUMENTED-PAPER`
- 理論動機：殘差的精度矩陣若非對角，逐點 MSE 的 direct forecasting 目標就與真實結構不符；論文用 `I + λ·Lap(E)` 這個高斯族說明（Theorem 3.1、Proposition 3.2）。`DOCUMENTED-PAPER`
- 預設 `fcv` 的實作（`TimeFilter/exp/exp_long_term_forecasting.py`）：
  - 以 `torch.randint` 在所有節點間**均勻隨機抽取配對**；
  - 排除「同一變量、不同 patch」的配對，其餘跨變量配對都保留，包含同步與跨 patch（非同步）；
  - 所有配對權重相同。`DOCUMENTED-CODE`
  - 論文明說，正文與附錄的所有準確度數字都來自這個完全圖設定，而且「沒有抽樣」。`DOCUMENTED-PAPER`
  - 但程式中即使設定 `num_pairs="max"`，仍是以 `randint` **有放回**地抽 N(N−1)/2 次，所以期望上只覆蓋約 63% 的不重複配對。這和論文描述略有出入，但不影響第 3(a) 點的不變性結論。`DOCUMENTED-CODE`

### 3. 可能限制效果的設計
- **(a) 已確認：預設損失不知道「哪些變量相依」。**
  - 配對分布對變量重新編號不變，所以期望上 `L_cv` 等於「同一樣本內、跨變量殘差 patch 的平均絕對差」，類似 Gini mean difference。它只能利用一種跨變量資訊：**殘差在同一時間窗內共同出現**，也就是共模誤差。
  - 由程式與式 (12) 直接推得：`DOCUMENTED-CODE`。作者在 Limitations 中也承認，均勻完全圖是「uninformative prior」：`DOCUMENTED-PAPER`。
- **(b) 合理假說：相等約束 `e_a ≈ e_b` 的設定可能有誤。**
  - 這個約束隱含正向、單位增益、尺度相同的耦合。若殘差耦合是負向、尺度不同，或有滯後（例如河川上游殘差領先下游一個流達時間），強迫兩者相等就不正確。
  - 完全圖有 O(D²P²) 條邊，真正有結構的配對只佔少數，懲罰會被稀釋。`PLAUSIBLE`
- **(c) 合理假說：效益來源不明。**
  - 論文只在標準資料集上評估（ETT、ECL、Traffic、Weather、PEMS）：`DOCUMENTED-PAPER`。
  - MixBench-TS 顯示這些資料集的滯後耦合很弱（中位數 23%），CD 增益為負：`DOCUMENTED-PAPER`。
  - 推論：CvLoss 的增益可能主要來自一般的殘差離散度正則化或共模效應，而不是特定的跨變量依賴。`PLAUSIBLE`
- **補充（風險，不是缺陷）**：在 MSE 評估下，貝氏最佳點預測就是逐變量的條件期望，與殘差之間的相關無關。因此任何跨變量殘差損失對 MSE 的幫助，只能來自有限樣本下的估計或正則化效應，在聯合結構指標上才有直接意義。`PLAUSIBLE`（標準決策理論）

### 4. 要修改哪個機制
- **只改 `L_cv` 的「邊集合與殘差耦合形式」**。backbone、MSE 項、patch 切法、α/β 的搜尋範圍都不動。
- 候選做法：把「均勻隨機配對 + 相等約束」改成「依殘差實際依賴決定的耦合」：
  - 在**訓練集殘差上整體估計**每個配對的耦合，包括顯著性、滯後 τ_ij、增益或符號 β_ij；不逐窗估計，這是 G0 的教訓。
  - 只對顯著配對懲罰 `|e_i(p) − β_ij·e_j(p − τ_ij)|`。
- **這個做法只在下面 S0、S1 的判定支持時才採用**。在那之前，本選項要解決的是第 3 點的「問題」，不預設解法。

### 5. 為什麼修改可能改善結果
- 如果殘差依賴確實稀疏、有滯後、有符號差異，均勻完全圖會把大部分正則化花在無資訊或設定錯誤的配對上。
- 依賴特定的耦合，會把約束集中在殘差場真正有結構的地方。
- 預期最直接改善的是聯合結構指標，例如 CvLoss 自己用的未來相關結構誤差，以及河網上下游預測的一致性；MSE 是否改善，要看第 3 點最後的風險。`SPECULATIVE`

### 6. 相較於調參或替換模組的方法貢獻
- 改的是目標函數中「結構先驗的定義」：哪些配對、什麼關係。對應的統計對象是殘差耦合，而不是調 α/β 或配對數量。
- 會附上一個**歸因分析**，區分三種可能的效益來源：
  1. 一般的殘差離散度正則化；
  2. 同一時間窗內的共模共現；
  3. 特定變量之間的依賴。
  這是原論文沒有做的檢驗。
- 風險：審查者可能認為這只是「把圖換成學出來的權重」，而作者已把這個方向列為未來工作。

### 7. 近期直接競品
- **CoRe**（ICONIP 2026，arXiv 2609.19670）：在 target-derived PCA 子空間上匹配抽樣配對差。它是**資料導出**的關係損失，依摘要看是同步的、沒有滯後或符號設定。這是最接近的競品，S2 必須和它比較。`DOCUMENTED-PAPER`（摘要）
- CvLoss 自己的附錄 D：依結構差異做 top-K 選邊，訓練時會讀 C(Y)；論文說只用於效率實驗。
- 同一 repo 中的 `corr` 選項（相關矩陣匹配）。
- 其他目標函數，與本題不同類：QDF、Time-o1、FreDF、DBLoss、PS loss。
- 學習完整殘差共變異的似然目標（如 GPVar / DeepVAR）：屬機率預測，與點預測正則化不同類。
- 本輪有限搜尋中，**沒有找到**「滯後與符號感知的殘差耦合損失」。這只代表本輪範圍內沒找到，未做完整查重。

### 8. 最適合的公開資料集
- **Bavaria-Donau**：11 通道的單一路徑河段，有滯後耦合；資料與 ID 映射已在 G0.0 逐值核對。
- **CzeLan**：MixBench-TS-Core，TFB 提供。
- **ETTh1**：CvLoss 原本的測試集之一，用作無傷害檢查與原結果重現。
- 可選 **PEMS08**：屬於 CvLoss 的原本測試集，有空間傳播延遲。

### 9. 最低成本的否證實驗（需另行授權，判準先凍結再跑）
- **S0：CPU，閉式 ridge，不做梯度訓練。**
  - 在三個資料集上，以 lookback 96、horizon 96 擬合逐通道 CI ridge。
  - 在驗證段計算殘差，整體估計每個配對在 patch lag −k…k 的殘差互相關，不逐窗估計。
  - 報告：峰值落在非零 lag 的配對比例、正負號分布、|峰值| 的變異係數、顯著配對比例；顯著性以 block bootstrap 判定。
  - **停止條件**：若兩個 MixBench 資料集的殘差耦合都以同步、正向、均質為主，則 CvLoss 的相等先驗已大致合適，停止選項 A。門檻須事先凍結，建議值：≥80% 配對峰值在 lag 0、≥90% 為正、變異係數 < 0.3。
- **S1：CPU，小型 backbone。** 使用 CvLoss repo 的 DLinear 與小型 iTransformer，3 個 seed，H=96。
  - 比較組：
    1. MSE；
    2. CvLoss `fcv`（官方設定）；
    3. 控制組 C1：配對分布相同，但兩端取自**不同樣本**，以破壞共現；
    4. 控制組 C2：只用同一變量、不同 patch 的配對，也就是時間方向的 TV。
  - **停止條件**：若 CvLoss 在三個資料集上都沒有超出 seed 標準差的改善，就沒有可改進的效益，停止。若 C1 ≈ `fcv`，記錄「增益與跨變量共現無關」這個發現；只有在 S0 顯示殘差依賴有異質性時，才申請 S2。
- **S2（另行授權）**：依賴特定的變體，對照 `fcv`、C1 與 CoRe 的關係損失。

### 10. 主要風險與停止條件
- **風險**：
  1. MSE 最佳性的論證意味著改善可能很小，或只出現在結構指標上。
  2. 被原作者（學習圖權重）或 CoRe 搶先。
  3. repo 沒有授權檔：可以閱讀與執行做研究，但不宜轉散布其程式。
  4. CPU 規模的 backbone 可能重現不出原論文的增益。
  5. ridge 估出的殘差依賴可能和神經網路 backbone 的不同；S2 改用 backbone 自身 warm-up 的殘差估計。
- **S2 的成功門檻（建議）**：
  - 在兩個 MixBench 資料集上，MSE 與結構指標都同時優於 `fcv` 和 C1，差距超出 seed 標準差；
  - 在 ETTh1 上的劣化不超過 1%；
  - 不劣於 CoRe。
  任一條不成立就停止。

---

## 選項 B（備案，不建議現在啟動）：MS-FLOW 的 Top-K 路由——沒被選中的來源學得到嗎？

### 1. 原始論文與官方程式碼
- Fan Zhang, Shiming Fan, Hua Wang，*What If We Let Forecasting Forget? A Sparse Bottleneck for Cross-Variable Dependencies*。arXiv 2605.08289，Round 2 記錄為 ICML 2026。
- 程式碼：https://github.com/Cola-Fsm/MS-FLOW（Apache-2.0）。本輪讀的是 commit `36b4687035e6e98cdd71ab52abc7a5d98d63dc26`。
  - repo **沒有任何執行腳本**，而且殘留 TimeMosaic、xPatch 的 `.pyc` 檔。`DOCUMENTED-CODE`

### 2. 主要機制
- 每個 `GraphPatchBlock` 依序做三件事：
  1. 沿 patch 維度做 MLP（time mixing）；
  2. `DynamicGraphLearner`：取 patch 平均作為節點特徵，經 64 維 Q、K 線性投影；每列保留 Top-K，其餘以 `masked_fill(−1e9)` 屏蔽，再做 softmax、dropout，最後做 GCN，同一張圖在所有 patch 位置共用；
  3. FFN。
- 每一步後面都接殘差連接與逐通道的 BatchNorm2d。`DOCUMENTED-CODE`

### 3. 可能限制效果的設計
- (a) K 是資料集層級的固定值。作者在 Limitations 中自承，對應 Round 2 的 R2-2。`DOCUMENTED-PAPER`
- (b) **本輪新增：選擇的可學習性。**
  - 沒被選中的配對 logit 設為 −1e9，softmax 後權重為 0，**沒有梯度**。選擇集合只能經由已選配對更新共用的 W_q、W_k，間接改變。`DOCUMENTED-CODE`
  - 推論：在 C ≫ K、真正來源稀疏且有滯後的資料上，路由可能停在早期「同期相似」的通道，有用的來源一直選不進來。`PLAUSIBLE`

### 4. 要修改哪個機制
只改 Top-K 的梯度路徑：前向仍保持 Top-K 稀疏，反向則讓沒被選中的候選也收到梯度，例如 straight-through Top-K。

### 5. 為什麼可能改善
路由器能「看見」錯過的有用來源，選擇集合可以向預測效益移動。`SPECULATIVE`

### 6. 方法貢獻
- **偏弱**：這類梯度估計在 MoE 文獻中已有成熟做法，例如 DSelect-k、SparseMixer、dense backprop routing；本輪未逐篇核對。
- 能成立的貢獻只有一項：證明 CD 預測的圖路由確實存在「選擇卡住」的失效，並量化其影響。

### 7. 近期直接競品
- **xCPD**（ICLR 2026，arXiv 2603.13702，https://github.com/Clearloveyuan/xCPD）：逐 patch 自適應調整跨通道互動程度。它直接壓縮了 R2-2「自適應入度」的空間。`DOCUMENTED-PAPER`（摘要）
- TimeFilter（ICML 2025）：Top-p 動態路由。
- 前述 MoE 路由估計方法。

### 8. 資料集
Bavaria-Donau、CzeLan，以及 Electricity（作者的高維設定）。

### 9. 最低成本的否證實驗
- 在 CPU 上訓練 MS-FLOW（Bavaria-Donau、CzeLan）。
- 推論時不重新訓練，把 Top-K 換成 dense softmax，或改用 K' ∈ {1, 2, K, C}。若 MSE 幾乎不變，表示選擇不是瓶頸，停止。
- 同時記錄訓練過程中選擇集合的變動率，以及選中物理上游鄰站的比例；後者只作描述，不作主要證據。

### 10. 主要風險與停止條件
- 風險：
  1. repo 缺少執行腳本，論文結果可能無法重現；
  2. 新穎性弱；
  3. 與 xCPD、TimeFilter 重疊。
- 停止條件：
  1. 重現 MS-FLOW 的 MSE 與論文差距超過 5%；
  2. 推論時更換選擇方式對 MSE 沒有影響；
  3. straight-through 變體沒有優於「在驗證集上調到最好的固定 K」。
  任一條成立就停止。

---

## 不列為選項的方向

- **CONTINUE_DUET**：理由見 g0_lessons_and_duet_reassessment.md 的第 4 節。修正 D1–D3 是工程修正；新的 CCM 假說需要先訓練 DUET，而 Reviewer 已明確停止 DUET 訓練。
- **Chameleon**（CD SSM，arXiv 2609.36453）：論文中的程式碼連結是匿名佔位網址（`anonymous/Chameleon-TSF`），無法取得，不投入。
- **CRAFT**（channel-wise retrieval，arXiv 2604.05543）：只讀了摘要，未確認程式碼；它的參考序列排序同樣依賴頻譜相似度，與已停止的 R2-1 主題相近，本輪不投入。
- **R2-3（lead-aware 路由）、R2-7（horizon 來源選擇）**：維持 Round 2 的淘汰理由。2609.32187 對神經模型的負面證據（11/20 勝、平均 0.208%）仍然成立。

# Round 2：原始方法深入分析

本文件逐一說明篩選出的方法：輸入、主要流程、核心創新、輸出，以及可能值得修改的**具體位置**。
程式碼位置都是本輪實際讀過的檔案。證據標記沿用 `DOCUMENTED` / `PLAUSIBLE` / `SPECULATIVE`。

---

## 1. DUET（KDD 2025）

### 方法在做什麼
- **輸入**：多變量回看窗 X ∈ R^{N×T}，N 個通道、長度 T。
- **主要流程**：
  1. **Temporal Clustering Module（TCM）**：每個通道各自用一個 distribution router 分派到 k 個 linear pattern extractor（MoE 形式），得到各通道的時間特徵。這一步是 channel-independent。
  2. **Channel Clustering Module（CCM）**：計算通道之間的關係機率 p_ij，再以 Bernoulli + Gumbel-Softmax 取樣成**二元**通道遮罩 M。
  3. **Fusion Module**：在通道維度做 masked self-attention，每個通道只能看到 M 允許的其他通道，最後輸出多步預測。
- **CCM 的具體計算**：論文式 15–16，並已核對 `ts_benchmark/baselines/duet/utils/masked_attention.py` 的 `Mahalanobis_mask`。
  1. `XF = |rFFT(X)|`：只取振幅，**相位被丟棄**。
  2. d(i,j) = ‖A(XF_i − XF_j)‖²，A 為可學習的 F×F 矩陣，F = T/2+1。
  3. p_ij ∝ 1/d(i,j)，逐列除以最大值，對角設為 0.99，接著做 Bernoulli Gumbel 硬取樣。
- **作者的理由**：在頻率空間以可學習的度量找出對預測最有幫助的鄰居。消融中有「改用時間域距離」（Tem-Info）的變體作比較，本輪未抄錄其數值。

### 可能值得改的位置
- **CCM 的關係度量**。振幅頻譜距離衡量的是「兩條序列的頻譜**形狀**相不相似」，而不是「一條能不能預測另一條」。由構造可直接推出三點：
  1. 相位被丟棄，所以度量對時間平移不敏感。這可能正是作者想要的穩健性，但它同時**無法分辨**「真正耦合、有延遲的兩條序列」和「頻譜剛好相似、但彼此獨立的序列」。這一點是 `DOCUMENTED`，由式 16 與程式碼可確認。
  2. 若 j 是 i 經濾波後的延遲副本（真正耦合），但兩者頻譜形狀不同，例如一條被平滑過，距離就會大，耦合會被漏掉。`PLAUSIBLE`，屬數學推論。
  3. 距離對稱，無法表達方向。`DOCUMENTED`，由式 15 可確認。
- MixBench-TS 指出，跨通道模型真正能獲益的是**滯後耦合**（`DOCUMENTED`）；Rethinking Cross-Channel Importance 指出「相關 ≠ 有用」（`DOCUMENTED`）。這兩點都和 1、2 項的疑慮一致。

---

## 2. MS-FLOW（ICML 2026）

### 方法在做什麼
- **輸入**：多變量回看窗；經 RevIN 與 patch embedding 後，表示為 [B, C 個通道, N 個 patch, D]。
- **每個 block 的流程**（已核對 `models/MS-FLOW.py` 的 `GraphPatchBlock` 與 `DynamicGraphLearner`）：
  1. **Time mixing**：每個通道在 patch 維度上做 MLP，因此每個 patch 位置都含有該通道整段歷史的資訊。
  2. **Sparse Dependency Bottleneck**：
     - 先把每個變量的狀態取所有 patch 的**平均**（`node_feat = x.mean(dim=1)`）；
     - 再用 Q、K 線性投影算出 C×C logits，每列只保留 **Top-K**，其餘設為 −∞，最後做 softmax；
     - 這張圖在**所有 patch 位置共用**，做一次圖卷積。
  3. **FFN**，加上殘差與 BatchNorm。
  4. 最後 flatten，經線性 head 輸出 H 步預測。
- **核心創新**：把跨變量互動視為「容量受限的資訊流」，先限制容量再傳遞，而不是先密集混合再過濾。作者主張這樣能抑制假相關的傳播與 over-smoothing。

### 可能值得改的位置
- **路由預算 K**。作者在附錄 G.3 Limitations 中自承：
  - K 是依資料集手動設定的，ETT 用 5–10、Electricity 用 20–30、Traffic 用 100；
  - 在更高維的情境下，資料集層級的啟發式可能不再適用；
  - 「依通道數、相關強度或當前輸入狀態自動分配路由容量」列為開放方向。
  - 這一項是 `DOCUMENTED`。
- **路由分數的輸入**。路由由 patch 平均後的狀態決定，而且整張圖在所有位置共用。由於前面的 time mixing 已把歷史混入每個位置，滯後資訊並非完全不可得。因此「看不到 lead-lag」只是 `PLAUSIBLE`，而且程度可能有限。
- 重疊提醒：
  - DUET 的 Bernoulli 遮罩本來就是逐對學習、度數可變；
  - TimeFilter 以 Top-p 動態選擇濾波器類型，並含跨通道的時空邊。

---

## 3. AxonAD（2026，TSB-AD-M leaderboard 上開源方法第一）

### 方法在做什麼
- **輸入**：多變量視窗 X ∈ R^{T×F}。
- **兩條路徑**：
  1. 重建路徑：雙向 self-attention 重建 X，得到 d_rec。
  2. 預測路徑：一個 history-only 的因果 TCN，從往後平移 s 步的嵌入序列預測未來的 multi-head query 向量。訓練時以 masked cosine loss 對齊 EMA target encoder 產生的 target query（JEPA 形式）。
- **推論**：
  - d_q 是視窗最後 k 步、所有 head **等權平均**的餘弦距離；
  - 最終分數 S = rz(d_rec) + rz(d_q)，rz 為 robust z-score。

### 已核對的關鍵事實
- **target query 只是「單一時間步」的投影**。程式中 EMA target encoder 只有 embed、pos、LayerNorm 和 W_q 四步，註解也說明只需要到 q-space 為止。所以 q_tgt(τ) 只由 x_τ 決定，**不含上下文**，屬 `DOCUMENTED`（程式碼）。
  - 意涵是：「query 可預測性」本質上是「預測一個學到的、經 LayerNorm 的單步線性投影」的餘弦誤差，與「attention routing 的演變」這個論文敘事有落差。
- **消融**（TSB-AD-M tuning 子集 20 條）：
  - 只用 query 分支時 AUC-PR 下降 0.145，但 PA-F1 仍有 0.822（Base 為 0.855）；
  - 兩分數相加只在 8/20 條序列上優於最佳單一分數；
  - 「query 不一致高、重建誤差低」的異常視窗佔 0.192，反過來的佔 0.095。
  - 以上皆 `DOCUMENTED`。

### 可能值得改的位置
- 只用 query 分支時 PA-F1 高、AUC-PR 低，這與「只在異常開頭有反應、持續段內被預測器吸收」的模式一致。但這只是 `PLAUSIBLE`：預測器的歷史輸入會包含已經異常的時間步。
- 分數融合方式（固定等權相加）屬於後處理，改它容易被視為工程調整。

---

## 4. TimeSqueeze（2026）

- 流程：
  1. 輕量 SSM encoder 抽出逐點特徵；
  2. 依規則切出可變長度的 patch，資訊密集處切短、平滑處切長；
  3. 交給 Transformer backbone（類 Time-MoE），最後 unpatch 還原。
- **邊界規則**：當 |x_i − x_{i−1}| > τ·√P_i（P_i 為局部功率）時切一個邊界；τ=0.3，最大 patch 長度 8，平均壓縮約 4 倍。作者在結論中指出 τ 仍需調整，並建議改為在嵌入空間端到端學習邊界（引用 Hwang et al. 2025 dynamic chunking）。`DOCUMENTED`。
- 不採用的原因：
  - 未找到官方程式碼；
  - 方法需要約 50B 時間步的預訓練；
  - 作者已點名的改進方向很可能被搶先。

---

## 5. MixBench-TS（作為驗證工具）

- **主要發現**（`DOCUMENTED`）：
  - 標準 MTSF 資料集中，滯後耦合的通道對中位數只有 23%，CD gain 中位數 −4.9%；
  - 六個模型調參後，channel-independent 模型在 10/10（MSE）個標準資料集上勝出；
  - 在作者提出的 10 個耦合資料集上，CI 只勝 3/10。
- **對本輪的意義**：任何跨通道機制的改良，若只在 ETT、Electricity 等標準資料集上驗證，都難以證明它確實學到了耦合。所以 R2-1、R2-2 的主要驗證都放在 MixBench-TS，尤其是其中滯後耦合佔主導的 7 個資料集（MixBench-TS-Core）。
- 其中 Bavaria-Iller / Bavaria-Donau 來自 **CausalRivers**，這是一個河川流量的因果探索 benchmark，有上下游的真實因果圖，可以直接檢查「模型選到的通道關係」是否對應真實的物理連接。

---

## 6. Rethinking Cross-Channel Importance（2026）

- 主要發現（`DOCUMENTED`）：
  - 依預測步數調整來源通道，能改善受控的 Ridge 預測器：32 個條件中贏 21 個，平均 5.16%；
  - 但把同樣邏輯加到 iTransformer，只贏 11/20，平均改善 0.208%。
- **對本輪的意義**：
  - 它提供「相關 ≠ 有用」的證據，支持 R2-1；
  - 「依 horizon 選來源」移植到神經模型的效果很小，所以不採用此方向（R2-7 淘汰）。

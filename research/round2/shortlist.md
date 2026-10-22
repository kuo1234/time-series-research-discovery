# Round 2 Shortlist

推薦 **2 個**方向，依研究價值排序。TSAD 方向本輪標記為 `NEEDS_MORE_SEARCH`。
每個方向都回答 Round 2 要求的 8 個問題。最小實驗細節見 [experiment_design.md](experiment_design.md)。

---

## #1（推薦）DUET 的通道關係度量：從「頻譜形狀相似」改為「頻譜可預測性（coherence）」

### 1. 原始論文提出了什麼？
- **DUET**（Qiu et al., KDD 2025；arXiv 2412.10859；程式碼 https://github.com/decisionintelligence/DUET，MIT）。
- 它用兩個「分群」模組處理多變量預測：
  - 時間面：用 MoE 把各通道分派給不同的線性 pattern extractor；
  - 通道面：Channel Clustering Module（CCM）算出通道之間的關係機率，取樣成二元遮罩，再讓通道只對遮罩允許的其他通道做 attention。
- 作者的想法是只讓「有幫助的通道」互相傳遞資訊，避免雜訊通道干擾。

### 2. 方法具體哪裡值得改善？
- CCM 用的關係度量是「兩通道 rFFT **振幅**向量差」的可學習 Mahalanobis 距離（論文式 15–16；程式 `utils/masked_attention.py` 的 `Mahalanobis_mask`，`XF = |rfft(X)|`）。
- 這個度量量的是**頻譜形狀相似度**，不是耦合：
  - 兩條彼此獨立、但頻譜相似的序列（例如都有日週期）會被判為高度相關；
  - 一條是另一條經濾波、延遲後的副本（真正耦合），卻可能因頻譜形狀不同而被判為無關；
  - 相位被丟棄，距離也是對稱的。
- 證據等級：
  - 度量只用振幅、且對稱：`DOCUMENTED`（論文與程式碼）。
  - 「形狀相似 ≠ 耦合」會導致選錯通道：`PLAUSIBLE`，屬數學推論。
  - 間接支持：MixBench-TS 顯示跨通道模型的效益只在**滯後耦合**資料上出現（`DOCUMENTED`）；2609.32187 顯示「統計相關 ≠ 預測有用」（`DOCUMENTED`）。

### 3. 我們只修改哪一個地方？
只改 CCM 計算 p_ij 的度量，其他都不動：TCM、Bernoulli-Gumbel 取樣、masked attention、loss 與訓練流程。新度量的計算步驟：
1. 把回看窗切成 S 段，相鄰段重疊 50%，逐段做 rFFT。
2. 對跨段平均後的 cross-spectrum S_ij(ω) 與 auto-spectrum，算 magnitude-squared coherence：MSC_ij(ω) = |S_ij(ω)|² / (S_ii(ω) S_jj(ω))。
3. 用一組可學習的非負頻率權重 w(ω)（對應 DUET 原本可學習的 A）加權，得到 r_ij = Σ_ω w(ω) MSC_ij(ω)。
4. 以 r_ij 取代原本的 1/d(i,j)，正規化與後續取樣維持原樣。

### 4. 為什麼這項修改可能有效？
- **理論**：在線性高斯假設下，MSC_ij(ω) 等於「通道 i 在頻率 ω 上可由通道 j 經任意線性濾波（含延遲）解釋的變異比例」（Wiener 濾波的標準結果）。
  - 純延遲只改變 cross-spectrum 的相位，不改變幅度，所以 coherence 保留了 DUET 想要的「對時間平移不敏感」；
  - 但它衡量的是**耦合**，不是形狀。
  - 限制：這個結果對應雙邊（非因果）濾波。預測只能使用過去的資料，所以 coherence 是「可預測性」的**上界**，不是等值。若來源通道其實落後於目標通道，coherence 仍可能偏高。這一點需在實驗中觀察，必要時以 cross-spectrum 的相位斜率判斷方向，作為消融，而非主要改動。
- **可檢驗的機制假說**：
  - H1：在 CausalRivers 上，coherence 遮罩對真實河川上下游邊的恢復率（AUROC）高於 DUET 原始遮罩。
  - H2：在 MixBench-TS-Core 上，預測 MSE 優於原始 DUET；在弱耦合的標準資料集上不變差。
  - H3：改良幅度與資料集的 MI_lag 正相關。

### 5. 相較普通資料處理或調參，研究貢獻是什麼？
- 這不是前處理，也不是調參。它改的是原方法**核心模組的關係定義**，並有明確的理論語意（可預測變異比例），參數量與計算量都沒有增加。
- 能指出審查者可檢查的具體差異：振幅距離與 coherence 在「獨立但同頻譜」和「耦合但不同頻譜」兩種情況下給出相反的判斷。
- 能用**外部真值**（CausalRivers 因果圖）驗證機制，而不只看 MSE。
- 已知的技術難點不是調參可以繞過的：單段估計的 coherence 恆等於 1，必須分段平均；這也決定了適用的回看窗長度。這一點應寫進論文。

### 6. 用哪個現有 Dataset 可以驗證？
- **主要**：MixBench-TS-Core 中的 CzeLan、ZafNoo（DUET repo 已有 TFB 腳本），以及 Bavaria-Iller、Bavaria-Donau（CausalRivers，有因果真值）。
- **無傷害檢查**：ETTh1、Weather。
- 來源與限制見 [dataset_feasibility.md](dataset_feasibility.md)。

### 7. 最便宜的實驗怎麼做？
1. **不需訓練的 kill test**：在 CausalRivers 的回看窗上，直接比較兩種度量對真實邊的 AUROC：振幅距離（A 取單位矩陣），以及固定權重的 coherence。如果 coherence 不優於振幅距離，就停止。
2. 若通過，用 DUET 官方腳本，只替換 `Mahalanobis_mask` 的度量，在 2 個 MixBench 資料集與 ETTh1 上比較 3 個變體：原始、coherence、隨機遮罩（相同稀疏度）。
3. 詳見 experiment_design 的 E1。

### 8. 有沒有近期論文已經提出幾乎相同的改善？
本輪搜尋範圍內**未發現**，只代表在本輪範圍內沒找到。相關但不同的工作：

| 工作 | 與 #1 的差異 |
|---|---|
| LIFT（ICLR 2024）、MillGNN（arXiv 2509.03852）、VCformer（IJCAI 2024） | 都用時間域或 FFT **互相關**做 lead-lag 估計或注意力，是顯式搜尋延遲；不是改 DUET 的振幅度量，也不使用 coherence |
| TimeFilter（ICML 2025） | 以動態路由選擇時間 / 空間 / 時空濾波器，處理的是「哪類邊」，不是「關係度量」 |
| CATFD（中文期刊，2026） | 同樣在頻域建可學習的通道遮罩，但依摘要所述並未使用 coherence（未讀全文） |
| CoRe（arXiv 2609.19670） | 標題中的 coherence 是訓練目標，不是頻譜 coherence |

風險：coherence 在神經科學（如 EEG 功能連結圖）中很常見，審查者可能認為只是「把已知統計量搬進來」。回應要靠兩點：DUET 振幅度量的具體失效分析，以及因果真值上的機制驗證。

---

## #2（附條件）MS-FLOW 的路由容量：從「資料集固定 Top-K」改為「狀態自適應入度」

### 1. 原始論文提出了什麼？
- **MS-FLOW**（Zhang, Fan, Wang, ICML 2026；arXiv 2605.08289；程式碼 https://github.com/Cola-Fsm/MS-FLOW，Apache-2.0）。
- 它把跨變量互動當成容量受限的資訊流：每個變量只保留 K 條相似度最高的邊，經 softmax 後做圖卷積。作者主張這能抑制假相關的傳播。

### 2. 方法具體哪裡值得改善？
- K 對所有樣本、所有變量都相同，依資料集手動設定：ETT 用 5–10、Electricity 用 20–30、Traffic 用 100。
- 作者在附錄 G.3 自承：在更高維的情境下，資料集層級的 K 可能不再合適；並把「依相關強度或當前輸入狀態自動分配容量」列為開放方向。`DOCUMENTED`。
- 與作者自己的動機也有落差：作者認為依賴關係會隨狀態變化，但每個變量接收的邊數卻固定不變。`PLAUSIBLE`。

### 3. 我們只修改哪一個地方？
- 只改 `DynamicGraphLearner` 的 Top-K 加 softmax 這一步：
  1. 改用稀疏正規化（sparsemax / α-entmax），讓每列的非零數量由資料決定；
  2. 加入一個可學習的 null（不傳遞）選項；
  3. 用正則項讓整體平均入度約等於原本的 K，使比較時通訊預算相同。
- 其他部分（time mixing、圖卷積、FFN、head）都不動。

### 4. 為什麼這項修改可能有效？
- 沒有有效來源的變量可以接收更少的訊息；耦合多的變量可以接收更多。
- 在相同平均預算下，訊息會從前者重新分配到後者。
- 可檢驗：學到的逐變量入度，應與 MixBench 逐對 MI 所量到的「有效來源數」正相關。

### 5. 相較普通調參，研究貢獻是什麼？
- **這是本方向最大的風險**：審查者可能認為只是「把 K 改成學出來」。
- 唯一能成立的論證是：逐樣本、逐變量的分配，表現優於任何一個全域固定 K。所以實驗必須包含「在驗證集上把 K 調到最好（含 K 很小）」的對照組；如果無法勝過它，本方向應停止。

### 6. 用哪個 Dataset？
- MixBench-TS-Core（耦合程度不均）；
- Electricity（作者使用的高維設定）；
- ETTh1（弱耦合，無傷害檢查）。

### 7. 最便宜的實驗
在 ETTh1 與 2 個 MixBench 資料集上，比較：
- 原始 MS-FLOW（作者設定的 K）；
- K 網格調到最好；
- 自適應入度（平均預算相同）；
- 移除圖模組（CI）。

詳見 experiment_design 的 E2。

### 8. 有沒有近期論文提出幾乎相同的改善？
有**部分**重疊：
- DUET 的 Bernoulli 遮罩本來就是逐對學習、入度可變；
- TimeFilter 用 Top-p 動態選擇濾波器數量；
- 自適應稀疏 attention（entmax 類）在其他領域已很常見；
- MS-FLOW 作者自己點名了這個方向，有被搶先的風險。

差異只在「在 MS-FLOW 的容量瓶頸中，以相同平均預算重新分配」。因此本方向列為附條件，排在 #1 之後。

---

## 沒有入選、但值得 Reviewer 知道的觀察
- **AxonAD**（TSB-AD-M 上開源方法第一，平均 VUS-PR 0.495）：程式碼顯示其 target query 只由單一時間步算出，所以「query 可預測性」本質上是對學到的單步投影做預測。只用 query 分支時 PA-F1 高但 AUC-PR 低。這些是 `DOCUMENTED` 的事實，可能代表持續型異常被吸收；但改法與第一輪暫緩的 C3 概念相同，所以只列為 BACKUP（R2-4）。
- TSAD 方向：`NEEDS_MORE_SEARCH`。

## 證據與待驗證摘要

| 項目 | #1 | #2 |
|---|---|---|
| 原方法設計事實 | `DOCUMENTED`（論文式 15–16 與程式碼） | `DOCUMENTED`（Limitations G.3 與程式碼） |
| 該設計造成實際損失 | `PLAUSIBLE` | `PLAUSIBLE`（偏弱） |
| 改良有效 | `SPECULATIVE` | `SPECULATIVE` |
| 機制可用外部真值檢驗 | 是（CausalRivers） | 部分（MixBench 逐對 MI） |
| 直接重疊 | 本輪未找到 | 部分重疊（DUET、TimeFilter、entmax） |

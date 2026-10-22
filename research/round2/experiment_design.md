# Round 2：最小驗證方案

本文件只是**設計**，尚未執行。依 Round 2 的最小驗證原則，每個方向只設計一個初步實驗，步驟如下：

1. 用原作者程式碼重現關鍵結果。
2. 只修改一個目標機制。
3. 其餘設定固定。
4. 加入一個簡單對照組。
5. 依預先宣告的停止條件決定是否繼續。

停止條件須在執行前凍結。

---

## E1（對應 #1）：DUET 的 CCM 度量，振幅距離 vs. coherence

### 階段 0：不需訓練的機制 kill test（CPU，數分鐘至數十分鐘）
- **資料**：CausalRivers 中與 MixBench 相同的 Bavaria-Iller（4 通道）與 Bavaria-Donau（11 通道），以及其真實上下游因果圖。
- **做法**：
  1. 以 DUET 預設回看窗長度 L 切出多個視窗，L 取該資料集在 DUET 或 TFB 腳本中的設定。
  2. 每個視窗計算兩種通道關係分數：(a) DUET 振幅距離的倒數，A 取單位矩陣，即未學習的版本；(b) Welch 分段平均的 MSC，各頻率等權。
  3. 把真實因果圖視為無向邊，計算兩種分數對真實邊的 AUROC，並對視窗做 bootstrap。
- **停止條件**：
  - (b) 的 AUROC 不高於 (a)，或差距的 95% CI 包含 0 → **STOP**。
  - 回看窗太短、Welch 段數 < 3 時估計不穩 → 記錄可行的最短 L；若 DUET 的預設 L 低於這個值 → **REFRAME**，改變回看窗會讓比較不公平，需另行處理。

### 階段 1：用原作者程式碼重現（GPU 數小時，或 CPU 較慢）
- 用 DUET repo 的 TFB 腳本重跑原始 DUET：CzeLan、ZafNoo（MixBench-TS-Core）與 ETTh1，horizon {96, 336}，3 個 seed。
- 重現標準：MSE 與 TFB / DUET 公布值的差距在 5% 以內。若差距過大，先查清設定，不進入下一階段。

### 階段 2：只改一個機制
- **變體**（除 CCM 度量外，所有超參數沿用原腳本）：

  | 變體 | 說明 |
  |---|---|
  | V0 | 原始 DUET |
  | V1 | 改用 coherence 度量，加可學習的非負頻率權重 w(ω)；Welch 段長與重疊率固定為 L/4、50%，不調參 |
  | C1 | 簡單對照：隨機 Bernoulli 遮罩，平均稀疏度與 V0 相同，用來排除「稀疏本身就有幫助」 |
  | C2 | 簡單對照：移除 CCM，改為 full attention（DUET 論文已有此消融） |

- **指標**：
  - 測試 MSE / MAE，3 個 seed 取平均並報告標準差；
  - 遮罩與 CausalRivers 真實邊的 AUROC（只在 Bavaria 上做，需加跑 Bavaria 的訓練）；
  - 平均遮罩密度，確認 V1 不是只靠改變稀疏度取勝。
- **停止條件**：
  - **STOP**：V1 在 CzeLan、ZafNoo 兩者的 MSE 都沒有優於 V0（差距落在 seed 標準差內），且遮罩 AUROC 也沒有提升。
  - **STOP**：C1（隨機遮罩）與 V0、V1 相當，表示 CCM 本身不是關鍵，此題失去意義。
  - **REFRAME**：遮罩 AUROC 明顯提升，但 MSE 沒有改善。此時貢獻變成「讓 DUET 的通道選擇可解釋且正確」，研究價值需由 Reviewer 判斷。
  - **GO**：V1 在 2 個以上耦合資料集上 MSE 優於 V0，ETTh1 不變差（在 1 個標準差內），遮罩 AUROC 也提升。

### 計算估計（未實測）
- 階段 0：純 numpy 計算，筆電可完成。
- 階段 1–2：約 4 個變體 × 3 個資料集 × 2 個 horizon × 3 個 seed，共 72 次訓練。這些資料集通道數少（4–11），單次訓練在單張 GPU 上估計為分鐘級；CPU 可行但會慢上許多倍。

### 已知風險
- coherence 只捕捉線性耦合；MixBench 中「非線性滯後」的耦合可能抓不到。
- coherence 對雙邊濾波成立，對只用過去資料的預測而言只是上界。
- DUET 的 TCM、RevIN 等元件可能讓 CCM 的影響變小。C2 可以量出 CCM 本身的上限。

---

## E2（對應 #2）：MS-FLOW 的路由容量

### 階段 1：重現
- 用 MS-FLOW repo 的 `run.py`，在 ETTh1 與 Electricity 上以作者的 K 重跑，horizon {96, 336}，3 個 seed，與論文表格比較。

### 階段 2：只改一個機制
- **變體**：

  | 變體 | 說明 |
  |---|---|
  | V0 | 原始 MS-FLOW（作者設定的 K） |
  | V0* | **關鍵對照**：在驗證集上調 K ∈ {1, 2, 5, 10, 20, C}，取最佳值 |
  | V1 | 只改 `DynamicGraphLearner`：Top-K 加 softmax 換成 α-entmax，加入 null logit，並以正則項讓平均入度約等於 V0 的 K |
  | C1 | 簡單對照：移除圖模組（CI） |

- **資料**：ETTh1、Electricity，以及 2 個 MixBench-TS-Core 資料集（CzeLan、Bavaria-Donau）。
- **指標**：
  - 測試 MSE / MAE；
  - 每個變量的實際入度分佈；
  - 入度與 MixBench 逐對滯後 MI 所算出的「有效來源數」之間的 Spearman 相關。
- **停止條件**：
  - **STOP**：V1 沒有優於 V0*，代表自適應只是調參的替代品。
  - **STOP**：入度與有效來源數的相關性不顯著，代表機制解釋不成立。
  - **GO**：V1 在 2 個以上資料集上優於 V0*，且相關性為正。

### 計算估計（未實測）
- Electricity（321 通道）需要 GPU；ETTh1 與 MixBench 小資料集可在 CPU 上執行。
- 約 4 個變體 × 4 個資料集 × 2 個 horizon × 3 個 seed，加上 V0* 的 K 網格。

---

## 本輪不執行
依授權範圍，以上實驗都未執行，也未下載資料。所有「預期」都是待驗證的假說。

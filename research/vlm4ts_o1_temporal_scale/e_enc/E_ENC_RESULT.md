# E-ENC 結果：同一條管線下替換編碼器的對照

> **補充通知（2026-10-28）**：Z 含有完全相同的輸入檔（`EXACT_DUPLICATE_INPUTS_WITHIN_FAMILY`），見文末「補充 1」。預註冊判定不變。

預註冊 `ea03edb`；Amendment 1 `522daf9`（Z 上的 S240 只計算 C2 的比較對象）；Amendment 2 `2993417`（彙總階段的合併 bug，只重新彙總，不重算任何分數）。

- 執行 job：kuo `85cdd876`（逐序列分數），`f79ea973`（Amendment 2 重新彙總）。
- 檢核：harness 經 E-ENC 跑 CLIP 與已存的 FIXED 相比，最大 |Δ| = 0.0。
- 指標：VUS-PR 的逐序列平均（macro）。
- 信賴區間：以資料族群為單位的 cluster bootstrap，2000 次，seed 20261029。

## 問題

ViT4TS（FIXED）的表現，是來自 CLIP 的預訓練表徵，還是來自「畫成圖 → 切 patch → 中位數記憶 → 最小餘弦匹配 → 平滑」這條管線本身？

三個對照組使用與 FIXED 完全相同的下游管線，只替換編碼器：
- RVIT：隨機初始化的 ViT（同架構）；
- PIX：16×16×3 的原始像素 patch；
- RAWV：16 個數值的原始值片段。

## 預註冊判定（Z 只使用一次）

| 判定 | 對照 | Δ macro VUS-PR | 95% CI | 結果 |
|---|---|---|---|---|
| C1 | FIXED − COMP（COMP 由 X 選出 = **PIX**） | +0.140 | [0.042, 0.282] | **CLIP_INCREMENT_CONFIRMED** |
| C1 敏感度 | 同上，以序列為單位的 bootstrap | +0.140 | [0.079, 0.205] | POS |
| C2 | FIXED − 由 X 選出的最佳 S240（SubPCA_S240） | +0.012 | [−0.104, 0.190] | LEAD_OVER_SMOOTHED_BASELINE_INCONCLUSIVE |
| C3 | FIXED − 由 X 選出的最佳原始方法（SubPCA） | −0.028 | [−0.149, 0.121] | LEAD_OVER_RAW_BASELINE_INCONCLUSIVE |

COMP 的選擇：X 上 PIX 0.2887、RVIT 0.2886，兩者幾乎相同。Z 上 FIXED − RVIT = +0.132 [0.035, 0.274]，FIXED − RAWV = +0.291 [0.107, 0.430]，所以換成哪一個比較對象都不改變結論。

## Macro VUS-PR

| 方法 | P (n=244) | X (n=188) | Z (n=84) |
|---|---|---|---|
| FIXED（CLIP） | 0.666 | 0.459 | 0.664 |
| RVIT | 0.458 | 0.289 | 0.532 |
| PIX | 0.458 | 0.289 | 0.524 |
| RAWV | 0.552 | 0.219 | 0.373 |
| SubPCA | 0.299 | 0.334 | **0.692** |
| SubPCA_S240 | 0.234 | 0.320 | 0.652 |
| IForest | 0.234 | 0.257 | 0.630 |
| Chronos-Bolt | 0.650 | 0.194 | 0.370 |
| TimesFM 2.5 | 0.640 | 0.192 | 0.369 |

## 解讀（只限預註冊規則可支持的範圍）

1. **CLIP 的預訓練表徵確實有貢獻。**
   - 在同一條管線下換成隨機 ViT 或原始像素，X 掉約 0.17，Z 掉約 0.13–0.14。
   - Z 的 7 個族群中有 6 個 FIXED > PIX，序列層級為 65/84。
   - 「ViT4TS 的分數只是管線（畫圖、記憶、平滑）造成的」這個解釋被排除。
2. **隨機 ViT 與原始像素 patch 幾乎一樣（RVIT ≈ PIX）。** 沒有預訓練的 ViT 不比直接拿像素更有用，所以增益來自預訓練權重，不是 ViT 架構本身。
3. **但 ViT4TS 在 Z 上沒有被證明勝過 SubPCA。**
   - C2、C3 的信賴區間都跨過 0，而且 Z 上原始 SubPCA 的點估計（0.692）高於 FIXED（0.664）。
   - E-EXPAND 在 X 上看到的領先（FIXED 0.459 vs SubPCA 0.334）在 Z 上沒有重現。
   - 這不是「FIXED 較差」的判定（區間同樣跨過 0）。
4. **分層的觀察（描述性，不是判定）：**
   - X 的 POINT 層（n=7）：RVIT/PIX 0.556 > FIXED 0.343；
   - Z 的 SHORT 層（n=3）：PIX 0.811 > FIXED 0.738；
   - LONG 層：CLIP 的優勢最大（X 0.442 vs 0.226；Z 0.620 vs 0.463）。
   - 可能的解讀：預訓練表徵主要幫助較長的、情境型的異常；對很短的異常不見得有幫助。這只是假設，未經檢定。
5. **族群差異大。** 例如 Z 中 SubPCA 在 SVDB、MITDB 明顯較好，FIXED 在 TODS、NEK、Exathlon 接近或勝出。

## 資料使用狀態

Z 已在本實驗中使用。TSB-AD-U 現在**已沒有乾淨的確認集**（X、Z 都已讀過；YAHOO/NAB/MSL/SMAP 早已使用）。之後任何新主張都需要新的外部資料。

## 檔案

- `results/ee_summary.json`
- `results/ee_per_series.csv`（只有逐序列指標，不含原始資料）
- `results/e_enc_summary.png`
- `results/logs/`
- `E_ENC_AMENDMENT_2.md`

## 補充 1：完全相同的輸入檔（PH-DUP，事後敏感度分析；宣告 `0a1264b`；判定不變）

**`EXACT_DUPLICATE_INPUTS_WITHIN_FAMILY`**
- Z 的 85 個檔案只有 71 種不同的 SHA-256。多出的 14 份全在 Exathlon（30 個檔案，16 種內容，分成 6 組）。
- 排除 MITDB 那 1 條之後，84 條有效序列只對應 **70 種不同內容**。
- 每組重複檔案在所有方法上的逐序列分數都完全相同，T 與標註點數也相同。TSB-AD-U 的標註在 CSV 檔內，所以這裡「檔案相同」＝「序列與標註相同」。
- 我們沒有原始 trial 的 metadata，無法判斷這些檔案是否來自不同的來源 trial。也沒有證據顯示這是蓄意的；它可能是 benchmark 本身就有的冗餘。
- 其他資料：X 沒有重複。P 的 A1 有 1 對（`real_18` 與 `real_49`），只影響 E-EXPAND R1 的描述，不影響任何判定。E-CONFIRM 沒有重複。
- 影響：原本 n=84 的分析單位不全是彼此獨立的序列。Exathlon 的權重從 30/84 被高估，去重後是 16/70。

使用的 bootstrap 與 `ee_metrics.cboot` 完全相同（2000 次、seed 20261029）。原始 C1 的區間可逐位重現：[0.0415, 0.2816]。

| 對照 | 原始 n=84（序列平均） | 去重 n=70（序列平均） [cluster CI] | 去重 n=70：族群等權平均 | 去重 LOFO 範圍 |
|---|---|---|---|---|
| C1 FIXED − PIX | +0.140 | **+0.180 [0.066, 0.290]**（序列 bootstrap [0.110, 0.252]） | +0.173 | +0.148（拿掉 NEK）～ +0.231（拿掉 TODS），全部為正 |
| C2 FIXED − SubPCA_S240 | +0.012 | +0.028 [−0.110, 0.200] | +0.044 | −0.041 ～ +0.092 |
| C3 FIXED − SubPCA | −0.028 | −0.027 [−0.156, 0.133] | −0.013 | −0.096 ～ +0.039 |

- 去重後的 macro VUS-PR：FIXED 0.623、RVIT 0.449、PIX 0.443、RAWV 0.356、SubPCA 0.650、SubPCA_S240 0.595、IForest 0.562、Chronos 0.338、TimesFM 0.340。
- 結論：
  - 重複檔案沒有推翻 C1，去重後增益反而變大。
  - C2、C3 依然未定。
  - 只有 7 個族群，cluster 區間本身就不穩定。
  - 這是事後分析，不能取代預註冊的確認檢定。

## 補充 2：解讀護欄（採納 owner 審查）

- **Transductive**：`few_shot` 的正常記憶由同一條被評估序列的所有視窗組成，其中包括 query 視窗與異常視窗；前處理也使用整條序列。所以所有結果描述的是離線、transductive 的 Stage 1，不是串流，也不是未見過單位的泛化。
- **編碼器對照的範圍**：
  - RVIT 與 CLIP 的架構、特徵維度相同，只差預訓練權重；所以 RVIT 這一臂確實控制了維度。
  - PIX、RAWV 的維度與 CLIP 不同。
  - 主張只限於「在這幾種替代特徵之下，CLIP 的預訓練特徵有增益」，不代表「一定需要視覺」，也不代表任何非視覺特徵都比不上。
- **分層（LONG/SHORT/POINT）**：依事件長度分類，不是獨立標註的形狀語意，只能作描述。
- **X→Z 的排名翻轉**：X 與 Z 之間簡單基線的排名改變很大，顯示族群之間的異質性很高。

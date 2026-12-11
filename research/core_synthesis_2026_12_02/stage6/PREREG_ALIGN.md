# PREREG ALIGN（v1 定稿）：保留時間／相位對應的 reference 配對

**狀態：v1 定稿。** 寫於 2026-12-11，早於任何 ALIGN 數字，也早於任何 W2-R C 系列結果被開啟。主模型與實作代理都還沒有看過 C、C-shuffle 的外折指標。只做一輪。

## 0. 依據與新意邊界
- 依據：外部審查 R11-8A 與 R11-4B（`stage5/reviews/S5_REVIEW_R11.md`）。E2 的審計顯示，在已知事件欄位時，aligned oracle 明顯高於跨位置的最佳匹配（受 f ≥ .75 限定）；所以 W2-R 的「在 225 個 patch 上取 argmax」可能丟掉了時間對應。那個 oracle 用了特權資訊，只是診斷。
- 新意邊界：RegAD 已用 feature registration 先對齊再比較；InCTRL 已學習 reference residual。可以爭取的只是：**在受污染的同序列自參照中，實測哪一種時間對應能區分正常規律與異常副本，並以錯位、內容、標量對照識別增量。**
- 結果不影響 W2-R 的判定。

## 1. 資料與主機
- 資料：P5 的 511 條／381 組，沿用 P5 的 5 折；token 是 W2-R 的 PCW 白化、L2 normalize 後的 patch token（fp16 store），選取快取與 W2-R 相同。
- **主機：整個比較在 lab 上完成**，包括重新訓練的 C-full。所有臂都在 lab 上，不與 kuo 的 W2-R 數字直接相減。
- 監督：只用真實逐點標籤，沒有合成增強。

## 2. 臂（全部使用 W2-R 的統一架構、選窗、K = 8、去重、mask 與訓練配方；參數量相同）
| 臂 | 窗內配對 | 角色 |
|---|---|---|
| B | 無（只有 RR 與距離摘要） | 摘要基準 |
| C-full | W2-R 的全格 argmax（225 個 patch） | 現行配對 |
| **C-align** | 以原始波形互相關估計粗位移，在同一列、±b 欄的有限帶內做 soft-match | 主臂 |
| C-misalign | 與 C-align 同寬的有限帶，但中心刻意錯開（固定 seed 20261221 的隨機位移，排除真實估計位移 ±1 欄） | 主要特異性對照 |

- 固定參數：**b = 1、τ = .05、信心門檻 = .05**。信心不足時退回 C-full 的配對；回報退回的比例。
- 估計位移只使用原始波形，不使用任何標籤、事件位置、事件數或副本身分（已有「標籤置亂、配對特徵不變」的測試）。
- 訓練：沿用 P5 A1-2 的配方與 W2-R 的 microbatch 與梯度累積（有效 batch 256），10 epochs，3 種子（20261208／09／10），外折推論。

## 3. 指標與統計
- 官方 harness 的 VUS-PR；每條序列算完先在組內平均，再取組等權。
- 組級 bootstrap 10,000 次，seed 202712111001，95% 雙尾 CI。
- 分層：UCR、MULTI、NONUCR。
- P-REF 的遮蔽量與正常重複增量，z 尺度與計分方式同 PREREG_W2 §6（各臂自己的分母，另報 B 臂的固定分母）。

## 4. 主要判準（`ALIGN_SUPPORTED` 需要全部通過）
| 編號 | 判準 |
|---|---|
| AL1 自然任務 | C-align − C-full 的 VUS-PR CI 下界 > 0；3 個種子各自的點估計都 > 0 |
| AL2 特異性 | C-align − C-misalign 的 VUS-PR CI 下界 > 0 |
| AL3 超出摘要 | C-align − B 的 VUS-PR 點估計 ≥ 0 |
| AL4 守衛 | C-align − C-full 的 P-REF 遮蔽量差點估計 ≤ 0；正常重複增量差點估計 ≤ .25 z；三層的 VUS-PR 點估計都 ≥ −.02 |

| 結果 | 判定 |
|---|---|
| AL1–AL4 全部通過 | `ALIGN_SUPPORTED` |
| AL1、AL3、AL4 通過，AL2 未通過 | `ALIGN_GAIN_NONSPECIFIC`：有增益，但不能歸因於正確的時間對應 |
| AL1 的 CI 下界 > 0，但其他未全過 | `ALIGN_POSITIVE_PARTIAL`，並註明哪些未過 |
| C-align − C-full 的 CI 上界 < 0 | `ALIGN_HARMFUL` |
| 其他 | `ALIGN_NO_GAIN` |

- 點估計規則不是非劣性。結果的解讀依 PREREG_W2 附錄 W2-I 的精神：受控 probe 的改善不等於自然效用；只有 AL1 與 AL2 都成立，才可以寫「時間對應本身有貢獻」。

## 5. 次要（描述）
- AP、p = 1% 候選預算召回、長事件覆蓋；各種子數值。
- 退回比例（全體與各分層）；估計位移的分布；aligned 與 full 配對選中同一個 patch 的比例。
- C-full − B、C-misalign − C-full。
- k3 讀出不適用（這是監督式讀出）。
- 成本與牆鐘時間。

## 6. 開跑前檢查
1. lab 上的 token store 與 kuo 的 W2-R fp16 store 逐位元相同（複製後核對 SHA）。
2. `S6_ALIGN` 的測試在 lab 上全部通過，包括四臂參數量相同。
3. 煙霧測試（1 折、1 epoch、少量序列）通過就直接執行（Owner 指示加快）。

## 修正案 ALIGN-A1：主機改為 kuo，並重用 W2-R 的 B 與 C-full（2026-12-11；早於任何 ALIGN fit 與任何 W2-R C 系列指標）
- **原因**：ALIGN 每一步都要從 fp16 store（約 43.6 GiB）隨機讀取參考 patch。lab 與 lab2 的 RAM 都只有約 30 GB，放不下這個 store；lab 的 `~/HDD` 又是傳統硬碟。依 W2-R 的經驗，在這兩台上會被 I/O 卡住。kuo 有 121 GB RAM，store 也已經在上面。
- **改為**：
  - 整個 ALIGN 比較在 **kuo** 上完成。
  - **B 與 C-full 直接重用 W2-R 在 kuo 上凍結的 fit 與外折分數**。資料、分折、種子、配方、store、選窗、K、去重與 mask 都與 ALIGN 相同，C-full 就是 W2-R 的 C 臂。
  - 只新訓練 **C-align 與 C-misalign**：5 折 × 3 種子 × 2 臂，共 30 個 fit。
- **排程**：W2-R 的主要 30 個 fit 完成後才開始，最多 2 個並行，使用 slot6–9，不影響 Stage 7 的全池 encode。
- **揭露**：W2-R 的 C 臂結果會先於 ALIGN 的結果公開。ALIGN 的臂、參數（b = 1、τ = .05、信心門檻 = .05）與判準（AL1–AL4）都已在 v1 凍結，不會依 W2-R 的結果調整。

# Research Discovery Round 3：G0 之後的方向重評

**建議：`SELECT_NEW_PAPER`**
- 主要候選為選項 A（CvLoss），附條件：先通過 S0、S1 的否證實驗。
- 選項 B（MS-FLOW）只作備案。
- 若 S0 與 S1 都不支持選項 A，建議改為 `NO_GO`，而不是回到 DUET 或 MS-FLOW。

本輪只做有界的研究設計：不跑實驗、不修改 PR #2，也不改寫 G0 的任何紀錄。

## 文件

1. [g0_lessons_and_duet_reassessment.md](g0_lessons_and_duet_reassessment.md)
   - G0 結論維持不變；整理三條與 MSC 無關的方法教訓。
   - 重讀 DUET 官方程式碼，確認 CCM 有三處實作與論文不一致（D1–D3）。
   - 結論：不建議 `CONTINUE_DUET`。
2. [options.md](options.md)
   - 兩個選項，各自回答 10 個問題。
   - 列出不採用的方向與理由。
3. [sources.md](sources.md)：本輪核對的論文、程式碼版本與核對深度。

## 四個路線的判斷

| 路線 | 判斷 | 主要理由 |
|---|---|---|
| `CONTINUE_DUET` | 不建議 | 1. G0 否定了 MSC 替換。2. 官方 CCM 的輸入未經 instance norm（D1）、遮罩是有限值的軟偏置（D2）、推論時隨機取樣（D3）；修正這些屬於工程。3. 新的 CCM 假說需要先訓練 DUET，但 Reviewer 已停止 DUET 訓練。 |
| `PIVOT_TO_MS_FLOW` | 不建議作為主線，保留為備案 | 1. R2-2（自適應 K）被 xCPD（ICLR 2026）直接擠壓，作者也已自承此限制。2. 本輪新增的「Top-K 選擇沒有梯度」雖然是程式碼確認的事實，但修正方法來自 MoE 的既有估計器，方法貢獻偏弱。3. repo 沒有執行腳本。 |
| `SELECT_NEW_PAPER` | **建議** | CvLoss（NeurIPS 2026，有程式碼）的預設損失對變量重新編號不變，**結構上無法表達「哪些變量相依」**；論文又只在耦合弱的標準資料集上驗證。這是一個可以用便宜介入實驗回答的明確問題。 |
| `NO_GO` | 有條件的後備 | 若 S0 顯示殘差耦合本來就同步、正向、均質，或 S1 顯示 CvLoss 在 CPU 規模重現不出增益，就建議 `NO_GO`。 |

## 區分三種證據

- **已確認的缺陷**：讀程式碼或論文確認。
  - DUET 的 D1–D3。
  - CvLoss `fcv` 的配對分布對變量重新編號不變；作者承認完全圖是 uninformative prior；論文只在標準資料集上評估。
  - MS-FLOW 的 Top-K 未選中配對沒有梯度；repo 沒有執行腳本。
- **合理假說**（`PLAUSIBLE`，未實測）：
  - CvLoss 的增益主要來自一般殘差正則化或共模效應；
  - 相等約束對滯後、負向或不同尺度的耦合設定錯誤；
  - MS-FLOW 的選擇會停在同期相似的通道。
- **尚未證實的改良效果**（`SPECULATIVE`）：選項 A 的依賴特定耦合損失、選項 B 的 straight-through Top-K，目前都沒有任何實證。

## 需要 Reviewer 決定的事項

1. 是否授權選項 A 的 **S0**：CPU、閉式 ridge、不做梯度訓練、只用已核對的 Bavaria-Donau，以及 CzeLan、ETTh1 兩個小檔案。
2. 若 S0 通過，是否授權 **S1**：CPU 小型 backbone 訓練，4 個比較組 × 3 seed × 3 資料集。
3. 判準與門檻要先凍結並提交，再執行，做法與 G0 相同。

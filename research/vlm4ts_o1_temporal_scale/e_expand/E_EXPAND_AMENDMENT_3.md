# E-EXPAND Amendment 3：評分效能修正（只改效能，輸出逐位元相同）

- 事件：Amendment 2 之後的執行（kuo job `0490af2e`）已完成 prepare、全部渲染、PARITY，以及 **P 的 247 條評分**（14,640 次 encode，1,158 s）。但 X 的第一條序列（CATSv2，4,997 個窗口）跑了約 1 小時仍未完成。
- 原因：上游 `few_shot` 對**每一個**查詢窗口重算一次 `torch.median(memory, 0)`。同一 batch 的 25 個窗口屬於同一序列，所以中位數重複計算 25 次，總成本約為 O(n²)。這在 Yahoo 長度（25 窗口）不明顯，在 TSB-AD 長度（數千到上萬窗口）就要以小時計。
- 處置：
  - 手動取消；當時 `out/scores/X` 為空，沒有任何 X 分數，也沒有任何指標；
  - P 的分數（上游原路徑）保留並沿用。
- 修改：只改 `ex_score.py` 一處（`EX_CACHED_MEDIAN=1`）。每條序列、每個分支只算一次逐位置中位數，再以 1 個元素的 memory 傳入上游 `few_shot`；1 個元素的中位數就是它本身，因此輸出應與原路徑完全相同。
- 驗證（都是 gate，失敗即 `EX_TECH_FAIL`）：
  1. dev 驗證（已做，在 commit 前）：A3 TS2、TS4 的 cached 與 uncached 分數 max|Δ| = **0.0**（ORIG、FIXED、PONLY）；對 Phase R 的 parity 仍為 8.4e-8、4.9e-8。
  2. 正式執行前的 PARITY（cached）：max|Δ| ≤ 1e-4。
  3. 正式執行前的 EQUIV：以 cached 路徑重算 5 條 P 序列（第 0、100、180 條，以及最長的 2 條），與已存的 uncached P 分數比較，max|Δ| ≤ 1e-6。
- 其餘方法、判定規則與腳本都不變。執行由 `run_e_expand_continue.sh` 接續：X 評分 → 基線 → TSFM → metrics。它有自己的 claim file `e_expand.continue.claim`。

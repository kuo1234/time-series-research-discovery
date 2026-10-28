# E-ENC Amendment 2：metrics 合併 bug（彙總階段，沒有看任何判定值）

- 事件：kuo job `85cdd876` 在 metrics 的彙總階段失敗（`ValueError: need at least one array to concatenate`）。
  - 逐序列的 VUS-PR 與 AP 已全部算完，並寫入 `ee_per_series.csv`。
  - 失敗是因為 dev 列（P、X）帶著 Z 專用的空欄位去和 E-EXPAND／PH1 的結果合併，產生 `_x`／`_y` 重名欄位，原名欄位全為 NaN，bootstrap 因此拿到全空輸入。
- 錯誤來源：我寫的合併程式。
- 我在修正前只檢查了每個欄位的缺值數，**沒有看任何判定值或平均值**。
- 修正（`ee_metrics.py`）：
  - 新增 `assemble()`：dev 列只帶 id 欄與三組對照的欄位去合併；Z 列保留自身所有原名欄位；並 assert 不得出現 `_x`／`_y`。
  - `cboot` 遇到全空輸入時直接 assert 失敗，不再以 concatenate 錯誤的形式出現。
  - 新增 `--from-rows` 模式：讀取 attempt 1 已算好的逐序列結果（改名保存為 `ee_per_series.attempt1.csv`），只重做彙總與判定，**不重算任何 VUS**。
  - 判定規則、估計量、比較對象都不變。
- 驗證：本機以合成資料表測試 `assemble()`，dev 列正確取得 E-EXPAND 的 CLIP 與基線值，Z 列保留自身的值，沒有重名欄位。

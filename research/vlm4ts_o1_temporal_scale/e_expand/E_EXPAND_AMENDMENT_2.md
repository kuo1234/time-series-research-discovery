# E-EXPAND Amendment 2：X 資料準備的程式錯誤（評分前停止）

- 事件：Amendment 1 之後的執行（kuo job `33bea3ec`）通過了 `EX_DATA_OK`，但 manifest 異常：每條 X 序列都顯示 297 個窗口、2 個事件。檢查後發現，`ex_prepare.py` 的 X 迴圈中，`name = f"X_…"` 被併入前一行行尾的註解（`# dropna as TSB-AD main.py; name = …`），因此 `name` 沿用了 NASA 迴圈最後的值 `SMAP_F-3`。所有 X 序列都寫到同一個 `SMAP_F-3.csv`，覆蓋了該 P 檔案及其標籤。
- 錯誤來源：我為 dropna 加註解時誤把語句併入註解。這不是 Amendment 1 的下載改動造成的。
- 停止時的狀態：
  - job 在**渲染階段**被我手動取消；
  - `e_expand/out` 為空，沒有任何 ViT 或基線分數，也沒有計算任何指標；
  - prepare 印出的 P 計數與論文 Table 4 完全一致；X 的計數是錯誤資料產生的，不具意義，沒有被使用。
- 修正：
  - X 準備移到函式 `prep_x()`；
  - 新增兩個 guard：(a) 寫入 X 前後，所有 P 檔的 SHA-256 必須相同；(b) 所有訊號名稱唯一，且數量等於標籤數。
  - 本機以合成 zip 測試（X、Z、過短序列與既有 P 檔混合）：Z 不寫出，過短序列被排除，P 檔未被改動，名稱唯一。
- 協定、判定規則、方法與其他腳本都不變。
- 重跑：
  - 損壞的工作目錄整體改名為 `$RUN/e_expand_attempt2_corrupt`（保留紀錄，不使用）；
  - 只把下載快取 `dl/` 移回新的 `$RUN/e_expand`；
  - claim file 改名為 `e_expand.claim.attempt2_prepare_bug`；
  - 腳本放到 `$RUN/e_expand_scripts_a2`，以新的 `SHA256SUMS` 核對。

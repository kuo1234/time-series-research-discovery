# M-G1 第一次啟動：`TECH_STOP vector_completeness`（讀 GT 之前；保留原始記錄）

- **Job：** kuo `10aa608a-1ce8-49e5-9287-95a408e179f6`，wrapper sha `2d33718c…fe80`（封存於 `3974276`）
- **停在哪裡：** wrapper 的 A1-2 檢查。`mg1_eval.py` **沒有啟動**，`$RUN/mg1.claim` **沒有寫入**，**沒有讀任何 GT**，也沒有算任何指標。

## 通過的檢查

- A1-1：7 個來源檔的 SHA 全部相符。
- 145 個向量檔的 SHA 全部相符。
- 每檔恰好六臂、全部有限。

## 失敗原因：wrapper 的規格錯誤，不是資料問題

- A1-2 預期每臂長度 = 窗口數 n = ⌊(T − 240) / 60⌋ + 1。
- 但 `mm_score.fuse` 的輸出是 **stitched 的點層級向量**（docstring：「returns stitched T vector」），長度是 (n − 1)·60 + 240，之後才由 `align_anomaly_vector` 補齊到 T。
- 870/870 個「問題」的長度**全部**正好等於 (n − 1)·60 + 240。A3 的 T = 1680 時，這個值恰好等於 T。
- M-G0 的 cos parity（與 MM-2 對齊後的差為 0.0）也證明這些向量就是既定格式。

## 處置

- 依 Amendment 1 §A1-4，當次停止，原始記錄全部保留在本目錄。
- 是否以修正長度規格的 Amendment 2 重新啟動，交由 owner 決定。

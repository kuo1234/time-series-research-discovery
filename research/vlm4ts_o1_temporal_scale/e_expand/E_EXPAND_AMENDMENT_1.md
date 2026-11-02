# E-EXPAND Amendment 1：TSB-AD-U 下載方式（評分前的技術失敗）

- 事件：一次性執行 kuo job `0be222e1` 在 `ex_prepare.py` 停止（exit 3）。原因是 Python `urllib` 下載 `https://www.thedatum.org/datasets/TSB-AD-U.zip` 時收到 **HTTP 403**；同一網址先前以 curl 的 HEAD 請求取得 200。
- 停止前的狀態：
  - P（A1、A2 的 HF 檔案，MSL、SMAP 的 Orion 檔案）已下載並寫入 data/raw；
  - X 尚未下載；
  - manifest 與計數尚未產生，**沒有計算任何標籤統計**；
  - 沒有渲染、沒有評分、沒有讀取任何分數。
- 修改：只改一處，zip 改用 `curl -fsSL` 下載（curl 自身的預設 client 標識，沒有偽裝成瀏覽器）。其他協定內容、判定規則與腳本完全不變。
- 重跑：
  - 原 claim file 改名為 `e_expand.claim.attempt1_prepare_403`，保留為紀錄；
  - 腳本重新放置到 `$RUN/e_expand_scripts_a1`，以新的 `SHA256SUMS` 核對；
  - 已下載的 P 檔案在 prepare 中會重新計算 SHA 並寫入 manifest。

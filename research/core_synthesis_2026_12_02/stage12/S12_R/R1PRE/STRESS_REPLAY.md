# 三機合成壓測重現

只用 `smoke.sh` 延伸的 `long/2.npz`，三機皆為同一份位元組，SHA-256 `36e7fee1aeac949d0dd0656a7a73c28355148324fad4940820237dd015972393`。不要在不同作業系統各自產生，`sin`、亂數或封裝可能不同。lab 原檔位於 `~/explore_2612/S12_R1PRE/long/2.npz`。以下工作目錄是本檔所在目錄。

1. **重算已有結果**。本機指定 `DEST` 為 git 外的新目錄。`bash collect.sh <host> <run> "$DEST"` 逐機取回狀態、時間、資源、指紋與 NPZ；run 名稱見 REPORT。`python3 -B stress_tables.py "$DEST" --check` 重核時間表、三機 SHA、成本與逐點差異。每機 NPZ 超過 5 MB，留於各機 `~/explore_2612/S12_R1PRE/<run>/output/2.npz`。壓測用的 `stress.py` 只為原 `windows.select` 計時，沒有變更回傳值。所有臂從同人同機同一份特徵算出，原 `score_new.py` 內的 S7 相等檢查必須通過後才寫 manifest。
2. **重跑 GPU**。先把同一 `long/2.npz` 放在各機上述相對路徑，查每機可用磁碟、RAM、GPU 與別人已分配份額。kuo 先確定所有執行程序份額合計加本工作 .25 後 ≤.95。`bash launch.sh <host> stress4`（每次用未使用的 `stress數字`），本機分別啟動；`nohup setsid` 後在 SSH 等待遠端 status，斷線重接。只用工作目錄及既有環境、權重，不寫共用模型程式。不要平行在同一台重跑。遇意外先留 log 查原因。重跑後時間與 manifest 必然不同，另存結果比對。
3. **口徑**。`resources` 以 Unix 秒記錄系統 MemAvailable、SwapFree、df 可用、工作目錄 du，單位 KiB。每 5 秒取樣，不能排除兩次間的尖峰。GNU time RSS 含映射檔的駐留頁；系統可用 RAM 包含可回收快取。`peak_cuda_bytes` 為 PyTorch `max_memory_allocated`，不含驅動與其他程序。`wall−S7` 扣掉 S7 同機參考計算及逐點比對；輸出 SHA 的封裝與模型啟動都保留。按每人單獨啟動、每人滿 75 分鐘估算，未含排隊、取得、斷線重算、血緣核查、上傳與開標。相同主機多人批次可攤提啟動費用，未實測。不得用模擬估算代替正式排程核可。

# 稽核與重播

## 公開驗證

在解壓後的 `night14_results_v1` 執行 `python3 -IB verify_public.py`。標準庫驗證器核對 SHA256SUMS、事前凍結、模型和依賴摘要、來源重抽分母、逐刪和區間、分層加權、兩帳警報、事件毛得失、同額、覆蓋上界及 GPU 停止判定。完整性以外部 `.zip.sha256` 和 PR 的摘要為準。驗證器能重算公開統計的守恆關係；重算預測、逐檔原生指標和 10,000 次重抽仍須有授權的私有輸入。

ZIP 將程式放在 `code/`，保留各輪相對目錄。`alarm/tables` 和 `marks/tables` 各自保存同名的 `source_ci`、`leave_out`、`tail`、`clean`，排名在頂層。部分 CSV 使用 gzip，定位收據核對解壓後的位元。驗證器與 P3 程式另在對應的驗證目錄保留副本。Git 中 `night14/` 內程式與結果並列。

## 原機執行差異

計畫和 18 臂原型維持原版。使用 `night10/run.sh` 的相同副本，限制共享 CPU 及執行緒。請在隔離研究目錄、全新輸出位置執行下列順序，任何回歸失敗先停止，不覆蓋既有收據。封存輸入、舊輪完整收據與上游套件須另外取得。變數為相應步驟產生的 SHA-256，不提供實檔名單。

1. 按 `night14_plan/RUN.md` 做四鍵 smoke、快取與重建比對，在 `night14_plan` 以 4 個名額執行 `seal14.py ../night11 ../night14/cpu --workers 4 --old-cpu ../night13/cpu`。合成正常校準另從 `night14` 執行 `calibrate14.py`，固定雜湊的 renderer、模型檔及相對位置見程式。兩組正常種子、門檻與留出彙總見 `freeze_public.json`。
2. CPU 封存後，從 `night14_plan` 用 `batch14.py` 獨立 staging 和分配，`WORK` 為 `../night14`。確認 CPU 和校準完成，從 `night14` 用 3 個名額執行 `supplement14.py "$CPU" "$CAL"`，再執行 `record14.py "$CPU" "$EXTRA" "$ROSTER" "$BATCH"`。多工時將啟動器 `post/budget.py 1 12` 的第一個數字改為所需名額。GPU 另按 `gpu/gpu_decision.md` 進行，不將真實目標交給合成程序。
3. 公開凍結設定、封存及 GPU 預鎖摘要。之後才以獨立程序執行 `opening14.py "$PUBLIC"`，核 30 個別名、D0 每個定位窗及九條歷史曲線，得到 `BOOK`。重播有新的時間與雜湊，原始收據不應覆寫。`opening14.py` 取代簡式報表開標，讓各計分工作共用核對過的同一份資料名單。
4. 從 `night14` 執行以下各工作，每個 `bash run.sh` 占一名額。`launch.sh` 每工逐筆搶鎖、用硬連結原子交付且跳過既存結果。先開六工，再依其餘工作釋出的共享額度加入工作。運算中未變更排名驅動程式。SCORECACHE02 依原曲線、真值、原 `w`、版本及環境分隔；完整原生、單項原生、歷史同曲線和快算分開。完整 `get_metrics` 使用釘選 `native4.py` 的 evaluate 函數，沒有啟動舊排程器。

```bash
bash launch.sh "$BOOK" 6 rank_logs
bash run.sh quick14.py "$BOOK"
bash run.sh marks/marks14.py "$BOOK"
bash run.sh alarm/alarm14.py "$BOOK"
bash run.sh movement14.py "$BOOK"
bash run.sh attrition14.py "$BOOK"
bash run.sh visibility14.py "$BOOK"
bash run.sh summary14.py "$BOOK" "$QUICK"
bash run.sh concordance14.py "$BOOK" "$NATIVE_RECEIPT"
```

5. `summary14.py` 在 7,700 筆原生、350 份快算和位移收據齊備後才可執行。`MOVEMENT` 釘選本次私有位移收據；新一輪必須另記該次摘要。開標後增加 `attrition14.py` 追蹤原選點的第一個排除原因，沒有新增預測臂。`marks/marks14.py` 和 `alarm/alarm14.py` 擴充簡版的彙總，分別驗收等額和同事件前後交集。定位與警報各有獨立的標準庫驗證器。

6. 開標後的 `visibility14.py` 依封存遮罩拆分長件內部，並比較同窗相鄰兩個單點。`long_visibility` 的 points 是各階段排除或保留的內部點數，events 將整件歸給其內部到達最遠的階段。`shared_pairs` 的 one 表示至少一個原位命中，both 表示兩個都原位命中。相鄰配對可能共用單點，不加總為獨立事件。`spacing` 的來源整群重抽以每檔單點數差為觀測，沒有把配對當作額外樣本。

7. `concordance14.py` 用上一步彙總的原生收據，核對同一檔的 VUS-PR、AP、Standard-F1 方向是否一致。這是開標後補充分析。`tolerance=0` 依未捨入數值，`1e-9` 將絕對差不超過容差的列計為平手；兩者的十分位貢獻都採原差值。

## 表格口徑

- `ranking` 的 `native250` 表示 VUS-PR 原生單項，另有 AP、Standard-F1；`get_metrics` 為完整套件。`official_metrics` 的 `full` 是舊介面另算的全閾值快算診斷，完整性按 `policy` 和 `n` 核對。N0 是 VP2 同協議重現。`accounting` 的 HIT／MISS 為完整原生快取命中／新算，NATIVE 是單項新算、HISTORY 是歷史同曲線；快算計時為 22 臂合計，另存 `rank_receipt.json`。
- 排名 `rank_sources` 依 LOCAL 來源均值編號，單檔來源彙成 pooled。`leave_out` 的 23 個值各列獨立排序；定位逐刪按該指標的貢獻排序，警報使用隨機匿名代碼，三組不能跨表拼接。來源等權與檔均是不同估計量；`ORACLE` 類回顧只表示同庫選擇上界。
- `outside` 表示事件未被原母框碰到；`new` 再扣首窗，`d0_added` 扣原精確中心。`window_grid` 的密集是同窗至少兩個單點；最近事件間距另列。`capacity` 各列是不同約束下的事後上界，彼此不可相加。配對統計中的 `NA` 保留未定義分母。
- 警報 `points`、`boxes_points` 固定各模式 M2 α=.1 的逐檔點數，後者要求框數也相同。`parent_cut`、`parent_mask` 對該模式的父臂；`original_mask` 對原 Bi 框。`internal` 指內部平滑，`proposal` 指使用平滑提議，`internal_changed` 核實與 W2 差異；`bypass_increment` 只繞過短增量的外部平滑。`peak_vs_D0` 是以峰與 D0 中心做事件 ID 對照，兩邊預算不同。

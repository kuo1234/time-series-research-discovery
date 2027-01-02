# NIGHT15 重播與查核

公開版解壓後進入 `night15_results_v1`，執行 `python3 -IB verify_public.py`。先以 PR 及外部 SHA-256 確認整包，再核包內清單、表格守恆、分母和判定。CSV 只含匿名彙整。重跑模型、官方計分、逐件與逐檔核對、重抽都需要經授權的原機資料。下列命令僅適用於備有該環境的全新工作目錄。

## 凍結

計畫的封包工具保留 `blind` 這個檔名。公開 ZIP 的 `blind_protocol.md` 與 Git 的 `night15/BLIND.md` 內容相同，公開驗證器會核開標前摘要。從 ZIP 重建時，先在另一個工作目錄放入 `code/` 全部子目錄，並把 `blind_protocol.md` 複製到該工作目錄的 `night15/BLIND.md`。本輪 `extra_pub/b_holm.csv` 以 `controls_holm.csv` 公開，避免和 `review/` 產生的另一張 `b_holm.csv` 混淆。

保留 `code/` 下各輪相對位置，另備 NIGHT11、NIGHT14 私有封存、VP2 的三批雜湊相符的原機快取及 `environment.txt` 所列外部依賴。`night15_plan` 在原機為唯讀原版，目錄內只放原型的 16 件 `.py` 與 `.md`，因 `seal15.code()` 會核整個目錄。所有輸出都是新目錄或排他建立的檔案。每次執行的時間摘要會不同，不能原樣帶入本輪的釘選值。

每條 `bash ../night10/run.sh` 獨占一個共享 CPU 名額，總額 12。命令從 `night15` 執行，`$UNION`、`$BANK` 等由前一步取得；不要將字串當作固定路徑。先在 `night15_plan` 執行 `bash ../night10/run.sh -m unittest test15`，從 `night15` 執行本輪測試。使用 `--smoke` 明確限制四鍵；省略此參數會跑全量。

```bash
export NUMPY_MADVISE_HUGEPAGE=0
bash ../night10/run.sh bank15.py
bash ../night10/run.sh ../night15_plan/stage15.py union "$UNION" bank
seal() { (cd ../night15_plan && bash ../night10/run.sh seal15.py "$@"); }
seal rank ../night11 ../night15/smoke_r --cpu ../night14/cpu --smoke
seal boxes ../night11 ../night15/smoke_b0 --smoke
seal boxes ../night11 ../night15/smoke_b --bank ../night15/bank --bank-pin "$BANK" --smoke
bash ../night10/run.sh controls15.py "$BANK" 1 0 --smoke
seal rank ../night11 ../night15/rank --cpu ../night14/cpu
seal boxes ../night11 ../night15/boxes --bank ../night15/bank --bank-pin "$BANK"
for i in 0 1 2; do bash ../night10/run.sh controls15.py "$BANK" 3 "$i"; done
bash ../night10/run.sh commitment15.py "$BANK" "$R" "$B" "$X0" "$X1" "$X2"
```

`bank15.py` 的暫存連結只供可信匯出程序核對，盲端只開 `bank`、`night11` 的盲檔及排名父曲線。三份補件互斥，可以並行。`commitment15.py` 對 396 個主帳逐一核對補件重建結果，通過再公告 `freeze_public.json` 摘要。

## 隔離開標及原生核對

公告後才切到原機 `night14`。`$EPOCH` 為 GitHub 留言時間（UTC 秒），`$PUBLIC` 為公告的摘要。`$OPENED` 為核對後的開標摘要，別名檢查也必須通過。警報、查閱與排名各自讀相同逐檔 book；GPU 合成獨立執行。

```bash
job() { bash ../night10/run.sh "../night15/$1" "${@:2}"; }
job native15.py open "$PUBLIC" "$EPOCH"
bash ../night15/launch15.sh "$OPENED" 7 logs1
job geometry15.py "$OPENED"
job extra_score15.py "$OPENED"
job report15.py fixed "$OPENED"
job attrition15.py "$OPENED"
job audit15.py "$OPENED"
job alarm/open_alarm.py "$R" --authorized
job review/open_review.py --published "$B" --out final
job report15.py report "$OPENED" "$FIXED"
```

原生佇列由長檔開始，每工以檔案鎖認領一條曲線。`SCORECACHE02` 以版本、環境、模式、真值、官方窗、長度和曲線作鍵；完整 `get_metrics`、快算分庫。額外用 `judge13.native` 的 `generate_curve(...,'opt',250)[-1]` 每個檔案與原分組合獨立重算一次，相同組合核摘要後共用查核值。`full` 是舊介面另列的全閾值診斷，正式分數在 `VUS-PR`。`N0` 是 VP2 的重現。`geometry15.py` 另驗歷史 D0；`report15.py fixed` 用獨立事件交集核固定兩讀出，僅在開標後算上界。`report` 須待全部原生和獨立核對完成。

本輪先用七工，獨立幾何與固定遮罩工作釋出名額後，以 `bash ../night15/launch15.sh "$OPENED" 3 logs2` 再加入三工，同用原先的佇列與計分程式。`attrition15.py` 與 `audit15.py` 為開標後的解釋性分析，只取固定臂。首輪手動的曲線摘要與真點重分配核對，可用 `audit15.py` 重建，另給原機摘要則驗證原清單。

完成後另執行 `job reconcile15.py "$OPENED" "$FIXED" "$ALARM" "$CURVES" "$REPORT"`。`ALARM` 為 `alarm/private_alarm_receipt.json` 的 SHA-256，`CURVES` 為 `audit15.py` 的 DIGEST_ROSTER，`REPORT` 為 `report15.py report` 的 RANK。這一步核對每檔每臂的原始曲線摘要、獨立計分結果、兩種固定讀出各八個欄位，沒有重選臂或改候選。私有收據和逐案記錄留在原機。

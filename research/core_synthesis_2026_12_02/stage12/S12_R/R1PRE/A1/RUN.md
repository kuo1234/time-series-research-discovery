# MGH A1 執行紀錄｜睡眠 EEG 覺醒的單領域轉移

依 `ab214623`，取代舊草案的取得、S7、排程與判定段落。此次只取得訊號與表頭，禁止開標。先由 lab 取得兩份名冊；PhysioNet 的 `RECORDS` 指向其公開 S3，原下載器拒絕 302，改直接取相同版本公開物件，與根清單中的 SHA 逐位相符。`6820217e` 已在任何訊號前推送 `LOCK`、根目錄兩檔、994 人三種預期 SHA 與 `order.csv`；A1 的 id 採 `RECORDS` 原始 record 名，另有不可逆摘要前 24 位作作業 ID。B1 第一人表頭先核 SHA、確認 `16+24`、200 Hz、C3-M2。無更新壓縮檔或標註請求。

## 變更與血緣

* `score_new.py --a1` 依 §4.4 跳過逐人 S7 重算、拒絕混用抽樣 profile，增加載入器 SHA、切點與單位硬檢查。無旗標保留壓測行為，`windows.py`、`transfer.merge`、`readouts.py` 不變。僅在三機各自 `~/explore_2612/S12_R1PRE/a1work/` 工作，不改共用載入器。
* `fetch_a1.py` 在 lab 用相同公開 S3 版本、僅固定正規式白名單、禁止轉址；核 SHA 後暫存抽取，逐人保留 `audit/`，正常退出自動刪原始。CPU 四路，網路失敗有限重試；雜湊／結構異常全局 `STOP`。不遞補。按批核完才寫 `ready.json`，不靠查分決定次序。
* 依 SCOUT9 的 1,120 DEV 血緣清查：MGH 睡眠室 200 Hz C3-M2 PSG 為 EEG；UCR apneaecg 為睡眠呼吸暫停 ECG、BIDMC 及其他呼吸衍生為不同記錄／訊號，未見相同 MGH CinC18 原始記錄。另核 `groups_v1`、`dev_series_v1`、R01 559 來源 ID、完整／截斷數位與物理量的 little-endian float64 及 S4 標準化 SHA；先前納入的 MGH 人也列入。無法依匿名 ID 排除同一人跨院就診。片段篩查只對 lab 有原始波形的 586 DEV（含全部 559）與各批可用截斷輸入做 1/2/4 步幅、1024 點、半窗步進的標準化指紋，略過低資訊片段。這只能偵測部分重疊、縮放與抽點關係；不能證明任意時間偏移、重採樣均無交集。

## 主機端

* 2026-12-19 02:05:19Z：lab2 的 `cc5f582413ca8dc109bdfeab` 在載入器啟動閘門遇 17 < 20 GiB，舊排程全域停止。停機後 43 個 B2 目錄中 42 個有 `done`（含停派後收尾的兩個），逐一核過輸入、輸出 SHA、主機、程式和權重。第 43 個在 lab 只有 owner，lab2 output 為空；原 job 移至 `a1work/gate-cc5f582413ca8dc109bdfeab`，lab 留 `STOP.gate-cc5f` 和 `owner.gate-cc5f`。02:22Z 續跑，kuo 接回該人，lab 正常領件，lab2 可用 10 GiB 等待。
* `queue.log` 的 `WAIT_RESOURCE` 只暫停該主機 600 秒，lab2 每次領件前以 `free -g` 重查 20 GiB。已領件的 `REQUEUE` 限主機及輸入 SHA 相符、退出碼 1、空 output、只有 owner，且為 `assert_runtime_gate` 的記憶體、GPU 程序數、vLLM 明確拒絕或 kuo 啟動前已有超過兩個 GPU 程序。釋放 owner，下一台按原順序領件；同機再試先保存拒絕紀錄，lab2 按本次請求讀回結果。其他計分錯誤、部分輸出、SHA 或版本不符全域 STOP。kuo 維持單工與 .25 份額。

* 下載續跑修正：原有 90 秒 socket timeout 無法限制慢速傳輸的總時間。核對 PID 後停掉舊下載與等待中的舊排程，清掉 `tmpjzxy3dqs` 未完成檔，沿用原 `order.csv` 和已核 15 人。改成四路持續補位，socket 60 秒、單檔子程序 300 秒硬上限，逾時刪除部分檔後重試，SHA 不符直接停。以 `available.json` 原子發布每位通過檢查的輸入；工人從當時已核准者依 A1 順序領取。`ready.json` 仍只在全批納排核完後產生，合片必須等該檔。原 15 份表頭均僅含記錄規格與 13 個訊號規格；舊 audit 原文只留 lab，新增 audit 不再存原文，公開版只取允許欄位。

* lab `~/explore_2612/S12_R1PRE/A1/` 是唯一佇列。`download.status`、`download.log` 為下載，`queue.status`、`queue.log` 為排程收集，`{kuo,lab,lab2}.status` 為各自等待或領件狀態。`B*/shards/<id>/owner` 固定領件、`done` 記起迄與狀態。遇 `STOP` 停止派件並保留紀錄，人工核查前不可重新啟動。收集後 `B*/batch/manifest.json`、`hashes.json`、`audit.json` 的 SHA 在 `B*/complete`。完整 NPZ 留主機。推送、遠端回讀核對與逐批鎖定另外進行；只有主模型可在該批鎖定後開標。
* 三機各單 GPU，一機一工人。lab、lab2 在每次領件前，由 lab 核 R2 `collect.status` 存在、非空且非 RUNNING，並從 `nvidia-smi` 的 GPU PID 查 PERIOD10 命令及自身程序工作目錄，任一未過則等。兩機 RSS 約 24–26 GiB，無雙工餘量。kuo 單機曾達 35.44 GiB RSS，兩工可能放得下，但與 KUO8 同卡，保守單工，啟動前最多另兩個 GPU 程序，研究版每程序 .25。另等 `stress3` 成功及載入器 SHA 相符。
* lab→lab2 以既有 SSH；lab→kuo 兩向 SSH 都沒有已授權金鑰，未新增登入權限。改以雙向 TLS、作業專用自簽憑證互釘、kuo 私網位址的單一工作服務，只接受本批 300 個 ID、定長上限的 NPZ、固定計分命令與指定產物。私鑰各自留機器，無入庫。完成後自動關閉，另設四天期限。`nohup setsid` 常駐啟動 lab 下載與佇列及 kuo 服務，lab2 任務亦獨立啟動；控制與收集不依賴 Mac。斷電／主機重開或遭強制終止仍須人工核查並續跑。

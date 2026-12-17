> **Owner gate｜Part V 暫停標籤評估。** Review 4 對 Part V 評估程式／執行流程的修正由 Owner／主模型控管；不得操作 runner、eval_part_v.py、評估 metadata 或其 hold 檔，也不得恢復 E0 標籤讀取。任何需改 Part V 條款或程式的工作先交 Owner 決定。本報告以下只記錄狀態與非 Part V 工作，不代表解除 hold。

# Stage 12 夜間交接｜2026-12-17

## 截至 02:40 CST

- **事實｜結果收集**：`S12_X/SHORT/`、`S12_X/LAYER/` 目前只見 `ARMS.md`，尚無 `REPORT.md`；指定的 kuo repo 路徑也未見這兩個輸出目錄或相符執行程序。沒有重啟任何程序。既有工作狀態可能在其他 session，繼續等報告。
- **事實｜PREFIX**：lab 上 `S12_PREFIX/run.sh` 與 `prefix.py` 仍在跑（PID 225129/225608）；最新可見 `run.log` 為 P2 第 261 條，`run_f2pref.log` 的合成測試通過後仍等待 GPU 主計分完成。GPU 有工作佔用，未干預；尚無 `REPORT.md` 或完成狀態檔。
- **事實｜Part V**：尚未計算任何 V 指標；SHORT／LAYER 未完成且尚未到 10:00 截止，因此未寫追加候選條款，也未啟動 GPU 試跑。
- **事實｜Git**：工作樹在 `research/stage4-2026-12-06`，HEAD `c9b3d04` 同時等於遠端 core 與 stage4 refs。本地 `research/core-synthesis-2026-12-02` 落後 349 筆；已切回同步分支，未改動或清除任何未追蹤檔，後續從同步 HEAD 按指定 refspec 推送。
- **事實｜能力限制**：此 session 沒有 spawn-agent 工具；未另派 luna。既有 SHORT／LAYER／PREFIX 工作不重做。
- **事實｜新探索設計**：建立 `S12_X/CALIBRATION/PLAN.md`；先只鎖定既有 11 條探索樣本上的 median/IQR、prefix-rank 與固定 split-prefix KS 可靠度權重對照。L6 快取為 FP16，結果不得外推到 Part V FP32 W6。計畫已寫定；尚未算新指標。

## 判讀與下一步

- **推論**：校準與配重值得在已曝光 E 樣本上做小型機制探索，但 11 條及 FP16 W6 的範圍不足以改寫 V 主臂或宣稱泛化。
- 等 SHORT／LAYER／PREFIX 報告後先核對附帶重建腳本、樣本池與標籤邊界；完成一項即更新本報告、日誌、PR #123 與審查快照。
- 若 12-17 10:00 CST 前 SHORT／LAYER 仍無報告，Part V 只跑預登記主要與既定次要比較；追加候選不納入。先做不看標籤的 5 條成本試跑並提交 `S12_FUSE/V/COST.md`，再依 PREREG 全量。
- CALIBRATION 只有在 PLAN 提交後才可計新指標；Part V 驗證池 `E == 0` 不得被任何探索臂讀標籤。

## 02:54 CST 補記

- **事實｜實作**：`S12_X/CALIBRATION/` 已有前綴校準、rank、可靠度權重、逐點融合與封存分數重建腳本；7 個純函式測試通過，`py_compile` 通過。`Z50`／B0 選窗與 Part E 精確對照設為執行時硬檢查。
- **事實｜邊界**：尚未執行 `run.py`，沒有新增標籤指標；接下來是既有 11 條的 CPU-only 探索，不用 GPU。
- **推論**：執行前仍需確認腳本的來源、雜湊與 Part E 對照；任何 Z50 不一致即停止，不讀 E==0。

## 02:57 CST 補記

- **事實｜啟動錯誤**：首次 GB10 CPU 重播立即因 `EDIR` 相對路徑錯置而終止，尚未開啟任何事件或序列標籤、未算指標，也未使用 GPU。已將資料目錄修正為 `S12_X` 的同層 `S12_FUSE/E`；修正後尚未重跑。
- **事實｜資源**：GB10 上 SHORT 的 GPU 程序可見且仍在跑；未觸碰該程序。校準工作僅 CPU。
- **推論**：此為路徑 bug，非設計偏離；只有在完整分數 SHA 和既有 B0/Z50 對照通過後才接受重播結果。

## 03:04 CST 補記

- **事實｜重播前檢查**：修正路徑後，啟動在檢查 Part E 對照列數時再度中止；原因是檢查器把所有既有 E 系統都納入，未限於 B0 與 mean+W6。中止點早於讀取原始序列標籤與新指標計算。
- **事實｜修正**：檢查器現只選 B0／mean+W6，新增篩選回歸測試；7 個純函式測試及語法編譯通過。第三次重跑尚未開始。
- **推論**：兩次均為重播前控制流程錯誤，不是實驗結果；`E == 0` 未讀取、未計分。

## 03:08 CST 補記

- **事實｜CALIBRATION 完成**：11 條 E==1／9 組、7 臂共 77 列 CPU 重播完成。完整逐點 archive SHA 通過；B0、Z50 的選窗、命中、AP、VUS-PR 均精確重現 Part E。Z50 命中 5/11、救回 #387／#806、無流失；固定 B0:W6=25:75 命中 6/11、另救 #048、無流失；rank 50:50 命中 4/11；KS 可靠度融合回到 B0 3/11。細表與限制見 `S12_X/CALIBRATION/REPORT.md`。
- **事實｜資源與資料**：此探索未使用 GPU；未讀取或計算 E==0 帶標籤指標。Part E 的 L6 是 FP16，不可外推至 Part V FP32。
- **事實｜報告選樣瑕疵**：在只讀選取 Part V 計時樣本的 metadata 查詢中，曾誤把 L.csv 的 `normal` 欄當作 `train_end` 輸出；該查詢未排序或選候選臂、未計算新指標。已停止使用該欄；後續只按去重 ID 與 T 選成本樣本，並把此讀取瑕疵揭露在交接。
- **推論**：小樣本支持「融合依賴配重」但不足以選權重。Part V 主要／次要比較不改；SHORT 尚在跑。

## 03:10 CST 補記

- **事實｜SHORT／LAYER**：kuo 上 SHORT GPU PID 2051707、LAYER GPU PID 2165828 仍在執行；兩者均未干預。SHORT 的 `gpu_stats.csv` 仍是部分輸出；LAYER 有中間 summary/metrics 與表格重建程式，但兩者都尚無最終 `REPORT.md`，所以未審核候選或挑選 Part V 追加臂。
- **事實｜Part V**：尚未做 COST 計時，也未算 V 指標。兩個既有 GPU 工作仍在執行，先不競爭 GPU；`COST.md` 與計時試跑待資源可用後執行。10:00 截止時若 SHORT／LAYER 未完成，僅依固定 `PREREG_S12_FUSE_V.md` 執行，不追加候選。
- **事實｜CALIBRATION 封存**：報告及 `out/{results,weights,summary}.csv`、`manifest.json` 均小於 5 MB；程式與輸出 SHA 已在本地核對，僅選定這些小檔進 Git，不納入逐點大檔或其他工作線產物。

## 03:15 CST 補記（稍後已更正）

- **更正前誤判**：那次查核誤連到 kuo 而非 lab；「目錄／程序不存在」結論無效，已由下方 03:19 的 lab 查核更正。
- **事實｜GPU**：SHORT PID 2051707、LAYER PID 2165828 仍在執行；兩者均未干預。

## 03:19 CST 更正與續行

- **事實｜PREFIX（lab）**：`ssh lab` 確認 `~/explore_2612/S12_PREFIX/` 存在，`run.sh` PID 225129、`run_f2pref.sh` PID 232137 存活，`exit.status` 尚未產生、最終 `REPORT.md` 尚未出現；先前連到 kuo 所得的「消失」結論撤回。依 owner 更新：第一輪 559/559，第二輪 GPU_DONE，03:00 CST 開始 CPU metrics；之後跑 `metrics.py check`，再跑 F2-PREF GPU。repo 副本為 `stage12/S12_PREFIX/`；Astra 子代理負責修重現流程並於完成時寫報告，我只等待，不重啟或代改。
- **事實｜自動等待**：背景監看分別等待 SHORT／LAYER 的最終 `REPORT.md` 和 lab 的 `exit.status`；SSH 斷線每 300 秒自動重試，收到完成通知後再收集與審核。
- **事實｜Part V COST**：依 owner 指示立即並行試跑；SHORT .15、LAYER .25、本試跑最多 .25，配置上限合計 .65。僅跑 5 條最長 E==0 的無標籤 W240 編碼／讀出，不讀 label、不算帶標籤指標。全量等待 10:00 追加候選期限，或 SHORT、LAYER 完成且 ADDENDUM 已提交。
- **Z25 限定**：CALIBRATION 的 25:75 是看過這 11 條既有 Part E 結果後才固定的敏感度臂；雖先於 CALIBRATION 重播登記，仍非獨立理由，不列 Part V 追加候選。

## 03:49 CST COST 前置錯誤與修正

- **事實**：首個 COST 程序 PID 2383778 因遠端 repo 副本沒有 `S12_FUSE/L/series.csv`，在候選讀取前 status 1 結束；未載入序列／標籤，未計算指標，原 log/status 保留。
- **修正**：成本程式改讀 `S12_FUSE/V/cost_metadata.csv`，只含 450 條 E==0 的 `id,T,train_end`，不含 E 或結果欄；按 T 遞減、ID 字典序選五件。三項遠端測試與依賴匯入前置檢查通過，待重新啟動無標籤試跑。
- **03:52 CST 重啟**：新程序 PID 2449822，輸出隔離於 `cost-output-retry1/`，GPU fraction 上限 .25；試跑完成通知器已啟動。未讀標籤、未算帶標籤指標。

## 04:51 CST 更新

- **COST retry1**：首條樣本已完成編碼、L12-B0 精確 parity、四項讀出及校準／pool 計時，寫 `timings.csv` 時因輸出路徑相對於已變動的工作目錄而 status 1；無標籤載入。已保留部分輸出與錯誤紀錄，改為絕對輸出路徑後另開目錄重跑。
- **PREFIX**：lab 的主流程 `exit.status` 是 exit=0（20:48:24 UTC），但 F2-PREF wrapper PID 232137／Python PID 256148 仍跑到 547/559，`exit_f2pref.status` 與最終報告未出。主流程 `check.json` 顯示 `pass=true`、`original_rule_pass=false`（FFF 110/489 超容差，最大差 .0001014374；PPP 489/489 exact；FFF-vs-P1_OFF 489/489 identical）；先不下結論，待 Astra 核對。監看已改等 `exit_f2pref.status`，300 秒自動重連。
- **COST retry2**：絕對輸出路徑修正已提交，遠端四項測試通過；PID 2842963 用新目錄 `cost-output-retry2/` 重跑，GPU fraction ≤.25，未讀標籤。

## 05:00 CST 審查與交接決策

- **Owner 決策**：跨模型審查略過，不呼叫任何外部 CLI；Codex review 由 owner 透過 PR #123 安排。
- **交付要求**：每項結果均須寫清報告、重建腳本／命令、輸入與產物識別（含必要 SHA）、以及核對步驟和預期結果；失敗嘗試亦保留並標示其資料存取／計分邊界。接下來依預登記條款及既有日誌判斷，不等待額外確認。

## 05:40 CST 更新

- **事實｜PREFIX 完成**：lab `~/explore_2612/S12_PREFIX/exit_f2pref.status` 為 `exit=0 2026-12-16T21:26:01+00:00`；`run.log` 主流程也為 exit 0。`check.json` 的 PX-A1 gate 通過（ppp 對 FIX240-PREF 489/489 最大差 0；fff 對同機 P1 OFF 489/489 逐點完全相同）；原跨機 FFF 對 FIX240 規則仍有 110/489 超過 1e-9、最大差 0.0001014374，保留為 `gate_deviation`，不是隱去。四條遮罩校準 F1 重算差為 0，其餘 485 條無覆寫。
- **核對**：lab `outputs.sha256` 五項均通過；本機 `python3 research/core_synthesis_2026_12_02/stage12/S12_PREFIX/reproduce_tables.py --check` 全表重建相符（1,716 個檢查格、容差 1e-12）；`python3 -m unittest -v test_replay.py` 3 項通過；`git diff --check` 通過。只重播既有 CSV／JSON，不重跑 GPU、不重新載入原始標籤。
- **結果判讀**：489 條／166 組上，N −.1587、C −.0679、R +.0087；C×R +.2868。F1−ppp +.1134（dev +.0946、validation +.1322），符合既定門檻；其餘 F1+L、L、F2、F2-PREF 未達。F1 仍比離線 fff 低 .0936；70 條因冷啟動時不足 3 個合法前綴參考而排除。數字是回溯測試段評分，不能當作實際線上及時告警證據。
- **產物定位／SHA**：`S12_PREFIX/REPORT.md` `c9c188e8fbd8d7f4c9cef16f218b4e0c77ea7bf06e2d3722e431e58c0a8bed7d`；`series.csv` `76ca4d8f52bead27daf10189e397596e729d62ee74e327f36b00043a3365e9fd`；`results.json` `e7804f5ff715daeed676c296cb557aa40a710d4e5c2a8fd82fad9ddfc70a48ca`；遠端輸出 manifest `outputs.sha256` `3d621255206489e545d2d6dada9f695fb220d758d0944cf8510ea59a266240f2`。五項清單含 `arms.json`、`controls.json`、`check.json`、`priors.json`、`priors_pref.json`。重建命令見 `S12_PREFIX/METHOD.md`；主表命令如上。
- **線上後續方案**：新增 `S12_PREFIX/ONLINE_PLAN.md`；聚焦 F1 的逐窗因果發布，並在固定 N=F1 下以 C/R 2×2 拆解自有前綴與跨來源前綴；限定 E==1 與合成資料，E==0 不新增帶標籤指標。方案尚未執行，沒有啟動 GPU。05:40 查詢時 lab GPU 為 0% 使用、27 MiB／46,068 MiB；後續單一成本／探索程序可在 owner 資源鎖定後開始。
- **其他工作線**：COST retry2（PID 2842963，kuo）仍在跑；SHORT／LAYER 本機副本仍只有 `ARMS.md`，沒有 `REPORT.md`。未干預，仍待收取與審核。

## 05:52 CST 範圍稽核與工作狀態

- **PREFIX E==0 範圍更正**：收表命令 `metrics.py compare` 進入 `compare_calibrations()`，對 005、013、026 NAB 與 147 MSL 四個遮罩校準目標讀取測試段標籤，並計算舊／新校準的固定候選召回及官方指標；四者在 `S12_FUSE/L/series.csv` 均為 E==0。這是既有後處理診斷，不是預登記 Part V 比較或乾淨的 E==0 確認。報告與方法已補明限制；四條分數 parity（max diff 0）為不讀標籤的核對。此次只讀程式、校準目標 ID 與 E 欄 metadata，未新增讀取標籤或計算指標；保留原產物，不重跑 compare。
- **COST retry2**：kuo PID 2842963（Python 子程序 2843106）仍執行；`cost-output-retry2/` 目前只有 `samples.csv`，尚無完成 status／timings。查詢時 GPU 利用率 96%；未干預。
- **SHORT／LAYER**：kuo SHORT GPU PID 2051707 仍執行，最新 `gpu_full.log` 為 35/109；LAYER PID 2220001 仍執行於序列 #459（T=200000）。均無最終 `REPORT.md` 或退出狀態，未干預。
- **06:02 CST 狀態續查**：COST retry2 仍執行，`timings.csv` 已有 1 條樣本計時、尚無退出狀態；SHORT 仍為 35/109；LAYER 剛完成 #499 並開始編碼 #504。均未干預。

## 06:04 CST 主機分工與範圍澄清

- **Part V 主機**：全量固定在 kuo 執行，不搬到 lab。`PREREG_S12_FUSE_V.md` §2 要求新編碼 L12 讀出逐點重現 Stage 7 release FIX240；已知 lab A6000 對 kuo 的 PREFIX 跨硬體差為 110/489 條超 1e−9、最大約 1e−4。
- **線上 PREFIX 探索主機**：lab A6000 適合線上前綴 E==1／合成探索，因既有 PREFIX 也在該機計算，可維持同機比較。`ONLINE_PLAN.md` 已補主機分工；目前未啟動，開始前要再次核實 GPU 空閒與資源鎖。
- **E==0 範圍澄清**：四個 E==0 標籤只用於既有 S12-PREFIX 校準後處理診斷；未涉及 S12-FUSE Part V 候選分支或選法，所以不影響 Part V「未參與候選選法」性質。診斷仍不作乾淨 E==0 確認或選臂依據。

## 09:33 CST Part V COST retry2 完成

- **事實**：kuo（hostname `spark-3994`）`cost.retry2.status=0`。5 筆最長 metadata 樣本計時完成；manifest 宣告 `labels_loaded=false`、FP32、GPU memory fraction 0.25。新編碼 L12-B0 對 Stage 7 每筆 max abs diff 均為 0。輸出 SHA、metadata 選樣重建及本機 4 個 `test_cost_trial.py` 測試均通過。
- **成本判讀**：每筆 elapsed 中位數 3364.2 秒（56.1 分）、範圍 2501.7–3446.5 秒；五筆 per-sample elapsed 加總為 16025.9 秒。SHORT／LAYER 有重疊執行，這是共享 GPU 負載下的成本，不是隔離 latency benchmark；五筆中兩個 ID 的 raw-x SHA 相同，僅四種不同訊號輸入。不能直接線性外推全量時長／記憶體。
- **產物**：[`S12_FUSE/V/COST.md`](S12_FUSE/V/COST.md)，SHA-256 `bf53dd98a2b830dc485e310b63e463549de478652e2010f7a46f0b5bcd7d0490`；manifest `82b5007b700824c1ca6e2b4ee55d969e678fbfb432faefd61db85b55b74c27fa`；samples `06fff423e1b3817057a5a03bf563d2b2c7c769158786f9cca5eb56bf2aa654cd`；timings `40e068e6a8241b1e392974bdde130ba319cc2c117cb6bcff467bcd246546bd40`。attempt0／retry1 的失敗 log/status 也保留。報告內含原始重建命令、輸入／程式／模型 SHA 及預期驗收結果。
- **其他工作線**：09:33 CST SHORT 進度 61/109；LAYER 正在處理 #80（T=190050）；兩者仍執行，未見最終報告，未干預。

## 13:12 CST 更新

- **事實｜SHORT／LAYER 收件核對**：kuo 上 SHORT PID 2051707 最新 log 為 83/109；LAYER PID 2220001 仍在編碼 `UCR2021::186_UCR_Anomaly_resperation1_100000_110260_110412`（T=200000）。兩者仍存活，沒有最終 `REPORT.md` 或退出狀態；未讀取部分結果作選臂、未重啟或干預。10:00 CST 追加候選期限已過，SHORT／LAYER 不追加 Part V 候選。
- **事實｜Part V**：kuo `S12_FUSE/V/out/full` PID 1224187 仍執行，最新 log 198/450；`run.status` 尚未產生。未讀標籤，未計算帶標籤結果。
- **事實｜線上 PREFIX 無標籤成本 preflight**：lab `online/run.status=0`；6 項 `test_online.py`、固定批次 `ONLINE_PPP_PARITY_PASS`、既有 `S12_PREFIX/test_prefix.py` 9 項均通過。固定 E1 cohort 109 條／9 組（SHA `814c21a00f2e4629532e3645ca527ee09e9bd34c6428a441f83ddacd6cd4e047`），無標籤成本 pilot 選最長序列 `UCR2021::186_UCR_Anomaly_resperation1_100000_110260_110412`（T=200000、train_end=100000），K=16，8 個 donor groups 共 16 個前綴窗；`labels_read=false`。四個 C×R 臂均完成。
- **成本／資源判讀**：端到端 38.48 秒（模型載入 6.35 秒、目標 F1 encode 18.46 秒、C/R fit+score 12.36 秒），讀出 0.248–0.293 秒／千個 prefix+test scored windows。GPU peak allocated/reserved 為 1.205/1.451 GB，低於 0.25 fraction 上限；host peak RSS 9,709,992 KiB，結束後 MemAvailable 28.25 GB。13:12 查詢時 lab GPU 27 MiB 使用、45,481 MiB free、0% 利用率；共用 `resource.lock` 無持有者。此成本 gate 僅覆蓋 K=16 的單一最長序列，不代表五個 K 的全 cohort 成本或全量記憶體。
- **產物／SHA**：`S12_PREFIX/online/out/preflight/preflight.json` SHA-256 `12ff25a5e8fc78e24239969ff91767572e0703e848eed52dd9dfe3fef4df3a7b`；`SHA256SUMS` `edc89a47aaf993ae62f45c79c4987daf20b39b63653caf4fc9862585173997ac`。lab 與本地副本 checksum 均通過。完整時間、各臂成本、donor 與來源 SHA 在 JSON；preflight 未讀 E1 標籤、未產生帶標籤結果，也未啟動 109 條正式分析或 synthetic fixture 評分。
- **決策／下一步**：K=16 無標籤 preflight 通過，但目前只驗證單一最長序列與 K=16；正式五 K 的 109 條分析尚未啟動。先補齊最高 K／全 K 的資源成本判斷與可續跑正式 runner，再依同一 `resource.lock` 執行；仍限 E1／synthetic，不讀 E0 標籤。
- **Review 4 程式稽核更正**：K=16 preflight 的 `Cself/Rcross` reference IDs 誤指到 self bank；該臂與 `Cself/Rself` 的 test-score SHA 相同。因此上列 K=16 僅作 F1 encode／self-fit 的歷史成本參考，不是有效四格 C×R、R-cross 或 cross-readout 成本證據。舊檔保留、不覆寫；K=256 cross gate 會用修正後獨立 reference-bank layout 重跑。K=1,500 self-only 不受此 indexing bug 影響。

## Review 4 後續成本與 runner 續記

- **K=1,500 self-only gate**：lab `out/review4_k1500_self/preflight.json` 完成，`labels_read=false`，最長目標仍為 T=200,000。端到端 64.78 秒；GPU peak allocated/reserved 3.27/3.87 GB，process peak RSS 14,864,260 KiB（約 14.17 GiB），結束後 MemAvailable 27,114,229,760 bytes（約 25.25 GiB）。單一 self arm 1,663 prefix 與 1,663 test queries 均可計分。這些為 preflight 實測成本紀錄；GPU/RAM 空閒等待政策已依 Owner 最新指示移除，仍需 K=256 cross gate 完成後進入全量。
- **產物 SHA-256**：`preflight.json` `5608ae19ff467ae441017d52c00bceecef35a944e0426407277d64f06f3daa72`；`SHA256SUMS` 檔案 `492893a25085231299b4053f93d60762b15c8f0752cf83563ec698e62f41ce1b`。保留在 lab `~/explore_2612/S12_PREFIX/online/out/review4_k1500_self/`。
- **正式 runner**：新增 gated/resumable `run_online.py`。它先驗 K=1,500 self-only、K=256 cross 四臂及 cohort/config/model/source SHA、quota 與 cost-gate 資源記錄，之後才讀 E1 labels；啟動腳本只用共用 `resource.lock` 防重複，不等待 GPU/RAM，也不因共用 GPU 上有其他程序而拒絕啟動。K=1,500 明確維持 self-only，synthetic 使用固定 seed/event 與 period 24→48、noise SD 0.04。逐序列輸出 scores/record SHA，支援中斷續跑及 `--rebuild-only`。本機／lab `test_online.py`＋`test_online_runner.py` 23/23 通過，py_compile、bash -n、diff check 通過。
- **待辦狀態（先前截點，以下續記已更新）**：K=256 cross gate 原先被 GPU process-list 等待條件阻塞；不再等待 SHORT／LAYER。後續啟動狀態及 E1-only 部分執行見下方 Owner 續記；E0 labels 與 Part V hold 不變。

## 第四次審查後續（Luna｜非 Part V）

- **PREFIX E0 更正**：`metrics.py compare` 的兩條讀標籤路徑共涉及六個 E0 ID：遮罩診斷 005／013／026 NAB、147 MSL；常數前綴更正 531／534 SMAP。140 MSL 在該路徑讀標籤前排除。已更正 `METHOD.md`、報告產生器及重建後的 `REPORT.md`；既有帶標籤產物只作範圍揭露，不重跑 compare、不作確認證據或選臂依據。
- **唯讀收表**：`collect.sh` 現要求既存 `calibration.json` 與 `calibration.sha256` 並驗證雜湊；移除 SSH compare 呼叫。`test_collect.sh` 覆蓋缺檔時先於 SSH 以 status 2 停止，以及完整 mock 收表不呼叫 compare；校準檔與五項遠端輸出 SHA 均通過。此切片不讀取新標籤。
- **CALIBRATION 解讀／provenance**：`ZR` W6 權重 20.56%–26.17%；10/11 條完整入選窗與固定 `Z75`（25% W6）相同，二者皆命中 3/11。報告以 Z75 作固定對照，不把近似固定配重歸為 KS 獨立增益。manifest 加入 `calibration.py` SHA `f0907d50…383957`、`evalx.py` SHA `e4e5e9fe…b7ce4`、E1 main 樣本身份與資料雜湊；manifest writer SHA `ca6c36b7…fbc3b0`。本機沒有原始 `points.f64`，故只補 manifest provenance、未重算分數；三個 CSV 輸出 SHA 不變。8 項單測通過。
- **線上計畫修訂**：`ONLINE_PLAN.md`／`online/config.json` 已凍結 Review 4 donor feasibility、no-replacement 規則、因果 unavailable 策略與 release/stitch/NMS 時間語意。最長目標 K=3/16/64/256 的配額測試通過；跨來源 K=1,500 不可行。K=1,500 self-only 無標籤資源 gate 已完成；修正後 cross K=256 gate 與全量啟動結果見下方 Owner 續記。新增 future replacement／NMS 時鐘 CPU 合約測試；preflight audit 找到並修正 Cself/Rcross bank alias。K=16 舊 pilot 限作部分成本參考。
- **Part V**：hold 仍有效；本報告開頭標示 Owner gate。此續記未操作 Part V runner、評估器或 hold 檔，未讀 E0 標籤。

## Owner 指示｜lab 共用資源啟動修訂

- 查得舊 K=256 launcher（本任務 PID 302931／runner PID 302932）因等待 `nvidia-smi --query-compute-apps` 回傳空清單而停住；當時 A6000 上另一使用者 PID 293519 正執行約 6.9 GiB 的 nanoGPT sweep。SHORT／LAYER 在 kuo，與 lab 無關。
- 依 Owner 最新指示，停止本任務舊等待程序，attempt exit status 記為 143，舊等待 log 保留為 `run_review4_k256_cross.wait-obsolete.log`；未觸碰 PID 293519。移除 `run_preflight.sh`、`run_online.sh` 的 GPU/RAM waits，並移除全量 runner 的即時 GPU/RAM 拒絕；兩者只保留 `resource.lock` 防止同一資源重複執行。兩個啟動腳本均記錄 PID／exit status，正式 runner 仍以 SHA、donor quotas 和兩個 cost-gate manifests 為標籤讀取前置驗收。
- `ONLINE_PLAN.md`／`online/ARMS.md` 已更新為共用 lab 不等 GPU/RAM 空閒、不干預其他使用者；程式與文件 commit `7e9f575f` 已推送至兩個研究 refs。本機與 lab 的 23 項 PREFIX 線上測試通過，shell 語法／py_compile 檢查通過。
- **K=256 retry1**：新版 launcher 的 CPU tests／PPP parity／既有 PREFIX CPU tests 均通過，但在任何 GPU 計時前以 exit 1 結束；原因是 launcher 預建 output dir，和 `run_preflight.py` 的 `mkdir(exist_ok=False)` 衝突。`review4_k256_sequence.retry1.status=1`、`out/review4_k256_cross.retry1.run.status=1` 與 log 已保留；控制流程未啟動 E1 全量，未讀 E1/E0 labels。已修正 launcher，將 PID／status 寫到 output directory 外，讓 cost runner 自行建立輸出目錄。
- **K=256 retry2 成功**：新版 preflight 的 CPU contract、PPP parity、既有 PREFIX CPU 測試全通過；K=256 四臂均有 1,663 prefix／1,663 test queries 且 score SHA 互異。`labels_read=false`；端到端 104.89 秒，GPU peak allocated/reserved 1.94/2.70 GB，process peak RSS 11,455,152 KiB（約 10.92 GiB），結束後 MemAvailable 26,474,020,864 bytes（約 24.66 GiB）。`run.status=0`、sequence preflight status=0。`preflight.json` SHA-256 `dc2b1c6febc66843f97ef47882052a0b162e8efce832a98a589447964ca0019b`；`SHA256SUMS` SHA-256 `06265cfd8345be735bce1b3ded3627e5b0eaf8523feecd7cbf13b3d4a5a45749`。
- **全量 retry1 失敗與修正**：runner 通過兩個 cost-gate manifest 驗收並開始第一條 E1 scoring；在 `Ccross/Rcross K=16` 遇到 self-prefix bank 不可用、cross bank 可用時，舊 joint-index 還預留缺少的 self-bank 區段，導致 query range 越界。`run_online.status=1`、`review4_online_sequence.status=1`；v1 manifest `completed=0`，只保留 partial scratch，無已完成逐序列分數。第一條 E1 label 已被讀取；未讀 E0。修正為按實際存在的 reference banks 動態計算 target offset，新增會先失敗、修正後通過的回歸測試；線上 tests 23/23 通過。舊 `out/full_e1_synthetic_v1/` 保留、不覆寫；完整重跑改用新的 versioned output dir。
- **執行狀態**：K=256 gate 已通過，不重跑。修正後全量已用 `nohup setsid` 啟動至 `out/full_e1_synthetic_v2/`；v1 partial output 與 failure status 保留，v2 使用新的 source-signature manifest。背景 launcher 後續自然結束、回報 exit 0；109 E1＋synthetic records、報表重建及 SHA 尚未由本記錄核收，交接代理唯讀驗證；E0 labels 未讀，Part V hold 不變。

## 交接給第五次審查代理

- **第四次審查收尾核對**：PREFIX 六個 E0 ID（005／013／026 NAB、147 MSL、531／534 SMAP）與保留歷史產物、不重跑 compare 的範圍修訂，以及唯讀 `collect.sh` 已在 `0fdc0d48` 完成並推送；收表要求既存 `calibration.json`＋SHA，缺件在 SSH 前 status 2 停止。此次重跑 `S12_PREFIX/test_collect.sh`、`bash -n` 均通過；既存 calibration SHA 為 `253c569535a6058410522584ce821d7db29f498223f68801e5cee671204a9a54`。
- **CALIBRATION 核對**：`7137bf4b` 已加入固定 Z75（B0:W6=75:25）對照與 provenance；ZR 權重 20.56%–26.17%，10/11 條完整選窗與 Z75 相同，兩者皆命中 3/11。`out/manifest.json` SHA-256 `39f1e95b4cdd443598c472b41daec7274d2c3179b2ef4217f942e1a5a4dd4f50`；內含 `calibration.py` SHA `f0907d50…383957`、`evalx.py` SHA `e4e5e9fe…b7ce4`、E1 main 樣本／資料身份及 manifest-writer SHA `ca6c36b7…fbc3b0`。本次 `test_calibration.py` 8/8 通過；未重算分數，三份 CSV SHA 不變。兩筆審查收尾提交都已包含在目前推送 refs。
- **Online F1（交 Opus）**：不再修改 `S12_PREFIX/online/` 程式、不殺除或重跑 v2。交接時最後遠端快照為 `manifest.json`=`RUNNING`、101/110，last ID `UCR2021::191_UCR_Anomaly_resperation9_38000_143411_143511`；runner PID 347915、launcher PID 347908。其後背景 launcher 自然結束並回報 exit 0；完整 manifest、109 E1＋synthetic records、報表及 SHA 尚未獨立核驗。`run_online.status=1` 是前一版 status，不能當作 v2 結果。第五次審查 §4.1 的 donor/query 來源索引與事件終點後才發布的命中判定，交新 Opus 代理依審查處理及唯讀驗證；不重跑成本 gate。
- **SHORT／LAYER（交 P0）**：依 Owner 指示不收件、不讀中間結果；停止了本 session 先前建立的兩個本機等待／收件迴圈（只停本機 watcher，未碰 kuo 上的 SHORT／LAYER runner）。後續由新的 P0 代理收取並核對。未再讀 E0 labels、未執行 compare、未操作 Part V；全量 runner 已 exit 0，最終輸出核收交新代理。
